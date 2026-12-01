#!/usr/bin/env python3
"""Validate vLLM affinity decisions against the current real environment."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import importlib.metadata as metadata
from pathlib import Path
from types import SimpleNamespace

SKIP = 77


def _status_value(name: str) -> str:
    for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
        key, separator, value = line.partition(":")
        if separator and key == name:
            return value.strip()
    raise RuntimeError(f"{name} is missing from /proc/self/status")


def _numactl_policy() -> dict[str, str]:
    completed = subprocess.run(
        ["numactl", "--show"],
        check=True,
        capture_output=True,
        text=True,
    )
    fields: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        key, separator, value = line.partition(":")
        if separator and key in {"policy", "cpubind", "nodebind", "membind"}:
            fields[key] = value.strip()
    return fields


def _child(connection) -> None:
    connection.send(
        {
            "pid": os.getpid(),
            "cpus_allowed_list": _status_value("Cpus_allowed_list"),
            "mems_allowed_list": _status_value("Mems_allowed_list"),
            "numactl": _numactl_policy(),
        }
    )
    connection.close()


def _config(device_count: int, nodes: list[int] | None = None):
    parallel = SimpleNamespace(
        numa_bind=True,
        numa_bind_nodes=nodes,
        numa_bind_cpus=None,
        distributed_executor_backend="mp",
        data_parallel_backend="mp",
        nnodes_within_dp=1,
        data_parallel_rank_local=0,
        data_parallel_index=0,
        pipeline_parallel_size=1,
        tensor_parallel_size=device_count,
    )
    return SimpleNamespace(parallel_config=parallel)


def _parse_nodes(value: str | None) -> list[int] | None:
    if value is None:
        return None
    try:
        nodes = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise RuntimeError(f"invalid explicit node list: {value!r}") from exc
    if not nodes or any(node < 0 for node in nodes):
        raise RuntimeError(f"invalid explicit node list: {value!r}")
    return nodes


def _native_nodes(numa_utils, platform) -> tuple[str, list[int] | None, str | None]:
    query = getattr(numa_utils, "get_auto_numa_nodes", None)
    if not callable(query):
        return "unavailable", None, "native query symbol is missing"
    try:
        raw = query()
    except Exception as exc:
        return "error", None, f"{type(exc).__name__}: {exc}"
    if raw is None or raw == []:
        return "unavailable", None, "native query returned no result"
    count = platform.device_count()
    if (
        not isinstance(raw, list)
        or len(raw) != count
        or any(not isinstance(node, int) or isinstance(node, bool) or node < 0 for node in raw)
    ):
        return "invalid", None, f"native result violates contract: {raw!r}"
    return "valid", list(raw), None


def _expected_cpus(nodes: list[int]) -> set[int]:
    from kunpeng_affinity.topology.cpulist import parse_cpulist

    cpus: set[int] = set()
    for node in set(nodes):
        cpulist = Path(f"/sys/devices/system/node/node{node}/cpulist")
        cpus.update(parse_cpulist(cpulist.read_text(encoding="ascii")))
    cpus.intersection_update(os.sched_getaffinity(0))
    return cpus


def _spawn(
    hook,
    config,
    *,
    local_rank: int,
    process_kind: str,
) -> dict[str, object]:
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    with hook(config, local_rank=local_rank, process_kind=process_kind):
        process = context.Process(target=_child, args=(send,))
        process.start()
    send.close()
    process.join(timeout=30)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
        raise RuntimeError("real vLLM wrapper child did not exit")
    if process.exitcode != 0:
        raise RuntimeError(f"real vLLM wrapper child exited with {process.exitcode}")
    result = receive.recv()
    receive.close()
    process.close()
    return result


def _verify_binding(nodes: list[int], child: dict[str, object]) -> None:
    from kunpeng_affinity.topology.cpulist import parse_cpulist

    expected = _expected_cpus(nodes)
    actual = set(parse_cpulist(str(child["cpus_allowed_list"])))
    if actual != expected:
        raise RuntimeError(f"CPU binding mismatch: expected={sorted(expected)} actual={sorted(actual)}")
    numactl = child["numactl"]
    if not isinstance(numactl, dict):
        raise RuntimeError("child numactl evidence is invalid")
    if numactl.get("policy") != "bind":
        raise RuntimeError(f"memory policy is not bind: {numactl!r}")
    if set(str(numactl.get("membind", "")).split()) != {str(node) for node in nodes}:
        raise RuntimeError(f"memory node binding mismatch: {numactl!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("explicit", "native", "generic", "auto-fallback"))
    parser.add_argument("--explicit-nodes")
    parser.add_argument("--provider", default="iluvatar-runtime-pci")
    parser.add_argument("--ixsmi", default="ixsmi")
    args = parser.parse_args()

    if sys.version_info[:2] != (3, 11):
        raise RuntimeError(
            "Python 3.11 is required for vLLM + Iluvatar validation, "
            f"found {sys.version_info.major}.{sys.version_info.minor}"
        )

    version = metadata.version("vllm")
    if version.split("+", 1)[0] != "0.23.0":
        raise RuntimeError(f"vLLM 0.23.0 is required, found {version}")

    os.environ["KUNPENG_AFFINITY_MODE"] = "strict"
    os.environ["KUNPENG_AFFINITY_PROVIDER"] = args.provider
    os.environ["KUNPENG_AFFINITY_IXSMI"] = args.ixsmi
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    from vllm.platforms import current_platform
    from vllm.utils import numa_utils

    native_status, native_nodes, native_detail = _native_nodes(numa_utils, current_platform)
    explicit_nodes = _parse_nodes(args.explicit_nodes)
    if args.case == "explicit":
        if explicit_nodes is None:
            raise RuntimeError("explicit case requires --explicit-nodes")
        if len(explicit_nodes) != current_platform.device_count():
            raise RuntimeError("explicit node count must match visible device count")
        os.environ["KUNPENG_AFFINITY_VLLM_FORCE_GENERIC"] = "1"
        os.environ["KUNPENG_AFFINITY_IXSMI"] = "/nonexistent/priority-poison"
        expected_nodes = explicit_nodes
    elif args.case == "native":
        if native_status != "valid":
            print(json.dumps({"status": "skipped", "case": args.case, "reason": native_detail}))
            return SKIP
        os.environ.pop("KUNPENG_AFFINITY_VLLM_FORCE_GENERIC", None)
        os.environ["KUNPENG_AFFINITY_IXSMI"] = "/nonexistent/priority-poison"
        expected_nodes = native_nodes
    elif args.case == "generic":
        os.environ["KUNPENG_AFFINITY_VLLM_FORCE_GENERIC"] = "1"
        expected_nodes = None
    else:
        if native_status == "valid":
            print(json.dumps({"status": "skipped", "case": args.case, "reason": "native result is available"}))
            return SKIP
        if native_status in {"error", "invalid"}:
            raise RuntimeError(native_detail or "native query is invalid")
        os.environ.pop("KUNPENG_AFFINITY_VLLM_FORCE_GENERIC", None)
        expected_nodes = None

    from vllm.plugins import load_general_plugins

    load_general_plugins()
    hook = numa_utils.configure_subprocess
    if not hasattr(hook, "__kunpeng_affinity_original__"):
        raise RuntimeError("kunpeng affinity vLLM hook was not installed")

    device_count = current_platform.device_count()
    if not isinstance(device_count, int) or isinstance(device_count, bool) or device_count <= 0:
        raise RuntimeError(f"invalid visible device count: {device_count!r}")

    config = _config(
        device_count,
        explicit_nodes if args.case == "explicit" else None,
    )
    first_child = _spawn(
        hook,
        config,
        local_rank=0,
        process_kind="worker",
    )
    committed_nodes = config.parallel_config.numa_bind_nodes
    nodes = expected_nodes or committed_nodes
    if not nodes:
        raise RuntimeError("no NUMA nodes were selected")
    if expected_nodes is not None and committed_nodes != expected_nodes:
        raise RuntimeError(f"selected nodes changed: expected={expected_nodes} actual={committed_nodes}")
    transaction = getattr(
        config.parallel_config,
        "_kunpeng_affinity_transaction",
        None,
    )
    if args.case in {"explicit", "native"} and transaction is not None:
        raise RuntimeError(f"{args.case} priority unexpectedly created a plugin transaction")
    if args.case in {"generic", "auto-fallback"} and not isinstance(transaction, dict):
        raise RuntimeError(f"{args.case} did not create a plugin transaction")
    worker_results = [first_child]
    _verify_binding([nodes[0]], first_child)
    for local_rank in range(1, device_count):
        child = _spawn(
            hook,
            config,
            local_rank=local_rank,
            process_kind="worker",
        )
        _verify_binding([nodes[local_rank]], child)
        worker_results.append(child)

    engine_core = _spawn(
        hook,
        config,
        local_rank=0,
        process_kind="EngineCore",
    )
    _verify_binding(sorted(set(nodes)), engine_core)
    print(
        json.dumps(
            {
                "status": "passed",
                "case": args.case,
                "native_status": native_status,
                "native_detail": native_detail,
                "nodes": nodes,
                "transaction_status": (
                    transaction.get("status")
                    if isinstance(transaction, dict)
                    else None
                ),
                "workers": worker_results,
                "engine_core": engine_core,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
