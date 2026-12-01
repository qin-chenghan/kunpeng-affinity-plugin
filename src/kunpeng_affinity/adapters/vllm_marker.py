# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate the committed vLLM affinity marker contract."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from kunpeng_affinity.adapters.vllm_contract import (
    CAPABILITY_PROFILE,
    CONTRACT_VERSION,
    TRANSACTION_MARKER,
    invalid_transaction,
    require_transaction,
)
from kunpeng_affinity.core.identity import serialized_snapshot_fingerprint


@dataclass(frozen=True)
class CommittedVllmMarker:
    """Validated fields needed to reuse a committed affinity transaction."""

    owner_pid: int
    nodes: tuple[int, ...]
    mappings: tuple[Any, ...]
    resolutions: tuple[Any, ...]
    visibility_fingerprint: str
    requested_provider: str | None


def read_committed_vllm_marker(
    parallel_config: Any,
) -> CommittedVllmMarker | None:
    """Validate and decode the plugin marker attached to a vLLM config."""
    marker = getattr(parallel_config, TRANSACTION_MARKER, None)
    if marker is None:
        return None
    require_transaction(
        isinstance(marker, dict),
        "vLLM affinity transaction marker is not a mapping",
    )
    if marker.get("status") in {"PREPARED", "APPLIED"}:
        raise invalid_transaction(
            "vLLM affinity transaction is still being committed",
            code="TRANSACTION_IN_PROGRESS",
        )
    require_transaction(
        marker.get("status") == "COMMITTED",
        "vLLM affinity transaction is not committed",
    )
    require_transaction(
        marker.get("contract_version") == CONTRACT_VERSION,
        "vLLM affinity transaction contract version is unsupported",
    )
    owner_pid = marker.get("pid")
    require_transaction(
        isinstance(owner_pid, int) and not isinstance(owner_pid, bool),
        "vLLM affinity transaction has no valid owner PID",
    )
    require_transaction(
        marker.get("capability_profile") == CAPABILITY_PROFILE,
        "vLLM affinity transaction capability profile is unsupported",
    )
    require_transaction(
        isinstance(marker.get("transaction_id"), str)
        and bool(marker["transaction_id"]),
        "vLLM affinity transaction has no transaction ID",
    )

    fingerprint = marker.get("visibility_fingerprint")
    snapshot_json = marker.get("snapshot_json")
    require_transaction(
        isinstance(fingerprint, str) and bool(fingerprint),
        "vLLM affinity transaction has no snapshot fingerprint",
    )
    require_transaction(
        isinstance(snapshot_json, str) and bool(snapshot_json),
        "vLLM affinity transaction has no serialized snapshot",
    )
    require_transaction(
        serialized_snapshot_fingerprint(snapshot_json) == fingerprint,
        "vLLM affinity transaction snapshot digest does not match",
    )
    try:
        snapshot = json.loads(snapshot_json)
    except (TypeError, ValueError) as exc:
        raise invalid_transaction(
            "vLLM affinity transaction snapshot is not valid JSON"
        ) from exc
    require_transaction(
        isinstance(snapshot, dict),
        "vLLM affinity transaction snapshot is not a mapping",
    )

    mappings = snapshot.get("mappings")
    resolutions = snapshot.get("resolutions")
    metadata = snapshot.get("metadata")
    require_transaction(
        isinstance(mappings, list)
        and isinstance(resolutions, list)
        and isinstance(metadata, dict)
        and metadata.get("adapter") == CAPABILITY_PROFILE
        and len(mappings) == len(resolutions),
        "vLLM affinity transaction snapshot schema is invalid",
    )

    nodes = marker.get("written_nodes")
    require_transaction(
        isinstance(nodes, list) and bool(nodes),
        "vLLM affinity transaction has no written NUMA nodes",
    )
    require_transaction(
        all(
            isinstance(node, int) and not isinstance(node, bool) and node >= 0
            for node in nodes
        ),
        "vLLM affinity transaction has invalid written NUMA nodes",
    )
    require_transaction(
        len(nodes) == len(resolutions),
        "vLLM affinity transaction node count does not match its snapshot",
    )
    require_transaction(
        getattr(parallel_config, "numa_bind_nodes", None) == nodes,
        "vLLM affinity transaction field numa_bind_nodes was modified externally",
    )
    requested_provider = marker.get("requested_provider")
    require_transaction(
        requested_provider is None or isinstance(requested_provider, str),
        "vLLM affinity transaction requested provider is invalid",
    )
    return CommittedVllmMarker(
        owner_pid=owner_pid,
        nodes=tuple(nodes),
        mappings=tuple(mappings),
        resolutions=tuple(resolutions),
        visibility_fingerprint=fingerprint,
        requested_provider=requested_provider,
    )
