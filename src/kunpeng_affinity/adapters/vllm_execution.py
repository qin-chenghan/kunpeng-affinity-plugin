# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply one resolved vLLM affinity decision around the native context."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from kunpeng_affinity.config import PluginMode
from kunpeng_affinity.core.errors import (
    AffinityDiscoveryError,
    AffinityIntegrationError,
)

DEFAULT_PARAMETER_NAMES = (
    "vllm_config",
    "local_rank",
    "dp_local_rank",
    "process_kind",
)


@dataclass(frozen=True)
class VllmCall:
    """Arguments and process metadata for one configure_subprocess call."""

    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    parallel_config: Any
    process_kind: str
    local_rank: int | None
    dp_local_rank: int | None

    @classmethod
    def from_invocation(
        cls,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        parameter_names: tuple[str, ...] = DEFAULT_PARAMETER_NAMES,
    ) -> VllmCall:
        bound = dict(zip(parameter_names, args))
        bound.update(kwargs)
        vllm_config = bound.get("vllm_config")
        return cls(
            args=args,
            kwargs=kwargs,
            parallel_config=getattr(vllm_config, "parallel_config", None),
            local_rank=bound.get("local_rank"),
            dp_local_rank=bound.get("dp_local_rank"),
            process_kind=bound.get("process_kind", "worker"),
        )

    @property
    def numa_bind(self) -> Any:
        return getattr(self.parallel_config, "numa_bind", "unknown")


def strict_failure(error: AffinityDiscoveryError) -> AffinityIntegrationError:
    return AffinityIntegrationError(
        f"strict vLLM affinity discovery failed [{error.code}]: {error}",
        code=error.code,
    )


@contextmanager
def automatic_affinity_context(
    *,
    current: Any,
    numa_utils: Any,
    mode: PluginMode,
    force_generic: bool,
    requested_provider: str | None,
    call: VllmCall,
    platform_factory: Callable[[], Any],
    resolver: Callable[..., Any],
    visibility_validator: Callable[..., None],
    commit_nodes: Callable[..., Any],
    logger: logging.Logger,
) -> Iterator[None]:
    """Resolve, commit, and delegate one automatic-affinity subprocess call."""
    platform = platform_factory()
    resolution: Any | None = None
    commit: Any | None = None
    fallback_to_current: bool | None = None
    try:
        resolution = resolver(
            numa_utils,
            platform,
            force_generic=force_generic,
            requested_provider=requested_provider,
            process_kind=call.process_kind,
            local_rank=call.local_rank,
            dp_local_rank=call.dp_local_rank,
        )
        visibility_validator(
            resolution,
            platform,
            process_kind=call.process_kind,
            local_rank=call.local_rank,
            dp_local_rank=call.dp_local_rank,
        )
        if resolution.source != "native":
            commit = commit_nodes(
                call.parallel_config,
                list(resolution.nodes),
                visibility_fingerprint=resolution.visibility_fingerprint,
                snapshot_json=resolution.snapshot_json,
                requested_provider=resolution.requested_provider,
            )
    except AffinityDiscoveryError as exc:
        if force_generic or mode is PluginMode.STRICT:
            logger.error(
                "[kunpeng-affinity] decision=fail source=generic "
                "generic_attempted=true fallback=none code=%s "
                "process_kind=%s local_rank=%s: %s",
                exc.code,
                call.process_kind,
                call.local_rank,
                exc,
            )
            raise strict_failure(exc) from exc
        fallback_to_current = (
            getattr(call.parallel_config, "numa_bind_cpus", None) is not None
        )
        if fallback_to_current:
            logger.warning(
                "[kunpeng-affinity] decision=fallback source=generic "
                "generic_attempted=true fallback=framework_cpu code=%s: %s",
                exc.code,
                exc,
            )
        else:
            logger.warning(
                "[kunpeng-affinity] decision=skip source=generic "
                "generic_attempted=true fallback=none code=%s: %s; "
                "launching without additional binding",
                exc.code,
                exc,
            )

    # Yield exactly once, outside the discovery try block, so an exception from
    # the delegated context cannot be mistaken for a discovery failure.
    if fallback_to_current is not None:
        if fallback_to_current:
            with current(*call.args, **call.kwargs):
                yield
        else:
            yield
        return

    if resolution is None:
        raise AffinityIntegrationError(
            "automatic affinity resolution produced no result",
            code="RESOLUTION_CONTRACT_VIOLATION",
        )
    if resolution.source == "native":
        logger.warning(
            "[kunpeng-affinity] decision=delegate source=native "
            "generic_attempted=false process_kind=%s local_rank=%s nodes=%s",
            call.process_kind,
            call.local_rank,
            list(resolution.nodes),
        )
        with current(*call.args, **call.kwargs):
            yield
        return
    if commit is None:
        raise AffinityIntegrationError(
            "generic affinity resolution produced no commit transaction",
            code="RESOLUTION_CONTRACT_VIOLATION",
        )

    logger.warning(
        "[kunpeng-affinity] selected NUMA nodes=%s source=%s%s",
        list(resolution.nodes),
        resolution.source,
        "; native GPU NUMA query bypassed" if force_generic else "",
    )
    try:
        manager = current(*call.args, **call.kwargs)
        manager.__enter__()
    except BaseException:
        commit.rollback()
        raise
    try:
        commit.mark_committed()
    except BaseException:
        error = sys.exc_info()
        try:
            manager.__exit__(*error)
        finally:
            commit.rollback()
        raise

    logger.warning(
        "[kunpeng-affinity] decision=commit source=generic "
        "generic_attempted=true process_kind=%s local_rank=%s nodes=%s "
        "transaction_status=COMMITTED",
        call.process_kind,
        call.local_rank,
        list(resolution.nodes),
    )

    try:
        yield
    except BaseException:
        if not manager.__exit__(*sys.exc_info()):
            raise
    else:
        manager.__exit__(None, None, None)
