# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit mapping provider used for deployment configuration and tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from kunpeng_affinity.core.errors import DeviceMappingError
from kunpeng_affinity.core.models import DeviceContext, DeviceMapping, ProbeResult
from kunpeng_affinity.providers.base import MappingBatch


class StaticMappingProvider:
    """Map logical IDs using a validated, deployment-supplied mapping.

    This provider deliberately does not infer device order. It is also useful
    as a contract test double before a target runtime provider exists.
    """

    name = "static"
    supports_shared_bdf = False

    def __init__(self, mapping: Mapping[int, str]) -> None:
        self._mapping = dict(mapping)

    def probe(self, contexts: Sequence[DeviceContext]) -> ProbeResult:
        missing = [
            context.logical_device_id
            for context in contexts
            if context.explicit_bdf is None
            and context.logical_device_id not in self._mapping
        ]
        if missing:
            return ProbeResult(
                provider=self.name,
                supported=False,
                reason=f"missing logical device mappings: {missing}",
            )
        return ProbeResult(provider=self.name, supported=True)

    def map_all(self, contexts: Sequence[DeviceContext]) -> tuple[DeviceMapping, ...]:
        batch = MappingBatch()
        for context in contexts:
            raw_bdf = context.explicit_bdf or self._mapping.get(
                context.logical_device_id
            )
            if raw_bdf is None:
                raise DeviceMappingError(
                    f"no PCI BDF mapping for logical device "
                    f"{context.logical_device_id}",
                    code="DEVICE_MAPPING_MISSING",
                )
            batch.add(
                context,
                raw_bdf,
                source="explicit-config",
                evidence=("deployment mapping",),
            )
        return batch.finish()
