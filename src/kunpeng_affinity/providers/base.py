"""Provider SPI for framework-visible device identity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from kunpeng_affinity.core.errors import DeviceMappingError
from kunpeng_affinity.core.models import DeviceContext, DeviceMapping, ProbeResult


class DeviceMapper(Protocol):
    """Map framework logical devices to verified PCI functions."""

    name: str
    supports_shared_bdf: bool

    def probe(self, contexts: Sequence[DeviceContext]) -> ProbeResult:
        """Report capability without modifying system state."""

    def map_all(self, contexts: Sequence[DeviceContext]) -> Sequence[DeviceMapping]:
        """Return one mapping per context, in exactly the input order."""


class CachedDeviceMapper:
    """Reuse the complete mapping produced by a successful capability probe."""

    name: str
    supports_shared_bdf: bool

    def __init__(self) -> None:
        self._probe_cache = None

    def probe(self, contexts: Sequence[DeviceContext]) -> ProbeResult:
        ordered_contexts = tuple(contexts)
        try:
            mappings = self._map_all(ordered_contexts)
        except DeviceMappingError as exc:
            self._probe_cache = None
            return ProbeResult(provider=self.name, supported=False, reason=str(exc))
        self._probe_cache = (ordered_contexts, mappings)
        return ProbeResult(provider=self.name, supported=True)

    def map_all(self, contexts: Sequence[DeviceContext]) -> tuple[DeviceMapping, ...]:
        ordered_contexts = tuple(contexts)
        cached = self._probe_cache
        self._probe_cache = None
        if cached is not None and cached[0] == ordered_contexts:
            return cached[1]
        return self._map_all(ordered_contexts)
