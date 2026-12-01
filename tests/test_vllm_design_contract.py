# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep the detailed-design interface index aligned with the implementation."""

from __future__ import annotations

import unittest

from kunpeng_affinity import config, vllm_plugin
from kunpeng_affinity.adapters import (
    vllm_adapter,
    vllm_candidate,
    vllm_commit,
    vllm_lifecycle,
    vllm_marker,
    vllm_native,
    vllm_resolution,
    vllm_revalidation,
)
from kunpeng_affinity.core import identity, models
from kunpeng_affinity.policy import batch
from kunpeng_affinity.providers import base, iluvatar_runtime, registry, vllm_platform
from kunpeng_affinity.topology import analyzer
from kunpeng_affinity.topology import models as topology_models


class DetailedDesignContractTest(unittest.TestCase):
    def test_detailed_design_vllm_interfaces_exist(self) -> None:
        interfaces = {
            config: ("load_plugin_mode", "load_plugin_config"),
            vllm_plugin: ("register",),
            vllm_adapter: ("install",),
            vllm_lifecycle: ("should_resolve", "VllmAffinityAdapter"),
            vllm_native: ("classify_vllm_native_result",),
            vllm_resolution: ("resolve_automatic_nodes",),
            vllm_commit: ("commit_vllm_nodes", "VllmConfigCommit"),
            vllm_marker: ("read_committed_vllm_marker",),
            vllm_revalidation: ("validate_inherited_vllm_transaction",),
            vllm_candidate: (
                "resolve_vllm_visibility_fingerprint",
                "resolve_vllm_consumed_device",
                "resolve_vllm_generic_affinity",
            ),
            base: ("DeviceMapper",),
            registry: ("ProviderRegistry",),
            batch: ("GenericAffinityProvider",),
            analyzer: ("analyze_bdf",),
            iluvatar_runtime: ("IluvatarRuntimeProvider",),
            vllm_platform: ("VllmPlatformProvider",),
            models: ("DeviceContext", "DeviceMapping", "BatchAffinityResult"),
            topology_models: ("PciPathNode", "AffinityResult"),
            identity: (
                "mapping_fingerprint",
                "affinity_snapshot_fingerprint",
                "affinity_snapshot_json",
                "serialized_snapshot_fingerprint",
            ),
        }

        missing = [
            f"{module.__name__}.{name}"
            for module, names in interfaces.items()
            for name in names
            if not hasattr(module, name)
        ]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
