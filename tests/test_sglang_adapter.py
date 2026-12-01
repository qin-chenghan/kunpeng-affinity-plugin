from __future__ import annotations

import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from kunpeng_affinity.adapters.sglang_generic import (
    SglangRuntimeProvider,
    SglangTorchPlatform,
    resolve_sglang_numa_node,
)
from kunpeng_affinity.config import CpuPolicy, PluginConfig, PluginMode
from kunpeng_affinity.core.errors import (
    AffinityIntegrationError,
    DeviceMappingError,
    NativeContractError,
    PluginConfigError,
)
from kunpeng_affinity.core.models import DeviceContext, NativeStatus
from kunpeng_affinity.sglang_plugin import (
    _around_numa_query,
    _check_generic_binding_prerequisites,
    _classify_native_node,
    _generic_node,
    _unsupported_generic_call_site,
    _validate_hook_signature,
    register,
)

UUID_0 = "8631681a-860d-5d5c-8937-fc4efe2beea4"


class FakeProperties:
    def __init__(self, uuid: str = UUID_0, pci_bus_id: str | None = None) -> None:
        self.uuid = uuid
        self.pci_bus_id = pci_bus_id


class FakeCuda:
    def __init__(self, properties: FakeProperties) -> None:
        self.properties = properties

    def get_device_properties(self, _device_id: int) -> FakeProperties:
        return self.properties


class FakeTorch:
    def __init__(self, properties: FakeProperties) -> None:
        self.cuda = FakeCuda(properties)


def completed(output: str) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["ixsmi"], returncode=0, stdout=output, stderr=""
    )


class SglangRuntimeProviderTest(unittest.TestCase):
    def _ascend_sysfs(self) -> tuple[tempfile.TemporaryDirectory[str], Path]:
        tempdir: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        root = Path(tempdir.name)
        endpoint = root / "devices/pci0000:00/0000:00:01.0/0000:45:00.0"
        endpoint.mkdir(parents=True)
        (endpoint / "class").write_text("0x120000\n", encoding="ascii")
        (endpoint / "numa_node").write_text("1\n", encoding="ascii")
        bridge = endpoint.parent
        (bridge / "class").write_text("0x060400\n", encoding="ascii")
        (bridge / "numa_node").write_text("1\n", encoding="ascii")
        device_links = root / "bus/pci/devices"
        device_links.mkdir(parents=True)
        link = device_links / "0000:45:00.0"
        link.symlink_to(endpoint)
        (link / "devdrv_sysfs_bdf_to_devid").write_text(
            "45:00.0 ---> 0\n", encoding="ascii"
        )
        node = root / "devices/system/node/node1"
        node.mkdir(parents=True)
        (node / "cpulist").write_text("8-11\n", encoding="ascii")
        cpu = root / "devices/system/cpu"
        cpu.mkdir(parents=True)
        (cpu / "online").write_text("0-11\n", encoding="ascii")
        return tempdir, root

    def test_direct_runtime_bdf_is_used_when_available(self) -> None:
        platform = SglangTorchPlatform(
            FakeTorch(FakeProperties(pci_bus_id="00000000:45:00.0"))
        )
        provider = SglangRuntimeProvider(platform, environ={})

        mappings = provider.map_all(
            (DeviceContext(framework="sglang", logical_device_id=0),)
        )

        self.assertEqual(mappings[0].pci_bdf, "0000:45:00.0")
        self.assertIn("PCI BDF", mappings[0].evidence[0])

    def test_uuid_fallback_uses_runtime_identity_not_inventory_order(self) -> None:
        output = (
            f"0, 00000000:45:00.0, GPU-{UUID_0}, Iluvatar\n"
            f"1, 00000000:48:00.0, GPU-62e9c670-d402-58b9-972f-f855b246d309, Iluvatar\n"
        )
        platform = SglangTorchPlatform(FakeTorch(FakeProperties()))
        provider = SglangRuntimeProvider(
            platform,
            command_runner=lambda *a, **k: completed(output),
            environ={},
        )

        mappings = provider.map_all(
            (DeviceContext(framework="sglang", logical_device_id=0),)
        )

        self.assertEqual(mappings[0].pci_bdf, "0000:45:00.0")
        self.assertEqual(mappings[0].source, provider.name)

    def test_explicit_ascend_provider_maps_visible_devices(self) -> None:
        tempdir, root = self._ascend_sysfs()
        try:
            platform = SglangTorchPlatform(FakeTorch(FakeProperties()))
            provider = SglangRuntimeProvider(
                platform,
                requested_provider="ascend-sysfs-pci",
                sysfs_root=root,
                environ={"ASCEND_RT_VISIBLE_DEVICES": "0"},
            )

            mappings = provider.map_all(
                (DeviceContext(framework="sglang", logical_device_id=0),)
            )

            self.assertEqual(mappings[0].pci_bdf, "0000:45:00.0")
            self.assertEqual(mappings[0].source, "ascend-sysfs-pci")
        finally:
            tempdir.cleanup()

    def test_auto_provider_selects_ascend_sysfs_from_visibility(self) -> None:
        tempdir, root = self._ascend_sysfs()
        try:
            platform = SglangTorchPlatform(FakeTorch(FakeProperties()))
            provider = SglangRuntimeProvider(
                platform,
                sysfs_root=root,
                environ={"ASCEND_RT_VISIBLE_DEVICES": "0"},
            )

            mappings = provider.map_all(
                (DeviceContext(framework="sglang", logical_device_id=0),)
            )

            self.assertEqual(mappings[0].source, "ascend-sysfs-pci")
        finally:
            tempdir.cleanup()

    def test_ascend_provider_resolves_sglang_numa_node(self) -> None:
        tempdir, root = self._ascend_sysfs()
        try:

            class Cuda:
                def device_count(self) -> int:
                    return 0

                def get_device_properties(self, _device_id: int) -> FakeProperties:
                    raise AssertionError(
                        "Ascend sysfs resolution must not query CUDA identity"
                    )

            fake_torch = types.SimpleNamespace(cuda=Cuda())
            for provider in ("auto", "sglang-runtime-pci", "ascend-sysfs-pci"):
                with self.subTest(provider=provider):
                    with (
                        patch.dict(
                            "os.environ",
                            {"ASCEND_RT_VISIBLE_DEVICES": "0"},
                            clear=False,
                        ),
                        patch(
                            "kunpeng_affinity.topology.analyzer.os.sched_getaffinity",
                            return_value=set(range(8, 12)),
                            create=True,
                        ),
                    ):
                        node = resolve_sglang_numa_node(
                            0,
                            torch_module=fake_torch,
                            sysfs_root=root,
                            provider=provider,
                        )

                    self.assertEqual(node, 1)
        finally:
            tempdir.cleanup()

    def test_ascend_visibility_builds_complete_batch_when_cuda_count_is_zero(
        self,
    ) -> None:
        class Cuda:
            def device_count(self) -> int:
                return 0

        fake_torch = types.SimpleNamespace(cuda=Cuda())
        result = types.SimpleNamespace(
            committable=True,
            visibility_fingerprint="same",
            ordered_results=tuple(
                types.SimpleNamespace(affinity=types.SimpleNamespace(numa_node=node))
                for node in (1, 1, 3, 3)
            ),
        )
        with (
            patch.dict(
                "os.environ", {"ASCEND_RT_VISIBLE_DEVICES": "3,1,7,2"}, clear=False
            ),
            patch(
                "kunpeng_affinity.policy.GenericAffinityProvider.resolve_all",
                return_value=result,
            ) as resolve,
        ):
            node = resolve_sglang_numa_node(3, torch_module=fake_torch)

        self.assertEqual(node, 3)
        contexts = resolve.call_args_list[0].args[0]
        self.assertEqual(
            [context.logical_device_id for context in contexts], [0, 1, 2, 3]
        )

    def test_runtime_bdf_query_failure_is_a_discovery_error(self) -> None:
        class Cuda(FakeCuda):
            def get_device_pci_bus_id(self, _device_id: int) -> str:
                raise RuntimeError("runtime unavailable")

        platform = SglangTorchPlatform(
            types.SimpleNamespace(cuda=Cuda(FakeProperties()))
        )

        with self.assertRaisesRegex(DeviceMappingError, "PCI BDF query failed"):
            platform.get_device_bdf(0)

    def test_node_resolution_analyzes_all_visible_devices_before_selecting_one(
        self,
    ) -> None:
        class Cuda:
            def device_count(self) -> int:
                return 3

        fake_torch = types.SimpleNamespace(cuda=Cuda())
        result = types.SimpleNamespace(
            committable=True,
            visibility_fingerprint="same",
            ordered_results=tuple(
                types.SimpleNamespace(affinity=types.SimpleNamespace(numa_node=node))
                for node in (1, 1, 3)
            ),
        )
        with patch(
            "kunpeng_affinity.policy.GenericAffinityProvider.resolve_all",
            return_value=result,
        ) as resolve:
            node = resolve_sglang_numa_node(2, torch_module=fake_torch)

        self.assertEqual(node, 3)
        self.assertEqual(resolve.call_count, 2)
        contexts = resolve.call_args_list[0].args[0]
        self.assertEqual([context.logical_device_id for context in contexts], [0, 1, 2])


class SglangHookDecisionTest(unittest.TestCase):
    def test_v1_binding_does_not_require_numactl_command(self) -> None:
        node = MagicMock()
        node.is_dir.return_value = True
        fake_utils = types.ModuleType("sglang.srt.utils")
        fake_utils.numa_utils = types.SimpleNamespace(_can_set_mempolicy=lambda: True)
        with (
            patch.dict(
                sys.modules,
                {
                    "sglang": types.ModuleType("sglang"),
                    "sglang.srt": types.ModuleType("sglang.srt"),
                    "sglang.srt.utils": fake_utils,
                },
            ),
            patch.dict("os.environ", {"SGLANG_NUMA_BIND_V2": "0"}, clear=False),
            patch(
                "kunpeng_affinity.sglang_plugin.Path.glob", return_value=[node, node]
            ),
            patch("kunpeng_affinity.sglang_plugin.shutil.which") as which,
        ):
            _check_generic_binding_prerequisites()

        which.assert_not_called()

    def test_hook_signature_requires_server_args_and_gpu_id(self) -> None:
        _validate_hook_signature(lambda server_args, gpu_id: None)

        with self.assertRaisesRegex(RuntimeError, "missing parameters: gpu_id"):
            _validate_hook_signature(lambda server_args: None)

    def test_unvalidated_call_sites_are_identified(self) -> None:
        self.assertIn(
            "data-parallel",
            _unsupported_generic_call_site(
                types.SimpleNamespace(dp_size=2, use_ray=False)
            )
            or "",
        )
        self.assertIn(
            "Ray",
            _unsupported_generic_call_site(
                types.SimpleNamespace(dp_size=1, use_ray=True)
            )
            or "",
        )
        with patch.dict("os.environ", {"SGLANG_SET_CPU_AFFINITY": "1"}, clear=False):
            self.assertIn(
                "overwrite",
                _unsupported_generic_call_site(
                    types.SimpleNamespace(dp_size=1, use_ray=False)
                )
                or "",
            )

    def test_generic_node_forwards_ascend_provider(self) -> None:
        with (
            patch(
                "kunpeng_affinity.sglang_plugin._check_generic_binding_prerequisites"
            ),
            patch(
                "kunpeng_affinity.adapters.sglang_generic.resolve_sglang_numa_node",
                return_value=6,
            ) as resolve,
        ):
            self.assertEqual(_generic_node(0, "ascend-sysfs-pci"), 6)

        self.assertEqual(resolve.call_args.kwargs["provider"], "ascend-sysfs-pci")

    def test_native_node_classification_has_explicit_states(self) -> None:
        self.assertEqual(
            _classify_native_node(2, "auto").status,
            NativeStatus.VALID,
        )
        self.assertEqual(
            _classify_native_node(None, "auto").status,
            NativeStatus.PRESERVE_NATIVE,
        )
        self.assertEqual(
            _classify_native_node(None, "auto", fallback_proven=True).status,
            NativeStatus.FALLBACK_ALLOWED,
        )

    def test_explicit_node_is_preserved(self) -> None:
        server_args = types.SimpleNamespace(numa_node=[7])
        with (
            patch("kunpeng_affinity.sglang_plugin._generic_node") as generic,
            self.assertLogs(
                "kunpeng_affinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            result = _around_numa_query(
                lambda _args, _gpu: 7,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertEqual(result, 7)
        generic.assert_not_called()
        self.assertTrue(
            any(
                "source=explicit generic_attempted=false" in message
                for message in captured.output
            )
        )

    def test_native_node_wins_over_generic_fallback(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None)
        with (
            patch(
                "kunpeng_affinity.sglang_plugin._generic_node", return_value=4
            ) as generic,
            self.assertLogs(
                "kunpeng_affinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            result = _around_numa_query(
                lambda _args, _gpu: 2,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertEqual(result, 2)
        generic.assert_not_called()
        self.assertTrue(
            any(
                "source=native generic_attempted=false" in message
                for message in captured.output
            )
        )

    def test_generic_node_is_used_when_native_query_is_empty(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None, dp_size=1, use_ray=False)
        with patch(
            "kunpeng_affinity.sglang_plugin._generic_node", return_value=4
        ) as generic:
            result = _around_numa_query(
                lambda _args, _gpu: None,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertEqual(result, 4)
        generic.assert_called_once_with(0, "auto")

    def test_unvalidated_call_site_does_not_run_generic_fallback(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None, dp_size=2, use_ray=False)
        with patch("kunpeng_affinity.sglang_plugin._generic_node") as generic:
            self.assertIsNone(
                _around_numa_query(
                    lambda _args, _gpu: None,
                    server_args,
                    0,
                    mode=PluginMode.AUTO,
                    provider="auto",
                )
            )
            with self.assertRaisesRegex(DeviceMappingError, "data-parallel"):
                _around_numa_query(
                    lambda _args, _gpu: None,
                    server_args,
                    0,
                    mode=PluginMode.STRICT,
                    provider="auto",
                )

        generic.assert_not_called()

    def test_expected_discovery_failure_skips_and_strict_failure_raises(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None)
        error = DeviceMappingError(
            "identity unavailable", code="RUNTIME_IDENTITY_UNAVAILABLE"
        )
        with (
            patch("kunpeng_affinity.sglang_plugin._generic_node", side_effect=error),
            self.assertLogs(
                "kunpeng_affinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            result = _around_numa_query(
                lambda _args, _gpu: None,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertIsNone(result)
        self.assertIn(
            "decision=fallback source=generic generic_attempted=true "
            "fallback=framework_native",
            "\n".join(captured.output),
        )
        with (
            patch("kunpeng_affinity.sglang_plugin._generic_node", side_effect=error),
            self.assertRaises(DeviceMappingError),
        ):
            _around_numa_query(
                lambda _args, _gpu: None,
                server_args,
                0,
                mode=PluginMode.STRICT,
                provider="auto",
            )

    def test_unsupported_call_site_skip_is_audited(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None, dp_size=2, use_ray=False)
        with (
            patch("kunpeng_affinity.sglang_plugin._generic_node") as generic,
            self.assertLogs(
                "kunpeng_affinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            result = _around_numa_query(
                lambda _args, _gpu: None,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertIsNone(result)
        generic.assert_not_called()
        self.assertIn(
            "decision=skip source=generic generic_attempted=false "
            "fallback=framework_native",
            "\n".join(captured.output),
        )

    def test_unexpected_generic_error_propagates_in_auto_mode(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None)
        with (
            patch(
                "kunpeng_affinity.sglang_plugin._generic_node",
                side_effect=RuntimeError("unexpected framework failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "unexpected framework failure"),
        ):
            _around_numa_query(
                lambda _args, _gpu: None,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

    def test_invalid_native_node_is_a_contract_error(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None)
        with self.assertRaises(NativeContractError):
            _around_numa_query(
                lambda _args, _gpu: "node-1",
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

    def test_exact_cpu_policy_is_rejected_before_framework_import(self) -> None:
        with (
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_config",
                return_value=PluginConfig(cpu_policy=CpuPolicy.EXACT),
            ),
            self.assertRaisesRegex(PluginConfigError, "exact CPU policy"),
        ):
            register()

    def test_iluvatar_provider_is_rejected_for_sglang(self) -> None:
        with (
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_mode",
                return_value=PluginMode.AUTO,
            ),
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_config",
                return_value=PluginConfig(provider="iluvatar-runtime-pci"),
            ),
            self.assertRaisesRegex(PluginConfigError, "not registered for SGLang"),
        ):
            register()

    def test_unvalidated_sglang_version_is_not_registered_in_auto_mode(self) -> None:
        with (
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_mode",
                return_value=PluginMode.AUTO,
            ),
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_config",
                return_value=PluginConfig(),
            ),
            patch(
                "kunpeng_affinity.sglang_plugin._sglang_version", return_value="9.9.9"
            ),
            self.assertLogs(
                "kunpeng_affinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            register()

        self.assertIn("Hook not registered", "\n".join(captured.output))

    def test_observed_non_baseline_build_is_not_registered(self) -> None:
        with (
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_mode",
                return_value=PluginMode.AUTO,
            ),
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_config",
                return_value=PluginConfig(),
            ),
            patch(
                "kunpeng_affinity.sglang_plugin._sglang_version",
                return_value="0.5.17.dev386+gc5bd3d7dc",
            ),
            self.assertLogs(
                "kunpeng_affinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            register()

        self.assertIn("Hook not registered", "\n".join(captured.output))

    def test_unvalidated_sglang_version_fails_in_strict_mode(self) -> None:
        with (
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_mode",
                return_value=PluginMode.STRICT,
            ),
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_config",
                return_value=PluginConfig(),
            ),
            patch(
                "kunpeng_affinity.sglang_plugin._sglang_version", return_value="9.9.9"
            ),
            self.assertRaisesRegex(
                AffinityIntegrationError, "unsupported SGLang version"
            ),
        ):
            register()

    def test_supported_version_and_signature_register_hook(self) -> None:
        hook_registry = MagicMock()
        plugins = types.ModuleType("sglang.srt.plugins")
        plugins.HookRegistry = hook_registry
        hook_registry_module = types.ModuleType("sglang.srt.plugins.hook_registry")
        hook_registry_module.HookType = types.SimpleNamespace(AROUND="around")
        utils = types.ModuleType("sglang.srt.utils")
        utils.numa_utils = types.SimpleNamespace(
            get_numa_node_if_available=lambda server_args, gpu_id: None
        )
        try:
            with (
                patch.dict(
                    sys.modules,
                    {
                        "sglang": types.ModuleType("sglang"),
                        "sglang.srt": types.ModuleType("sglang.srt"),
                        "sglang.srt.plugins": plugins,
                        "sglang.srt.plugins.hook_registry": hook_registry_module,
                        "sglang.srt.utils": utils,
                    },
                ),
                patch(
                    "kunpeng_affinity.sglang_plugin.load_plugin_mode",
                    return_value=PluginMode.AUTO,
                ),
                patch(
                    "kunpeng_affinity.sglang_plugin.load_plugin_config",
                    return_value=PluginConfig(),
                ),
                patch(
                    "kunpeng_affinity.sglang_plugin._sglang_version",
                    return_value="0.5.18",
                ),
            ):
                register()

            hook_registry.register.assert_called_once()
            self.assertEqual(
                hook_registry.register.call_args.args[0],
                "sglang.srt.utils.numa_utils.get_numa_node_if_available",
            )
        finally:
            if hasattr(register, "__kunpeng_affinity_sglang_hook__"):
                delattr(register, "__kunpeng_affinity_sglang_hook__")

    def test_incompatible_signature_is_not_registered_in_auto_mode(self) -> None:
        hook_registry = MagicMock()
        plugins = types.ModuleType("sglang.srt.plugins")
        plugins.HookRegistry = hook_registry
        hook_registry_module = types.ModuleType("sglang.srt.plugins.hook_registry")
        hook_registry_module.HookType = types.SimpleNamespace(AROUND="around")
        utils = types.ModuleType("sglang.srt.utils")
        utils.numa_utils = types.SimpleNamespace(
            get_numa_node_if_available=lambda server_args: None
        )
        with (
            patch.dict(
                sys.modules,
                {
                    "sglang": types.ModuleType("sglang"),
                    "sglang.srt": types.ModuleType("sglang.srt"),
                    "sglang.srt.plugins": plugins,
                    "sglang.srt.plugins.hook_registry": hook_registry_module,
                    "sglang.srt.utils": utils,
                },
            ),
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_mode",
                return_value=PluginMode.AUTO,
            ),
            patch(
                "kunpeng_affinity.sglang_plugin.load_plugin_config",
                return_value=PluginConfig(),
            ),
            patch(
                "kunpeng_affinity.sglang_plugin._sglang_version", return_value="0.5.18"
            ),
            self.assertLogs(
                "kunpeng_affinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            register()

        hook_registry.register.assert_not_called()
        self.assertIn("Hook not registered", "\n".join(captured.output))


if __name__ == "__main__":
    unittest.main()
