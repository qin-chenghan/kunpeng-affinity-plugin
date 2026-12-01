# Provider and Batch Demo

## Boundary

This demo defines the boundary between framework-visible device identity and
the provider-neutral Linux topology analyzer:

```text
DeviceContext -> DeviceMapper -> canonical PCI BDF
              -> GenericAffinityProvider -> AffinityResult
```

The demo does not enumerate GPUs, call a vendor runtime from the generic core,
execute `numactl`, or change process affinity. The concrete mappers are:

- `StaticMappingProvider`: requires an explicit logical-device-to-BDF mapping
  and is intended for deployment configuration and tests.
- `LinuxContextProvider`: accepts only a BDF already carried by
  `DeviceContext.explicit_bdf`, a BDF-valued `runtime_device_id`, or a real
  `device_node` path resolving below the configured sysfs devices tree.
- `VllmPlatformProvider`: consumes the vLLM 0.23 platform methods
  `get_all_gpu_pci_bus_ids()` and `device_id_to_physical_device_id()`; it is
  loaded by an adapter and does not import vLLM in the framework-neutral core.
- `IluvatarRuntimeProvider`: consumes vLLM `get_device_uuid()` and the
  read-only `ixsmi --query-gpu=index,uuid,pci.bus_id` inventory when a direct
  platform BDF method is unavailable. It joins by normalized UUID, never by
  `ixsmi` enumeration order.

`LinuxContextProvider` does not infer identity from logical IDs, sysfs ordering,
bus numbers, names, or device model. A target GPU runtime provider is still
required when the target framework or hardware exposes none of these trusted
facts. The vLLM provider is not a replacement for a target provider on
framework platforms that do not implement these APIs.

The Iluvatar implementation details and its remaining real-runtime validation
boundary are documented in `docs/iluvatar-runtime-provider.md`.

## Mapping contract

`DeviceMapper.map_all()` must return exactly one `DeviceMapping` for every
input `DeviceContext`, in the same order. The batch layer then:

1. Normalizes and validates every provider BDF.
2. Verifies logical-device order and result count.
3. Rejects duplicate BDFs unless a provider explicitly supports shared device
   instances.
4. Resolves every BDF through the existing sysfs analyzer.
5. Returns `committable=False` if any device is not bindable.

The batch layer never submits a partial framework configuration. It returns
all per-device results when mapping succeeds so callers can inspect diagnostics,
but only `committable=True` may be converted into framework settings.

## Visibility consistency

`DeviceContext.visibility_fingerprint` is optional. If present, all contexts in
one batch must carry the same value. Different fingerprints return
`VISIBILITY_CHANGED` before topology analysis begins.

## Provider selection

`ProviderRegistry.select()` supports an explicitly requested provider or
automatic selection. Automatic selection probes every registered provider;
a provider whose probe raises a selection error is skipped so that another
provider can still map the devices. Selection succeeds only when exactly one
remaining provider reports support. Zero providers returns
`PROVIDER_NOT_FOUND` with the skipped probe failures in the message; multiple
providers returns `PROVIDER_AMBIGUOUS`. An explicitly requested provider is
not best-effort: its probe failure is fatal.

## Verification

The unit tests cover input-order preservation, canonicalization, explicit and
context-derived BDFs, device-path resolution, provider ambiguity, missing
mappings, duplicate/malformed mapping boundaries, visibility mismatch,
per-device topology failure, and successful multi-device resolution.
