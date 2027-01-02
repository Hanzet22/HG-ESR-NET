# Stable Public Execution API (ROADMAP 18.11 Phase 10)

The execution engine's public contract lives in one module:

```python
from realesrgan.exec import api
```

`EXEC_API_VERSION` is currently **1**. The symbol set is frozen by
`ESR Test/test_exec_api.py` - any change to it fails CI, so the API cannot drift
silently.

## Compatibility guarantees (API v1)

- **Additive only.** New symbols may be added to `realesrgan.exec.api`
  between releases without bumping `EXEC_API_VERSION`.
- **No removals, no renames, no behavior changes** to exported symbols
  without bumping `EXEC_API_VERSION` to 2 and recording the change in
  `VERSION.md`.
- **Deprecation policy.** A symbol slated for removal is first marked
  deprecated in its docstring for at least one minor release, then removed
  only together with an `EXEC_API_VERSION` major bump.
- **Everything not exported here is internal** and may change without
  notice - including all of `realesrgan/exec/*.py` module internals.

## Quick start

```python
import torch
from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.api import (
    AdaptiveExecutionPolicy,
    ArtifactRegistry,
    CooperativeExecutor,
    DeviceOrchestrator,
    PressureMonitor,
    prepare_aot_region,
    probe_devices,
)

model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                num_grow_ch=64, scale=4).eval()
registry = ArtifactRegistry()          # artifact cache (integrity-checked)

# AOT: export once, reuse the ORT session (measured fastest warm path)
session, record, decision = prepare_aot_region(
    model, torch.rand(1, 3, 64, 64), 'my-graph', 'rrdbnet', registry,
    cache_dir='weights/artifacts')

# Adaptive policy + device orchestration (both optional)
executor = CooperativeExecutor(
    model,
    registry,
    cache_dir='weights/artifacts',
    graph_id='my-graph',
    arch_name='rrdbnet',
    tile=128,
    policy=AdaptiveExecutionPolicy(),
    monitor=PressureMonitor(),
    orchestrator=DeviceOrchestrator(requested=probe_devices()))

output, telemetry = executor.run(torch.rand(1, 3, 512, 512))
print(telemetry['tile_paths'], telemetry['device_fallbacks'])
```

Telemetry is part of the contract: every decision, error kind, fallback
reason, per-tile path and device is recorded - the engine never hides what
it did (SPM honesty). Per-tile path values: `jit`, `aot`, `device`, `eager`
(classified fallback) and `zero-filled` (V1.6.2 containment: the tile could
not produce a result at all, so its canvas region stays at the zero default
and the paired `backend_failure` error kind plus FALLBACK decision carry the
evidence - the run never reports a lost tile as a success).

## Symbol inventory (API v1)

| Category | Symbols |
| --- | --- |
| Versioning | `EXEC_API_VERSION`, `POLICY_VERSION` |
| Contracts | `TensorSpec`, `RegionSpec`, `DependencyEdge`, `GraphContract`, `ShapeDynamism`, `ExecutionPath`, `ExecutionDecision`, `ExecutionErrorKind` |
| Execution | `CooperativeExecutor`, `build_coordinator`, `PythonTaskQueue`, `RustBridge` |
| AOT | `ArtifactRegistry`, `ArtifactKey`, `ArtifactRecord`, `sha256_of_file`, `prepare_aot_region`, `execute_aot_region`, `export_dynamic_onnx`, `open_session`, `ONNX_OPSET`, `DEFAULT_DRIFT_TOLERANCE` |
| JIT | `prepare_jit_region`, `warm_jit_async`, `JIT_COMPILER_NAME` |
| Adaptation | `AdaptiveExecutionPolicy`, `PressureMonitor`, `RuntimeState` |
| Devices | `DeviceOrchestrator`, `DeviceAssignment`, `probe_devices` |
| Analysis | `build_graph_contract`, `infer_supported_paths` |

## Release-hardening evidence

- `ESR Test/test_exec_api.py`: frozen symbol set equality, version constant, per-symbol
  importability, package re-export identity, and missing-symbol `AttributeError`.
- Full exec battery (79 tests) plus the Phase 8 qualification harness
  (`scripts/qualify_exec.py`, exit non-zero on regression) gate every release.
