"""Cooperative execution layer (ROADMAP 18).

Phase 1 (V1.4.1) shipped the execution contract; Phase 2 (V1.4.2) the graph
analysis and partitioning; Phase 3 (V1.4.3) the artifact registry and the
ONNX Runtime AOT path with full-key cache safety; Phase 4 (V1.4.4) the Rust
coordination core prototype with its C ABI bridge, the torch.compile JIT path
with async warm-up, and the CooperativeExecutor that runs AOT tiles on a
bounded worker pool while JIT compiles beside it - both paths active in the
same wall-clock window, every decision and error kind reported in telemetry.
Phase 5 (V1.4.5) mixed-path cooperative graph execution: JIT and AOT regions
participate in one inference (a tile dispatches to JIT only when the artifact
is ready and its shape signature matches, otherwise AOT), with per-tile
parity, classified fallback evidence, and the 18.10 benchmark harness.
Phase 6 (V1.4.6) parallel workload execution: a streaming bounded-memory
scheduler (lazy submission through the coordinator's bounded queue and
memory budget, backpressure counted in telemetry) and measured worker-count
scaling in the benchmark harness. Phase 7 (V1.4.7) real-time adaptation: a
deterministic adaptive policy that chooses the execution path from shape,
cache warmth, resource pressure, and recent error kinds, with safe recorded
fallback to the native path under pressure. Phase 8 (V1.4.8) production
qualification: the hardware/backend matrix and regression suite in
`scripts/qualify_exec.py` (parity, bounded memory, tamper quarantine and
recovery, policy fallback, cold/warm timings) with measured results and
documented limitations in `docs/QUALIFICATION.md`. Phase 9 (V1.4.9)
multi-device orchestration: a deterministic device planner assigns tiles
cross eligible devices with device-neutral handoff and explicit recorded
fallback when a requested device is unavailable. V1.5.1 adds SPM-driven
precision selection: requested/effective/accumulation precision stay
distinguishable, fp16 AOT artifacts are verified-converted with recorded
reasons, and converted execution is never presented as native. V1.6.6 adds
mixed-region execution (Phase C): first-class regions - one path decision,
one classified fallback, one metric set per region instead of per tile -
with 'tile' (default, pre-V1.6.6 behavior) and 'shape' partition modes.
V1.6.7 expands the Rust core (Phase D): run statistics and telemetry
aggregation move into the coordination core over an integer-only FFI, with
an identical pure-Python fallback and the live backend always reported.
"""
from .analysis import build_graph_contract, infer_supported_paths
from .artifacts import (ArtifactKey, ArtifactRecord, ArtifactRegistry, integrity_memo_stats, report_artifact_cache,
                        reset_integrity_memo, sha256_of_file, sha256_of_file_cached)
from .contracts import (POLICY_VERSION, DependencyEdge, ExecutionDecision, ExecutionErrorKind, ExecutionPath,
                        GraphContract, RegionSpec, ShapeDynamism, TensorSpec)
from .coordinator import CooperativeExecutor, PythonTaskQueue, RustBridge, build_coordinator
from .devices import DeviceAssignment, DeviceOrchestrator, probe_devices
from .jit_path import JIT_COMPILER_NAME, prepare_jit_region, warm_jit_async
from .onnx_path import invoke_stats, reset_invoke_stats, reset_session_cache, session_cache_stats
from .pipeline import run_cooperative
from .policy import AdaptiveExecutionPolicy, PressureMonitor, RuntimeState, resolve_tile_size
from .precision import (FP16_DRIFT_TOLERANCE, INT8_DRIFT_TOLERANCE, SUPPORTED_AOT_DTYPE_KEYS, PrecisionPlan,
                        convert_aot_fp16, convert_aot_int8, resolve_execution_precision, resolve_for_checkpoint)
from .regions import REGION_MODES, partition_regions, region_summary
from .telemetry_core import PythonTelemetryCore, RustTelemetryCore, build_telemetry_core

__all__ = [
    'POLICY_VERSION',
    'ArtifactKey',
    'ArtifactRecord',
    'AdaptiveExecutionPolicy',
    'ArtifactRegistry',
    'CooperativeExecutor',
    'DependencyEdge',
    'DeviceAssignment',
    'DeviceOrchestrator',
    'ExecutionDecision',
    'ExecutionErrorKind',
    'ExecutionPath',
    'FP16_DRIFT_TOLERANCE',
    'GraphContract',
    'INT8_DRIFT_TOLERANCE',
    'JIT_COMPILER_NAME',
    'PressureMonitor',
    'PrecisionPlan',
    'PythonTaskQueue',
    'RegionSpec',
    'SUPPORTED_AOT_DTYPE_KEYS',
    'REGION_MODES',
    'RuntimeState',
    'RustBridge',
    'RustTelemetryCore',
    'PythonTelemetryCore',
    'ShapeDynamism',
    'TensorSpec',
    'build_coordinator',
    'build_graph_contract',
    'convert_aot_fp16',
    'convert_aot_int8',
    'infer_supported_paths',
    'probe_devices',
    'partition_regions',
    'build_telemetry_core',
    'report_artifact_cache',
    'region_summary',
    'resolve_execution_precision',
    'resolve_for_checkpoint',
    'prepare_jit_region',
    'sha256_of_file',
    'sha256_of_file_cached',
    'integrity_memo_stats',
    'reset_integrity_memo',
    'session_cache_stats',
    'reset_session_cache',
    'invoke_stats',
    'reset_invoke_stats',
    'resolve_tile_size',
    'run_cooperative',
    'warm_jit_async',
]
