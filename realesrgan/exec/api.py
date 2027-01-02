"""Stable public execution API (ROADMAP 18.11 Phase 10, EXEC_API_VERSION 1).

This module is the versioned contract of the execution engine. The symbol
set is frozen by `test_exec_api.py`: adding a symbol is allowed between
minor versions, removing or renaming one requires bumping EXEC_API_VERSION
to 2 (documented deprecation policy in docs/EXECUTION-API.md). Everything
not exported here is internal and may change without notice.
"""
from __future__ import annotations

from .analysis import build_graph_contract, infer_supported_paths
from .artifacts import (ArtifactKey, ArtifactRecord, ArtifactRegistry, integrity_memo_stats, report_artifact_cache,
                        reset_integrity_memo, sha256_of_file, sha256_of_file_cached)
from .contracts import (POLICY_VERSION, DependencyEdge, ExecutionDecision, ExecutionErrorKind, ExecutionPath,
                        GraphContract, RegionSpec, ShapeDynamism, TensorSpec)
from .coordinator import CooperativeExecutor, PythonTaskQueue, RustBridge, build_coordinator
from .devices import DeviceAssignment, DeviceOrchestrator, probe_devices
from .jit_path import JIT_COMPILER_NAME, prepare_jit_region, warm_jit_async
from .onnx_path import (DEFAULT_DRIFT_TOLERANCE, ONNX_OPSET, execute_aot_region, export_dynamic_onnx, invoke_stats,
                        open_session, prepare_aot_region, reset_invoke_stats, reset_session_cache, session_cache_stats)
from .pipeline import run_cooperative
from .policy import AdaptiveExecutionPolicy, PressureMonitor, RuntimeState, resolve_tile_size
from .precision import (FP16_DRIFT_TOLERANCE, INT8_DRIFT_TOLERANCE, SUPPORTED_AOT_DTYPE_KEYS, PrecisionPlan,
                        convert_aot_fp16, convert_aot_int8, resolve_execution_precision, resolve_for_checkpoint)
from .regions import REGION_MODES, partition_regions, region_summary
from .telemetry_core import PythonTelemetryCore, RustTelemetryCore, build_telemetry_core

EXEC_API_VERSION = 1

__all__ = [
    'EXEC_API_VERSION',
    'POLICY_VERSION',
    'JIT_COMPILER_NAME',
    'DEFAULT_DRIFT_TOLERANCE',
    'ONNX_OPSET',
    'AdaptiveExecutionPolicy',
    'ArtifactKey',
    'ArtifactRecord',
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
    'execute_aot_region',
    'export_dynamic_onnx',
    'infer_supported_paths',
    'open_session',
    'session_cache_stats',
    'reset_session_cache',
    'invoke_stats',
    'reset_invoke_stats',
    'resolve_tile_size',
    'run_cooperative',
    'prepare_aot_region',
    'prepare_jit_region',
    'probe_devices',
    'partition_regions',
    'build_telemetry_core',
    'report_artifact_cache',
    'region_summary',
    'resolve_execution_precision',
    'resolve_for_checkpoint',
    'sha256_of_file',
    'sha256_of_file_cached',
    'integrity_memo_stats',
    'reset_integrity_memo',
    'warm_jit_async',
]
