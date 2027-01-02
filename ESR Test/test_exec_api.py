"""Phase 10 stable public API tests - frozen symbol set (ROADMAP 18.11)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib

import realesrgan.exec.api as api

FROZEN_SYMBOLS = [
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
    'INT8_DRIFT_TOLERANCE',
    'GraphContract',
    'PressureMonitor',
    'PythonTaskQueue',
    'PrecisionPlan',
    'REGION_MODES',
    'RegionSpec',
    'SUPPORTED_AOT_DTYPE_KEYS',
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
    'partition_regions',
    'probe_devices',
    'region_summary',
    'resolve_execution_precision',
    'resolve_for_checkpoint',
    'build_telemetry_core',
    'report_artifact_cache',
    'sha256_of_file',
    'sha256_of_file_cached',
    'integrity_memo_stats',
    'reset_integrity_memo',
    'warm_jit_async',
]


def test_api_version_is_1():
    assert api.EXEC_API_VERSION == 1


def test_all_matches_frozen_symbol_set_exactly():
    assert sorted(api.__all__) == sorted(FROZEN_SYMBOLS)


def test_every_frozen_symbol_is_importable():
    for name in FROZEN_SYMBOLS:
        assert getattr(api, name) is not None, name


def test_stable_surface_reexport_matches_package():
    package = importlib.import_module('realesrgan.exec')
    for name in FROZEN_SYMBOLS:
        if name == 'EXEC_API_VERSION' or not hasattr(package, name):
            continue
        assert getattr(package, name) is getattr(api, name), name


def test_removed_symbol_raises_attribute_error():
    import pytest

    with pytest.raises(AttributeError):
        getattr(api, 'symbol_that_never_existed')
