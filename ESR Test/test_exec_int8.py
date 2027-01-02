"""V1.6.4 INT8 AOT execution tests (ROADMAP 3.5, 11.8).

Covers the int8 leg of the precision bridge: the SPM resolver hands ``int8``
through as a supported AOT artifact dtype, ``quantize_dynamic`` produces a
genuinely quantized artifact that is accepted only after an ORT zero-input
probe, quantization failures are recorded instead of faked, the measured
drift on the reference harness stays inside ``INT8_DRIFT_TOLERANCE``, the
drift gate uses the per-dtype tolerance automatically, and JIT stays
honestly fp32-only.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.coordinator import CooperativeExecutor
from realesrgan.exec.onnx_path import invoke, max_abs_drift, prepare_aot_region
from realesrgan.exec.precision import (FP16_DRIFT_TOLERANCE, INT8_DRIFT_TOLERANCE, PrecisionPlan, convert_aot_int8,
                                       drift_tolerance_for, resolve_execution_precision)


@pytest.fixture(scope='module')
def model():
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


@pytest.fixture(scope='module')
def int8_drift(model, tmp_path_factory):
    """Measured int8-vs-native drift on the reference workload (recorded honestly)."""
    cache_dir = tmp_path_factory.mktemp('int8-drift')
    registry = ArtifactRegistry(cache_dir=cache_dir)
    example = torch.rand(1, 3, 64, 64)
    session, _, _ = prepare_aot_region(
        model, example, 'drift-probe-int8', 'rrdbnet', registry, cache_dir, dtype_key='int8')
    native = model(example).detach()
    aot_out = invoke(session, example)
    return max_abs_drift(native.numpy(), aot_out.numpy())


def test_int8_request_resolves_to_int8():
    plan = resolve_execution_precision('int8')
    assert isinstance(plan, PrecisionPlan)
    assert plan.requested == 'int8' and plan.effective == 'int8'
    assert plan.aot_dtype_key == 'int8'
    assert plan.converted is False
    assert any('QUANTIZED execution' in warning for warning in plan.warnings)


def test_mxint8_request_lands_on_int8_artifact():
    plan = resolve_execution_precision('mxint8')
    assert plan.effective == 'int8'
    assert plan.aot_dtype_key == 'int8'
    assert any('int8' in reason for reason in plan.reasons)


def test_unsupported_aot_dtype_prefers_int8_fallback():
    plan = resolve_execution_precision('uint8')
    assert plan.aot_dtype_key == 'int8'
    assert any('not a supported AOT artifact dtype' in reason for reason in plan.reasons)


def test_drift_tolerance_for_per_dtype_mapping():
    assert drift_tolerance_for('fp16', 0.05) == FP16_DRIFT_TOLERANCE
    assert drift_tolerance_for('int8', 0.05) == INT8_DRIFT_TOLERANCE
    assert drift_tolerance_for('fp32', 0.05) == 0.05
    assert drift_tolerance_for('anything-else', 0.07) == 0.07


def test_int8_drift_measured_within_tolerance(int8_drift):
    assert int8_drift is not None
    assert int8_drift > 0.0, 'a quantized artifact must not be presented as drift-free'
    assert int8_drift <= INT8_DRIFT_TOLERANCE, f'measured int8 drift {int8_drift} exceeds tolerance'


def test_int8_artifact_end_to_end(model, tmp_path, int8_drift):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    session, record, decision = prepare_aot_region(
        model, example, 'int8-e2e', 'rrdbnet', registry, tmp_path, dtype_key='int8')
    assert record is not None and record.key.dtype_key == 'int8'
    assert 'int8 graph quantized' in decision.reason
    assert 'quantize_dynamic(QInt8)' in decision.reason
    out = invoke(session, example)
    assert out.dtype == torch.float32
    assert out.shape == (1, 3, 256, 256)
    native = model(example).detach()
    assert max_abs_drift(native.numpy(), out.numpy()) <= INT8_DRIFT_TOLERANCE


def test_int8_warm_cache_hit(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    prepare_aot_region(model, example, 'int8-warm', 'rrdbnet', registry, tmp_path, dtype_key='int8')
    session, record, decision = prepare_aot_region(
        model, example, 'int8-warm', 'rrdbnet', registry, tmp_path, dtype_key='int8')
    assert 'warm cache hit' in decision.reason
    assert record.key.dtype_key == 'int8'


def test_int8_fp16_fp32_are_distinct_cache_entries(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    prepare_aot_region(model, example, 'triple', 'rrdbnet', registry, tmp_path, dtype_key='fp32')
    prepare_aot_region(model, example, 'triple', 'rrdbnet', registry, tmp_path, dtype_key='fp16')
    prepare_aot_region(model, example, 'triple', 'rrdbnet', registry, tmp_path, dtype_key='int8')
    assert len(registry) == 3


def test_int8_conversion_failure_is_recorded_not_faked(model, tmp_path, monkeypatch):
    from realesrgan.exec import precision as precision_module

    def broken_convert(fp32_path, int8_path):
        return False, 'none', 'simulated quantizer absence'

    monkeypatch.setattr(precision_module, 'convert_aot_int8', broken_convert)
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    session, record, decision = prepare_aot_region(
        model, example, 'int8-broken', 'rrdbnet', registry, tmp_path, dtype_key='int8')
    assert session is None and record is None
    assert 'int8 quantization failed' in decision.reason
    assert 'simulated quantizer absence' in decision.reason


def test_executor_runs_int8_artifact_with_jit_skipped(model, tmp_path, int8_drift):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 120, 120)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='int8-exec',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True,
        parity_sample=1)
    out, telemetry = executor.run(image, dtype_key='int8')
    assert telemetry['aot_dtype_key'] == 'int8'
    assert 'fp32-only' in telemetry['jit_skipped_reason']
    assert set(telemetry['tile_paths']) == {'aot'}
    assert telemetry['jit_tiles'] == 0 and telemetry['aot_tiles'] == 4
    assert telemetry['error_kinds'] == []
    assert telemetry['drift_max'] <= INT8_DRIFT_TOLERANCE
    assert out.shape == (1, 3, 480, 480)


def test_executor_int8_precision_request_via_resolver(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 64, 64)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='int8-resolver',
        arch_name='rrdbnet',
        tile=64,
        max_workers=1,
        precision_request='int8')
    out, telemetry = executor.run(image)
    assert telemetry['precision']['requested'] == 'int8'
    assert telemetry['precision']['aot_dtype_key'] == 'int8'
    assert telemetry['precision']['converted'] is False
    assert telemetry['aot_dtype_key'] == 'int8'
    assert telemetry['drift_max'] <= INT8_DRIFT_TOLERANCE
    assert telemetry['error_kinds'] == []
    assert out.shape == (1, 3, 256, 256)


def test_convert_aot_int8_produces_a_loadable_artifact(model, tmp_path):
    fp32_dir = tmp_path / 'fp32-src'
    fp32_dir.mkdir()
    registry = ArtifactRegistry(cache_dir=fp32_dir)
    example = torch.rand(1, 3, 32, 32)
    session, record, _ = prepare_aot_region(
        model, example, 'int8-src', 'rrdbnet', registry, str(fp32_dir), dtype_key='fp32')
    assert session is not None
    int8_path = tmp_path / 'converted.int8.onnx'
    ok, approach, detail = convert_aot_int8(record.artifact_path, str(int8_path))
    assert ok is True
    assert 'quantize_dynamic(QInt8)' in approach
    import onnxruntime as ort

    probe = ort.InferenceSession(str(int8_path), providers=['CPUExecutionProvider'])
    assert probe.get_inputs()[0].type == 'tensor(float)'
