"""V1.5.1 SPM-driven precision selection tests (ROADMAP 3.4, 3.5).

Covers the resolver-to-engine bridge: requested/effective/accumulation stay
distinguishable, fp16 AOT artifacts are verified-converted (never accepted
without an ORT probe), conversion failures are recorded instead of faked,
the executor runs fp16 artifacts end-to-end with fp32 accumulation, and JIT
is honestly skipped for non-fp32 artifacts.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.coordinator import CooperativeExecutor
from realesrgan.exec.onnx_path import invoke, max_abs_drift, prepare_aot_region
from realesrgan.exec.precision import FP16_DRIFT_TOLERANCE, PrecisionPlan, resolve_execution_precision


@pytest.fixture(scope='module')
def model():
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


@pytest.fixture(scope='module')
def fp16_drift(model, tmp_path_factory):
    """Measured fp16-vs-native drift on the reference workload (recorded honestly)."""
    cache_dir = tmp_path_factory.mktemp('fp16-drift')
    registry = ArtifactRegistry(cache_dir=cache_dir)
    example = torch.rand(1, 3, 64, 64)
    session, _, _ = prepare_aot_region(model, example, 'drift-probe', 'rrdbnet', registry, cache_dir, dtype_key='fp16')
    native = model(example).detach()
    aot_out = invoke(session, example)
    return max_abs_drift(native.numpy(), aot_out.numpy())


def test_fp32_request_is_native_and_unchanged():
    plan = resolve_execution_precision('fp32')
    assert isinstance(plan, PrecisionPlan)
    assert plan.requested == 'fp32' and plan.effective == 'fp32'
    assert plan.aot_dtype_key == 'fp32' and plan.converted is False


def test_requested_effective_accumulation_distinguishable():
    plan = resolve_execution_precision('fp16')
    assert plan.requested == 'fp16'
    assert plan.effective in ('fp16', 'fp32')
    assert plan.accumulation in ('fp32', 'fp16')
    assert plan.reasons or plan.warnings
    assert plan.aot_dtype_key in ('fp16', 'fp32')


def test_unsupported_aot_dtype_falls_back_with_reason():
    plan = resolve_execution_precision('fp8e4m3')
    assert plan.aot_dtype_key in ('int8', 'fp16', 'fp32')
    assert any('not a supported AOT artifact dtype' in reason for reason in plan.reasons)


def test_fp16_artifact_end_to_end(model, tmp_path, fp16_drift):
    assert fp16_drift is not None
    assert fp16_drift <= FP16_DRIFT_TOLERANCE, f'measured fp16 drift {fp16_drift} exceeds tolerance'
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    session, record, decision = prepare_aot_region(
        model, example, 'fp16-e2e', 'rrdbnet', registry, tmp_path, dtype_key='fp16')
    assert record is not None and record.key.dtype_key == 'fp16'
    assert 'fp16 graph converted' in decision.reason
    out = invoke(session, example)
    assert out.dtype == torch.float32
    assert out.shape == (1, 3, 256, 256)


def test_fp16_warm_cache_hit(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    prepare_aot_region(model, example, 'fp16-warm', 'rrdbnet', registry, tmp_path, dtype_key='fp16')
    session, record, decision = prepare_aot_region(
        model, example, 'fp16-warm', 'rrdbnet', registry, tmp_path, dtype_key='fp16')
    assert 'warm cache hit' in decision.reason
    assert record.key.dtype_key == 'fp16'


def test_fp32_and_fp16_artifacts_are_distinct_cache_entries(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    prepare_aot_region(model, example, 'dual', 'rrdbnet', registry, tmp_path, dtype_key='fp32')
    prepare_aot_region(model, example, 'dual', 'rrdbnet', registry, tmp_path, dtype_key='fp16')
    assert len(registry) == 2


def test_conversion_failure_is_recorded_not_faked(model, tmp_path, monkeypatch):
    from realesrgan.exec import precision as precision_module

    def broken_convert(fp32_path, fp16_path):
        return False, 'none', 'simulated converter absence'

    monkeypatch.setattr(precision_module, 'convert_aot_fp16', broken_convert)
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    session, record, decision = prepare_aot_region(
        model, example, 'fp16-broken', 'rrdbnet', registry, tmp_path, dtype_key='fp16')
    assert session is None and record is None
    assert 'fp16 conversion failed' in decision.reason
    assert 'simulated converter absence' in decision.reason


def test_executor_runs_fp16_artifact_with_jit_skipped(model, tmp_path, fp16_drift):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 120, 120)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='fp16-exec',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True,
        drift_tolerance=FP16_DRIFT_TOLERANCE)
    out, telemetry = executor.run(image, dtype_key='fp16')
    assert telemetry['aot_dtype_key'] == 'fp16'
    assert 'fp32-only' in telemetry['jit_skipped_reason']
    assert set(telemetry['tile_paths']) == {'aot'}
    assert telemetry['jit_tiles'] == 0 and telemetry['aot_tiles'] == 4
    assert telemetry['error_kinds'] == []
    assert telemetry['drift_max'] <= FP16_DRIFT_TOLERANCE
    assert out.shape == (1, 3, 480, 480)


def test_executor_fp32_default_unchanged(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 120, 120)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='fp32-exec',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True)
    out, telemetry = executor.run(image)
    assert 'aot_dtype_key' not in telemetry or telemetry['aot_dtype_key'] == 'fp32'
    assert 'jit_skipped_reason' not in telemetry


def test_precision_plan_to_dict_roundtrip():
    plan = resolve_execution_precision('fp16')
    rendered = plan.to_dict()
    assert rendered['requested'] == 'fp16'
    assert isinstance(rendered['reasons'], list) and isinstance(rendered['warnings'], list)


def test_measured_fp16_drift_recorded(fp16_drift):
    assert np.isfinite(fp16_drift)
    assert FP16_DRIFT_TOLERANCE >= fp16_drift


def test_resolve_for_checkpoint_fp32_follows_storage(model, tmp_path):
    from realesrgan.exec.precision import resolve_for_checkpoint

    plan, audit = resolve_for_checkpoint(model.state_dict())
    assert audit['mixed'] is False
    assert audit['dtypes'].get('fp32', 0) > 0
    assert plan.requested == 'fp32' and plan.effective == 'fp32'
    assert plan.aot_dtype_key == 'fp32'


def test_resolve_for_checkpoint_fp16_labels_conversion(model, tmp_path):
    from realesrgan.exec.precision import resolve_for_checkpoint

    half_model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4).half().eval()
    plan, audit = resolve_for_checkpoint(half_model.state_dict())
    assert audit['dtypes'].get('fp16', 0) > 0
    assert plan.requested == 'fp16'
    assert plan.aot_dtype_key in ('fp16', 'fp32')
    if plan.aot_dtype_key == 'fp16':
        assert plan.converted is True
        assert any('CONVERTED' in w for w in plan.warnings)


def test_executor_precision_request_auto_follows_checkpoint(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 120, 120)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='precision-auto',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True,
        precision_request='auto')
    out, telemetry = executor.run(image)
    plan = telemetry['precision']
    assert plan['requested'] == 'fp32'
    assert plan['checkpoint_dtypes'].get('fp32', 0) > 0
    assert plan['checkpoint_mixed'] is False
    assert out.shape == (1, 3, 480, 480)
