"""V1.6.5 dynamic-shape AOT maturity tests (ROADMAP 18.5).

Covers the two halves of the dynamic-shape AOT contract:

  1. Parameterized artifacts  - dynamic exports stay the default; the new
     static counterpart is exported only on explicit request, keyed by
     shape_mode + shape_signature, warm-hits only for the same signature,
     and lives in its own cache entry.
  2. Invocation-time shape validation - a feed that violates the artifact's
     declared shape constraints (rank, pinned axes) is rejected with a
     precise reason as BACKEND_FAILURE before the backend ever sees it.

Honest measurement note: on CPUExecutionProvider a static graph measures
equal to a dynamic one within noise (ABAB-interleaved, reference harness) -
static artifacts exist for the shape-constraint contract and for backends
where pinning helps, never as a claimed speed win.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import onnxruntime as ort
import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.coordinator import CooperativeExecutor
from realesrgan.exec.onnx_path import (ExecutionErrorKind, execute_aot_region, export_dynamic_onnx, export_static_onnx,
                                       prepare_aot_region, shape_constraint_reason)


@pytest.fixture(scope='module')
def model():
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


def test_export_static_produces_a_fully_pinned_graph(model, tmp_path):
    path = tmp_path / 'static.onnx'
    meta = export_static_onnx(model, torch.zeros(1, 3, 64, 64), path)
    assert meta['dynamic_axes'] is False
    assert meta['shape'] == [1, 3, 64, 64]
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    declared = session.get_inputs()[0].shape
    assert declared == [1, 3, 64, 64]
    assert all(isinstance(d, int) for d in declared)


def test_export_dynamic_keeps_symbolic_axes(model, tmp_path):
    path = tmp_path / 'dynamic.onnx'
    meta = export_dynamic_onnx(model, torch.zeros(1, 3, 64, 64), path)
    assert meta['dynamic_axes'] is True
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    declared = session.get_inputs()[0].shape
    assert isinstance(declared[2], str) and isinstance(declared[3], str)


def test_static_prepare_is_keyed_by_signature(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    session, record, decision = prepare_aot_region(
        model, torch.zeros(1, 3, 64, 64), 'sig', 'rrdbnet', registry, tmp_path, shape_signature='1x3x64x64')
    assert record.key.shape_mode == 'static'
    assert record.key.shape_signature == '1x3x64x64'
    assert f'static shape {record.key.shape_signature}' in decision.reason


def test_static_warm_hit_requires_the_same_signature(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    prepare_aot_region(
        model, torch.zeros(1, 3, 64, 64), 'sig', 'rrdbnet', registry, tmp_path, shape_signature='1x3x64x64')
    _, _, warm = prepare_aot_region(
        model, torch.zeros(1, 3, 64, 64), 'sig', 'rrdbnet', registry, tmp_path, shape_signature='1x3x64x64')
    assert 'warm cache hit' in warm.reason
    _, record_cold, cold = prepare_aot_region(
        model, torch.zeros(1, 3, 96, 96), 'sig', 'rrdbnet', registry, tmp_path, shape_signature='1x3x96x96')
    assert 'cold' in cold.reason
    assert record_cold.key.shape_signature == '1x3x96x96'
    assert len(registry) == 2


def test_static_and_dynamic_are_distinct_cache_entries(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    prepare_aot_region(model, torch.zeros(1, 3, 64, 64), 'dual', 'rrdbnet', registry, tmp_path)
    prepare_aot_region(
        model, torch.zeros(1, 3, 64, 64), 'dual', 'rrdbnet', registry, tmp_path, shape_signature='1x3x64x64')
    modes = {record.key.shape_mode for record in registry.valid_records()}
    assert modes == {'dynamic', 'static'}


def test_shape_constraint_reason_accepts_and_rejects(model, tmp_path):
    session, _, _ = prepare_aot_region(model, torch.zeros(1, 3, 64, 64), 'probe', 'rrdbnet',
                                       ArtifactRegistry(cache_dir=tmp_path), tmp_path)
    assert shape_constraint_reason(session, torch.zeros(1, 3, 64, 64)) is None
    assert shape_constraint_reason(session, torch.zeros(1, 3, 128, 128)) is None
    assert 'rank mismatch' in shape_constraint_reason(session, torch.zeros(3, 64, 64))
    assert 'axis' in shape_constraint_reason(session, torch.zeros(1, 4, 64, 64))


def test_static_shape_violation_is_classified_before_the_backend(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    session, _, _ = prepare_aot_region(
        model, torch.zeros(1, 3, 64, 64), 'viol', 'rrdbnet', registry, tmp_path, shape_signature='1x3x64x64')
    output, error_kind, detail = execute_aot_region(session, torch.zeros(1, 3, 80, 80))
    assert output is None
    assert error_kind is ExecutionErrorKind.BACKEND_FAILURE
    assert 'shape constraint violation' in detail
    assert 'axis 2' in detail


def test_executor_auto_uses_static_for_uniform_crops(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='uniform',
        arch_name='rrdbnet',
        tile=64,
        max_workers=2,
        mixed_jit=False,
        aot_shape_mode='auto')
    out, telemetry = executor.run(torch.rand(1, 3, 128, 128))
    assert telemetry['aot_shape_mode'] == 'static'
    assert set(telemetry['tile_paths']) == {'aot'}
    assert telemetry['error_kinds'] == []
    assert out.shape == (1, 3, 512, 512)
    static_records = [r for r in registry.valid_records() if r.key.shape_mode == 'static']
    assert len(static_records) == 1 and static_records[0].key.shape_signature == '1x3x64x64'


def test_executor_auto_falls_back_to_dynamic_for_mixed_tile_shapes(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='mixed',
        arch_name='rrdbnet',
        tile=64,
        max_workers=2,
        mixed_jit=False,
        aot_shape_mode='auto')
    out, telemetry = executor.run(torch.rand(1, 3, 130, 130))
    assert telemetry['aot_shape_mode'] == 'dynamic'
    assert set(telemetry['tile_paths']) == {'aot'}
    assert telemetry['error_kinds'] == []
    assert out.shape == (1, 3, 520, 520)


def test_executor_default_is_unchanged_dynamic(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='default',
        arch_name='rrdbnet',
        tile=64,
        max_workers=2,
        mixed_jit=False)
    out, telemetry = executor.run(torch.rand(1, 3, 130, 130))
    assert telemetry['aot_shape_mode'] == 'dynamic'
    assert set(telemetry['tile_paths']) == {'aot'}
    assert out.shape == (1, 3, 520, 520)
    assert all(r.key.shape_mode == 'dynamic' for r in registry.valid_records())


def test_executor_rejects_unknown_shape_mode(model, tmp_path):
    with pytest.raises(ValueError):
        CooperativeExecutor(
            model, ArtifactRegistry(cache_dir=tmp_path), cache_dir=tmp_path, graph_id='bad', aot_shape_mode='whenever')


def test_execute_tile_auto_is_static_per_signature(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='tile-auto',
        arch_name='rrdbnet',
        tile=64,
        max_workers=1,
        mixed_jit=False,
        aot_shape_mode='auto')
    out, telemetry = executor.execute_tile(torch.rand(1, 3, 64, 64))
    assert telemetry['aot_shape_mode'] == 'static'
    assert telemetry['tile_paths'] == ['aot']
    assert telemetry['error_kinds'] == []
    assert out.shape == (1, 3, 256, 256)
    out2, telemetry2 = executor.execute_tile(torch.rand(1, 3, 96, 96))
    assert telemetry2['aot_shape_mode'] == 'static'
    assert telemetry2['tile_paths'] == ['aot']
    assert telemetry2['error_kinds'] == []
    assert out2.shape == (1, 3, 384, 384)
    signatures = {r.key.shape_signature for r in registry.valid_records() if r.key.shape_mode == 'static'}
    assert signatures == {'1x3x64x64', '1x3x96x96'}
