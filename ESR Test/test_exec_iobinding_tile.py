"""Reference tests for V1.5.6: zero-copy IOBinding invoke (B10) + B8 tile policy."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.coordinator import CooperativeExecutor
from realesrgan.exec.onnx_path import (export_dynamic_onnx, invoke, invoke_stats, open_session, prepare_aot_region,
                                       reset_invoke_stats)
from realesrgan.exec.policy import resolve_tile_size

pytest.importorskip('onnxruntime', reason='onnxruntime is required for the AOT path tests')


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=2)
    return net.eval()


@pytest.fixture(scope='module')
def session(model, tmp_path_factory):
    artifact = tmp_path_factory.mktemp('aot') / 'tiny.onnx'
    export_dynamic_onnx(model, torch.rand(1, 3, 32, 32), artifact)
    return open_session(artifact)


def test_zero_copy_invoke_matches_the_copied_path(session):
    """The IOBinding feed must be numerically identical to the numpy feed."""
    reset_invoke_stats()
    x = torch.rand(1, 3, 32, 32)
    reference = invoke(session, x, zero_copy=False)
    reset_invoke_stats()
    bound = invoke(session, x, zero_copy=True)
    assert tuple(bound.shape) == tuple(reference.shape)
    assert (bound - reference).abs().max().item() == 0.0
    assert invoke_stats()['zero_copy_runs'] == 1
    assert invoke_stats()['copied_runs'] == 0


def test_strided_crop_is_counted_as_bound_after_copy(session):
    """A strided tile crop needs one materialized contiguity copy - counted, never hidden."""
    reset_invoke_stats()
    base = torch.rand(1, 3, 64, 64)
    crop = base[..., 8:40, 8:40]
    assert not crop.is_contiguous()
    output = invoke(session, crop, zero_copy=True)
    assert output.shape == (1, 3, 64, 64)
    assert invoke_stats()['bound_after_copy_runs'] == 1
    assert invoke_stats()['zero_copy_runs'] == 0


def test_fp16_session_falls_back_to_the_recorded_copied_feed(tmp_path):
    """fp16 session inputs need a cast: the copied feed runs and the counter says so."""
    torch.manual_seed(1)
    fp16_model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4).eval()
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    fp16_session, _, _ = prepare_aot_region(
        fp16_model, example, 'fp16-probe', 'rrdbnet', registry, tmp_path, dtype_key='fp16')
    assert fp16_session.get_inputs()[0].type == 'tensor(float16)'
    reset_invoke_stats()
    reference = invoke(fp16_session, example, zero_copy=False)
    output = invoke(fp16_session, example, zero_copy=True)
    assert (output - reference).abs().max().item() < 1e-6
    assert invoke_stats()['copied_runs'] == 2
    assert invoke_stats()['zero_copy_runs'] == 0


def test_invoke_stats_reset():
    reset_invoke_stats()
    assert invoke_stats() == {'zero_copy_runs': 0, 'bound_after_copy_runs': 0, 'copied_runs': 0}


def test_resolve_tile_size_fixed_never_overrides_the_requested_tile():
    """SPM honesty: an explicit caller tile is never silently replaced."""
    tile, reason = resolve_tile_size(96, policy='fixed', bounded_memory=True, backpressure_ratio=0.9)
    assert tile == 96
    assert 'fixed' in reason and '96' in reason


def test_resolve_tile_size_auto_floors_on_oom_and_errors():
    tile, reason = resolve_tile_size(256, policy='auto', recent_error_kinds=['oom'])
    assert tile == 64
    assert 'OOM' in reason
    tile, reason = resolve_tile_size(256, policy='auto', recent_error_kinds=['backend_failure'] * 2)
    assert tile == 64
    assert 'errors' in reason


def test_resolve_tile_size_auto_steps_up_under_backpressure():
    tile, reason = resolve_tile_size(128, policy='auto', backpressure_ratio=0.8)
    assert tile == 256
    assert 'backpressure' in reason


def test_resolve_tile_size_auto_defaults_to_the_measured_optimum():
    tile, reason = resolve_tile_size(64, policy='auto')
    assert tile == 128
    assert 'B8' in reason
    tile, reason = resolve_tile_size(64, policy='auto', bounded_memory=True)
    assert tile == 128
    assert 'bounded memory' in reason


def test_executor_auto_policy_records_decision_and_changes_crops(model, tmp_path):
    """tile_policy='auto' owns the B8 tradeoff: decision recorded, crops follow it."""
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model, registry, tmp_path, graph_id='auto_tile', arch_name='rrdbnet', tile=64, tile_policy='auto')
    image = torch.rand(1, 3, 128, 128)
    output, telemetry = executor.run(image)
    decision = telemetry['tile_policy']
    assert decision['policy'] == 'auto'
    assert decision['requested_tile'] == 64
    assert decision['resolved_tile'] == 128
    assert 'B8' in decision['reason']
    assert telemetry['tiles_completed'] == 1
    assert output.shape == (1, 3, 256, 256)


def test_executor_default_policy_keeps_the_requested_tile(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(model, registry, tmp_path, graph_id='fixed_tile', arch_name='rrdbnet', tile=64)
    image = torch.rand(1, 3, 128, 128)
    output, telemetry = executor.run(image)
    assert 'tile_policy' not in telemetry
    assert telemetry['tiles_completed'] == 4
    assert output.shape == (1, 3, 256, 256)
