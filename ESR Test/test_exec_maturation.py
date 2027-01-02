"""V1.5.2 SPM/JIT/AOT maturation tests (ROADMAP 18.5, 3.1, 18.10).

Covers the bounded JIT LRU cache with recorded evictions, multi-shape JIT
prewarm for deterministic mixed dispatch, SPM capability-driven device
orchestration, the full precision plan surfaced in executor telemetry, and
the on-disk artifact cache report.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry, report_artifact_cache
from realesrgan.exec.coordinator import CooperativeExecutor
from realesrgan.exec.devices import DeviceOrchestrator
from realesrgan.exec.onnx_path import prepare_aot_region


@pytest.fixture(scope='module')
def model():
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


def test_jit_cache_stays_bounded(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='lru',
        arch_name='rrdbnet',
        tile=100,
        max_workers=1,
        mixed_jit=True,
        prewarm_jit=True,
        max_jit_shapes=1)
    executor.run(torch.rand(1, 3, 120, 120))
    assert len(executor._jit_models) == 1
    executor.run(torch.rand(1, 3, 200, 200))
    assert len(executor._jit_models) <= 1
    assert executor._jit_models, 'cache should hold the most recent signature'


def test_jit_cache_eviction_reason_recorded(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='lru-reason',
        arch_name='rrdbnet',
        tile=100,
        max_workers=1,
        mixed_jit=True,
        prewarm_jit=True,
        max_jit_shapes=1,
        prewarm_shapes=[torch.rand(1, 3, 50, 50)])
    _, telemetry = executor.run(torch.rand(1, 3, 120, 120))
    evictions = telemetry.get('jit_cache_evictions', [])
    assert evictions, 'compiling the extra shape must evict the first-crop signature at bound 1'
    assert any('least-recently-used' in e['reason'] for e in evictions)
    assert all('evicted_shape' in e for e in evictions)
    assert len(executor._jit_models) == 1


def test_prewarm_shapes_enable_multi_shape_mixed_dispatch(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 120, 120)
    planner = CooperativeExecutor(model, registry, cache_dir=tmp_path, graph_id='pw', arch_name='rrdbnet', tile=100)
    crops = [crop for _, _, crop in planner._crops(image)]
    shapes = list({tuple(crop.shape) for crop in crops})
    assert len(shapes) > 1, 'reference workload must contain more than one tile shape'
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='prewarm-shapes',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True,
        prewarm_jit=True,
        prewarm_shapes=crops)
    out, telemetry = executor.run(image)
    assert telemetry['jit_tiles'] == len(crops), 'every tile shape was prewarmed, so every tile can go JIT'
    assert telemetry['mixed_path_used'] is False
    assert not telemetry.get('error_kinds')
    assert out.shape == (1, 3, 480, 480)


def test_orchestrator_from_capability_orders_accelerators_first():
    from realesrgan.spm.capability import DeviceCapability, StackCapability

    stack = StackCapability(
        python_version='test',
        torch_version='test',
        torch_available=True,
        accelerator_runtime='cuda',
        onnxruntime_version=None,
        onnxruntime_providers=[],
        jax_version=None,
        devices=[DeviceCapability(kind='cpu', name='cpu'),
                 DeviceCapability(kind='cuda', name='fake-gpu')])
    orchestrator = DeviceOrchestrator.from_capability(stack)
    assert orchestrator.requested == ['cuda', 'cpu']
    assert orchestrator._eligible[-1] == 'cpu'


def test_orchestrator_from_capability_real_stack_includes_cpu():
    from realesrgan.spm.capability import discover

    orchestrator = DeviceOrchestrator.from_capability(discover())
    assert orchestrator.requested[-1] == 'cpu'
    assert 'cpu' in orchestrator.available


def test_precision_request_surfaces_full_plan_in_telemetry(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 120, 120)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='precision-plan',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True,
        precision_request='fp16',
        drift_tolerance=0.01)
    out, telemetry = executor.run(image)
    plan = telemetry['precision']
    assert plan['requested'] == 'fp16'
    assert plan['aot_dtype_key'] in ('fp16', 'fp32')
    assert plan['accumulation'] in ('fp32', 'fp16')
    assert isinstance(plan['reasons'], list) and isinstance(plan['warnings'], list)
    assert telemetry['aot_dtype_key'] == plan['aot_dtype_key']
    assert out.shape == (1, 3, 480, 480)


def test_precision_request_fp32_is_native(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 120, 120)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='precision-fp32',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True,
        precision_request='fp32')
    _, telemetry = executor.run(image)
    plan = telemetry['precision']
    assert plan['requested'] == 'fp32' and plan['effective'] == 'fp32'
    assert plan['aot_dtype_key'] == 'fp32' and plan['converted'] is False


def test_explicit_dtype_key_overrides_precision_request(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 120, 120)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='precision-override',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True,
        precision_request='fp16')
    _, telemetry = executor.run(image, dtype_key='fp32')
    assert telemetry['aot_dtype_key'] == 'fp32'
    assert 'precision' not in telemetry


def test_report_artifact_cache_counts_and_sizes(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    prepare_aot_region(model, example, 'cache-report', 'rrdbnet', registry, tmp_path, dtype_key='fp32')
    prepare_aot_region(model, example, 'cache-report', 'rrdbnet', registry, tmp_path, dtype_key='fp16')
    report = report_artifact_cache(tmp_path)
    assert report['artifacts'] == 2
    assert report['total_bytes'] > 0
    assert len(report['files']) == 2
    assert all(entry['bytes'] > 0 for entry in report['files'])


def test_report_artifact_cache_missing_dir_reports_zero(tmp_path):
    report = report_artifact_cache(tmp_path / 'does-not-exist')
    assert report['artifacts'] == 0 and report['total_bytes'] == 0 and report['files'] == []
