"""V1.6.6 mixed-region execution tests (ROADMAP 18.6, 18.11 gate 5, Phase C).

Covers the region-level cooperative execution contract:

  1. Partitioning      - `partition_regions` builds first-class regions
                         ('tile' degenerate = one region per tile, exactly
                         the pre-V1.6.6 behavior; 'shape' groups tiles by
                         exact shape signature, first-seen order); unknown
                         modes are rejected, never silently degenerate.
  2. Region dispatch   - with region_mode='shape' one path decision per
                         region (pinned jit only for an already-warm
                         artifact, else aot, else native), per-region
                         metrics and mixed_region_used in telemetry, and
                         pixel-identical output vs the per-tile mode
                         (regions carry no cross-tile data dependency).
  3. Region fallback   - a classified failure of a region's pinned path
                         routes that region to native eager with one
                         explicit FALLBACK decision - the other regions
                         keep their paths (gate 5: per-region fallback
                         evidence, never a silent substitution).
  4. Gate-5 mixed run  - a prewarmed JIT region and AOT regions participate
                         in ONE inference with parity within tolerance.

Usage
-----
    python -m pytest "ESR Test/test_exec_regions.py" -q -o addopts=
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.contracts import ExecutionErrorKind
from realesrgan.exec.coordinator import CooperativeExecutor
from realesrgan.exec.regions import REGION_MODES, partition_regions

TILE = 64


@pytest.fixture(scope='module')
def model():
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


def _crops_of(tensor, tile=TILE):
    height, width = tensor.shape[-2:]
    tops = list(range(0, height, tile))
    lefts = list(range(0, width, tile))
    return [(top, left, tensor[..., top:top + tile, left:left + tile]) for top in tops for left in lefts]


def test_partition_tile_mode_is_one_region_per_tile():
    tensor = torch.zeros(1, 3, 128, 96)
    crops = _crops_of(tensor)
    regions = partition_regions(crops, 'tile')
    assert len(regions) == len(crops)
    assert [region['region_id'] for region in regions] == list(range(len(crops)))
    assert all(region['tile_count'] == 1 for region in regions)
    assert all(region['uniform'] for region in regions)


def test_partition_shape_mode_groups_by_signature_in_first_seen_order():
    tensor = torch.zeros(1, 3, 300, 224)
    crops = _crops_of(tensor, tile=128)
    regions = partition_regions(crops, 'shape')
    signatures = [region['shape_signature'] for region in regions]
    assert signatures[0] == '1x3x128x128'
    assert len(signatures) == len(set(signatures))
    total = sum(region['tile_count'] for region in regions)
    assert total == len(crops)
    by_signature = {region['shape_signature']: region['tile_indices'] for region in regions}
    assert len(by_signature['1x3x128x128']) == 2
    assert len(by_signature['1x3x44x96']) == 1
    flat = [index for region in regions for index in region['tile_indices']]
    assert sorted(flat) == list(range(len(crops)))


def test_partition_rejects_unknown_mode():
    tensor = torch.zeros(1, 3, 64, 64)
    with pytest.raises(ValueError) as exc:
        partition_regions(_crops_of(tensor), 'diagonal')
    assert 'region_mode' in str(exc.value)


def test_executor_rejects_unknown_region_mode(model, tmp_path):
    with pytest.raises(ValueError) as exc:
        CooperativeExecutor(model, ArtifactRegistry(cache_dir=tmp_path), tmp_path, region_mode='bands')
    assert 'region_mode' in str(exc.value)


def test_region_modes_constant():
    assert REGION_MODES == ('tile', 'shape')


def test_shape_mode_output_is_identical_to_tile_mode(model, tmp_path):
    tensor = torch.rand(1, 3, 300, 224)
    out_tile, tel_tile = _run(model, tmp_path, 'tile', tensor)
    out_shape, tel_shape = _run(model, tmp_path, 'shape', tensor)
    assert tel_shape['region_mode'] == 'shape'
    assert len(tel_shape['regions']) == 4
    assert tel_shape['tiles_completed'] == tel_tile['tiles_completed'] == 20
    assert tel_shape['error_kinds'] == []
    assert tel_tile['regions'] == [] and tel_tile['mixed_region_used'] is False
    assert torch.equal(out_tile, out_shape)
    for region in tel_shape['regions']:
        assert region['path'] in ('jit', 'aot', 'eager')
        assert region['fallback_used'] is False


def _run(model, tmp_path, region_mode, tensor, **kwargs):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='regions',
        arch_name='rrdbnet',
        tile=TILE,
        max_workers=2,
        mixed_jit=False,
        region_mode=region_mode,
        **kwargs)
    try:
        return executor.run(tensor, dtype_key='fp32')
    finally:
        executor.close()


def _failing_run_tile_for(signature):
    """Build a _run_tile override that classifies a failure for ONE signature.

    Mirrors the real classified-failure shape of ``execute_aot_region``: the
    tile returns native-eager output WITH an error kind instead of raising
    (a raise would hit the V1.6.2 worker containment, which is a different,
    coarser path than the per-region fallback under test).
    """

    def _run_tile(self, session, crop, tile_index=0, dtype_key='fp32'):
        if 'x'.join(map(str, crop.shape)) == signature and session is not None:
            native = CooperativeExecutor._eager(self, crop)
            return native, ExecutionErrorKind.BACKEND_FAILURE, None, 0.001
        return CooperativeExecutor._run_tile(self, session, crop, tile_index, dtype_key=dtype_key)

    return _run_tile


def test_region_fallback_is_scoped_and_recorded(model, tmp_path, monkeypatch):
    tensor = torch.rand(1, 3, 192, 160)
    monkeypatch.setattr(CooperativeExecutor, '_run_tile', _failing_run_tile_for('1x3x64x64'))
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='fallback',
        arch_name='rrdbnet',
        tile=TILE,
        max_workers=2,
        mixed_jit=False,
        region_mode='shape')
    try:
        out, telemetry = executor.run(tensor, dtype_key='fp32')
    finally:
        executor.close()
    assert telemetry['tiles_completed'] == 9
    assert telemetry['mixed_region_used'] is True
    failed = [region for region in telemetry['regions'] if region['shape_signature'] == '1x3x64x64']
    survived = [region for region in telemetry['regions'] if region['shape_signature'] != '1x3x64x64']
    assert len(failed) == 1 and failed[0]['fallback_used'] is True
    assert failed[0]['path'] == 'aot'
    assert failed[0]['effective_path'] == 'eager'
    assert failed[0]['error_kinds']
    assert len(survived) == 1
    assert all(region['fallback_used'] is False for region in survived)
    fallback_decisions = [
        d for d in telemetry['decisions'] if d.path.name == 'FALLBACK' and 'region fallback' in d.reason
    ]
    assert len(fallback_decisions) == 1
    assert out.shape == (1, 3, 768, 640)


def test_default_executor_reports_no_regions(model, tmp_path):
    tensor = torch.rand(1, 3, 128, 128)
    _, telemetry = _run(model, tmp_path, 'tile', tensor)
    assert telemetry['region_mode'] == 'tile'
    assert telemetry['regions'] == []
    assert telemetry['mixed_region_used'] is False
    assert telemetry['tiles_completed'] == 4


def test_jit_region_and_aot_regions_share_one_inference(model, tmp_path):
    tensor = torch.rand(1, 3, 192, 96)
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='gate5',
        arch_name='rrdbnet',
        tile=TILE,
        max_workers=2,
        mixed_jit=True,
        prewarm_jit=True,
        region_mode='shape')
    try:
        out, telemetry = executor.run(tensor, dtype_key='fp32')
    finally:
        executor.close()
    paths = {region['path'] for region in telemetry['regions']}
    assert 'jit' in paths and 'aot' in paths
    assert telemetry['mixed_region_used'] is True
    assert telemetry['jit_tiles'] > 0 and telemetry['aot_tiles'] > 0
    assert telemetry['drift_max'] <= 2e-4
    assert out.shape == (1, 3, 768, 384)
