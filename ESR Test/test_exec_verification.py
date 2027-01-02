"""V1.5.4 verification-budget tests: sampled parity + integrity memo (B7).

The verification cost measurements (BOTTLENECK-ANALYSIS round 2, finding B7)
showed the parity gate costing about as much as the verified compute when it
runs on every tile of every run. These tests pin the honest sampled gate:
every ``parity_sample``-th tile is verified, the skipped tiles are counted in
telemetry, failures on unverified tiles still fall back to native output,
and the artifact integrity memo re-hashes whenever the file actually changes.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec import reset_integrity_memo
from realesrgan.exec.artifacts import (ArtifactKey, ArtifactRecord, ArtifactRegistry, integrity_memo_stats,
                                       sha256_of_file, sha256_of_file_cached)
from realesrgan.exec.contracts import ExecutionErrorKind
from realesrgan.exec.coordinator import CooperativeExecutor

pytest.importorskip('torch', reason='torch is required for the verification tests')
pytest.importorskip('onnxruntime', reason='onnxruntime is required for the AOT tile path')


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


@pytest.fixture(autouse=True)
def clean_memo():
    reset_integrity_memo()
    yield
    reset_integrity_memo()


def _register_file(registry, path, graph_id='memo'):
    key = ArtifactKey(
        graph_id=graph_id,
        arch_name='test',
        weights_hash='w',
        compiler='onnx',
        compiler_version='1',
        dtype_key='fp32',
        shape_mode='dynamic',
        device_class='cpu')
    record = ArtifactRecord(key=key, artifact_path=str(path), integrity_hash=sha256_of_file(path))
    assert registry.register(record) == []
    return key


def test_integrity_memo_hits_on_repeat_lookup(tmp_path):
    artifact = tmp_path / 'a.onnx'
    artifact.write_bytes(b'artifact-bytes')
    registry = ArtifactRegistry(cache_dir=tmp_path)
    key = _register_file(registry, artifact)
    first = registry.lookup(key)
    second = registry.lookup(key)
    assert first is not None and second is not None
    stats = integrity_memo_stats()
    assert stats['hits'] >= 1
    assert stats['invalidations'] == 0


def test_integrity_memo_rehashes_when_file_changes(tmp_path):
    artifact = tmp_path / 'a.onnx'
    artifact.write_bytes(b'original-bytes')
    registry = ArtifactRegistry(cache_dir=tmp_path)
    key = _register_file(registry, artifact)
    assert registry.lookup(key) is not None
    artifact.write_bytes(b'tampered-bytes-of-different-size')
    assert registry.lookup(key) is None
    assert registry._records[key].status == 'quarantined'
    stats = integrity_memo_stats()
    assert stats['invalidations'] >= 1
    assert stats['misses'] >= 2


def test_reset_integrity_memo_clears_counters(tmp_path):
    artifact = tmp_path / 'a.onnx'
    artifact.write_bytes(b'bytes')
    sha256_of_file_cached(artifact)
    sha256_of_file_cached(artifact)
    assert integrity_memo_stats()['hits'] == 1
    reset_integrity_memo()
    assert integrity_memo_stats() == {'hits': 0, 'misses': 0, 'invalidations': 0}
    assert sha256_of_file_cached(artifact) == sha256_of_file(artifact)


def test_default_parity_verifies_every_tile(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model, registry, tmp_path, graph_id='vp1', arch_name='rrdbnet', tile=128, max_workers=2, mixed_jit=False)
    image = torch.rand(1, 3, 256, 256)
    _, telemetry = executor.run(image)
    assert telemetry['parity_sample'] == 1
    assert telemetry['parity_verified_tiles'] == telemetry['tiles_completed']
    assert telemetry['parity_skipped_tiles'] == 0
    assert telemetry['drift_max'] < 0.01


def test_sampled_parity_verifies_the_recorded_subset(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        tmp_path,
        graph_id='vp3',
        arch_name='rrdbnet',
        tile=128,
        max_workers=2,
        mixed_jit=False,
        parity_sample=3)
    image = torch.rand(1, 3, 256, 256)
    output, telemetry = executor.run(image)
    total = telemetry['tiles_completed']
    assert total == 4
    expected_verified = len([index for index in range(total) if index % 3 == 0])
    assert telemetry['parity_verified_tiles'] == expected_verified
    assert telemetry['parity_skipped_tiles'] == total - expected_verified
    assert telemetry['parity_verified_tiles'] + telemetry['parity_skipped_tiles'] == total
    assert telemetry['drift_max'] < 0.01
    assert output.shape == (1, 3, 1024, 1024)
    assert torch.isfinite(output).all()


def test_sampled_parity_output_matches_full_parity(model, tmp_path):
    image = torch.rand(1, 3, 256, 256)
    outputs = []
    for sample, graph in ((1, 'vf1'), (3, 'vf3')):
        registry = ArtifactRegistry(cache_dir=tmp_path)
        executor = CooperativeExecutor(
            model,
            registry,
            tmp_path,
            graph_id=graph,
            arch_name='rrdbnet',
            tile=128,
            max_workers=2,
            mixed_jit=False,
            parity_sample=sample)
        outputs.append(executor.run(image)[0])
    assert torch.equal(outputs[0], outputs[1])


def test_unverified_jit_tile_failure_still_returns_native(model, tmp_path):
    executor = CooperativeExecutor(
        model,
        ArtifactRegistry(cache_dir=tmp_path),
        tmp_path,
        graph_id='vj',
        arch_name='rrdbnet',
        tile=128,
        parity_sample=2)

    def raising_model(crop):
        raise RuntimeError('simulated compilation failure')

    crop = torch.rand(1, 3, 128, 128)
    output, error_kind, drift, _, decision = executor._run_jit_tile(raising_model, crop, tile_index=1)
    assert error_kind == ExecutionErrorKind.COMPILATION_FAILURE
    assert drift is None
    assert torch.allclose(output, executor._eager(crop))
    assert 'JIT tile raised' in decision.reason


def test_unverified_aot_tile_backend_failure_still_returns_native(model, tmp_path, monkeypatch):
    import realesrgan.exec.coordinator as coordinator_module
    executor = CooperativeExecutor(
        model,
        ArtifactRegistry(cache_dir=tmp_path),
        tmp_path,
        graph_id='va',
        arch_name='rrdbnet',
        tile=128,
        parity_sample=2)

    def failing_execute(session, crop, native_output=None, drift_tolerance=0.05):
        return None, ExecutionErrorKind.BACKEND_FAILURE, None

    monkeypatch.setattr(coordinator_module, 'execute_aot_region', failing_execute)
    crop = torch.rand(1, 3, 128, 128)
    output, error_kind, drift, _ = executor._run_tile(object(), crop, tile_index=1)
    assert error_kind == ExecutionErrorKind.BACKEND_FAILURE
    assert drift is None
    assert torch.allclose(output, executor._eager(crop))
