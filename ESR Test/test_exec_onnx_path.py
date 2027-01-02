"""Reference tests for Phase 3: artifact registry + AOT path (ROADMAP 18.11 gate 3)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactKey, ArtifactRegistry
from realesrgan.exec.contracts import ExecutionErrorKind, ExecutionPath
from realesrgan.exec.onnx_path import (execute_aot_region, export_dynamic_onnx, max_abs_drift, open_session,
                                       prepare_aot_region, weights_hash)

pytest.importorskip('onnxruntime', reason='onnxruntime is required for the AOT path tests')


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=32, num_block=2, num_grow_ch=32, scale=4)
    return net.eval()


def test_dynamic_artifact_accepts_edge_tiles(model, tmp_path):
    """Finding B4 regression: 148 (interior) and 138 (edge tile) both pass."""
    artifact = tmp_path / 'tiny.onnx'
    export_dynamic_onnx(model, torch.rand(1, 3, 148, 148), artifact)
    session = open_session(artifact)
    for hw in (148, 138):
        output, error, _ = execute_aot_region(session, torch.rand(1, 3, hw, hw))
        assert error is None
        assert output.shape == (1, 3, hw * 4, hw * 4)


def test_aot_output_matches_native_within_tolerance(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    session, record, decision = prepare_aot_region(model, example, 'tiny_rrdb', 'rrdbnet', registry, tmp_path)
    with torch.no_grad():
        native = model(example)
    output, error, drift = execute_aot_region(session, example, native_output=native)
    assert error is None
    assert drift is not None and drift < 0.01
    assert tuple(output.shape) == tuple(native.shape)


def test_cold_then_warm_registry_flow(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    _, _, cold = prepare_aot_region(model, example, 'tiny_rrdb', 'rrdbnet', registry, tmp_path)
    assert cold.path == ExecutionPath.AOT and 'cold' in cold.reason
    assert len(registry) == 1
    _, _, warm = prepare_aot_region(model, example, 'tiny_rrdb', 'rrdbnet', registry, tmp_path)
    assert 'warm cache hit' in warm.reason
    assert len(registry) == 1


def test_changed_weights_get_a_new_key(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    prepare_aot_region(model, example, 'tiny_rrdb', 'rrdbnet', registry, tmp_path)
    other = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=32, num_block=2, num_grow_ch=32, scale=4)
    other.eval()
    _, _, decision = prepare_aot_region(other, example, 'tiny_rrdb', 'rrdbnet', registry, tmp_path)
    assert 'cold' in decision.reason
    assert len(registry) == 2


def test_tampered_artifact_is_quarantined(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    _, record, _ = prepare_aot_region(model, example, 'tiny_rrdb', 'rrdbnet', registry, tmp_path)
    with open(record.artifact_path, 'ab') as handle:
        handle.write(b'tampered')
    assert registry.lookup(record.key) is None
    stored = registry._records[record.key]
    assert stored.status == 'quarantined' and 'integrity mismatch' in stored.quarantine_reason


def test_key_requires_every_compatibility_field():
    incomplete = ArtifactKey(
        graph_id='g',
        arch_name='a',
        weights_hash='h',
        compiler='onnx',
        compiler_version='1',
        dtype_key='fp32',
        shape_mode='dynamic',
        device_class='')
    assert any('device_class' in issue for issue in incomplete.problems())
    bad_mode = ArtifactKey(
        graph_id='g',
        arch_name='a',
        weights_hash='h',
        compiler='onnx',
        compiler_version='1',
        dtype_key='fp32',
        shape_mode='whenever',
        device_class='cpu')
    assert any('shape_mode' in issue for issue in bad_mode.problems())


def test_weights_hash_is_deterministic_and_sensitive(model):
    first = weights_hash(model)
    assert first == weights_hash(model)
    clone = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=32, num_block=2, num_grow_ch=32, scale=4)
    clone.eval()
    assert weights_hash(clone) != first


class OffsetSession:
    """A session stand-in whose output is off by exactly 1.0."""

    def get_inputs(self):

        class Spec:
            name = 'input'

        return [Spec()]

    def run(self, _names, feed):
        return [np.asarray(feed['input']) + 1.0]


def test_backend_failure_is_classified_not_swallowed():

    class Rejecting:

        def get_inputs(self):

            class Spec:
                name = 'input'

            return [Spec()]

        def run(self, _names, _feed):
            raise RuntimeError('simulated backend failure')

    output, error, detail = execute_aot_region(Rejecting(), torch.rand(1, 3, 8, 8))
    assert output is None
    assert error == ExecutionErrorKind.BACKEND_FAILURE
    assert 'simulated backend failure' in detail


def test_drift_beyond_tolerance_is_artifact_mismatch():
    zeros = torch.zeros(1, 3, 8, 8)
    output, error, drift = execute_aot_region(OffsetSession(), zeros, native_output=zeros, drift_tolerance=0.05)
    assert error == ExecutionErrorKind.ARTIFACT_MISMATCH
    assert drift == pytest.approx(1.0)
    assert output is not None


def test_drift_check_detects_shape_mismatch():
    with pytest.raises(ValueError, match='shape mismatch'):
        max_abs_drift([1.0, 2.0], [1.0, 2.0, 3.0])
