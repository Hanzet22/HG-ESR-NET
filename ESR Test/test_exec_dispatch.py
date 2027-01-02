"""V1.5.5 liveness tests: event-driven dispatch + bounded session cache (B10).

The round-2 profile showed the prototype coordinator burning measurable time
in sleep-polling (finding B10). These tests pin the replacement: workers and
the feed wait on a condition with no ``time.sleep`` anywhere in the
dispatch path, backpressure still records hits and still completes, and the
ORT session cache reuses sessions per stat stamp, re-opens when an artifact
file changes, and evicts within its documented bound.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec import reset_session_cache, session_cache_stats
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.coordinator import CooperativeExecutor
from realesrgan.exec.onnx_path import MAX_CACHED_SESSIONS, open_session

pytest.importorskip('torch', reason='torch is required for the dispatch tests')
pytest.importorskip('onnxruntime', reason='onnxruntime is required for the session cache tests')


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


@pytest.fixture(autouse=True)
def clean_session_cache():
    reset_session_cache()
    yield
    reset_session_cache()


def test_event_driven_dispatch_uses_no_sleep_polling(model, tmp_path, monkeypatch):
    import realesrgan.exec.coordinator as coordinator_module

    def no_sleep(seconds):
        raise AssertionError(f'sleep-polling is gone (V1.5.5): time.sleep({seconds!r}) was called')

    monkeypatch.setattr(coordinator_module.time, 'sleep', no_sleep)
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model, registry, tmp_path, graph_id='live', arch_name='rrdbnet', tile=128, max_workers=2, mixed_jit=False)
    image = torch.rand(1, 3, 256, 256)
    output, telemetry = executor.run(image)
    assert output.shape == (1, 3, 1024, 1024)
    assert telemetry['event_driven_dispatch'] is True
    assert telemetry['tiles_completed'] == 4
    assert telemetry['error_kinds'] == []


def test_event_driven_backpressure_still_completes(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        tmp_path,
        graph_id='bp',
        arch_name='rrdbnet',
        tile=64,
        max_workers=2,
        mixed_jit=False,
        bounded_memory=True)
    image = torch.rand(1, 3, 256, 256)
    output, telemetry = executor.run(image)
    assert telemetry['tiles_completed'] == telemetry['tile_paths'].count('aot') + telemetry['tile_paths'].count('jit')
    assert telemetry['error_kinds'] == []
    assert output.shape == (1, 3, 1024, 1024)
    assert 'backpressure_hits' in telemetry
    assert telemetry['event_driven_dispatch'] is True


def test_dispatch_waits_recorded_in_telemetry(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model, registry, tmp_path, graph_id='dw', arch_name='rrdbnet', tile=128, max_workers=2, mixed_jit=False)
    _, telemetry = executor.run(torch.rand(1, 3, 256, 256))
    assert isinstance(telemetry['dispatch_waits'], int)
    assert telemetry['dispatch_waits'] >= 0


def test_session_cache_reuses_open_session(tmp_path):
    path = _tiny_onnx(tmp_path)
    session = open_session(path)
    again = open_session(path)
    assert session is again
    stats = session_cache_stats()
    assert stats['hits'] >= 1
    assert stats['misses'] == 1


def test_session_cache_reopens_when_artifact_file_changes(tmp_path):
    path = _tiny_onnx(tmp_path)
    session = open_session(path)
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    reopened = open_session(path)
    assert reopened is not session
    stats = session_cache_stats()
    assert stats['misses'] == 2
    assert stats['hits'] == 0


def test_session_cache_evicts_within_bound(tmp_path, monkeypatch):
    import realesrgan.exec.onnx_path as onnx_module
    monkeypatch.setattr(onnx_module, 'MAX_CACHED_SESSIONS', 1)
    first = open_session(_tiny_onnx(tmp_path, name='a.onnx'))
    second = open_session(_tiny_onnx(tmp_path, name='b.onnx'))
    assert first is not second
    stats = session_cache_stats()
    assert stats['evictions'] >= 1
    assert len(onnx_module._session_cache) == 1
    assert MAX_CACHED_SESSIONS == 4


def test_reset_session_cache_drops_sessions(tmp_path):
    path = _tiny_onnx(tmp_path)
    session = open_session(path)
    reset_session_cache()
    assert session_cache_stats() == {'hits': 0, 'misses': 0, 'evictions': 0}
    reopened = open_session(path)
    assert reopened is not session


def _tiny_onnx(tmp_path, name='tiny.onnx'):
    from onnx import TensorProto, helper, numpy_helper

    node = helper.make_node('Identity', ['x'], ['y'])
    graph = helper.make_graph([node], 'tiny', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
                              [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])],
                              [numpy_helper.from_array(np.zeros(1, dtype=np.float32), 'unused')])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    path = tmp_path / name
    path.write_bytes(model.SerializeToString())
    return path
