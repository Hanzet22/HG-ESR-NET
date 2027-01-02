"""Reference tests for Phase 4: coordinator backends + cooperative execution (18.4, 18.7)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import threading
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.contracts import ExecutionDecision, ExecutionPath
from realesrgan.exec.coordinator import (COORDINATOR_LIB_ENV, SUBMIT_OK, SUBMIT_OVER_BUDGET, SUBMIT_QUEUE_FULL,
                                         SUBMIT_UNKNOWN, CooperativeExecutor, PythonTaskQueue, RustBridge,
                                         build_coordinator)

pytest.importorskip('torch', reason='torch is required for the coordinator tests')


def _rust_available():
    bridge = RustBridge(queue_capacity=1, budget_bytes=1 << 40)
    ok = bridge.available
    bridge.free()
    return ok


RUST_LIB_EXISTS = _rust_available()


def test_python_fallback_queue_dependency_order():
    queue = PythonTaskQueue(queue_capacity=8, budget_bytes=1 << 40)
    first = queue.add_task('stem', [], 10)
    second = queue.add_task('body', [first], 10)
    third = queue.add_task('coda', [second], 10)
    assert queue.submit(first) == SUBMIT_OK
    assert queue.submit(second) == SUBMIT_OK
    assert queue.submit(third) == SUBMIT_OK
    assert queue.dispatch() == first
    assert queue.dispatch() is None
    assert queue.complete(first) is True
    assert queue.dispatch() == second
    queue.complete(second)
    assert queue.dispatch() == third


def test_python_fallback_backpressure_budget_and_cancel():
    queue = PythonTaskQueue(queue_capacity=1, budget_bytes=100)
    big = queue.add_task('big', [], 150)
    assert queue.submit(big) == SUBMIT_OVER_BUDGET
    small = queue.add_task('small', [], 1)
    other = queue.add_task('other', [], 1)
    assert queue.submit(small) == SUBMIT_OK
    assert queue.submit(other) == SUBMIT_QUEUE_FULL
    assert queue.submit(9999) == SUBMIT_UNKNOWN
    assert queue.cancel_all() == 3
    assert queue.submit(other) == SUBMIT_UNKNOWN


def test_python_fallback_wait_completed_releases_on_complete():
    queue = PythonTaskQueue(queue_capacity=4, budget_bytes=1 << 40)
    ids = [queue.add_task(f'r{index}', [], 1) for index in range(3)]
    for task_id in ids:
        queue.submit(task_id)

    def drain():
        while True:
            task_id = queue.dispatch()
            if task_id is None:
                return
            queue.complete(task_id)

    threading.Timer(0.05, drain).start()
    assert queue.wait_completed(3, 2.0) == 3


@pytest.mark.skipif(not RUST_LIB_EXISTS, reason='Rust coordinator shared library not built')
def test_rust_bridge_round_trip_matches_python_semantics():
    bridge = RustBridge(queue_capacity=8, budget_bytes=1 << 40)
    assert bridge.available
    try:
        first = bridge.add_task('stem', [], 10)
        second = bridge.add_task('body', [first], 10)
        assert bridge.submit(first) == SUBMIT_OK
        assert bridge.submit(second) == SUBMIT_OK
        assert bridge.dispatch() == first
        assert bridge.dispatch() is None
        assert bridge.complete(first) is True
        assert bridge.dispatch() == second
        bridge.complete(second)
        assert bridge.wait_completed(2, 1.0) == 2
    finally:
        bridge.free()


def test_build_coordinator_reports_backend(monkeypatch, tmp_path):
    monkeypatch.delenv(COORDINATOR_LIB_ENV, raising=False)
    coordinator = build_coordinator(4, 1 << 40, lib_path=tmp_path / 'missing.so')
    try:
        assert coordinator.backend in ('rust-prototype', 'python-fallback')
        if coordinator.backend == 'python-fallback':
            assert coordinator.available is True
    finally:
        coordinator.free()


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


pytest.importorskip('onnxruntime', reason='onnxruntime is required for the AOT tile path')


def test_cooperative_run_matches_native_on_single_tile(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model, registry, tmp_path, graph_id='coop', arch_name='rrdbnet', tile=128, max_workers=2)
    image = torch.rand(1, 3, 128, 128)
    output, telemetry = executor.run(image)
    with torch.no_grad():
        native = model(image)
    assert output.shape == native.shape
    drift = (output - native).abs().max().item()
    assert drift < 0.01
    assert telemetry['tiles_completed'] == 1
    assert telemetry['max_concurrent'] <= 2
    assert telemetry['error_kinds'] == []
    assert telemetry['drift_max'] < 0.01
    assert telemetry['coordinator_backend'] in ('rust-prototype', 'python-fallback')
    paths = [decision.path for decision in telemetry['decisions']]
    assert ExecutionPath.AOT in paths
    assert telemetry['jit_overlap'] is True
    assert telemetry['jit_warmup']['record_registered'] is True


def test_cooperative_run_tiles_a_multi_tile_image(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model, registry, tmp_path, graph_id='grid', arch_name='rrdbnet', tile=128, max_workers=2)
    output, telemetry = executor.run(torch.rand(1, 3, 256, 256))
    assert output.shape == (1, 3, 1024, 1024)
    assert telemetry['tiles_completed'] == 4
    assert telemetry['max_concurrent'] <= 2
    assert telemetry['error_kinds'] == []


def test_cooperative_run_respects_single_worker(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model, registry, tmp_path, graph_id='serial', arch_name='rrdbnet', tile=128, max_workers=1)
    _, telemetry = executor.run(torch.rand(1, 3, 256, 256))
    assert telemetry['max_concurrent'] == 1
    assert telemetry['tiles_completed'] == 4


def test_cooperative_run_survives_edge_tiles(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model, registry, tmp_path, graph_id='edges', arch_name='rrdbnet', tile=100, max_workers=2)
    image = torch.rand(1, 3, 250, 260)
    output, telemetry = executor.run(image)
    assert output.shape == (1, 3, 1000, 1040)
    assert telemetry['tiles_completed'] == 9
    assert telemetry['error_kinds'] == []


def test_cooperative_run_falls_back_to_eager_when_aot_fails(model, tmp_path, monkeypatch):
    import realesrgan.exec.coordinator as module

    def broken_prepare(*args, **kwargs):
        raise RuntimeError('export exploded')

    monkeypatch.setattr(module, 'prepare_aot_region', broken_prepare)
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model, registry, tmp_path, graph_id='fallback', arch_name='rrdbnet', tile=128, max_workers=2)
    output, telemetry = executor.run(torch.rand(1, 3, 128, 128))
    assert output.shape == (1, 3, 512, 512)
    assert telemetry['tiles_completed'] == 1
    assert telemetry['decisions'][0].path == ExecutionPath.FALLBACK
    assert 'backend_failure' in telemetry['decisions'][0].reason


def test_mixed_path_dispatches_jit_and_aot_in_one_run(model, tmp_path):
    """Phase 5 gate: JIT and AOT regions participate in one inference graph."""
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        tmp_path,
        graph_id='mixed',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True,
        prewarm_jit=True)
    image = torch.rand(1, 3, 250, 260)
    output, telemetry = executor.run(image)
    assert output.shape == (1, 3, 1000, 1040)
    assert telemetry['tiles_completed'] == 9
    assert telemetry['jit_tiles'] == 4
    assert telemetry['aot_tiles'] == 5
    assert telemetry['mixed_path_used'] is True
    assert sorted(set(telemetry['tile_paths'])) == ['aot', 'jit']
    assert telemetry['error_kinds'] == []
    assert telemetry['drift_max'] < 0.01
    jit_reasons = [decision.reason for decision in telemetry['decisions'] if decision.path == ExecutionPath.JIT]
    assert any('shape signature matched' in reason for reason in jit_reasons)


def test_async_jit_warmup_tiles_stay_valid_without_prewarm(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        tmp_path,
        graph_id='async',
        arch_name='rrdbnet',
        tile=128,
        max_workers=2,
        mixed_jit=True,
        prewarm_jit=False)
    output, telemetry = executor.run(torch.rand(1, 3, 256, 256))
    assert output.shape == (1, 3, 1024, 1024)
    assert telemetry['tiles_completed'] == 4
    assert set(telemetry['tile_paths']) <= {'aot', 'jit'}
    assert telemetry['error_kinds'] == []
    assert telemetry['jit_warmup']['decision'].path in (ExecutionPath.JIT, ExecutionPath.FALLBACK)


def test_mixed_jit_disabled_keeps_all_tiles_on_aot(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model, registry, tmp_path, graph_id='aotonly', arch_name='rrdbnet', tile=128, max_workers=2, mixed_jit=False)
    _, telemetry = executor.run(torch.rand(1, 3, 256, 256))
    assert telemetry['tile_paths'] == ['aot', 'aot', 'aot', 'aot']
    assert telemetry['mixed_path_used'] is False
    assert 'jit_warmup' not in telemetry


def test_jit_tile_failure_falls_back_with_explicit_evidence(model, tmp_path, monkeypatch):
    """Phase 5 gate: explicit fallback evidence when the JIT region fails."""
    import realesrgan.exec.coordinator as module

    class ExplodingCompiled:

        def __call__(self, x):
            raise RuntimeError('compiled region exploded')

    def broken_prepare_jit(*args, **kwargs):
        return ExplodingCompiled(), None, ExecutionDecision(
            region_id='x', path=ExecutionPath.FALLBACK, reason='forced failure'), 0.0

    monkeypatch.setattr(module, 'prepare_jit_region', broken_prepare_jit)
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        tmp_path,
        graph_id='jitfail',
        arch_name='rrdbnet',
        tile=128,
        max_workers=2,
        mixed_jit=True,
        prewarm_jit=True)
    output, telemetry = executor.run(torch.rand(1, 3, 128, 128))
    assert output.shape == (1, 3, 512, 512)
    assert telemetry['tiles_completed'] == 1
    assert telemetry['tile_paths'] == ['eager']
    assert 'compilation_failure' in telemetry['error_kinds']
    fallback_reasons = [
        decision.reason for decision in telemetry['decisions'] if decision.path == ExecutionPath.FALLBACK
    ]
    assert any('JIT tile raised' in reason for reason in fallback_reasons)
    with torch.no_grad():
        native = model(torch.rand(1, 3, 128, 128))
    assert native.shape == (1, 3, 512, 512)


def test_bounded_memory_streaming_keeps_inflight_under_bound(model, tmp_path):
    """Phase 6 gate: bounded memory - peak in-flight tiles never exceed the bound."""
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        tmp_path,
        graph_id='bounded',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=False,
        bounded_memory=True)
    output, telemetry = executor.run(torch.rand(1, 3, 250, 260))
    assert output.shape == (1, 3, 1000, 1040)
    assert telemetry['tiles_completed'] == 9
    assert telemetry['bounded_memory'] is True
    assert telemetry['inflight_peak'] <= 6
    assert telemetry['backpressure_hits'] >= 1
    assert telemetry['max_concurrent'] <= 2
    assert telemetry['error_kinds'] == []
    assert telemetry['drift_max'] < 0.01


def test_bounded_memory_streaming_with_jit_mixed(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        tmp_path,
        graph_id='bounded-mixed',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True,
        prewarm_jit=True,
        bounded_memory=True)
    output, telemetry = executor.run(torch.rand(1, 3, 250, 260))
    assert output.shape == (1, 3, 1000, 1040)
    assert telemetry['tiles_completed'] == 9
    assert telemetry['inflight_peak'] <= 6
    assert telemetry['backpressure_hits'] >= 1
    assert telemetry['jit_tiles'] == 4
    assert telemetry['aot_tiles'] == 5
    assert telemetry['error_kinds'] == []


def test_unbounded_mode_still_completes_all_tiles(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        tmp_path,
        graph_id='unbounded',
        arch_name='rrdbnet',
        tile=128,
        max_workers=2,
        mixed_jit=False,
        bounded_memory=False)
    _, telemetry = executor.run(torch.rand(1, 3, 256, 256))
    assert telemetry['tiles_completed'] == 4
    assert telemetry['bounded_memory'] is False
    assert telemetry['error_kinds'] == []


class _HostileInWorkerModel(torch.nn.Module):
    """Answers the main-thread probe and raises inside every worker thread.

    Reproduces the V1.6.2 containment bug: before the fix an exception that
    escaped the classified handlers killed the worker threads and the run
    returned a silent all-zero canvas with 0 tiles completed and an empty
    error list.
    """

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        if threading.current_thread().name.startswith('hg-tile'):
            raise RuntimeError('hostile worker-thread failure')
        return self.inner(x)


class _HostileOnceModel(torch.nn.Module):
    """Raises inside worker threads exactly once, then behaves."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.failures_left = 1

    def forward(self, x):
        if threading.current_thread().name.startswith('hg-tile') and self.failures_left > 0:
            self.failures_left -= 1
            raise RuntimeError('hostile one-shot failure')
        return self.inner(x)


def test_worker_thread_exception_is_contained_and_recorded(tmp_path):
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    hostile = _HostileInWorkerModel(net).eval()
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        hostile, registry, tmp_path, graph_id='contained', arch_name='rrdbnet', tile=128, max_workers=2)
    image = torch.rand(1, 3, 256, 256)
    output, telemetry = executor.run(image)
    with torch.no_grad():
        native = net(image)
    assert output.shape == native.shape
    assert telemetry['tiles_completed'] == 4
    assert telemetry['tile_paths'] == ['zero-filled'] * 4
    assert telemetry['error_kinds'] == ['backend_failure'] * 4
    tile_decisions = [d for d in telemetry['decisions'] if d.region_id.startswith('contained:tile-')]
    assert len(tile_decisions) == 4
    assert all('zero-filled' in decision.reason for decision in tile_decisions)
    assert all(decision.path == ExecutionPath.FALLBACK for decision in tile_decisions)
    # the canvas default is an honest zero fill for the lost tiles
    assert output.abs().max().item() == 0.0


def test_worker_exception_midrun_keeps_other_tiles_running(tmp_path):
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    hostile = _HostileOnceModel(net).eval()
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        hostile,
        registry,
        tmp_path,
        graph_id='contained-once',
        arch_name='rrdbnet',
        tile=128,
        max_workers=2,
        mixed_jit=False)
    _, telemetry = executor.run(torch.rand(1, 3, 256, 256))
    assert telemetry['tiles_completed'] == 4
    assert telemetry['tile_paths'].count('zero-filled') == 1
    assert len(telemetry['tile_paths']) == 4
    assert telemetry['error_kinds'] == ['backend_failure']
    assert set(telemetry['tile_paths']) <= {'aot', 'jit', 'device', 'eager', 'zero-filled'}
