"""V1.6.7 Rust core expansion tests (ROADMAP 18.7, Phase D).

Covers the expansion of the Rust coordination core along the two 18.7
responsibilities it did not yet own, both coordination-only (no tensor data
crosses the FFI):

  1. Run statistics        - `hg_coord_stats` returns an aggregated counter
                             snapshot (added/submitted/dispatched/completed/
                             cancelled, queue-full and budget rejections,
                             committed-bytes peak) through a fixed-layout
                             ctypes Structure that mirrors the Rust ABI.
  2. Telemetry aggregation - `hg_tel_*` records per-tile path/error counters
                             and per-region effective paths inside the Rust
                             core; `PythonTelemetryCore` mirrors the exact
                             protocol so the engine behaves identically when
                             the shared library is absent.

Backward compatibility is part of the contract: a library without the new
symbols keeps working - `run_stats()` returns None and
`build_telemetry_core()` falls back to the Python core, with the live
backend always reported in snapshots (never a silent substitution).

Usage
-----
    python -m pytest "ESR Test/test_exec_rust_expansion.py" -q -o addopts=
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.coordinator import CooperativeExecutor, RustBridge
from realesrgan.exec.telemetry_core import PythonTelemetryCore, build_telemetry_core


def _rust_available():
    bridge = RustBridge(queue_capacity=1, budget_bytes=1 << 40)
    return bridge.available


RUST_AVAILABLE = _rust_available()


def test_python_telemetry_core_protocol():
    core = PythonTelemetryCore()
    assert core.backend == 'python-fallback'
    core.record_tile('aot')
    core.record_tile('aot')
    core.record_tile('jit', error_kind='compilation_failure', drift=1.5e-06)
    core.record_tile('eager', error_kind='backend_failure')
    core.record_region('aot')
    core.record_region('eager')
    snapshot = core.snapshot()
    assert snapshot['backend'] == 'python-fallback'
    assert snapshot['degraded'] is False
    assert snapshot['tiles_completed'] == 4
    assert snapshot['path_counts'] == {'aot': 2, 'jit': 1, 'eager': 1}
    assert snapshot['error_counts'] == {'compilation_failure': 1, 'backend_failure': 1}
    assert snapshot['region_counts'] == {'aot': 1, 'eager': 1}
    assert snapshot['drift_max'] == 1.5e-06
    assert snapshot['drift_samples'] == 1
    core.close()


def test_python_core_drift_max_takes_the_worst_sample():
    core = PythonTelemetryCore()
    core.record_tile('aot', drift=1e-07)
    core.record_tile('aot', drift=9e-06)
    core.record_tile('aot', drift=2e-06)
    assert core.snapshot()['drift_max'] == 9e-06
    core.close()


def test_python_core_close_is_idempotent():
    core = PythonTelemetryCore()
    core.close()
    core.close()


def test_build_telemetry_core_reports_its_backend():
    core = build_telemetry_core()
    assert core.backend in ('rust-prototype', 'python-fallback')
    core.record_tile('aot', drift=1e-06)
    core.record_region('aot')
    snapshot = core.snapshot()
    assert snapshot['backend'] == core.backend
    assert snapshot['tiles_completed'] == 1
    assert snapshot['drift_max'] == 1e-06
    core.close()


@pytest.mark.skipif(not RUST_AVAILABLE, reason='Rust coordinator shared library not built')
def test_rust_telemetry_core_matches_python_protocol():
    from realesrgan.exec.telemetry_core import RustTelemetryCore

    core = RustTelemetryCore()
    assert core.backend == 'rust-prototype'
    core.record_tile('aot')
    core.record_tile('aot')
    core.record_tile('jit', error_kind='compilation_failure', drift=1.5e-06)
    core.record_region('aot')
    core.record_region('eager')
    snapshot = core.snapshot()
    assert snapshot['backend'] == 'rust-prototype'
    assert snapshot['degraded'] is False
    assert snapshot['tiles_completed'] == 3
    assert snapshot['drift_max'] == pytest.approx(1.5e-06, abs=1e-12)
    core.close()


@pytest.mark.skipif(not RUST_AVAILABLE, reason='Rust coordinator shared library not built')
def test_rust_run_stats_track_a_full_task_lifecycle():
    bridge = RustBridge(queue_capacity=8, budget_bytes=1 << 40)
    task_id = bridge.add_task('region-a', [], 64)
    assert bridge.submit(task_id) == 0
    dispatched = bridge.dispatch()
    assert dispatched == task_id
    bridge.complete(dispatched)
    stats = bridge.run_stats()
    assert stats is not None
    assert stats['tasks_added'] == 1
    assert stats['tasks_submitted'] == 1
    assert stats['tasks_dispatched'] == 1
    assert stats['tasks_completed'] == 1
    assert stats['tasks_cancelled'] == 0
    assert stats['committed_bytes_peak'] == 64
    bridge.free()


@pytest.mark.skipif(not RUST_AVAILABLE, reason='Rust coordinator shared library not built')
def test_rust_run_stats_record_admission_rejections():
    bridge = RustBridge(queue_capacity=1, budget_bytes=100)
    first = bridge.add_task('region-a', [], 10)
    second = bridge.add_task('region-b', [], 10)
    third = bridge.add_task('region-c', [], 200)
    assert bridge.submit(first) == 0
    assert bridge.submit(second) == 1
    assert bridge.submit(third) == 2
    stats = bridge.run_stats()
    assert stats['queue_full_rejections'] == 1
    assert stats['budget_rejections'] == 1
    assert stats['tasks_submitted'] == 1
    bridge.free()


def test_old_library_without_stats_symbol_reports_none(monkeypatch):
    bridge = RustBridge(queue_capacity=1, budget_bytes=1 << 40)

    class _OldLib:
        """Simulates a pre-V1.6.7 shared library: no hg_coord_stats symbol."""

        def __getattr__(self, name):
            raise AttributeError(name)

    monkeypatch.setattr(bridge, '_lib', _OldLib(), raising=False)
    assert bridge.run_stats() is None


def test_bridge_without_library_reports_none():
    bridge = RustBridge(queue_capacity=1, budget_bytes=1 << 40)
    if bridge.available:
        pytest.skip('Rust library present; the absent-library case is covered by the old-lib test')
    assert bridge.run_stats() is None


def test_executor_run_carries_core_stats(tmp_path):
    torch.manual_seed(5)
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4).eval()
    registry = ArtifactRegistry(cache_dir=tmp_path)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='rust-expansion',
        arch_name='rrdbnet',
        tile=64,
        max_workers=2,
        mixed_jit=False)
    try:
        output, telemetry = executor.run(torch.rand(1, 3, 128, 128), dtype_key='fp32')
    finally:
        executor.close()
    assert 'core_stats' in telemetry
    assert telemetry['telemetry_core'] in ('rust-prototype', 'python-fallback')
    core_stats = telemetry['core_stats']
    assert core_stats['backend'] == telemetry['telemetry_core']
    assert core_stats['tiles_completed'] == telemetry['tiles_completed']
    assert core_stats['degraded'] is False
    if core_stats.get('drift_samples'):
        assert core_stats['drift_max'] == pytest.approx(telemetry['drift_max'], rel=1e-6)
    assert output.shape == (1, 3, 512, 512)
