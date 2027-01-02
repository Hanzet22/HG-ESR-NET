"""Reference tests for Phase 7: adaptive runtime policy (ROADMAP 18.7, 18.11 gate 7)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.contracts import ExecutionPath
from realesrgan.exec.coordinator import CooperativeExecutor
from realesrgan.exec.policy import AdaptiveExecutionPolicy, PressureMonitor, RuntimeState

pytest.importorskip('torch', reason='torch is required for the policy tests')


def _state(**overrides):
    base = {
        'shape_signature': '256x256',
        'aot_warm': False,
        'jit_warm': False,
        'backpressure_ratio': 0.0,
        'recent_error_kinds': [],
    }
    base.update(overrides)
    return RuntimeState(**base)


def test_policy_cold_prefers_aot_with_measured_reason():
    decision = AdaptiveExecutionPolicy().decide(_state())
    assert decision.path == ExecutionPath.AOT
    assert 'B3' in decision.reason and 'B4' in decision.reason


def test_policy_prefers_warm_aot_artifact():
    decision = AdaptiveExecutionPolicy().decide(_state(aot_warm=True))
    assert decision.path == ExecutionPath.AOT
    assert 'warm artifact hit' in decision.reason


def test_policy_uses_jit_only_when_warm_and_no_warm_aot():
    decision = AdaptiveExecutionPolicy().decide(_state(jit_warm=True))
    assert decision.path == ExecutionPath.JIT
    assert 'no warm AOT' in decision.reason


def test_policy_backpressure_downgrades_to_native():
    decision = AdaptiveExecutionPolicy().decide(_state(aot_warm=True, backpressure_ratio=0.8))
    assert decision.path == ExecutionPath.NATIVE
    assert 'backpressure' in decision.reason


def test_policy_oom_downgrades_to_native_even_when_warm():
    decision = AdaptiveExecutionPolicy().decide(_state(aot_warm=True, recent_error_kinds=['oom']))
    assert decision.path == ExecutionPath.NATIVE
    assert 'OOM' in decision.reason


def test_policy_error_limit_downgrades_to_native():
    decision = AdaptiveExecutionPolicy().decide(
        _state(aot_warm=True, recent_error_kinds=['backend_failure', 'artifact_mismatch']))
    assert decision.path == ExecutionPath.NATIVE
    assert 'classified' in decision.reason


def test_policy_is_deterministic_for_identical_state():
    policy = AdaptiveExecutionPolicy()
    state = _state(aot_warm=True, backpressure_ratio=0.1)
    first = policy.decide(state)
    second = policy.decide(state)
    assert first.path == second.path
    assert first.reason == second.reason


def test_monitor_averages_backpressure_and_keeps_error_window():
    monitor = PressureMonitor(window=4)
    monitor.observe_state(1.0, ['backend_failure'])
    monitor.observe_state(0.0, [])
    monitor.observe_state(0.5, ['artifact_mismatch'])
    assert monitor.backpressure_ratio == pytest.approx(0.5)
    assert monitor.recent_error_kinds == ['backend_failure', 'artifact_mismatch']
    for _ in range(10):
        monitor.observe_state(0.0, [])
    assert monitor.backpressure_ratio == 0.0
    assert monitor.recent_error_kinds == []


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


def test_executor_policy_downgrades_to_native_under_pressure(model, tmp_path):
    """Phase 7 gate: safe fallback under changing workloads, decision recorded."""
    monitor = PressureMonitor()
    monitor.observe_state(0.9, [])
    executor = CooperativeExecutor(
        model,
        ArtifactRegistry(cache_dir=tmp_path),
        tmp_path,
        graph_id='policy',
        arch_name='rrdbnet',
        tile=128,
        max_workers=2,
        policy=AdaptiveExecutionPolicy(),
        monitor=monitor)
    output, telemetry = executor.run(torch.rand(1, 3, 128, 128))
    assert output.shape == (1, 3, 512, 512)
    assert telemetry['policy_fallback'] is True
    assert telemetry['decisions'][0].path == ExecutionPath.NATIVE
    assert telemetry['tile_paths'] == ['eager']


def test_executor_policy_runs_aot_when_healthy_and_records_observation(model, tmp_path):
    executor = CooperativeExecutor(
        model,
        ArtifactRegistry(cache_dir=tmp_path),
        tmp_path,
        graph_id='healthy',
        arch_name='rrdbnet',
        tile=128,
        max_workers=2,
        policy=AdaptiveExecutionPolicy())
    output, telemetry = executor.run(torch.rand(1, 3, 128, 128))
    assert output.shape == (1, 3, 512, 512)
    assert telemetry['decisions'][0].path == ExecutionPath.AOT
    assert 'policy_fallback' not in telemetry
    assert executor.monitor.backpressure_ratio == 0.0
    second, _ = executor.run(torch.rand(1, 3, 128, 128))
    assert second.shape == (1, 3, 512, 512)


def test_executor_reuses_warm_aot_session_across_runs(model, tmp_path):
    executor = CooperativeExecutor(
        model,
        ArtifactRegistry(cache_dir=tmp_path),
        tmp_path,
        graph_id='warm',
        arch_name='rrdbnet',
        tile=128,
        max_workers=2,
        policy=AdaptiveExecutionPolicy())
    executor.run(torch.rand(1, 3, 128, 128))
    _, telemetry = executor.run(torch.rand(1, 3, 128, 128))
    reasons = [decision.reason for decision in telemetry['decisions']]
    assert any('warm in-process session reused' in reason for reason in reasons)
