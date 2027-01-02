"""Phase 9 multi-device orchestration tests - measured on CPU-only machines.

Cross-device execution on a real accelerator cannot be measured here, so the
tests cover exactly what this machine can prove: device probing, deterministic
round-robin planning, the explicit unsupported-device fallback (requested
device absent -> recorded CPU fallback), planner-level multi-device mapping,
and end-to-end parity of orchestrator-driven runs vs single-device runs.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec import devices as devices_module
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.coordinator import CooperativeExecutor
from realesrgan.exec.devices import DeviceOrchestrator, probe_devices


@pytest.fixture()
def model():
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


def test_probe_devices_always_reports_cpu_last():
    found = probe_devices()
    assert found[-1] == 'cpu'
    assert all(isinstance(d, str) for d in found)


def test_round_robin_assignment_is_deterministic():
    orchestrator = DeviceOrchestrator(requested=['cpu'], available=['cpu'])
    first = [orchestrator.assign(i).device for i in range(6)]
    orchestrator.reset()
    second = [orchestrator.assign(i).device for i in range(6)]
    assert first == second == ['cpu'] * 6
    assert orchestrator.telemetry()['device_fallbacks'] == 0


def test_planner_maps_multi_device_round_robin():
    orchestrator = DeviceOrchestrator(requested=['cuda', 'cpu'], available=['cuda', 'cpu'])
    plan = [orchestrator.assign(i).device for i in range(4)]
    assert plan == ['cuda', 'cpu', 'cuda', 'cpu']
    telemetry = orchestrator.telemetry()
    assert telemetry['multi_device_used'] is True
    assert telemetry['eligible_devices'] == ['cuda', 'cpu']


def test_unavailable_device_falls_back_explicitly():
    orchestrator = DeviceOrchestrator(requested=['cuda', 'cpu'], available=['cpu'])
    assignment = orchestrator.assign(0)
    assert assignment.device == 'cpu'
    assert 'not available' in assignment.reason
    assert orchestrator.telemetry()['device_fallbacks'] == 1


def test_probe_sources_drive_planner(monkeypatch):
    monkeypatch.setattr(devices_module, 'probe_devices', lambda: ['cuda', 'cpu'])
    orchestrator = DeviceOrchestrator(requested=['cuda', 'cpu'])
    assert orchestrator.available == ['cuda', 'cpu']
    assert orchestrator._eligible == ['cuda', 'cpu']


def test_executor_unsupported_device_run_falls_back_with_parity(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 120, 120)
    orchestrator = DeviceOrchestrator(requested=['cuda'] * 4, available=['cpu'])
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='dev-fallback',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=False,
        orchestrator=orchestrator)
    out, telemetry = executor.run(image)
    assert telemetry['device_fallbacks'] == 4
    assert set(telemetry['tile_devices']) == {'cpu'}
    assert telemetry['multi_device_used'] is False
    assert out.shape == (1, 3, 480, 480)
    assert telemetry['drift_max'] <= 0.05
    assert telemetry['error_kinds'] == []


def test_executor_orchestrator_run_parity_matches_plain_run(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    image = torch.rand(1, 3, 120, 120)
    plain = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_path,
        graph_id='dev-plain',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=False)
    plain_out, _ = plain.run(image)
    registry2 = ArtifactRegistry(cache_dir=tmp_path)
    orchestrated = CooperativeExecutor(
        model,
        registry2,
        cache_dir=tmp_path,
        graph_id='dev-orch',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=False,
        orchestrator=DeviceOrchestrator(requested=['cpu']))
    orch_out, telemetry = orchestrated.run(image)
    assert telemetry['tile_devices'] == ['cpu'] * 4
    assert torch.max(torch.abs(plain_out - orch_out)).item() == 0.0
