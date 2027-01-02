"""Reference tests for V1.5.8: device-aware tile policy + device-tile sampled parity (Phase 9)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.contracts import ExecutionErrorKind
from realesrgan.exec.devices import DeviceAssignment
from realesrgan.exec.pipeline import run_cooperative
from realesrgan.exec.policy import resolve_tile_size

pytest.importorskip('onnxruntime', reason='onnxruntime is required for the AOT path tests')


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=2)
    return net.eval()


def test_resolve_tile_size_auto_prefers_large_tile_multi_device():
    """More than one eligible device: fewer, larger tiles amortize the handoff."""
    tile, reason = resolve_tile_size(64, policy='auto', eligible_devices=2)
    assert tile == 256
    assert 'eligible devices' in reason
    assert 'pending hardware' in reason


def test_resolve_tile_size_oom_rule_precedes_device_rule():
    """Safety rules keep priority over placement preferences."""
    tile, _ = resolve_tile_size(256, policy='auto', eligible_devices=2, recent_error_kinds=['oom'])
    assert tile == 64


def test_device_tile_sampled_parity_verifies_and_records_drift(model, tmp_path):
    """The device path follows the same parity_sample gate as AOT and JIT."""
    from realesrgan.exec.artifacts import ArtifactRegistry
    from realesrgan.exec.coordinator import CooperativeExecutor

    registry = ArtifactRegistry(cache_dir=None)
    executor = CooperativeExecutor(model, registry, tmp_path, graph_id='p9', parity_sample=1)
    crop = torch.rand(1, 3, 32, 32)
    assignment = DeviceAssignment(tile_index=0, device='cpu', reason='test handoff')
    output, error_kind, drift, _, decision = executor._run_device_tile(assignment, crop, tile_index=0)
    assert error_kind is None
    assert drift is not None and drift < 0.01
    assert 'device execution on cpu' in decision.reason


def test_device_tile_unverified_sample_has_no_drift(model, tmp_path):
    from realesrgan.exec.artifacts import ArtifactRegistry
    from realesrgan.exec.coordinator import CooperativeExecutor

    registry = ArtifactRegistry(cache_dir=None)
    executor = CooperativeExecutor(model, registry, tmp_path, graph_id='p9', parity_sample=2)
    crop = torch.rand(1, 3, 32, 32)
    assignment = DeviceAssignment(tile_index=1, device='cpu', reason='test handoff')
    _, error_kind, drift, _, _ = executor._run_device_tile(assignment, crop, tile_index=1)
    assert error_kind is None
    assert drift is None


def test_device_tile_drift_beyond_tolerance_keeps_native_output(model, tmp_path):
    """A cross-device drift beyond tolerance falls back to the native output."""
    from realesrgan.exec.artifacts import ArtifactRegistry
    from realesrgan.exec.coordinator import CooperativeExecutor

    class Drifting(torch.nn.Module):
        """Emulates a device backend that shifts outputs after the first call."""

        def __init__(self, base):
            super().__init__()
            self.base = base
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            out = self.base(x)
            if self.calls > 1:
                out = out + 0.5
            return out

    registry = ArtifactRegistry(cache_dir=None)
    executor = CooperativeExecutor(model, registry, tmp_path, graph_id='p9', drift_tolerance=0.0)
    crop = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        reference = model(crop)
    executor.model = Drifting(model)
    assignment = DeviceAssignment(tile_index=0, device='cpu', reason='test handoff')
    output, error_kind, drift, _, decision = executor._run_device_tile(assignment, crop, tile_index=0)
    assert error_kind == ExecutionErrorKind.ARTIFACT_MISMATCH
    assert drift > 0.0
    assert (output - reference).abs().max().item() == 0.0
    assert 'native output kept' in decision.reason


def test_device_tile_failure_falls_back_to_cpu_eager(model, tmp_path):
    """An unavailable device classifies BACKEND_FAILURE and runs CPU eager."""
    from realesrgan.exec.artifacts import ArtifactRegistry
    from realesrgan.exec.coordinator import CooperativeExecutor

    registry = ArtifactRegistry(cache_dir=None)
    executor = CooperativeExecutor(model, registry, tmp_path, graph_id='p9')
    crop = torch.rand(1, 3, 32, 32)
    native = executor._eager(crop)
    assignment = DeviceAssignment(tile_index=0, device='cuda', reason='requested cuda')
    output, error_kind, drift, _, decision = executor._run_device_tile(assignment, crop, tile_index=0)
    assert error_kind == ExecutionErrorKind.BACKEND_FAILURE
    assert drift is None
    assert (output - native).abs().max().item() == 0.0
    assert 'CPU eager fallback' in decision.reason


def test_run_cooperative_end_to_end_with_spm_precision(model, tmp_path):
    """The one-call entry assembles registry + executor + SPM precision."""
    image = torch.rand(1, 3, 128, 128)
    output, telemetry = run_cooperative(model, image, cache_dir=tmp_path)
    assert output.shape == (1, 3, 256, 256)
    with torch.no_grad():
        native = model(image)
    assert (output - native).abs().max().item() < 0.01
    assert telemetry['precision']['effective'] == 'fp32'
    assert telemetry['tiles_completed'] == 1
    assert telemetry['buffer_registered_tasks'] == 1
    assert telemetry['error_kinds'] == []


def test_run_cooperative_fixed_tile_is_honored(model, tmp_path):
    """Default tile_policy='fixed': the caller's tile is never silently replaced."""
    image = torch.rand(1, 3, 128, 128)
    output, telemetry = run_cooperative(model, image, cache_dir=tmp_path, tile=64)
    assert 'tile_policy' not in telemetry
    assert telemetry['tiles_completed'] == 4
    assert output.shape == (1, 3, 256, 256)
