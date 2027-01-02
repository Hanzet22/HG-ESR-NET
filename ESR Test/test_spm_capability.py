"""Tests for SPM capability discovery (ROADMAP 3.1)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace

from realesrgan.spm.capability import DeviceCapability, discover


def _fake_torch(dtypes_ok=(), cuda=False, hip=None):
    """Build a minimal torch stand-in exposing only what the probes touch."""

    class _Version(SimpleNamespace):
        pass

    torch = SimpleNamespace()
    torch.__version__ = '9.9.9-fake'
    torch.version = _Version(cuda='12.0' if cuda else None, hip=hip)
    for dtype in ('float64', 'float32', 'bfloat16', 'float16', 'int8', 'uint8', 'int64'):
        setattr(torch, dtype, dtype)
    torch.zeros = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('no')) if (kw.get('dtype') not in dtypes_ok
                                                                                 ) else SimpleNamespace()
    torch.cuda = SimpleNamespace(
        is_available=lambda: cuda, get_device_name=lambda i: 'Fake A100', mem_get_info=lambda i: (8 << 30, 16 << 30))
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    return torch


def test_discover_reports_cpu_even_without_torch():
    """A bare interpreter still gets a CPU device, honestly marked unprobed."""
    report = discover(torch_module=False, onnxruntime_module=None, jax_module=None)
    assert report.torch_available is False
    assert report.torch_version is None
    kinds = [dev.kind for dev in report.devices]
    assert 'cpu' in kinds
    cpu = report.device('cpu')
    assert cpu.dtype_support == {}
    assert any('torch not installed' in note for note in cpu.notes)


def test_discover_probes_cpu_dtypes_with_torch():
    """With torch present, every probed dtype key exists and maps to a bool."""
    report = discover(torch_module=_fake_torch(dtypes_ok=('float32', )))
    assert report.torch_available is True
    assert report.torch_version == '9.9.9-fake'
    cpu = report.device('cpu')
    assert cpu.dtype_support['fp32'] is True
    assert cpu.dtype_support['bf16'] is False
    assert set(cpu.dtype_support) >= {'fp32', 'bf16', 'fp16', 'int8'}


def test_discover_detects_cuda_and_memory():
    """A CUDA-visible stack reports the accelerator, its name, and memory."""
    report = discover(torch_module=_fake_torch(dtypes_ok=('float32', 'float16'), cuda=True))
    assert report.accelerator_runtime == 'cuda'
    gpu = report.device('cuda')
    assert gpu is not None and gpu.name == 'Fake A100'
    assert gpu.memory_total_bytes == 16 << 30
    assert gpu.dtype_support['fp16'] is True


def test_discover_prefers_accelerator_over_cpu():
    """preferred_device() returns the accelerator when one exists."""
    report = discover(torch_module=_fake_torch(dtypes_ok=('float32', ), cuda=True))
    assert report.preferred_device().kind == 'cuda'


def test_discover_cpu_only_preference_falls_back_to_cpu():
    """Without accelerators, preferred_device() is the CPU device."""
    report = discover(torch_module=_fake_torch(dtypes_ok=('float32', )))
    assert report.preferred_device().kind == 'cpu'


def test_dtypes_probed_keys_match_registry_keys():
    """Probe keys must be registry keys so resolver lookups always hit."""
    from realesrgan.spm.capability import DTYPES_PROBED
    from realesrgan.spm.formats import REGISTRY
    assert all(key in REGISTRY for key in DTYPES_PROBED)


def test_device_capability_defaults_are_safe():
    """A fresh DeviceCapability has empty probes, no memory claim, no notes."""
    dev = DeviceCapability(kind='cpu', name='x')
    assert dev.dtype_support == {} and dev.memory_total_bytes is None and dev.notes == []
