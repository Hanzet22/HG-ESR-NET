"""SPM hardware capability discovery (ROADMAP 3.1).

Discovery reports what the installed software stack actually exposes, not
what hardware marketing claims: every dtype flag is the result of a real
probe on a real device handle, and an unavailable accelerator is reported
as absent rather than assumed. Probes never raise; a failed probe simply
means "this stack does not expose that capability here".

torch, onnxruntime, and jax are all optional. The module imports cleanly in
a bare interpreter so the registry and resolver stay usable in tooling,
Workers, and CI containers without the inference stack. Dependency modules
are injectable so tests can exercise every branch without hardware.
"""
from __future__ import annotations

import platform
from dataclasses import dataclass, field

DTYPES_PROBED = ('fp64', 'fp32', 'bf16', 'fp16', 'fp8e4m3', 'fp8e5m2', 'int16', 'int8', 'uint8', 'int64')

_TORCH_DTYPES = {
    'fp64': 'float64',
    'fp32': 'float32',
    'bf16': 'bfloat16',
    'fp16': 'float16',
    'fp8e4m3': 'float8_e4m3fn',
    'fp8e5m2': 'float8_e5m2',
    'int8': 'int8',
    'int16': 'int16',
    'uint8': 'uint8',
    'int64': 'int64',
}


def _probe_dtype(torch, dtype_name: str, device_str: str) -> bool:
    """Probe whether one torch dtype can be constructed on one device."""
    attr = _TORCH_DTYPES.get(dtype_name)
    if attr is None or not hasattr(torch, attr):
        return False
    try:
        torch.zeros(1, dtype=getattr(torch, attr), device=device_str)
        return True
    except Exception:
        return False


@dataclass
class DeviceCapability:
    """What one detected device exposes through the installed stack."""

    kind: str
    name: str
    dtype_support: dict[str, bool] = field(default_factory=dict)
    memory_total_bytes: int | None = None
    memory_available_bytes: int | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class StackCapability:
    """The discovered state of the whole software/hardware stack."""

    python_version: str
    torch_version: str | None
    torch_available: bool
    accelerator_runtime: str | None
    onnxruntime_version: str | None
    onnxruntime_providers: list[str]
    jax_version: str | None
    devices: list[DeviceCapability]

    def device(self, kind: str) -> DeviceCapability | None:
        """Return the first discovered device of a kind, or None."""
        for dev in self.devices:
            if dev.kind == kind:
                return dev
        return None

    def preferred_device(self) -> DeviceCapability:
        """Return the fastest available device (accelerators first)."""
        for kind in ('cuda', 'rocm', 'xpu', 'mps', 'cpu'):
            dev = self.device(kind)
            if dev is not None:
                return dev
        raise RuntimeError('capability discovery produced no devices at all')


def _discover_torch(torch, report_notes: list[str]) -> tuple[str | None, str | None, list[DeviceCapability]]:
    """Populate devices from a torch module (or report absence)."""
    if torch is None:
        report_notes.append('torch not installed: dtype probes skipped, CPU device reported without probes')
        cpu = DeviceCapability(kind='cpu', name=platform.processor() or 'cpu')
        return None, None, [cpu]
    devices: list[DeviceCapability] = []
    accelerator = None
    if getattr(torch.version, 'hip', None):
        accelerator = 'rocm'
    elif hasattr(torch.version, 'cuda') and torch.version.cuda:
        accelerator = 'cuda'
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        devices.append(_probe_xpu(torch))
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        devices.append(_probe_mps(torch))
    if torch.cuda.is_available():
        devices.append(_probe_cuda(torch, accelerator or 'cuda'))
    devices.append(_probe_cpu(torch))
    return torch.__version__, accelerator, devices


def _probe_cpu(torch) -> DeviceCapability:
    """Probe dtype support on the CPU device."""
    support = {name: _probe_dtype(torch, name, 'cpu') for name in DTYPES_PROBED}
    return DeviceCapability(kind='cpu', name=platform.processor() or 'cpu', dtype_support=support)


def _probe_cuda(torch, kind: str) -> DeviceCapability:
    """Probe dtype support and memory on the first CUDA/ROCm device."""
    support = {name: _probe_dtype(torch, name, 'cuda') for name in DTYPES_PROBED}
    dev = DeviceCapability(kind=kind, name=torch.cuda.get_device_name(0), dtype_support=support)
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        dev.memory_available_bytes = int(free_bytes)
        dev.memory_total_bytes = int(total_bytes)
    except Exception:
        dev.notes.append('memory query unsupported by this driver/runtime')
    return dev


def _probe_mps(torch) -> DeviceCapability:
    """Probe dtype support on Apple MPS."""
    support = {name: _probe_dtype(torch, name, 'mps') for name in DTYPES_PROBED}
    return DeviceCapability(
        kind='mps',
        name='Apple MPS',
        dtype_support=support,
        notes=['MPS fp16 is first-class; fp64/bf16 support varies by macOS version'])


def _probe_xpu(torch) -> DeviceCapability:
    """Probe dtype support on Intel XPU."""
    support = {name: _probe_dtype(torch, name, 'xpu') for name in DTYPES_PROBED}
    return DeviceCapability(kind='xpu', name='Intel XPU', dtype_support=support)


def discover(torch_module=None, onnxruntime_module=None, jax_module=None) -> StackCapability:
    """Discover the full stack. Dependency modules are injectable for tests.

    Passing ``None`` auto-detects the real dependency; passing ``False``
    explicitly declares the dependency absent, which lets tests exercise the
    no-torch path on machines where torch is installed.
    """
    notes: list[str] = []
    torch = torch_module
    if torch is False:
        torch = None
    elif torch is None:
        try:
            import torch as torch
        except ImportError:
            torch = None
    ort_version, ort_providers = None, []
    ort = onnxruntime_module
    if ort is None:
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None
    if ort is not None:
        ort_version = getattr(ort, '__version__', None)
        ort_providers = list(getattr(ort, 'get_available_providers', lambda: [])())
    jax_version = None
    jax = jax_module
    if jax is None:
        try:
            import jax as jax
        except ImportError:
            jax = None
    if jax is not None:
        jax_version = getattr(jax, '__version__', None)
    torch_version, accelerator, devices = _discover_torch(torch, notes)
    for note in notes:
        for dev in devices:
            if note not in dev.notes:
                dev.notes.append(note)
    return StackCapability(
        python_version=platform.python_version(),
        torch_version=torch_version,
        torch_available=torch_available(torch),
        accelerator_runtime=accelerator,
        onnxruntime_version=ort_version,
        onnxruntime_providers=ort_providers,
        jax_version=jax_version,
        devices=devices)


def torch_available(torch) -> bool:
    """Whether a usable torch module is present."""
    return torch is not None and hasattr(torch, '__version__')
