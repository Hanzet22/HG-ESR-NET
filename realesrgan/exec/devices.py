"""Multi-device orchestration for the execution engine (ROADMAP 18.11 Phase 9).

Schedules one graph's tiles across eligible devices with device-neutral
handoff and explicit, recorded fallbacks (SPM honesty: a device that is
requested but not actually available downgrades to CPU with the reason
recorded - never a silent substitution, never a fabricated accelerator).
On a CPU-only machine the orchestrator still runs, assigns every tile to
CPU, and reports the evidence; accelerator evidence requires hardware and
is documented as such in docs/QUALIFICATION.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

PROBE_ERRORS = []

ORT_PROVIDER_DEVICES = {
    'CUDAExecutionProvider': 'cuda',
    'CoreMLExecutionProvider': 'coreml',
    'DmlExecutionProvider': 'directml',
    'ROCMExecutionProvider': 'rocm',
}


def probe_devices():
    """Return the device classes actually available on this machine, CPU last."""
    import torch

    devices = []
    if torch.cuda.is_available():
        devices.append('cuda')
    try:
        import onnxruntime as ort

        for provider in ort.get_available_providers():
            mapped = ORT_PROVIDER_DEVICES.get(provider)
            if mapped and mapped not in devices:
                devices.append(mapped)
    except Exception as error:
        PROBE_ERRORS.append(repr(error))
    devices.append('cpu')
    return devices


@dataclass
class DeviceAssignment:
    """One tile's recorded device handoff (why it ran where it ran)."""

    tile_index: int
    device: str
    reason: str


@dataclass
class DeviceOrchestrator:
    """Deterministic round-robin tile placement over eligible devices (Phase 9).

    ``requested`` is the caller's device preference order; ``available`` is
    what ``probe_devices`` actually found. A requested device that is not
    available produces an explicit CPU fallback with a recorded reason for
    that tile. The assignment is a pure function of (tile_index, requested,
    available), so it is reproducible and auditable.
    """

    requested: list = field(default_factory=lambda: ['cpu'])
    available: list = field(default_factory=list)

    def __post_init__(self):
        if not self.available:
            self.available = probe_devices()
        self.assignments = []
        self.fallbacks = []
        self._eligible = [d for d in self.requested if d in self.available]
        if not self._eligible:
            self._eligible = ['cpu']

    def reset(self):
        """Clear per-run assignment records so telemetry reflects one run."""
        self.assignments = []
        self.fallbacks = []

    @property
    def eligible(self):
        """The device classes this run may actually place tiles on."""
        return list(self._eligible)

    @classmethod
    def from_capability(cls, capability=None):
        """Build the requested device order from SPM capability discovery (V1.5.2).

        SPM's ``StackCapability`` is the single source of truth for what the
        installed stack exposes; actual per-tile eligibility is still gated
        by ``probe_devices`` so a capability entry without a real runtime
        degrades to the explicit recorded CPU fallback.
        """
        if capability is None:
            from ..spm.capability import discover

            capability = discover()
        accelerators = [dev.kind for dev in capability.devices if dev.kind != 'cpu']
        return cls(requested=accelerators + ['cpu'])

    def assign(self, tile_index):
        """Assign one tile index to a device, recording the handoff reason."""
        if tile_index < len(self.requested) and self.requested[tile_index] not in self.available:
            requested_device = self.requested[tile_index]
            assignment = DeviceAssignment(
                tile_index=tile_index,
                device='cpu',
                reason=f'device fallback: requested {requested_device!r} is not available on this machine')
            self.fallbacks.append(assignment)
        else:
            device = self._eligible[tile_index % len(self._eligible)]
            assignment = DeviceAssignment(
                tile_index=tile_index,
                device=device,
                reason=f'round-robin placement over eligible devices {self._eligible!r}')
        self.assignments.append(assignment)
        return assignment

    def telemetry(self):
        """Per-tile device telemetry for the run that used this orchestrator."""
        return {
            'tile_devices': [a.device for a in self.assignments],
            'device_reasons': [a.reason for a in self.assignments],
            'device_fallbacks': len(self.fallbacks),
            'eligible_devices': list(self._eligible),
            'available_devices': list(self.available),
            'multi_device_used': len(set(a.device for a in self.assignments)) > 1,
        }
