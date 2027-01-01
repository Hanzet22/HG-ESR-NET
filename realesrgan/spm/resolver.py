"""SPM precision resolver (ROADMAP 3.4 and 3.5).

Selects an execution precision from the intersection of the requested
format, the model checkpoint, and the capabilities the installed stack
actually exposes. The resolver keeps requested, effective, and accumulation
precision distinguishable (ROADMAP 11.5), explains every fallback with a
recorded reason, and never presents conversion or emulation as native
execution - an emulated or converted path is labeled as such and never
claims native speed or energy behavior (ROADMAP 3.5, 11.6).

Fallback chains are deterministic and ordered: the first format the device
actually supports wins, and the whole chain walk is visible in
``Resolution.reasons``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .capability import StackCapability, discover
from .formats import FormatSpec, get_format

FALLBACK_CHAINS: dict[str, tuple[str, ...]] = {
    'fp128': ('fp64', 'fp32'),
    'fp64': ('fp32', ),
    'tf32': ('fp32', ),
    'bf16': ('fp16', 'fp32'),
    'fp16': ('bf16', 'fp32'),
    'fp8e4m3': ('bf16', 'fp32'),
    'fp8e5m2': ('bf16', 'fp32'),
    'fp8e4m3fnuz': ('bf16', 'fp32'),
    'fp8e5m2fnuz': ('bf16', 'fp32'),
    'mxfp8': ('bf16', 'fp32'),
    'mxfp4': ('bf16', 'fp32'),
    'nvfp4': ('mxfp4', 'bf16', 'fp32'),
    'fp6e3m2': ('bf16', 'fp32'),
    'fp6e2m3': ('bf16', 'fp32'),
    'mxfp6': ('bf16', 'fp32'),
    'fp4e2m1': ('bf16', 'fp32'),
    'fp3e1m1': ('bf16', 'fp32'),
    'int16': ('int8', 'fp16', 'fp32'),
    'int8': ('uint8', 'fp16', 'fp32'),
    'mxint8': ('int8', 'fp16', 'fp32'),
    'uint8': ('int8', 'fp16', 'fp32'),
    'int7': ('int8', 'fp16', 'fp32'),
    'int6': ('int8', 'fp16', 'fp32'),
    'int5': ('int8', 'fp16', 'fp32'),
    'int4': ('int8', 'fp16', 'fp32'),
    'uint4': ('uint8', 'fp16', 'fp32'),
    'int3': ('int8', 'fp16', 'fp32'),
    'int2': ('int8', 'fp16', 'fp32'),
    'nf4': ('fp16', 'fp32'),
    'dlfloat': ('bf16', 'fp32'),
    'posit16': ('fp16', 'fp32'),
    'posit32': ('fp32', ),
    'takum16': ('fp16', 'fp32'),
    'bfp16': ('bf16', 'fp32'),
    'flexpoint': ('bf16', 'fp32'),
    'q78': ('int16', 'fp16', 'fp32'),
    'q1516': ('int32', 'fp32'),
    'q3132': ('int64', 'fp32'),
    'dynfxp': ('int8', 'fp16', 'fp32'),
    'uint3': ('uint4', 'uint8', 'fp16', 'fp32'),
    'pq': ('fp16', 'fp32'),
    'aq': ('fp16', 'fp32'),
    'aqlm': ('fp16', 'fp32'),
    'quip': ('fp16', 'fp32'),
    'quips': ('fp16', 'fp32'),
    'qtip': ('fp16', 'fp32'),
    'vptq': ('fp16', 'fp32'),
    'gguf_q8_0': ('int8', 'fp16', 'fp32'),
    'gguf_q4k': ('int4', 'fp16', 'fp32'),
    'gguf_q5k': ('int5', 'fp16', 'fp32'),
    'gguf_q6k': ('int6', 'fp16', 'fp32'),
}

ACCUMULATION_DEFAULTS: dict[str, str] = {
    'fp16': 'fp32',
    'bf16': 'fp32',
    'tf32': 'fp32',
    'fp8e4m3': 'fp32',
    'fp8e5m2': 'fp32',
    'mxfp8': 'fp32',
    'mxfp6': 'fp32',
    'int16': 'int32',
    'int8': 'int32',
    'mxint8': 'int32',
    'uint8': 'int32',
    'int7': 'int32',
    'int6': 'int32',
    'int5': 'int32',
    'int4': 'int32',
    'int3': 'int32',
    'nf4': 'fp32',
}


@dataclass
class Resolution:
    """The outcome of one precision resolution, with its full audit trail."""

    requested: str
    effective: str
    accumulation: str
    execution_path: str
    device_kind: str
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return a JSON-serializable view of the resolution."""
        return {
            'requested': self.requested,
            'effective': self.effective,
            'accumulation': self.accumulation,
            'execution_path': self.execution_path,
            'device_kind': self.device_kind,
            'reasons': list(self.reasons),
            'warnings': list(self.warnings),
        }


def _supported(capability: StackCapability, device_kind: str, spec: FormatSpec) -> bool:
    """Whether the device's installed stack exposes the format's torch dtype."""
    device = capability.device(device_kind)
    if device is None:
        return False
    if spec.torch_dtype is None:
        return False
    return bool(device.dtype_support.get(spec.key, False))


def resolve(requested: str,
            capability: StackCapability | None = None,
            device_kind: str = 'auto',
            model_dtype: str | None = None) -> Resolution:
    """Resolve one requested precision against real device capabilities."""
    try:
        spec = get_format(requested)
    except KeyError as err:
        raise ValueError(str(err)) from None
    if capability is None:
        capability = discover()
    if device_kind == 'auto':
        device_kind = capability.preferred_device().kind
    device = capability.device(device_kind)
    if device is None:
        raise ValueError(f'no {device_kind} device was discovered; available kinds: '
                         f'{", ".join(dev.kind for dev in capability.devices)}')
    resolution = Resolution(
        requested=requested,
        effective=requested,
        accumulation=ACCUMULATION_DEFAULTS.get(requested, 'fp32' if spec.is_float_like else 'int32'),
        execution_path='native',
        device_kind=device_kind)

    if not capability.torch_available:
        resolution.execution_path = 'unavailable'
        resolution.reasons.append('torch is not installed: no execution path can be honored; '
                                  'this resolution describes intent only')
        resolution.warnings.append(f'requested precision {requested} was NOT applied - no torch runtime')
        return resolution

    if requested == 'tf32' and device_kind != 'cuda':
        resolution.reasons.append('tf32 is an NVIDIA Tensor Core mode and only exists on cuda devices; '
                                  'falling back to fp32')
        resolution.effective = 'fp32'
        resolution.execution_path = 'native'
        resolution.accumulation = 'fp32'

    if resolution.effective == requested and not _supported(capability, device_kind, spec):
        chain = FALLBACK_CHAINS.get(requested, ('fp32', ) if spec.is_float_like else ('int8', 'fp32'))
        for candidate_key in chain:
            candidate = get_format(candidate_key)
            if candidate.torch_dtype is not None and _supported(capability, device_kind, candidate):
                if spec.torch_dtype is None:
                    resolution.execution_path = 'conversion'
                    resolution.reasons.append(
                        f'{requested} has no standalone torch dtype on this stack; SPM resolves it through '
                        f'{candidate_key} (conversion or decomposition, never claimed native)')
                else:
                    resolution.execution_path = 'fallback'
                    resolution.reasons.append(
                        f'{device_kind} stack did not expose {requested} (probe failed or dtype absent); '
                        f'first supported fallback is {candidate_key}')
                resolution.effective = candidate_key
                break
        else:
            resolution.execution_path = 'unavailable'
            resolution.reasons.append(f'neither {requested} nor any fallback in {chain} is supported '
                                      f'on {device_kind}')

    if resolution.effective != requested and requested in FALLBACK_CHAINS:
        resolution.accumulation = ACCUMULATION_DEFAULTS.get(
            resolution.effective, 'fp32' if get_format(resolution.effective).is_float_like else 'int32')
    if requested in ('fp16', ) and device_kind == 'cpu' and resolution.effective == 'fp16':
        resolution.warnings.append('fp16 tensors can be created on cpu but many cpu kernels lack fp16 '
                                   'support; expect slow or emulated execution despite the native probe')
    if model_dtype is not None and model_dtype != resolution.effective:
        resolution.warnings.append(f'checkpoint storage dtype {model_dtype} differs from the effective '
                                   f'precision {resolution.effective}; the weights are converted at load '
                                   f'time and this conversion is recorded, not silent')
    return resolution
