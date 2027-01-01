"""SPM checkpoint auditing and conversion validation (ROADMAP 3.3, 3.6).

SPM inspects what a checkpoint actually stores - per-tensor storage dtypes,
mixed-precision mixes, and unknown encodings - and validates the conversion
the resolver prescribed against what the checkpoint can honestly provide.
The audit never touches tensor data and never executes conversions: it
reports, and the loader executes (ROADMAP 11.8).

The audit is import-light: any mapping of parameter name to an object with a
``.dtype`` whose ``str()`` looks like ``torch.float32`` works, so tests and
tooling can audit without torch. Loading real ``.pth``/``.safetensors``
files lives in :mod:`realesrgan.spm.__main__` behind a lazy torch import.
"""
from __future__ import annotations

from .capability import StackCapability
from .formats import get_format
from .resolver import Resolution

TORCH_DTYPE_TO_KEY: dict[str, str] = {
    'torch.float64': 'fp64',
    'torch.float32': 'fp32',
    'torch.bfloat16': 'bf16',
    'torch.float16': 'fp16',
    'torch.float8_e4m3fn': 'fp8e4m3',
    'torch.float8_e5m2': 'fp8e5m2',
    'torch.float8_e4m3fnuz': 'fp8e4m3fnuz',
    'torch.float8_e5m2fnuz': 'fp8e5m2fnuz',
    'torch.int64': 'int64',
    'torch.int32': 'int32',
    'torch.int16': 'int16',
    'torch.int8': 'int8',
    'torch.uint8': 'uint8',
}

_BOOKKEEPING_KEYS = ('int64', 'int32')


def audit_checkpoint(state_dict: dict) -> dict:
    """Inspect one checkpoint's storage dtypes without touching tensor data.

    Returns a dict with ``dtypes`` (registry key -> tensor count),
    ``unknown_dtypes`` (dtype labels no registry key maps to), ``mixed``
    (more than one weight-bearing storage dtype), and ``notes``.
    """
    counts: dict[str, int] = {}
    unknown: dict[str, int] = {}
    skipped = 0
    for name, tensor in state_dict.items():
        dtype = getattr(tensor, 'dtype', None)
        label = str(dtype) if dtype is not None else None
        if label is None:
            skipped += 1
            continue
        key = TORCH_DTYPE_TO_KEY.get(label)
        if key is None:
            unknown[label] = unknown.get(label, 0) + 1
        else:
            counts[key] = counts.get(key, 0) + 1
    weight_keys = [key for key in counts if key not in _BOOKKEEPING_KEYS]
    notes: list[str] = []
    if skipped:
        notes.append(f'{skipped} entries expose no dtype and were skipped (non-tensor objects)')
    if unknown:
        notes.append('dtypes outside the SPM registry: ' + ', '.join(sorted(unknown)))
    mixed = len(weight_keys) > 1
    if mixed:
        notes.append('checkpoint stores more than one weight dtype: ' + ', '.join(sorted(weight_keys)))
    return {
        'dtypes': dict(sorted(counts.items())),
        'unknown_dtypes': dict(sorted(unknown.items())),
        'mixed': mixed,
        'notes': notes
    }


def dominant_storage_dtype(audit: dict) -> str | None:
    """Return the most common non-bookkeeping storage dtype key, or None."""
    counts = {key: n for key, n in audit.get('dtypes', {}).items() if key not in _BOOKKEEPING_KEYS}
    if not counts:
        return None
    return max(sorted(counts), key=lambda key: counts[key])


def validate_conversion(audit: dict, resolution: Resolution) -> dict:
    """Validate the resolution's conversion story against audited storage dtypes.

    Returns a dict with ``verdict`` (``ok``, ``conversion_required``, or
    ``lossy_quantization``) plus ``findings`` and ``warnings`` lists. A lossy
    quantization finding means the loader would have to quantize at load
    time - SPM reports it, never performs it silently (ROADMAP 11.8).
    """
    findings: list[str] = []
    warnings: list[str] = []
    storage = dominant_storage_dtype(audit)
    effective = resolution.effective
    if resolution.execution_path == 'unavailable':
        warnings.append('no execution path exists on this stack; the checkpoint audit is informational only')
    if storage is None:
        findings.append('checkpoint stores no weight-bearing tensors SPM recognized')
        return {'verdict': 'ok', 'findings': findings, 'warnings': warnings}
    if storage == effective:
        verdict = 'ok'
        findings.append(f'checkpoint already stores weights in {effective}; no conversion at load')
    else:
        storage_spec = get_format(storage)
        effective_spec = get_format(effective)
        if storage_spec.is_float_like and not effective_spec.is_float_like:
            verdict = 'lossy_quantization'
            warnings.append(f'effective precision {effective} is not representable by the checkpoint\'s '
                            f'{storage} weights; quantizing at load needs calibration data and would be '
                            f'a lossy, recorded conversion - SPM does not do this silently')
        elif not storage_spec.is_float_like and effective_spec.is_float_like:
            verdict = 'conversion_required'
            findings.append(f'checkpoint weights are {storage}; the loader dequantizes to {effective} at '
                            f'load time and the scale metadata must travel with the checkpoint')
        else:
            verdict = 'conversion_required'
            findings.append(f'checkpoint stores {storage} but the effective precision is {effective}; '
                            f'weights are converted at load time and this conversion is recorded')
    if resolution.execution_path == 'conversion':
        findings.append(f'{resolution.requested} resolves through conversion ({effective}); never claimed native')
    return {'verdict': verdict, 'findings': findings, 'warnings': warnings}


def audit_and_validate(state_dict: dict,
                       capability: StackCapability,
                       requested: str = 'fp32',
                       device_kind: str = 'auto') -> dict:
    """Audit one checkpoint and validate a precision request against it."""
    from .resolver import resolve
    audit = audit_checkpoint(state_dict)
    resolution = resolve(requested, capability, device_kind=device_kind)
    return {'audit': audit, 'resolution': resolution.to_dict(), 'conversion': validate_conversion(audit, resolution)}
