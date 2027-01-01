"""CLI report for SPM: ``python -m realesrgan.spm``.

Prints a JSON capability report for the current machine plus sample
resolutions, so users can see exactly which precision path their stack
would take before running inference.
"""
from __future__ import annotations

import json

from .capability import discover
from .formats import list_formats, registry_problems
from .resolver import resolve

SAMPLE_REQUESTS = ('fp32', 'fp16', 'bf16', 'fp8e4m3', 'mxfp6', 'int8', 'nf4', 'nvfp4')


def build_report() -> dict:
    """Build the full SPM report for this machine."""
    capability = discover()
    device = capability.preferred_device()
    resolutions = {}
    for requested in SAMPLE_REQUESTS:
        try:
            resolutions[requested] = resolve(requested, capability, device.kind).to_dict()
        except (KeyError, ValueError) as exc:
            resolutions[requested] = {'error': str(exc)}
    return {
        'stack': {
            'python':
            capability.python_version,
            'torch':
            capability.torch_version,
            'torch_available':
            capability.torch_available,
            'accelerator_runtime':
            capability.accelerator_runtime,
            'onnxruntime':
            capability.onnxruntime_version,
            'onnxruntime_providers':
            capability.onnxruntime_providers,
            'jax':
            capability.jax_version,
            'devices': [{
                'kind': dev.kind,
                'name': dev.name,
                'dtype_support': dev.dtype_support,
                'memory_total_bytes': dev.memory_total_bytes,
                'memory_available_bytes': dev.memory_available_bytes,
                'notes': dev.notes,
            } for dev in capability.devices],
        },
        'registry': {
            'formats': list_formats(),
            'problems': registry_problems(),
        },
        'sample_resolutions': resolutions,
    }


def main() -> None:
    """Print the SPM report as JSON."""
    print(json.dumps(build_report(), indent=2))


if __name__ == '__main__':
    main()
