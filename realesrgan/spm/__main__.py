"""CLI report for SPM: ``python -m realesrgan.spm [model]``.

With no arguments, prints a JSON capability report for the current machine
plus sample resolutions, so users can see exactly which precision path their
stack would take before running inference. With a checkpoint path, audits
the checkpoint's storage dtypes (ROADMAP 3.3) and validates the fp32/fp16
resolution against it (ROADMAP 3.6) in the same report. torch is imported
lazily and only when a checkpoint audit was requested.
"""
from __future__ import annotations

import argparse
import json

from .capability import discover
from .formats import list_formats, registry_problems
from .resolver import resolve
from .validation import audit_and_validate

AUDIT_REQUESTS = ('fp32', 'fp16')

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


def load_state_dict(path: str) -> dict:
    """Load a checkpoint's tensors for auditing; torch is required for this."""
    try:
        import torch
    except ImportError as err:
        raise SystemExit('auditing a checkpoint file needs torch installed') from err
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(checkpoint, dict):
        for container_key in ('state_dict', 'params_ema', 'params'):
            if container_key in checkpoint and isinstance(checkpoint[container_key], dict):
                return checkpoint[container_key]
    return checkpoint


def build_audit_report(path: str) -> dict:
    """Audit one checkpoint file against this machine's capability."""
    state_dict = load_state_dict(path)
    capability = discover()
    device = capability.preferred_device()
    report = {'checkpoint': path, 'stack': capability.torch_version, 'device': device.kind}
    for requested in AUDIT_REQUESTS:
        try:
            report[requested] = audit_and_validate(state_dict, capability, requested, device.kind)
        except (KeyError, ValueError) as exc:
            report[requested] = {'error': str(exc)}
    return report


def main() -> None:
    """Print the SPM report (and optional checkpoint audit) as JSON."""
    parser = argparse.ArgumentParser(description='SPM capability report and checkpoint audit')
    parser.add_argument('model', nargs='?', default=None, help='optional checkpoint path (.pth) to audit')
    args = parser.parse_args()
    if args.model:
        report = build_audit_report(args.model)
    else:
        report = build_report()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
