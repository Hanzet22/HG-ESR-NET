"""
Round-trip verification for the spandrel primary backend of the universal loader.

For every verified architecture this builds the default model, saves its
state_dict to a temporary .pth file, reloads it through
realesrgan.universal_loader.load_sr_model (the exact production code path),
and checks that the reloaded model reproduces the original's output.

  1. Registry check   - spandrel_arch_names() reports at least 40
                        architectures, including a required subset of
                        well-known names (all from spandrel's main registry,
                        so this holds with or without spandrel_extra_arches)
  2. Round-trip check - 17 default-constructible architectures reload via
                        load_sr_model and produce identical outputs on a
                        64x64 input

GRL registers non-persistent random hash tables in __init__ (table_w, index_w,
mask_w, ...) which are never stored in a state_dict, so a reloaded GRL is
proven by exact state_dict equality instead of output equality. For the same
reason, any architecture whose reference output turns out nondeterministic
across two forward passes is only shape-, backend- and scale-checked. HAT is
excluded from the round-trip: its default-argument forward has an unrelated
reshape quirk, and SPAN, SAFMN, SwinIR, Swin2SR, KBNet and MMRealSR are
excluded because their constructors need explicit hyperparameters that the
default construction used here cannot provide.

Usage
-----
    python test_spandrel_archs.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
import torch

EXPECTED_MIN_ARCHS = 40

REQUIRED_ARCHS = (
    'ESRGAN',
    'SPAN',
    'HAT',
    'DAT',
    'SwinIR',
    'OmniSR',
    'SAFMN',
    'PLKSR',
    'RetinexFormer',
    'SCUNet',
    'RealCUGAN',
    'RestoreFormer',
)

ROUND_TRIP_ARCHS = (
    ('OmniSR', 'OmniSR', 'OmniSR', 4, True),
    ('DITN', 'DITN', 'DITN', 4, True),
    ('CRAFT', 'CRAFT', 'CRAFT', 4, True),
    ('Swift-SRGAN', 'SwiftSRGAN', 'SwiftSRGAN', 4, True),
    ('DCTLSA', 'DCTLSA', 'DCTLSA', 4, True),
    ('MixDehazeNet', 'MixDehazeNet', 'MixDehazeNet', 1, True),
    ('ATD', 'ATD', 'ATD', 1, True),
    ('DAT', 'DAT', 'DAT', 2, True),
    ('MoSR', 'MoSR', 'MoSR', 4, True),
    ('PLKSR', 'PLKSR', 'PLKSR', 4, True),
    ('GRL', 'GRL', 'GRL', 1, False),
    ('RetinexFormer', 'RetinexFormer', 'RetinexFormer', 1, True),
    ('ESRGAN', 'ESRGAN', 'ESRGAN', 4, True),
    ('RGT', 'RGT', 'RGT', 2, True),
    ('DRCT', 'DRCT', 'DRCT', 1, True),
    ('FDAT', 'FDAT', 'FDAT', 4, True),
    ('SeemoRe', 'SeemoRe', 'SeemoRe', 4, True),
)


def check_registry(spandrel_names):
    """Check 1: the exposed registry is complete and non-empty."""
    print('=== 1. spandrel registry check ===')
    if not spandrel_names:
        print('  FAIL  spandrel_arch_names() returned an empty list - spandrel is not installed')
        return False
    if len(spandrel_names) < EXPECTED_MIN_ARCHS:
        print(f'  FAIL  only {len(spandrel_names)} architectures registered, expected >= {EXPECTED_MIN_ARCHS}')
        return False
    missing = [name for name in REQUIRED_ARCHS if name not in spandrel_names]
    if missing:
        print(f'  FAIL  required architectures missing from the registry: {", ".join(missing)}')
        return False
    print(f'  OK    {len(spandrel_names)} architectures registered via spandrel_arch_names()')
    print(f'  OK    required subset present: {", ".join(REQUIRED_ARCHS)}')
    return True


def round_trip_one(arch_name, module_name, class_name, expected_scale, compare_output):
    """Build, save, reload and compare one architecture through load_sr_model.

    Returns (ok, detail) where detail is a human-readable one-line result.
    """
    module = __import__(f'spandrel.architectures.{module_name}', fromlist=[class_name])
    model = getattr(module, class_name)()
    model.eval()

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f'{arch_name}.pth')
        torch.save(model.state_dict(), path)

        from realesrgan.universal_loader import load_sr_model

        reloaded, meta = load_sr_model(path, device='cpu')
        reloaded.eval()

        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            ref1 = model(x)
            ref2 = model(x)
            got = reloaded(x)

    stochastic = not torch.allclose(ref1, ref2, rtol=1e-4, atol=1e-5)

    if meta['backend'] != 'spandrel':
        return False, f'backend={meta["backend"]}, expected spandrel'
    if meta['arch'] != arch_name:
        return False, f'arch={meta["arch"]}, expected {arch_name}'
    if meta['scale'] != expected_scale:
        return False, f'scale={meta["scale"]}, expected {expected_scale}'
    if got.shape[-1] != 64 * meta['scale']:
        return False, f'output {tuple(got.shape)}, expected last dim {64 * meta["scale"]}'
    if compare_output and not stochastic:
        if not torch.allclose(ref1, got, rtol=1e-4, atol=1e-5):
            return False, 'reloaded output differs from the original model'
    else:
        original_sd = model.state_dict()
        reloaded_sd = reloaded.state_dict()
        if set(original_sd.keys()) != set(reloaded_sd.keys()):
            return False, 'reloaded state_dict has different keys'
        if not all(torch.equal(original_sd[k], reloaded_sd[k]) for k in original_sd):
            return False, 'reloaded state_dict values differ from the original model'

    if stochastic:
        note = ' (stochastic forward - state_dict/backend/shape checks only)'
    elif not compare_output:
        note = ' (non-persistent random buffers - state_dict equality instead of output)'
    else:
        note = ''
    return True, f'backend={meta["backend"]}, arch={meta["arch"]}, scale={meta["scale"]}{note}'


def main():
    """Run both checks and exit non-zero on any failure."""
    from realesrgan.universal_loader import spandrel_arch_names

    spandrel_names = spandrel_arch_names()
    ok = check_registry(spandrel_names)

    print(f'\n=== 2. spandrel round-trip check ({len(ROUND_TRIP_ARCHS)} architectures) ===')
    for arch_name, module_name, class_name, expected_scale, compare_output in ROUND_TRIP_ARCHS:
        try:
            passed, detail = round_trip_one(arch_name, module_name, class_name, expected_scale, compare_output)
        except Exception as e:
            passed, detail = False, f'{type(e).__name__}: {e}'
        tag = 'OK   ' if passed else 'FAIL '
        print(f'  {tag} {arch_name:<14} {detail}')
        ok = ok and passed

    if not ok:
        print('\nspandrel verification FAILED')
        sys.exit(1)
    print('\nAll spandrel architecture checks passed.')


if __name__ == '__main__':
    main()
