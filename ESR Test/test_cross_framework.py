"""
Cross-framework conformance test - the killer parity check.

The SAME tiny 2x SR model - nearest-2x upsample, then a per-channel identity
3x3 conv (only the center tap of each channel is 1, all other weights 0, so
the conv is an EXACT value pass-through) - is built in FOUR frameworks, saved
in each runtime's native checkpoint format, and run through the repo's REAL
loading paths (universal loader + RealESRGANer backend routing):

  torch       nn.Sequential(Upsample(2, nearest), Conv2d identity) saved as a
              raw .pth state_dict and loaded via the universal loader. The
              tiny model is registered with spandrel's MAIN_REGISTRY at test
              time - the same mechanism spandrel_extra_arches uses - because
              spandrel only auto-detects known architectures and a 1-key
              state_dict is not one of them. backend label: 'spandrel'
              (or 'archs2').
  onnx        torch.onnx.export of the very same torch module (dynamic axes,
              opset 17, dynamo=False with TypeError fallback for older
              builds), run through RealESRGANer's ONNXRuntime routing.
              backend label: 'onnxruntime'.
  tensorflow  tf.keras equivalent (Input(16,16,3) -> UpSampling2D nearest ->
              Conv2D identity) saved as BOTH a .h5 file and a SavedModel
              directory, run through RealESRGANer's TF routing with the
              explicit scale=2 the TF path requires. backend label:
              'tensorflow'.
  jax/flax    a flax.linen Module (nearest-2x via jnp.repeat + Conv identity,
              HWIO kernels), params serialized to a .flax msgpack checkpoint,
              run through RealESRGANer's JAX routing two ways: option (b)
              direct Module instance, and the checkpoint file explicitly via
              load_flax_sr_model. backend label: 'flax'.

Input: one deterministic 24x32 uint8 BGR image (4x4 checkerboard + horizontal
ramp + vertical ramp - structured, includes 0 and 255, no RNG). The expected
output of every row is the exact nearest-2x upscale of the input, (48, 64, 3)
uint8.

Parity: the identity conv passes every value through exactly (all weights are
0 or 1, so every product is exact and sums only ever add zeros to x) and
nearest upsampling copies without arithmetic - so every float32 runtime
should produce BIT-IDENTICAL uint8 output. A pair that differs by at most
1 LSB still passes but is REPORTED with its measured value (TF's import log
carries a oneDNN banner warning about float round-off from different
computation orders - this test measures whether it actually happens here).

Skip rules: TF rows are skipped cleanly when tensorflow cannot import (the
realesrgan.tf_backend numpy-pairing shim is applied first); flax rows are
skipped when jax/flax is missing. The torch + onnx rows always run.

Usage
-----
    python test_cross_framework.py
    python test_cross_framework.py --keep_tmp   # keep the built artifacts
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import logging
import numpy as np
import shutil
import tempfile
import torch
import torch.nn as nn

# tf_backend must be imported BEFORE tensorflow ever is: its
# _import_tensorflow() applies the numpy>=2.6 shim (wrapping the
# np.issubdtype builtin for TF's tf_export decorator - the "numpy pairing
# bug") before the tensorflow import happens.
import realesrgan.tf_backend  # noqa: F401
from realesrgan.utils import RealESRGANer

logging.getLogger('realesrgan').setLevel(logging.ERROR)

TMP_DIR = tempfile.mkdtemp(prefix='cross_framework_test_')

# labels of the parity rows, in canonical order; 'tf-savedmodel' is a bonus
# row beyond the required five (torch, onnx, tf, flax-instance, flax-checkpoint)
ROWS = {}  # label -> {'output': np.ndarray, 'backend': str, 'ups': RealESRGANer}
SKIPPED = []  # human-readable skip notes
FAILURES = []  # collected fail messages; nonzero exit at the end if non-empty


def check(cond, ok_msg, fail_msg):
    """Print an OK/FAIL line and collect failures (script keeps running so
    the full parity matrix is always printed)."""
    if cond:
        print(f'  OK   {ok_msg}')
    else:
        FAILURES.append(fail_msg)
        print(f'  FAIL {fail_msg}')
    return bool(cond)


# ---------------------------------------------------------------------------
# The canonical tiny model - one math, four implementations
# ---------------------------------------------------------------------------

# torch-side identity conv kernel (OCIW): only the center tap of each channel
# pair is 1 - the conv is an exact per-channel pass-through
_TORCH_IDENT = torch.zeros(3, 3, 3, 3)
_TORCH_IDENT[:, :, 1, 1] = torch.eye(3)


def build_torch_tiny():
    """The reference implementation: nearest 2x upsample + identity conv."""
    m = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(3, 3, 3, padding=1, bias=False))
    with torch.no_grad():
        m[1].weight.zero_()
        m[1].weight[:, :, 1, 1] = torch.eye(3)
    return m


def _spandrel_detect(state_dict):
    """Exact signature of THIS test's checkpoint: a single '1.weight' key of
    shape (3,3,3,3) holding the exact identity kernel. Hyper-specific on
    purpose - it must never hijack a real model."""
    if list(state_dict.keys()) != ['1.weight']:
        return False
    w = state_dict['1.weight']
    if not isinstance(w, torch.Tensor) or tuple(w.shape) != (3, 3, 3, 3):
        return False
    return bool(torch.equal(w.detach().cpu().float(), _TORCH_IDENT))


def register_tiny_arch_with_spandrel():
    """Register the tiny model with spandrel's MAIN_REGISTRY so the universal
    loader (the production torch path) can auto-detect and load the .pth -
    the same extension mechanism spandrel_extra_arches uses."""
    from spandrel import MAIN_REGISTRY, Architecture, ArchSupport, ImageModelDescriptor

    class TinyCrossFrameworkSR(Architecture):

        def __init__(self):
            super().__init__(id='tiny_cross_framework_sr', name='TinyCrossFrameworkSR', detect=_spandrel_detect)

        def load(self, state_dict):
            model = build_torch_tiny()
            model.load_state_dict(state_dict)
            return ImageModelDescriptor(
                model,
                state_dict,
                architecture=self,
                purpose='SR',
                tags=[],
                supports_half=True,
                supports_bfloat16=True,
                scale=2,
                input_channels=3,
                output_channels=3)

    MAIN_REGISTRY.add(ArchSupport.from_architecture(TinyCrossFrameworkSR()), ignore_duplicates=True)


def _canonical_input():
    """Deterministic 24x32 uint8 BGR image: 4x4 checkerboard (B), horizontal
    ramp (G, hits 0 and 255), vertical ramp (R, hits 0 and 255) - structured,
    no RNG, extremes included to stress the denormalize rounding."""
    ys, xs = np.mgrid[0:24, 0:32]
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    img[..., 0] = ((ys // 4 + xs // 4) % 2) * 180 + 40
    img[..., 1] = (xs * 255) // 31
    img[..., 2] = (ys * 255) // 23
    return img


def _maxdiff(a, b):
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


def _run_row(label, upsampler, img):
    """Run one row end-to-end through RealESRGANer.enhance and record it."""
    out, _mode = upsampler.enhance(img, outscale=2)
    ROWS[label] = {'output': out, 'backend': upsampler._load_meta.get('backend'), 'ups': upsampler}
    return out


# ---------------------------------------------------------------------------
# Row builders (one per runtime)
# ---------------------------------------------------------------------------


def run_torch_row(img):
    print('=== 1. torch reference: universal loader (.pth) via a registered spandrel arch ===')
    register_tiny_arch_with_spandrel()
    torch_model = build_torch_tiny()
    pth_path = os.path.join(TMP_DIR, 'tiny_sr_2x.pth')
    torch.save(torch_model.state_dict(), pth_path)

    # scale=None: the universal loader must infer 2 from the checkpoint
    ups = RealESRGANer(scale=None, model_path=pth_path, tile=0, tile_pad=4, pre_pad=0)
    _run_row('torch', ups, img)
    meta = ups._load_meta
    print(f'  OK   universal loader: backend={meta["backend"]}, arch={meta["arch"]}, '
          f'scale inferred={ups.scale} (torch {torch.__version__})')
    return pth_path


def run_onnx_row(img, torch_model):
    print('=== 2. ONNX: torch.onnx.export of the same module -> RealESRGANer ONNX path ===')
    onnx_path = os.path.join(TMP_DIR, 'tiny_sr_2x.onnx')
    example = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    axes = {'input': {0: 'batch', 2: 'h', 3: 'w'}, 'output': {0: 'batch', 2: 'h', 3: 'w'}}
    try:
        torch.onnx.export(
            torch_model.eval(),
            example,
            onnx_path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=axes,
            opset_version=17,
            dynamo=False)
    except TypeError:
        # older torch builds without the dynamo kwarg
        torch.onnx.export(
            torch_model.eval(),
            example,
            onnx_path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=axes,
            opset_version=17)

    ups = RealESRGANer(scale=None, model_path=onnx_path, tile=0, tile_pad=4, pre_pad=0)
    _run_row('onnx', ups, img)
    print(f'  OK   ONNXRuntime routing: backend={ups._load_meta["backend"]}, '
          f'scale inferred={ups.scale}')
    return onnx_path


def run_tf_rows(img):
    """TF rows - skipped cleanly when tensorflow cannot import (even after
    the tf_backend shim)."""
    print('=== 3. TensorFlow: .h5 + SavedModel -> RealESRGANer TF path (scale=2 required) ===')
    try:
        tf = realesrgan.tf_backend._import_tensorflow()  # the shim itself
    except Exception as e:  # noqa: BLE001 - any TF import failure skips the rows
        SKIPPED.append('TF rows skipped: tensorflow unavailable after the tf_backend shim '
                       f'({type(e).__name__}: {str(e)[:100]})')
        print(f'  SKIP tensorflow unavailable after the shim: {type(e).__name__}: {str(e)[:100]}')
        print('=== 3. SKIP - TF rows ===')
        return None

    print(f'  OK   tensorflow imported: {tf.__version__} (keras {tf.keras.__version__}); '
          'note: TF\'s oneDNN banner warns about float round-off - measured below')

    inp = tf.keras.Input(shape=(16, 16, 3), name='img')
    x = tf.keras.layers.UpSampling2D(size=2, interpolation='nearest')(inp)
    conv = tf.keras.layers.Conv2D(3, 3, padding='same', use_bias=False, name='identity_conv')
    out = conv(x)
    keras_model = tf.keras.Model(inp, out, name='tiny_sr_2x')
    kernel = np.zeros((3, 3, 3, 3), dtype=np.float32)
    for c in range(3):
        kernel[1, 1, c, c] = 1.0
    conv.set_weights([kernel])

    h5_path = os.path.join(TMP_DIR, 'tiny_sr_2x.h5')
    sm_dir = os.path.join(TMP_DIR, 'tiny_sr_2x_savedmodel')
    keras_model.save(h5_path)
    keras_model.export(sm_dir)

    for label, path in (('tf-h5', h5_path), ('tf-savedmodel', sm_dir)):
        ups = RealESRGANer(scale=2, model_path=path, tile=0, tile_pad=4, pre_pad=0)
        _run_row(label, ups, img)
        print(f'  OK   {label}: backend={ups._load_meta["backend"]}, '
              f'arch={ups._load_meta["arch"]}, format={ups._load_meta.get("format")}')
    return h5_path, sm_dir


def run_flax_rows(img):
    """Flax rows - skipped cleanly when jax/flax is missing."""
    print('=== 4. JAX/Flax: option (b) direct instance + checkpoint file -> RealESRGANer Flax path ===')
    try:
        import flax.linen as flax_nn
        import flax.serialization
        import jax
        import jax.numpy as jnp
    except ImportError as e:
        SKIPPED.append(f'flax rows skipped: jax/flax unavailable ({type(e).__name__}: {str(e)[:100]})')
        print(f'  SKIP jax/flax unavailable: {type(e).__name__}: {str(e)[:100]}')
        print('=== 4. SKIP - flax rows ===')
        return None

    print(f'  OK   jax imported: {jax.__version__} (flax {flax.__version__ if hasattr(flax, "__version__") else "ok"})')

    def identity_kernel(key, shape, dtype=jnp.float32):
        # HWIO: only the center tap of each in/out channel pair is 1
        k = jnp.zeros(shape, dtype)
        c = min(shape[2], shape[3])
        return k.at[shape[0] // 2, shape[1] // 2, jnp.arange(c), jnp.arange(c)].set(jnp.asarray(1.0, dtype))

    class TinyFlaxSR(flax_nn.Module):
        """Nearest-2x via jnp.repeat, then an identity 3x3 conv (HWIO)."""

        @flax_nn.compact
        def __call__(self, x):
            x = jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)
            return flax_nn.Conv(
                features=3,
                kernel_size=(3, 3),
                padding='SAME',
                use_bias=False,
                kernel_init=identity_kernel,
                name='conv')(
                    x)

    params = TinyFlaxSR().init(jax.random.PRNGKey(0), jnp.zeros((1, 4, 4, 3), jnp.float32))
    flax_path = os.path.join(TMP_DIR, 'tiny_sr_2x.flax')
    with open(flax_path, 'wb') as f:
        f.write(flax.serialization.to_bytes(params))

    # option (b): the pre-built Module instance handed to RealESRGANer directly;
    # RealESRGANer itself loads the parameter tree from the .flax checkpoint
    ups = RealESRGANer(scale=2, model_path=flax_path, model=TinyFlaxSR(), tile=0, tile_pad=4, pre_pad=0)
    _run_row('flax-instance', ups, img)
    print(f'  OK   flax-instance (option b): backend={ups._load_meta["backend"]}, '
          f'arch={ups._load_meta["arch"]}')

    # the checkpoint file, explicitly: model code in a .py (self-contained copy
    # of the same math) + params_path, via load_flax_sr_model (opt-in path),
    # then the adapter handed to RealESRGANer
    user_py = os.path.join(TMP_DIR, 'tiny_flax_sr_user_model.py')
    with open(user_py, 'w') as f:
        f.write('import jax.numpy as jnp\n'
                'import flax.linen as nn\n'
                '\n'
                '\n'
                'def identity_kernel(key, shape, dtype=jnp.float32):\n'
                '    k = jnp.zeros(shape, dtype)\n'
                '    c = min(shape[2], shape[3])\n'
                '    return k.at[shape[0] // 2, shape[1] // 2,\n'
                '                jnp.arange(c), jnp.arange(c)].set(jnp.asarray(1.0, dtype))\n'
                '\n'
                '\n'
                'class TinyFlaxSR(nn.Module):\n'
                '    """Nearest-2x via jnp.repeat, then an identity 3x3 conv."""\n'
                '\n'
                '    @nn.compact\n'
                '    def __call__(self, x):\n'
                '        x = jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)\n'
                '        return nn.Conv(features=3, kernel_size=(3, 3), padding="SAME", use_bias=False,\n'
                '                       kernel_init=identity_kernel, name="conv")(x)\n')
    from realesrgan.jax_backend import load_flax_sr_model
    adapter = load_flax_sr_model(module_path=user_py, class_name='TinyFlaxSR', params_path=flax_path)
    ups2 = RealESRGANer(scale=2, model_path=flax_path, model=adapter, tile=0, tile_pad=4, pre_pad=0)
    _run_row('flax-checkpoint', ups2, img)
    print(f'  OK   flax-checkpoint (checkpoint file via load_flax_sr_model): '
          f'backend={ups2._load_meta["backend"]}, arch={ups2._load_meta["arch"]}')
    return flax_path, user_py


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_shape_dtype(expected):
    print('=== 5. shape/dtype contract on every row ===')
    for label, row in ROWS.items():
        out = row['output']
        check(
            tuple(out.shape) == (48, 64, 3) and out.dtype == np.uint8, f'{label:<15} output {out.shape} {out.dtype}',
            f'{label}: wrong output shape/dtype {out.shape} {out.dtype}')
        d = _maxdiff(out, expected)
        note = 'bit-identical to the nearest-2x reference' if d == 0 \
            else f'within the <=1 LSB relaxation of the reference (measured {d})'
        check(d <= 1, f'{label:<15} vs nearest-2x reference: max|diff| = {d} ({note})',
              f'{label}: output deviates from the nearest-2x reference by {d} LSB (> 1)')


def check_parity():
    print('=== 6. pairwise parity matrix (max|diff|, uint8 LSB) ===')
    labels = list(ROWS)
    if len(labels) < 2:
        print('  FAIL fewer than 2 rows ran - nothing to compare')
        FAILURES.append('parity matrix needs at least 2 rows')
        return

    col_w = max(9, *(len(lbl) for lbl in labels)) + 1
    print(' ' * col_w + ''.join(f'{lbl:>{col_w}}' for lbl in labels))
    for a in labels:
        cells = []
        for b in labels:
            if a == b:
                cells.append('-'.rjust(col_w))
            elif labels.index(b) < labels.index(a):
                cells.append(''.rjust(col_w))
            else:
                cells.append(str(_maxdiff(ROWS[a]['output'], ROWS[b]['output'])).rjust(col_w))
        print(f'{a:>{col_w}}' + ''.join(cells))

    bit_identical, tolerance, violations = [], [], []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            d = _maxdiff(ROWS[a]['output'], ROWS[b]['output'])
            if d == 0:
                bit_identical.append((a, b))
            elif d <= 1:
                tolerance.append((a, b, d))
            else:
                violations.append((a, b, d))

    for a, b, d in tolerance:
        print(f'  TOL  pair ({a}, {b}) needed the <=1 LSB relaxation - measured max|diff| = {d} '
              '(passed; a float round-off of one runtime, reported per the relaxation rule)')
    for a, b, d in violations:
        check(False, '', f'parity pair ({a}, {b}) differs by {d} LSB (> 1) - runtimes disagree')
    if bit_identical and not tolerance and not violations:
        print(f'  OK   all {len(bit_identical)} pairs bit-identical (max|diff| = 0): ' +
              ', '.join(f'({a}, {b})' for a, b in bit_identical))
    elif violations:
        pass  # already reported via check() above
    elif tolerance:
        print(f'  OK   {len(bit_identical)}/{len(bit_identical) + len(tolerance)} pairs '
              'bit-identical; remaining pairs within the <=1 LSB relaxation (see TOL lines)')


def check_backend_labels():
    print('=== 7. backend labels via RealESRGANer._load_meta ===')
    expected_backend = {
        'torch': ('spandrel', 'archs2'),
        'onnx': ('onnxruntime', ),
        'tf-h5': ('tensorflow', ),
        'tf-savedmodel': ('tensorflow', ),
        'flax-instance': ('flax', ),
        'flax-checkpoint': ('flax', ),
    }
    for label, row in ROWS.items():
        allowed = expected_backend[label]
        got = row['backend']
        check(got in allowed, f'{label:<15} _load_meta["backend"] = {got!r}',
              f'{label}: _load_meta["backend"] = {got!r}, expected one of {allowed}')
        check(row['ups'].scale == 2, f'{label:<15} RealESRGANer.scale = {row["ups"].scale}',
              f'{label}: RealESRGANer.scale = {row["ups"].scale}, expected 2')


def main():
    parser = argparse.ArgumentParser(description='Cross-framework (torch/onnx/tf/flax) '
                                     'tiny-2x-SR parity conformance test.')
    parser.add_argument('--keep_tmp', action='store_true', help='Keep the built artifacts (printed on exit).')
    args = parser.parse_args()

    img = _canonical_input()
    expected = np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)
    print(f'input: deterministic 24x32 uint8 BGR (checkerboard + ramps, '
          f'values {img.min()}..{img.max()}, no RNG)')

    torch_model = build_torch_tiny()
    pth_path = run_torch_row(img)
    onnx_path = run_onnx_row(img, torch_model)
    tf_paths = run_tf_rows(img)
    flax_paths = run_flax_rows(img)

    check_shape_dtype(expected)
    check_parity()
    check_backend_labels()

    print()
    if SKIPPED:
        for note in SKIPPED:
            print(f'  SKIP {note}')

    kept = None
    if args.keep_tmp:
        kept = tempfile.mkdtemp(prefix='cross_framework_test_kept_')
        for p in (pth_path, onnx_path, *(tf_paths or ()), *(flax_paths or ())):
            if p and os.path.isfile(p):
                shutil.copy2(p, kept)
            elif p and os.path.isdir(p):
                shutil.copytree(p, os.path.join(kept, os.path.basename(p)))
        shutil.rmtree(TMP_DIR, ignore_errors=True)
        print(f'\nartifacts kept under: {kept}')
    else:
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    if FAILURES:
        print(f'\nCROSS-FRAMEWORK CONFORMANCE FAILED ({len(FAILURES)} failures):')
        for f in FAILURES:
            print(f'  - {f}')
        sys.exit(1)

    skipped_note = ' (skipped rows: ' + '; '.join(SKIPPED) + ')' if SKIPPED else ''
    print(f'\nALL CROSS-FRAMEWORK CHECKS PASSED{skipped_note}')


if __name__ == '__main__':
    main()
