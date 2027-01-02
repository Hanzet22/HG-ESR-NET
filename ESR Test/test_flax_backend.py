"""
JAX/Flax inference backend smoke test.

Verifies the third runtime routing in RealESRGANer (after torch and
ONNXRuntime): models defined as flax.linen Modules, loaded from Flax msgpack
checkpoints behind the same adapter surface the ONNX path uses.

What it checks:

  1. Checkpoint detection    - is_flax_checkpoint() verdicts: .flax/.msgpack
     files and flax checkpoint directories yes; torch/.pth, .onnx, garbage
     bytes and bare directories no
  2. Option (b) safe path    - a pre-built flax.linen Module instance passed
     to RealESRGANer + a .flax params file: end-to-end enhance() on a
     24x32 uint8 image -> 48x64 uint8, deterministic, and EXACTLY equal to
     a nearest-2x reference (the test model is nearest-resize + identity
     conv), untiled and tiled; scale-required error when omitted
  3. Trust boundary          - a bare .flax file through the universal path
     (no model code) is refused with a diagnosis instead of executing
     anything, and the adapter never imports model code on its own
  4. Option (a) opt-in path  - model code in a .py file loaded via
     load_flax_sr_model(module_path=..., class_name=...) runs the same
     end-to-end; the docstring documents the code-execution risk
     (weights_only=False equivalent); error paths produce real diagnoses
  5. Output contract         - a model returning the wrong channel count is
     rejected with a diagnosis, not a bare shape error

Usage
-----
    python test_flax_backend.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flax.linen as nn
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import tempfile
import torch

from realesrgan.jax_backend import FlaxSRModelAdapter, is_flax_checkpoint, load_flax_sr_model
from realesrgan.utils import RealESRGANer

ONNX_HEADER = b'\x08\x08\x12\x07pytorch\x1a\x052.2'  # real pytorch export prefix


def _identity_kernel(key, shape, dtype=jnp.float32):
    """flax kernel_init returning a per-channel identity kernel (HWIO):
    only the center tap of each in/out channel pair is 1, so the conv is an
    exact value pass-through (no blur, no bias). With more out- than
    in-channels the diagonal covers min(in, out) pairs (partial identity) -
    enough for a runnable model with a non-3-channel output."""
    k = jnp.zeros(shape, dtype)
    c = min(shape[2], shape[3])
    return k.at[shape[0] // 2, shape[1] // 2, jnp.arange(c), jnp.arange(c)].set(jnp.asarray(1.0, dtype))


class TinyFlaxSR(nn.Module):
    """Deterministic 2x SR: nearest-2x resize, then an identity 3x3 conv -
    the output is exactly np.repeat(input, 2, axis) per spatial axis."""

    @nn.compact
    def __call__(self, x):
        x = jax.image.resize(x, (x.shape[0], x.shape[1] * 2, x.shape[2] * 2, x.shape[3]), method='nearest')
        return nn.Conv(
            features=3, kernel_size=(3, 3), padding='SAME', use_bias=False, kernel_init=_identity_kernel, name='conv')(
                x)


class TinyFlaxSRWrongChannels(nn.Module):
    """Same 2x SR but emitting 8 channels - used to prove the adapter's
    output contract validation rejects it with a diagnosis."""

    @nn.compact
    def __call__(self, x):
        x = jax.image.resize(x, (x.shape[0], x.shape[1] * 2, x.shape[2] * 2, x.shape[3]), method='nearest')
        return nn.Conv(
            features=8, kernel_size=(3, 3), padding='SAME', use_bias=False, kernel_init=_identity_kernel, name='conv')(
                x)


# Self-contained model-definition file written to /tmp for the option (a)
# path: defines the Module class AND a zero-arg get_model() factory (both
# class_name conventions load_flax_sr_model supports).
_USER_MODEL_PY = '''"""Tiny Flax SR model definition (written by test_flax_backend.py).

Defines the flax.linen Module subclass AND a zero-arg get_model() factory -
both class_name= conventions of load_flax_sr_model load from this file.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn


def _identity_kernel(key, shape, dtype=jnp.float32):
    k = jnp.zeros(shape, dtype)
    c = min(shape[2], shape[3])
    return k.at[shape[0] // 2, shape[1] // 2,
                jnp.arange(c), jnp.arange(c)].set(jnp.asarray(1.0, dtype))


class TinyFlaxSR(nn.Module):
    """Nearest-2x resize then an identity 3x3 conv."""

    @nn.compact
    def __call__(self, x):
        x = jax.image.resize(x, (x.shape[0], x.shape[1] * 2, x.shape[2] * 2, x.shape[3]), method='nearest')
        return nn.Conv(features=3, kernel_size=(3, 3), padding='SAME', use_bias=False,
                       kernel_init=_identity_kernel, name='conv')(x)


def get_model():
    return TinyFlaxSR()
'''


def _nearest_2x_reference(img):
    """What the identity+nearest model SHOULD produce: each pixel repeated
    twice per spatial axis."""
    return np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)


def check_checkpoint_detection(tmp):
    print('=== 1. is_flax_checkpoint detection (extension + try-parse; msgpack has no magic) ===')

    params = TinyFlaxSR().init(jax.random.PRNGKey(0), jnp.zeros((1, 4, 4, 3), jnp.float32))
    flax_bytes = flax.serialization.to_bytes(params)

    flax_path = os.path.join(tmp, 'tiny.flax')
    with open(flax_path, 'wb') as f:
        f.write(flax_bytes)
    assert is_flax_checkpoint(flax_path), 'a real .flax checkpoint must be detected'
    print(f'  OK   tiny.flax ({len(flax_bytes)} bytes) -> True')

    msgpack_path = os.path.join(tmp, 'tiny.msgpack')
    with open(msgpack_path, 'wb') as f:
        f.write(flax_bytes)
    assert is_flax_checkpoint(msgpack_path), 'the same params under .msgpack must be detected'
    print('  OK   tiny.msgpack -> True')

    pth_path = os.path.join(tmp, 'model.pth')
    torch.save({'params': {'w': torch.zeros(1)}}, pth_path)
    assert not is_flax_checkpoint(pth_path), 'a torch zip checkpoint must NOT be detected as flax'
    print('  OK   model.pth (torch zip bytes) -> False')

    onnx_path = os.path.join(tmp, 'model.onnx')
    with open(onnx_path, 'wb') as f:
        f.write(ONNX_HEADER + b'\x00' * 64)
    assert not is_flax_checkpoint(onnx_path), 'ONNX protobuf bytes must NOT be detected as flax'
    print('  OK   model.onnx -> False')

    bin_path = os.path.join(tmp, 'mystery.bin')  # legacy pickle bytes, unknown extension
    with open(bin_path, 'wb') as f:
        f.write(b'\x80\x02}q\x00.')
    assert not is_flax_checkpoint(bin_path), 'garbage bytes under an unknown extension must fail the try-parse'
    print('  OK   mystery.bin (pickle bytes, unknown extension) -> False')

    empty_dir = os.path.join(tmp, 'empty_dir')
    os.makedirs(empty_dir)
    assert not is_flax_checkpoint(empty_dir), 'a bare directory is not a flax checkpoint'
    print('  OK   bare directory -> False')

    ckpt_dir = os.path.join(tmp, 'flax_ckpt_dir')
    os.makedirs(ckpt_dir)
    with open(os.path.join(ckpt_dir, 'checkpoint'), 'wb') as f:
        f.write(flax_bytes)
    assert is_flax_checkpoint(ckpt_dir), \
        "a directory with flax.training.checkpoints' 'checkpoint' file is a flax layout"
    print("  OK   directory with 'checkpoint' file -> True")

    return flax_path


def check_option_b_safe_path(flax_path):
    print('=== 2. Option (b) - pre-built Module instance + .flax params, end-to-end ===')
    # deterministic 24x32 uint8 RGB input
    img = np.random.default_rng(7).integers(0, 256, size=(24, 32, 3)).astype(np.uint8)
    reference = _nearest_2x_reference(img)

    upsampler = RealESRGANer(scale=2, model_path=flax_path, model=TinyFlaxSR())
    out_a, mode_a = upsampler.enhance(img)
    assert out_a.shape == (48, 64, 3), f'wrong output shape {out_a.shape}'
    assert out_a.dtype == np.uint8, f'wrong output dtype {out_a.dtype}'
    assert mode_a == 'RGB', f'wrong img_mode {mode_a}'
    out_b, _ = upsampler.enhance(img)
    assert np.array_equal(out_a, out_b), 'two runs of the same image differ - not deterministic'
    assert np.array_equal(out_a, reference), 'identity+nearest model deviates from the np.repeat reference'
    print(f'  OK   untiled: {img.shape[0]}x{img.shape[1]} uint8 -> {out_a.shape} uint8, '
          'two runs identical, exactly equals nearest-2x reference')

    tiled = RealESRGANer(scale=2, model_path=flax_path, model=TinyFlaxSR(), tile=8, tile_pad=2)
    out_tiled, _ = tiled.enhance(img)
    assert out_tiled.shape == (48, 64, 3) and out_tiled.dtype == np.uint8
    assert np.array_equal(out_tiled, reference), \
        'tiled path deviates from the reference (identity conv + nearest is tile-exact)'
    print('  OK   tiled (tile=8): identical to the untiled/reference output')

    try:
        RealESRGANer(model_path=flax_path, model=TinyFlaxSR())
        raise AssertionError('scale=None must be refused for a Flax model')
    except ValueError as e:
        assert 'scale' in str(e).lower(), f'scale-required error lost its diagnosis: {e}'
    print('  OK   scale= omitted -> ValueError with a scale diagnosis')

    adapter = upsampler.model
    assert isinstance(adapter, FlaxSRModelAdapter) and adapter.scale == 2
    x = torch.rand(1, 3, 8, 8)
    y = adapter(x)
    assert y.shape == (1, 3, 16, 16) and y.dtype == x.dtype, f'adapter surface broken: {y.shape} {y.dtype}'
    assert adapter.eval() is adapter and adapter.to('cpu') is adapter and adapter.half() is adapter
    print(f'  OK   adapter surface: torch {tuple(x.shape)} -> {tuple(y.shape)} '
          f'({y.dtype}); eval()/to()/half() no-ops')


def check_trust_boundary(flax_path):
    print('=== 3. Trust boundary - a bare .flax checkpoint alone must not run ===')
    try:
        RealESRGANer(scale=2, model_path=flax_path)  # universal path, no model code available
        raise AssertionError('a bare Flax checkpoint must not run without model code')
    except ValueError as e:
        msg = str(e)
        assert 'flax' in msg.lower() and 'weights_only' in msg, \
            f'universal-path refusal lost its diagnosis: {msg}'
    print('  OK   universal path refuses a bare .flax file with a diagnosis naming both load options '
          '(no model code is imported or executed on the automatic path)')


def check_option_a_module_file(tmp, flax_path):
    print('=== 4. Option (a) - model code imported from a .py file (explicit opt-in) ===')
    doc = load_flax_sr_model.__doc__ or ''
    assert 'weights_only=False' in doc, 'load_flax_sr_model docstring must document the weights_only=False equivalence'
    assert 'arbitrary' in doc.lower(), 'load_flax_sr_model docstring must say the import executes arbitrary code'
    print('  OK   load_flax_sr_model docstring documents the code-execution risk '
          '(arbitrary code / weights_only=False equivalent, opt-in)')

    model_py = os.path.join(tmp, 'tiny_flax_sr_user_model.py')
    with open(model_py, 'w') as f:
        f.write(_USER_MODEL_PY)

    # the file defines both conventions; the class path gets the full e2e run
    adapter = load_flax_sr_model(module_path=model_py, class_name='TinyFlaxSR', params_path=flax_path)
    assert isinstance(adapter, FlaxSRModelAdapter)
    img = np.random.default_rng(7).integers(0, 256, size=(24, 32, 3)).astype(np.uint8)
    upsampler = RealESRGANer(scale=2, model_path=flax_path, model=adapter)
    out, mode = upsampler.enhance(img)
    assert out.shape == (48, 64, 3) and out.dtype == np.uint8
    assert np.array_equal(out, _nearest_2x_reference(img)), 'option (a) run deviates from the reference'
    assert upsampler.model.module_source and 'imported from' in upsampler.model.module_source
    print(f'  OK   class_name="TinyFlaxSR": end-to-end 24x32 -> {out.shape} uint8, exact vs reference; '
          'module_source records the import')

    factory_adapter = load_flax_sr_model(module_path=model_py, class_name='get_model', params_path=flax_path)
    y = factory_adapter(torch.rand(1, 3, 8, 8))
    assert y.shape == (1, 3, 16, 16), f'factory path broken: {y.shape}'
    print('  OK   class_name="get_model" (zero-arg factory): adapter forward works')

    # error paths must produce real diagnoses
    cases = [
        (dict(module=TinyFlaxSR()), 'params_path'),  # module without its checkpoint
        (dict(module_path=model_py, params_path=flax_path), 'class_name'),  # file without the class name
        (dict(module_path=model_py, class_name='NoSuchClass',
              params_path=flax_path), 'attribute named'),  # class that does not exist in the file
        (dict(module=TinyFlaxSR(), module_path=model_py, class_name='TinyFlaxSR',
              params_path=flax_path), 'not both'),  # safe path and opt-in path mixed
        (dict(module=torch.nn.Linear(3, 3),
              params_path=flax_path), 'flax.linen.Module'),  # a torch module is not a flax module
    ]
    for kwargs, needle in cases:
        try:
            load_flax_sr_model(**kwargs)
            raise AssertionError(f'load_flax_sr_model({list(kwargs)}) must fail')
        except ValueError as e:
            assert needle in str(e), f'error for {list(kwargs)} lost its diagnosis ({needle}): {e}'
    print(f'  OK   {len(cases)} error paths raise ValueError with real diagnoses')


def check_output_contract(tmp):
    print('=== 5. Output contract - wrong channel counts are rejected with a diagnosis ===')
    bad_params = TinyFlaxSRWrongChannels().init(jax.random.PRNGKey(0), jnp.zeros((1, 4, 4, 3), jnp.float32))
    bad_path = os.path.join(tmp, 'wrong_channels.flax')
    with open(bad_path, 'wb') as f:
        f.write(flax.serialization.to_bytes(bad_params))
    adapter = load_flax_sr_model(module=TinyFlaxSRWrongChannels(), params_path=bad_path)
    try:
        adapter(torch.rand(1, 3, 8, 8))
        raise AssertionError('an 8-channel output must be rejected')
    except ValueError as e:
        assert '3 channels' in str(e), f'output-contract error lost its diagnosis: {e}'
    print('  OK   8-channel output -> ValueError naming the expected rank-4 NHWC/3-channel contract')


def main():
    with tempfile.TemporaryDirectory(prefix='flax_backend_test_') as tmp:
        flax_path = check_checkpoint_detection(tmp)
        check_option_b_safe_path(flax_path)
        check_trust_boundary(flax_path)
        check_option_a_module_file(tmp, flax_path)
        check_output_contract(tmp)
    print('\nALL FLAX-BACKEND CHECKS PASSED')


if __name__ == '__main__':
    main()
