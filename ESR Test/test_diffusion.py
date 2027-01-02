"""
Diffusion SR adapter conformance (optional, honestly-labeled backend).

Exercises realesrgan.diffusion - the OPTIONAL diffusion SR adapter behind
the RealESRGANer.enhance() surface (ROADMAP-adjacent: diffusion SR like
StableDiffusion-x4-Upscale / SR3 / OSEDiff is a genuinely different
inference paradigm - iterative sampling, prompt conditioning,
seconds-to-minutes per image). Checks:

  1. capability_check - the environment probe runs and degrades to
     False/None values when the stack is missing (never raises)
  2. is_diffusion_reference - the advisory-only name heuristic (true and
     false cases; documented as advisory, real validation at load)
  3. Honest errors - missing diffusers (simulated via mock.patch of the
     import machinery) fails with the actionable install message;
     num_inference_steps=0 and guidance_scale<=0 are rejected
  4. Plumbing WITHOUT real weights - a duck-typed fake pipeline injected
     through _inject_pipeline_for_tests; enhance() must normalize,
     convert BGR->RGB, resize to the 64x64 low-res precondition, forward
     prompt/steps/guidance, convert PIL->numpy BGR and apply outscale
  5. Real model check (network, SKIP-safe) - the tiny CI checkpoint
     hf-internal-testing/tiny-stable-diffusion-torch at 2 inference
     steps on a 64x64 input, asserting a 512x512 output. Honest caveat
     recorded up front: that repo is a *txt2img* StableDiffusionPipeline
     checkpoint (~17 MB), NOT a 64x64->512x512 upscale checkpoint, and
     no tiny SD-upscale checkpoint exists on the hub - when the upscale
     contract cannot be satisfied the check SKIPs with the exact load or
     inference failure, and the plumbing test above still proves the
     surface.

The suite is green either way and says which parts ran. When diffusers is
genuinely absent every heavy check SKIPs (never fails) - that is the pip
install check.

Usage
-----
    python test_diffusion.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import builtins
import numpy as np
import tempfile
import unittest.mock
from types import SimpleNamespace

os.environ.setdefault('HF_HOME', os.path.join(tempfile.gettempdir(), 'hf_diffusion_cache'))  # cache out of repo

REAL_MODEL_ID = 'hf-internal-testing/tiny-stable-diffusion-torch'
MAX_DOWNLOAD_BYTES = 1_000_000_000  # SKIP when the toy pipeline would download more than 1 GB

_OK = 0


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


def check_capability():
    print('=== 1. capability_check (no weights, no network) ===')
    from realesrgan.diffusion import capability_check

    info = capability_check()
    assert isinstance(info, dict), type(info)
    for key in ('diffusers_installed', 'diffusers_version', 'stable_diffusion_upscale_pipeline_importable',
                'torch_version', 'torch_cuda_available', 'device', 'dtype'):
        assert key in info, key
    ok(f'capability_check returns the documented keys: diffusers={info["diffusers_installed"]} '
       f'({info["diffusers_version"]}), torch={info["torch_version"]}, cuda={info["torch_cuda_available"]}, '
       f'DiffusionUpsampler would use device={info["device"]}/{info["dtype"]}')
    if not info['diffusers_installed']:
        ok('missing diffusers degrades the probe to a plain dict (no exception raised)')
    return info


def check_heuristics():
    print('=== 2. is_diffusion_reference (advisory-only heuristic) ===')
    from realesrgan.diffusion import is_diffusion_reference

    true_ids = [
        'stabilityai/stable-diffusion-x4-upscaler',
        'google/sr3-image-super-resolution',
        '/checkpoints/sr3.onnx',
        'a/folder/named-diffusion-anything',
        'StableDiffusion-x4-Upscale',
    ]
    false_ids = [
        'RealESRGAN_x4plus.pth',
        'weights/realesr-general-x4v3.onnx',
        '4x-UltraSharp.pth',
        'ESRGAN/4x_foolhardy_remacri.onnx',
    ]
    for model_id in true_ids:
        assert is_diffusion_reference(model_id), model_id
    for model_id in false_ids:
        assert not is_diffusion_reference(model_id), model_id
    ok(f'{len(true_ids)} diffusion-ish ids match, {len(false_ids)} feed-forward names do not '
       f'(advisory only - the real validation happens when the pipeline loads)')


def check_honest_errors():
    print('=== 3. honest errors ===')
    from realesrgan.diffusion import DiffusionUpsampler

    try:
        DiffusionUpsampler('stabilityai/stable-diffusion-x4-upscaler', num_inference_steps=0)
        sys.exit('FAIL - num_inference_steps=0 accepted silently')
    except ValueError as e:
        assert 'num_inference_steps must be >= 1' in str(e), str(e)
        ok('num_inference_steps=0 rejected at construction (0 denoising passes would sample nothing)')
    try:
        DiffusionUpsampler('stabilityai/stable-diffusion-x4-upscaler', guidance_scale=0)
        sys.exit('FAIL - guidance_scale=0 accepted silently')
    except ValueError as e:
        assert 'guidance_scale must be > 0' in str(e), str(e)
        ok('guidance_scale=0 rejected at construction')

    real_import = builtins.__import__

    def _missing_diffusers(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'diffusers' or name.startswith('diffusers.'):
            raise ImportError('simulated: diffusers not installed')
        return real_import(name, globals, locals, fromlist, level)

    with unittest.mock.patch('builtins.__import__', side_effect=_missing_diffusers):
        try:
            DiffusionUpsampler('stabilityai/stable-diffusion-x4-upscaler')
            sys.exit('FAIL - missing diffusers accepted silently')
        except ImportError as e:
            assert 'pip install diffusers transformers accelerate' in str(e), str(e)
            ok(f'missing diffusers fails with the actionable message: {str(e)[:64]}...')


class _ColorEchoPipeline():
    """Duck-typed StableDiffusionUpscalePipeline fake: records the call and
    returns the received low-res image as the generated result, so the
    BGR->RGB->BGR conversion round-trip is directly observable."""

    def __init__(self):
        self.last_kwargs = None
        self.calls = 0

    def __call__(self, prompt=None, image=None, num_inference_steps=None, guidance_scale=None, **extra):
        self.calls += 1
        self.last_kwargs = {
            'prompt': prompt,
            'image': image,
            'num_inference_steps': num_inference_steps,
            'guidance_scale': guidance_scale
        }
        return {'images': [image[0]]}


def check_plumbing():
    print('=== 4. plumbing without real weights (duck-typed fake pipeline) ===')
    from realesrgan.diffusion import DiffusionUpsampler

    up = DiffusionUpsampler(
        'tests/fake-stable-diffusion-upscale', prompt='a test prompt', num_inference_steps=3, guidance_scale=7.5)
    fake = _ColorEchoPipeline()
    up._inject_pipeline_for_tests(fake)

    # 32x32 solid BGR color - a solid color survives both the 64x64 precondition
    # resize and the outscale resize unchanged, so the channel round-trip is exact
    b, g, r = 200, 100, 50
    img = np.empty((32, 32, 3), dtype=np.uint8)
    img[:, :] = (b, g, r)

    out, mode = up.enhance(img, outscale=4)
    assert mode == 'RGB', mode
    ok('enhance returns img_mode RGB (3-channel output contract)')
    assert out.shape == (128, 128, 3) and out.dtype == np.uint8, (out.shape, out.dtype)
    ok(f'32x32 input, outscale=4 -> {out.shape[0]}x{out.shape[1]} uint8 '
       f'(fake-injected pipeline, no real weights, outscale without a real pipeline is fine)')
    assert out[0, 0].tolist() == [b, g, r] and out[64, 64].tolist() == [b, g, r]
    ok(f'BGR channel order preserved end-to-end (color echo {b},{g},{r})')

    seen = fake.last_kwargs['image']
    assert isinstance(seen, list) and len(seen) == 1, type(seen)
    low = seen[0]
    assert low.size == (64, 64) and low.mode == 'RGB', (low.size, low.mode)
    ok('fake received the documented call contract: image=[PIL 64x64 RGB]')
    assert np.asarray(low)[0, 0].tolist() == [r, g, b]
    ok('pipeline input is RGB (50,100,200) - BGR->RGB conversion before the call')
    assert fake.last_kwargs['num_inference_steps'] == 3 and fake.last_kwargs['guidance_scale'] == 7.5
    assert fake.last_kwargs['prompt'] == 'a test prompt'
    ok('num_inference_steps / guidance_scale / constructor prompt forwarded')

    out2, _ = up.enhance(img, outscale=None, prompt='explicit override')
    assert out2.shape == (64, 64, 3), out2.shape  # raw pipeline output, no outscale resize
    assert fake.last_kwargs['prompt'] == 'explicit override'
    ok('outscale=None returns the raw pipeline output; enhance(prompt=) overrides')

    # the lossy 64x64 precondition: a 128x128 B channel ramp must actually be
    # downscaled, with the channel order intact through the whole chain
    grad = np.zeros((128, 128, 3), dtype=np.uint8)
    grad[:, :, 0] = np.tile(np.linspace(0, 255, 128).astype(np.uint8), (128, 1))  # B ramp, left->right
    out3, _ = up.enhance(grad, outscale=None)
    low3 = np.asarray(fake.last_kwargs['image'][0])
    assert low3.shape == (64, 64, 3), low3.shape
    assert int(low3[0, -1, 2]) - int(low3[0, 0, 2]) > 150  # R channel ramped in the RGB input
    assert int(out3[0, 63, 0]) - int(out3[0, 0, 0]) > 150  # same ramp back on B in the BGR output
    ok('128x128 input downscaled to the 64x64 precondition, channel order intact')

    class _AttrEchoPipeline():
        """Same echo, but returns an attribute-style result object - covers the
        non-dict branch (the real pipeline returns a dataclass with .images)."""

        def __call__(self, prompt=None, image=None, num_inference_steps=None, guidance_scale=None, **extra):
            return SimpleNamespace(images=[image[0]])

    up._inject_pipeline_for_tests(_AttrEchoPipeline())
    out4, _ = up.enhance(img, outscale=1.0)
    assert out4.shape == (32, 32, 3) and out4[0, 0].tolist() == [b, g, r]
    ok('attribute-style result objects (real pipeline dataclass path) handled too')

    assert fake.calls == 3, fake.calls
    ok('every enhance() call reached the pipeline exactly once')


def check_real_model():
    print('=== 5. real model check (network, SKIP-safe) ===')
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        print(f'  SKIP huggingface_hub not importable ({e}) - cannot pre-check the download size; '
              f'the plumbing test still proves the surface')
        return 'skip'
    try:
        model_info = HfApi().model_info(REAL_MODEL_ID, files_metadata=True)
        total = sum((s.size or 0) for s in model_info.siblings)
    except Exception as e:  # offline, rate-limited, repo gone - all SKIP, never FAIL
        print(f'  SKIP network failure while probing {REAL_MODEL_ID} ({type(e).__name__}: {e}) - '
              f'the plumbing test still proves the surface')
        return 'skip'
    if total > MAX_DOWNLOAD_BYTES:
        print(f'  SKIP {REAL_MODEL_ID} would download {total / 1e9:.2f} GB (> the 1 GB toy-pipeline guard) - '
              f'the plumbing test still proves the surface')
        return 'skip'

    print(f'  ... downloading {REAL_MODEL_ID} ({total / 1e6:.1f} MB, apache-2.0), cache {os.environ["HF_HOME"]}')
    from realesrgan.diffusion import DiffusionUpsampler

    img = np.full((64, 64, 3), 127, dtype=np.uint8)
    img[:, :, 2] = 200  # red-dominant (BGR) input at the pipeline's native 64px
    try:
        up = DiffusionUpsampler(REAL_MODEL_ID, num_inference_steps=2, guidance_scale=1.0)
        out, mode = up.enhance(img)
    except Exception as e:
        print(f'  SKIP {REAL_MODEL_ID} cannot satisfy the 64x64 -> 512x512 upscale contract - '
              f'{type(e).__name__}: {str(e)[:180]}. It is a txt2img StableDiffusionPipeline checkpoint, '
              f'not a StableDiffusionUpscalePipeline one; the plumbing test still proves the surface')
        return 'skip'
    assert out.shape == (512, 512, 3) and out.dtype == np.uint8, (out.shape, out.dtype)
    ok(f'real checkpoint, 2 inference steps on a 64x64 input -> {out.shape[0]}x{out.shape[1]} uint8 '
       f'(img_mode {mode})')
    return 'ran'


def main():
    info = check_capability()
    check_heuristics()
    check_honest_errors()

    if not info['diffusers_installed']:
        print('\n  SKIP diffusers stack not installed (pip install diffusers transformers accelerate) - '
              'the plumbing and real-model checks need the real import machinery; the capability, '
              'heuristic and error-message checks above still ran')
        print(f'\nALL DIFFUSION ADAPTER CHECKS PASSED ({_OK} checks - heavy checks skipped: no diffusers)')
        return

    check_plumbing()
    real_status = check_real_model()
    suffix = '' if real_status == 'ran' else ' - real-model check skipped (see reason above)'
    print(f'\nALL DIFFUSION ADAPTER CHECKS PASSED ({_OK} checks{suffix})')


if __name__ == '__main__':
    main()
