"""
Diffusion-based super-resolution adapter - an OPTIONAL, honestly-labeled
backend behind the RealESRGANer.enhance() surface.

Why this exists
---------------
ROADMAP-adjacent: diffusion SR (StableDiffusion-x4-Upscale, SR3, OSEDiff,
...) is a genuinely different inference paradigm from the feed-forward
regression/GAN SR this repo wraps elsewhere - iterative stochastic
sampling conditioned on a text prompt, seconds-to-minutes per image
instead of milliseconds, and detail that is REGENERATED rather than
reconstructed. This module wires exactly one pipeline class -
diffusers.StableDiffusionUpscalePipeline, the one with a hard SR contract
(a 64x64 low-res input is latents-upscaled x4 to a 512x512 output) -
behind the same two-value surface RealESRGANer.enhance() exposes:

    output, img_mode = upsampler.enhance(img, outscale=4)

so a caller can swap a RealESRGANer for a DiffusionUpsampler without
changing its plumbing. CLI-wired via ``--diffusion`` with
``--diffusion_model/--diffusion_prompt/--diffusion_steps/
--diffusion_guidance`` (mutually exclusive with --video and -n).

Honest limitations (all of them)
--------------------------------
  - Iterative sampling: enhance() runs num_inference_steps denoising
    passes (default 20) per image. Even on a GPU that is seconds per
    image, not the milliseconds of the feed-forward path; on CPU it is
    minutes per image. fp16 + CUDA is strongly recommended.
  - Lossy 64x64 precondition: the pipeline was trained to upscale 64x64
    low-res images. Any other input size is RESIZED to exactly 64x64
    first (INTER_AREA when shrinking, INTER_CUBIC when enlarging - the
    repo's video_metrics convention). Feeding a 4096x4096 photo through
    it compresses the whole image into 4096 pixels before the model
    runs; that is the checkpoint's contract, not a bug - and it is a
    real quality tradeoff whenever the input is not already 64x64.
  - Fixed output contract: the pipeline emits 512x512 8-bit RGB. With
    outscale the result is resized to (h_input * outscale,
    w_input * outscale) with the same safe_resize (LANCZOS4) the
    feed-forward path uses for its final resize; without outscale you
    get the raw pipeline output. The output is ALWAYS uint8 BGR - the
    input's bit depth does not carry through (unlike RealESRGANer's
    finalize, which preserves 16-bit/float sources); diffusion output
    mapped to 16-bit would be fake precision, so none is manufactured.
  - No quality claims: diffusion SR hallucinates plausible detail that
    may not exist in the source. Nothing here measures or bounds that -
    measure outputs against the source before trusting them for
    anything (same rule as ROADMAP 15.12 rule 8: detail proven only by
    plausibility is not fidelity).
  - Memory heavy: UNet + VAE + text encoder + CLIP - the standard
    x4-upscale checkpoint is ~2.5 GB of weights in fp16, more in fp32,
    and there is no tiling (the 64x64 precondition keeps activation
    memory small; the weights themselves do not shrink).
  - Prompt conditioning: enhance(prompt=...) steers the regenerated
    texture; the constructor's prompt (default '') is the fallback.
  - Alpha and grayscale are not preserved: RGBA inputs are flattened
    (alpha dropped, logged), grayscale is replicated to 3 channels.
  - safety_checker: this adapter does NOT disable content filtering -
    the pipeline keeps whatever the checkpoint ships.
  - is_diffusion_reference() is ADVISORY ONLY: a substring heuristic
    over ids/paths. The real validation happens when the pipeline
    actually loads.

The optional dependency
-----------------------
diffusers (plus transformers + accelerate) is NOT a hard dependency of
this repo and is NOT imported at module load: `import realesrgan` and
the whole feed-forward path work untouched without it. The import
happens inside DiffusionUpsampler.__init__, which fails fast with an
actionable message when the stack is missing - construction still never
touches the network; weight loading is deferred to the first enhance()
call, mirroring how video_vfi.RifeOnnxVFI defers session creation.

Test seam
---------
_inject_pipeline_for_tests lets the conformance suite run the full
enhance() conversion path (normalize -> BGR->RGB -> 64x64 precondition
-> pipeline call -> PIL->numpy BGR -> outscale resize) against a
duck-typed fake pipeline with no weights and no network.
"""

import logging
import numpy as np
import re

from .utils import denormalize_from_unit_float, normalize_to_unit_float, safe_resize

logger = logging.getLogger('realesrgan.diffusion')

_DIFFUSION_HINTS = ('stable-diffusion', 'upscale', 'sr3', 'diffusion')

# The checkpoint contract of StableDiffusionUpscalePipeline: it was
# trained on 64x64 low-res images and produces 512x512 (x4 latent upscale).
LOW_RES_SIZE = 64
NATIVE_OUTPUT_SIZE = 512

_INSTALL_HINT = 'pip install diffusers transformers accelerate'


def is_diffusion_reference(path_or_id):
    """Advisory-only guess whether an id/path names a diffusion SR model.

    True when the (lowercased) string contains one of the diffusion-ish
    markers: 'stable-diffusion', 'upscale', 'sr3', 'diffusion'. This is a
    routing/display heuristic ONLY - it cannot validate a checkpoint (a
    folder called ".../upscale/" could hold anything, and
    "stablediffusion" without the hyphen matches via 'diffusion'). The
    real validation happens when DiffusionUpsampler loads the pipeline:
    from_pretrained fails loudly on a non-diffusers checkpoint.
    """
    lowered = str(path_or_id).lower()
    return any(hint in lowered for hint in _DIFFUSION_HINTS)


class DiffusionUpsampler():
    """Diffusion SR behind the RealESRGANer.enhance() surface (optional backend).

    Args:
        pipeline_id_or_path (str): A HuggingFace model id or a local
            directory holding a StableDiffusionUpscalePipeline checkpoint
            (e.g. 'stabilityai/stable-diffusion-x4-upscaler'). Weights are
            NOT loaded at construction - the first enhance() call downloads
            (hub ids) or reads (local paths) them.
        prompt (str): Default text prompt for every enhance() call unless
            enhanced with an explicit prompt=. Default '' (empty - the
            model then conditions on the low-res image only).
        num_inference_steps (int): Denoising steps per image. More steps =
            slower. Default 20.
        guidance_scale (float or None): Classifier-free guidance strength.
            None (default) leaves the pipeline's own default (9.0 for the
            x4-upscale pipeline) in charge.
        torch_dtype ('auto' or torch.dtype): 'auto' uses fp16 on CUDA and
            fp32 on CPU (fp16 on CPU is neither fast nor universally
            supported). Default 'auto'.
        device (str or torch.device or None): None mirrors RealESRGANer -
            cuda when torch sees a GPU, else cpu.

    Honest usage notes are in the module docstring and hold for every
    method here: iterative sampling, lossy 64x64 precondition, uint8 BGR
    output, no quality claims.
    """

    def __init__(self,
                 pipeline_id_or_path,
                 prompt='',
                 num_inference_steps=20,
                 guidance_scale=None,
                 torch_dtype='auto',
                 device=None):
        self.pipeline_id_or_path = str(pipeline_id_or_path)
        self.prompt = '' if prompt is None else str(prompt)

        self.num_inference_steps = int(num_inference_steps)
        if self.num_inference_steps < 1:
            raise ValueError(f'num_inference_steps must be >= 1 (got {num_inference_steps}) - diffusion SR runs '
                             f'that many denoising passes per image; 0 would sample nothing.')
        self.guidance_scale = None if guidance_scale is None else float(guidance_scale)
        if self.guidance_scale is not None and self.guidance_scale <= 0:
            raise ValueError(f'guidance_scale must be > 0 (got {guidance_scale}) - '
                             f'pass None to use the pipeline default.')

        # Optional stack, imported lazily (module load stays diffusers-free)
        # but validated EAGERLY here so a missing dependency fails at
        # construction with an actionable message, not at the first image.
        try:
            import diffusers
        except ImportError as e:
            raise ImportError('DiffusionUpsampler needs the diffusers stack, which is not installed. '
                              f'Install it with: {_INSTALL_HINT}. '
                              f'Original import error: {e}') from e
        if not hasattr(diffusers, 'StableDiffusionUpscalePipeline'):
            raise ImportError(
                f'diffusers {getattr(diffusers, "__version__", "(unknown version)")} does not expose '
                f'StableDiffusionUpscalePipeline (needs diffusers >= 0.14). Install it with: {_INSTALL_HINT}.')
        self._diffusers = diffusers
        self.diffusers_version = getattr(diffusers, '__version__', None)
        # the recorded pipeline type - the one pipeline class with a hard SR
        # contract (64x64 low-res -> 512x512 x4 latent upscaling)
        self.pipeline_type = 'StableDiffusionUpscalePipeline'

        # device selection mirrors RealESRGANer.__init__: cuda if torch sees
        # a GPU, unless the caller pinned one
        import torch
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)

        if torch_dtype == 'auto':
            self.torch_dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        elif isinstance(torch_dtype, torch.dtype):
            self.torch_dtype = torch_dtype
        else:
            raise ValueError(f'torch_dtype must be \'auto\' or a torch.dtype, got {torch_dtype!r}.')
        if self.torch_dtype == torch.float16 and self.device.type == 'cpu':
            logger.warning('fp16 on CPU is slow and not supported by all torch builds - '
                           'pass torch_dtype=torch.float32 or device="cuda" if this run stalls.')

        if self.device.type == 'cpu':
            logger.warning('DiffusionUpsampler on CPU: expect MINUTES per image (iterative sampling, fp32). '
                           'The feed-forward RealESRGAN path is the fast option for CPU runs.')
        if not is_diffusion_reference(self.pipeline_id_or_path):
            logger.warning(f'{self.pipeline_id_or_path} does not look like a diffusion SR reference by name - '
                           f'this heuristic is advisory only; loading will fail loudly if it is not a '
                           f'StableDiffusionUpscalePipeline checkpoint.')

        self._pipeline = None

    def _inject_pipeline_for_tests(self, fake_pipeline):
        """TEST-ONLY: replace the lazily loaded pipeline with a duck-typed fake.

        The fake needs __call__(prompt=..., image=[PIL], num_inference_steps=...,
        guidance_scale=...) returning an object with .images / ['images'] = [PIL].
        Not part of the public contract; used by test_diffusion.py to exercise
        the full enhance() conversion path without weights or network.
        """
        self._pipeline = fake_pipeline
        return self

    def _dtype_kwargs(self):
        """from_pretrained kwarg name for the dtype: diffusers 0.31 renamed
        torch_dtype -> dtype (the old name emits a FutureWarning from 0.31 on
        and is slated for removal in 1.0.0). The version is parsed rather
        than the signature probed, because from_pretrained silently swallows
        unknown kwargs into its config - a signature check cannot detect the
        rename. Unparsable versions keep the old name (legacy installs)."""
        match = re.match(r'(\d+)\.(\d+)', str(getattr(self._diffusers, '__version__', '')))
        if match and (int(match.group(1)), int(match.group(2))) >= (0, 31):
            return {'dtype': self.torch_dtype}
        return {'torch_dtype': self.torch_dtype}

    def _ensure_pipeline(self):
        """Load the diffusers pipeline lazily (first enhance() call).

        Construction must not touch the network; from_pretrained downloads
        on first use for hub ids (HF cache) and reads local directories
        directly. safety_checker is deliberately left at the checkpoint's
        default - this adapter does not disable content filtering.
        """
        if self._pipeline is not None:
            return self._pipeline
        logger.info(f'loading diffusion SR pipeline {self.pipeline_id_or_path} '
                    f'(type={self.pipeline_type}, dtype={self.torch_dtype}, device={self.device}) - '
                    f'weights download on first use for hub ids')
        pipe = self._diffusers.StableDiffusionUpscalePipeline.from_pretrained(self.pipeline_id_or_path,
                                                                              **self._dtype_kwargs())
        self._pipeline = pipe.to(self.device)
        return self._pipeline

    def _to_low_res_pil(self, img_rgb_unit):
        """Map a [0, 1] float RGB array to the pipeline's 64x64 8-bit PIL input.

        The resize uses the repo's downscale/up-scale convention
        (INTER_AREA shrinks without aliasing, INTER_CUBIC enlarges) - see
        video_metrics._resize_geometry. A 64x64 input skips the resize
        entirely.
        """
        import cv2

        h, w = img_rgb_unit.shape[:2]
        low = denormalize_from_unit_float(img_rgb_unit, 255.0, np.dtype(np.uint8))
        if (h, w) != (LOW_RES_SIZE, LOW_RES_SIZE):
            interp = cv2.INTER_AREA if LOW_RES_SIZE * LOW_RES_SIZE < h * w else cv2.INTER_CUBIC
            low = cv2.resize(low, (LOW_RES_SIZE, LOW_RES_SIZE), interpolation=interp)
        from PIL import Image
        return Image.fromarray(low, mode='RGB')

    def enhance(self, img, outscale=None, prompt=None):
        """Diffusion-upscale one image. Same surface as RealESRGANer.enhance.

        Args:
            img (np.ndarray): HxW (gray), HxWx3 (BGR, cv2 convention) or
                HxWx4 (BGRA; alpha is dropped with a logged warning) of any
                dtype normalize_to_unit_float accepts.
            outscale (float or None): Final size is
                (int(w * outscale), int(h * outscale)) - reached by resizing
                the pipeline's 512x512 output with safe_resize (LANCZOS4).
                None returns the raw pipeline output (512x512 for the
                standard contract).
            prompt (str or None): Overrides the constructor prompt.

        Returns:
            (output, img_mode): output is uint8 BGR (H, W, 3); img_mode is
            always 'RGB' (3-channel output - this adapter never emits
            alpha or single-channel images; input bit depth does not
            carry through 8-bit diffusion output).

        Honest note: this is ITERATIVE sampling (self.num_inference_steps
        denoising passes), seconds-to-minutes per image even on GPU -
        nothing like the feed-forward path's single forward pass. The
        pipeline regenerates detail; it does not reconstruct it, and no
        quality claim is made here.
        """
        h_input, w_input = img.shape[0:2]
        img, _, _ = normalize_to_unit_float(img)  # output is 8-bit regardless of source dtype
        if len(img.shape) == 2:  # gray image
            img = np.repeat(img[..., None], 3, axis=2)
        elif img.shape[2] == 4:  # BGRA - diffusion output has no alpha channel
            logger.warning('DiffusionUpsampler.enhance: BGRA input - the alpha channel is DROPPED '
                           '(diffusion output is 8-bit RGB; the returned img_mode is always RGB).')
            img = img[:, :, 0:3]
        img = img[:, :, [2, 1, 0]]  # cv2 BGR -> RGB (diffusers pipeline convention)

        low_res = self._to_low_res_pil(img)

        pipe = self._ensure_pipeline()
        call_kwargs = {
            'prompt': prompt if prompt is not None else self.prompt,
            'image': [low_res],  # batch of one; StableDiffusionUpscalePipeline takes a list
            'num_inference_steps': self.num_inference_steps,
        }
        if self.guidance_scale is not None:
            call_kwargs['guidance_scale'] = self.guidance_scale  # else the pipeline default applies
        result = pipe(**call_kwargs)
        images = result['images'] if isinstance(result, dict) else result.images
        if not images:
            raise ValueError(f'{self.pipeline_type} returned no images.')

        out_rgb = np.asarray(images[0])
        if out_rgb.ndim != 3 or out_rgb.shape[2] != 3:
            raise ValueError(f'{self.pipeline_type} returned a non-RGB image '
                             f'(shape {out_rgb.shape}) - cannot convert to BGR.')
        output = out_rgb[:, :, [2, 1, 0]]  # RGB -> BGR (cv2 convention, matches RealESRGANer.enhance)

        if outscale is not None:
            dsize = (int(w_input * outscale), int(h_input * outscale))
            output = safe_resize(output, dsize)

        return output, 'RGB'


def capability_check():
    """Probe the optional diffusion SR environment WITHOUT loading weights or network.

    Returns a dict describing what DiffusionUpsampler would do on this
    machine right now: whether the diffusers stack is importable (and its
    version), whether StableDiffusionUpscalePipeline is exposed by it,
    torch's CUDA visibility, and the device/dtype DiffusionUpsampler would
    pick. Every check degrades to None/False on ImportError - a missing
    optional dependency is an expected state, not an error.
    """
    info = {
        'diffusers_installed': False,
        'diffusers_version': None,
        'stable_diffusion_upscale_pipeline_importable': False,
        'torch_version': None,
        'torch_cuda_available': None,
        'device': None,
        'dtype': None,
    }
    try:
        import diffusers
    except ImportError as e:
        info['diffusers_import_error'] = str(e)
    else:
        info['diffusers_installed'] = True
        info['diffusers_version'] = getattr(diffusers, '__version__', None)
        info['stable_diffusion_upscale_pipeline_importable'] = \
            hasattr(diffusers, 'StableDiffusionUpscalePipeline')
    try:
        import torch
    except ImportError as e:
        info['torch_import_error'] = str(e)
        return info
    info['torch_version'] = torch.__version__
    info['torch_cuda_available'] = bool(torch.cuda.is_available())
    device = 'cuda' if info['torch_cuda_available'] else 'cpu'
    info['device'] = device
    info['dtype'] = 'float16' if device == 'cuda' else 'float32'
    return info
