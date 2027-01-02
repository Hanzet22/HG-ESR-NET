import cv2
import logging
import math
import numpy as np
import os
import queue
import threading
import torch
from torch.nn import functional as F

logger = logging.getLogger('realesrgan.utils')

try:
    # basicsr's download helper is convenient but optional now - only needed
    # if the caller passes a model_path starting with https://. If basicsr
    # isn't installed (it's no longer a hard dependency, see requirements.txt),
    # fall back to a small local implementation.
    from basicsr.utils.download_util import load_file_from_url
except ImportError:
    from torch.hub import download_url_to_file
    from urllib.parse import urlparse

    def load_file_from_url(url, model_dir=None, progress=True, file_name=None):
        os.makedirs(model_dir, exist_ok=True)
        filename = file_name or os.path.basename(urlparse(url).path)
        dest = os.path.join(model_dir, filename)
        if not os.path.isfile(dest):
            download_url_to_file(url, dest, progress=progress)
        return dest


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_FINALIZE_STRIP_TARGET_BYTES = 1 << 25
_CPU_NO_TILE_WARN_BYTES = 1 << 30


def normalize_to_unit_float(img):
    """Map an image of any supported dtype to float32 in [0, 1].

    Returns (img_float32, max_range, out_dtype) so the result can be mapped
    back with denormalize_from_unit_float(). Supported dtypes:

      - unsigned integers (8/16/32-bit, and wider if a format ever carries
        them): normalized by the dtype's full scale (255, 65535, 4294967295,
        ...), output cast back to the input dtype
      - signed integers with no negative samples: treated like the matching
        unsigned scale
      - floats (16/32/64-bit): by convention already [0, 1] (HDR/LDR float
        TIFF/PNG); values are clipped to [0, 1], output cast back to the
        input dtype. Floats storing 0-255 (seen in the wild from tools that
        exported floats without scaling) are detected by their maximum and
        normalized accordingly; anything above 255 - e.g. Radiance HDR with
        physical luminance values - is normalized by its own maximum so
        bright-enough model input is preserved.

    The old heuristic (np.max(img) > 256 -> 16-bit) broke 16-bit images whose
    samples never exceed 256 and float images in [0, 1] (which got divided by
    255 and came out nearly black); dtype-based handling fixes both.
    """
    if img.dtype.kind == 'b':
        img = img.astype(np.uint8) * 255
    if img.dtype.kind == 'c':
        raise ValueError('complex-valued images are not supported '
                         f'(got dtype {img.dtype})')
    if img.dtype.kind == 'f':
        img_max = float(img.max()) if img.size else 0.0
        if img_max <= 1.0:
            max_range = 1.0
        elif img_max <= 255.0:
            max_range = 255.0
        else:
            max_range = img_max
            logger.debug(f'float image with max {img_max:g} outside usual ranges - '
                         'normalizing by its own maximum')
        return img.astype(np.float64) / max_range, max_range, img.dtype
    if img.dtype.kind in 'ui':
        info = np.iinfo(img.dtype)
        if img.dtype.kind == 'i' and img.size and img.min() < 0:
            raise ValueError('signed-integer image contains negative samples '
                             f'(min {img.min()}) - shift to unsigned before upscaling')
        return img.astype(np.float64) / info.max, info.max, img.dtype
    raise ValueError(f'unsupported image dtype {img.dtype}')


def denormalize_from_unit_float(img, max_range, out_dtype):
    """Map a [0, 1] float image back to max_range scale and out_dtype.

    The scaling runs in float32 whenever max_range is exactly representable
    (<= 2**24, covering the 8/16-bit integer scales and usual float ranges)
    and in float64 only for wider integer scales such as 32-bit, whose full
    range float32 cannot represent exactly (4294967295 rounds to 2**32,
    which would wrap the brightest samples back to 0 on the final cast).
    All arithmetic is done in place on the converted copy, so peak memory is
    one float32 (or float64) image instead of several stacked copies.
    """
    if float(max_range) <= 2.0**24:
        img = img.astype(np.float32)
        img *= np.float32(max_range)
    else:
        img = img.astype(np.float64) * float(max_range)
    if out_dtype.kind in 'iub':
        info = np.iinfo(out_dtype) if out_dtype.kind in 'iu' else None
        high = info.max if info else 255
        return np.clip(np.rint(img, out=img), 0, high).astype(out_dtype)
    return np.clip(img, 0, max_range).astype(out_dtype, casting='unsafe')


def _finalize_tensor_to_numpy(output, out_dtype, max_range, to_gray=False):
    """Convert a (1, 3, H, W) float tensor in [0, 1] into the final numpy
    image, one row-strip at a time.

    Peaks for the old full-image path were the float32 device copy plus a
    float64 scale copy plus rint/clip copies, several multiples of the whole
    output at once; here each step only ever touches a ~32 MB strip, so a
    CPU run of a high-scale model on a large input no longer spikes several
    gigabytes past the canvas itself. The per-strip math (clamp, BGR->RGB or
    gray, denormalize) is identical to the old full-image version.
    """
    _, _, out_h, out_w = output.shape
    rows_per_strip = max(1, _FINALIZE_STRIP_TARGET_BYTES // (out_w * 3 * output.element_size()))
    if to_gray:
        result = np.empty((out_h, out_w), dtype=out_dtype)
    else:
        result = np.empty((out_h, out_w, 3), dtype=out_dtype)
    for y0 in range(0, out_h, rows_per_strip):
        y1 = min(y0 + rows_per_strip, out_h)
        strip = output[0, :, y0:y1, :].float().clamp_(0, 1).cpu().numpy()
        strip = np.transpose(strip, (1, 2, 0))
        if to_gray:
            strip = _bgr_to_gray(strip)
        else:
            strip = strip[..., [2, 1, 0]]
        result[y0:y1] = denormalize_from_unit_float(strip, max_range, out_dtype)
    return result


def safe_resize(img, dsize, interpolation=cv2.INTER_LANCZOS4):
    """cv2.resize with an upcast guard for dtypes OpenCV cannot resize
    (uint32, int32, float16, float64): those are resized as float32 and cast
    back, so 32/64-bit outputs do not crash on the final --outscale resize.
    """
    if img.dtype in (np.uint8, np.uint16, np.int16, np.float32):
        return cv2.resize(img, dsize, interpolation=interpolation)
    out = cv2.resize(img.astype(np.float32), dsize, interpolation=interpolation)
    return _cast_like(out, img)


def _bgr_to_gray(img):
    """cv2.cvtColor COLOR_BGR2GRAY equivalent that also accepts 64F data
    (OpenCV's color conversions only support 8U/16U/32F, which would crash
    on float64 inputs from 32-bit integer sources)."""
    return img[..., 2] * 0.299 + img[..., 1] * 0.587 + img[..., 0] * 0.114


def _cast_like(img, ref):
    """Cast img back to ref's dtype with integer rounding when ref is integral."""
    if ref.dtype.kind in 'iub':
        info = np.iinfo(ref.dtype) if ref.dtype.kind in 'iu' else None
        high = info.max if info else 255
        return np.clip(np.rint(img), 0, high).astype(ref.dtype)
    return np.clip(img, 0, None).astype(ref.dtype, casting='unsafe')


class RealESRGANer():
    """A helper class for upsampling images with RealESRGAN.

    Args:
        scale (int): Upsampling scale factor used in the networks. It is usually 2 or 4.
            Optional if model_path is given and model=None - the scale will be
            inferred from the checkpoint via universal_loader when possible.
        model_path (str): The path to the pretrained model. It can be urls (will first download it automatically).
        model (nn.Module): The defined network. Default: None.
            If None, model_path is loaded through realesrgan.universal_loader
            (spandrel primary, archs2/ fallback, supports .pth/.ckpt/.pt/.bin/.pkl/
            .safetensors/.npz)
            instead of requiring the caller to pre-construct the right nn.Module.
            Pass a constructed nn.Module here to keep the old explicit-arch behavior.
        arch (str): Optional architecture hint forwarded to universal_loader's
            archs2/ fallback when model=None and spandrel doesn't recognize the
            checkpoint. Ignored if model is not None. Default: None.
        tile (int): As too large images result in the out of GPU memory issue, so this tile option will first crop
            input images into tiles, and then process each of them. Finally, they will be merged into one image.
            0 denotes for do not use tile. Default: 0.
        tile_pad (int): The pad size for each tile, to remove border artifacts. Default: 10.
        use_extra_arches (bool or None): Control the separately installed
            spandrel_extra_arches registry when loading checkpoints via the
            universal loader (non-commercial / restrictively licensed
            architectures). None (default) uses it automatically when the
            package is installed; False guarantees those architectures never
            load; True additionally warns when it is missing.
        pre_pad (int): Pad the input images to avoid border artifacts. Default: 10.
        half (float): Whether to use half precision during inference. Default: False.
        cooperative (bool): Route every tile's forward pass through the
            cooperative JIT/AOT execution engine (realesrgan.exec) instead of
            plain eager torch. This is an explicit OPT-IN - the default stays
            eager and nothing about the pipeline changes silently. Padding,
            tiling, OOM retry, alpha handling, and canvas semantics are all
            owned by this class exactly as before; only the per-tile model
            call is dispatched (JIT when the compiled artifact is warm and
            the shape signature matches, else AOT, else eager) with sampled
            parity verification and classified fallbacks recorded in
            ``cooperative_telemetry``. Requires fp32 (half=False) - the
            validated JIT path is fp32-only and fp16 AOT artifacts are
            converted execution, so a mixed-precision cooperative run is
            refused up front instead of quietly mislabelled. Default: False.
        cooperative_parity_sample (int): Verify every N-th tile against the
            eager shadow forward when cooperative=True (1 = every tile).
            Default: 1.
        cooperative_cache_dir (str): Artifact cache directory for the
            cooperative engine. Default: None uses HG_EXEC_CACHE or
            ~/.cache/hg-esr-net/exec.
    """

    def __init__(self,
                 scale=None,
                 model_path=None,
                 dni_weight=None,
                 model=None,
                 arch=None,
                 tile=0,
                 tile_pad=10,
                 pre_pad=10,
                 half=False,
                 device=None,
                 gpu_id=None,
                 show_tile_progress=True,
                 use_extra_arches=None,
                 onnx_providers=None,
                 onnx_threads=None,
                 onnx_graph_opt=None,
                 cooperative=False,
                 cooperative_parity_sample=1,
                 cooperative_cache_dir=None,
                 resize_filter=None):
        if model_path is None:
            raise ValueError('model_path is required.')
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.mod_scale = None
        self.show_tile_progress = show_tile_progress
        self.half = half
        self.cooperative = bool(cooperative)
        self.cooperative_parity_sample = max(1, int(cooperative_parity_sample))
        self.cooperative_cache_dir = cooperative_cache_dir
        self.cooperative_telemetry = None
        self._cooperative_executor = None
        self.resize_filter = resize_filter

        # initialize device
        # note: `is not None`, not truthiness - gpu_id=0 (the first GPU) must
        # not silently fall through to the plain-'cuda' branch
        if gpu_id is not None:
            self.device = torch.device(
                f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu') if device is None else device
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device is None else device

        # resolve model_path (download if it's a URL) before either load path below
        def _resolve(path):
            if path.startswith(('https://', 'http://')):
                return load_file_from_url(
                    url=path, model_dir=os.path.join(ROOT_DIR, 'weights'), progress=True, file_name=None)
            return path

        if isinstance(model_path, list):
            model_path = [_resolve(p) for p in model_path]
        else:
            model_path = _resolve(model_path)

        if model is not None and not isinstance(model, torch.nn.Module):
            # A flax.linen Module (JAX) or a flax backend adapter - neither is a
            # torch nn.Module, so torch.load/load_state_dict below would be wrong
            # for it; route through the JAX inference path instead. Sets
            # self.model/self.scale and returns early, like the ONNX path.
            from .jax_backend import is_flax_backend_model
            if is_flax_backend_model(model):
                self._init_flax_model(model_path, scale, module=model)
                return
            # not torch and not flax - fall through so the explicit path below
            # fails with its own diagnosis for whatever this model type is

        if model is not None:
            # --- Explicit-arch path (backward compatible with pre-existing callers) ---
            if scale is None:
                raise ValueError('scale must be given when a pre-constructed model is passed.')
            self.scale = scale

            if isinstance(model_path, list):
                # dni
                assert len(model_path) == len(dni_weight), 'model_path and dni_weight should have the save length.'
                loadnet = self.dni(model_path[0], model_path[1], dni_weight)
            else:
                loadnet = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)

            # prefer to use params_ema
            if 'params_ema' in loadnet:
                keyname = 'params_ema'
            elif 'params' in loadnet:
                keyname = 'params'
            else:
                keyname = None  # raw state_dict, no wrapping
            state_dict = loadnet[keyname] if keyname else loadnet
            model.load_state_dict(state_dict, strict=True)
        else:
            # --- Universal loader path (spandrel primary, archs2/ fallback) ---
            from .universal_loader import load_sr_model
            if isinstance(model_path, list):
                # dni against two universally-loaded checkpoints of the same arch
                assert len(model_path) == len(dni_weight), 'model_path and dni_weight should have the save length.'
                model, meta_a = load_sr_model(
                    model_path[0], arch_hint=arch, device='cpu', use_extra_arches=use_extra_arches)
                sd_a = model.state_dict()
                model_b, _ = load_sr_model(
                    model_path[1], arch_hint=arch, device='cpu', use_extra_arches=use_extra_arches)
                sd_b = model_b.state_dict()
                if set(sd_a.keys()) != set(sd_b.keys()):
                    raise ValueError(f'Cannot dni {model_path[0]} and {model_path[1]}: the two checkpoints have '
                                     f'different state_dict keys ({len(sd_a)} vs {len(sd_b)} keys). Both models '
                                     f'must share the exact same architecture for weight interpolation.')
                missing = [k for k in sd_a if k not in sd_b or sd_a[k].shape != sd_b[k].shape]
                if missing:
                    raise ValueError(f'Cannot dni {model_path[0]} and {model_path[1]}: shape mismatch for keys '
                                     f'like {missing[:3]}... The two checkpoints must be the same architecture '
                                     f'with identical layer shapes for weight interpolation.')
                interpolated = {k: dni_weight[0] * v + dni_weight[1] * sd_b[k] for k, v in sd_a.items()}
                model.load_state_dict(interpolated, strict=True)
                meta = meta_a
            else:
                from .tf_backend import is_tensorflow_model
                if is_tensorflow_model(model_path):
                    # Keras/TF checkpoints (.h5 files / SavedModel directories)
                    # run through TensorFlow, not torch - same idea as the ONNX
                    # routing below: keep this class's whole pipeline (padding,
                    # tiling, OOM retry, alpha handling, finalize) and swap only
                    # the forward call. Sets self.model/self.scale and returns
                    # early; torch .eval()/.to()/.half() below would be wrong
                    # for a TF-backed model.
                    self._init_tf_model(model_path, scale, gpu_id)
                    return
                from .universal_loader import detect_checkpoint_format
                if detect_checkpoint_format(model_path) in ('onnx', 'ort'):
                    if self.cooperative:
                        raise ValueError('cooperative=True requires a torch checkpoint: the cooperative JIT/AOT '
                                         'engine compiles torch graphs, while a .onnx/.ort model is already '
                                         'executed by ONNXRuntime directly. Drop --cooperative for ONNX models.')
                    # ONNX is a different runtime (graph + weights, not a torch
                    # state_dict) - keep this whole class's pipeline (padding,
                    # tiling, OOM retry, alpha handling, finalize) and swap only
                    # the forward call for ONNXRuntime. Sets self.model/self.scale
                    # and returns early; torch .eval()/.to()/.half() below would
                    # be wrong for a session-backed model.
                    self._init_onnx_model(
                        model_path,
                        scale,
                        gpu_id,
                        onnx_providers=onnx_providers,
                        onnx_threads=onnx_threads,
                        onnx_graph_opt=onnx_graph_opt)
                    return
                from .jax_backend import is_flax_checkpoint
                if is_flax_checkpoint(model_path):
                    # Flax/JAX checkpoints (.msgpack/.flax files or flax checkpoint
                    # directories) are parameter TREES for a third runtime - keep
                    # this class's whole pipeline (padding, tiling, OOM retry,
                    # alpha handling, finalize) and swap only the forward call,
                    # same idea as the ONNX/TF routing above. Unlike those, there
                    # is NO executable graph inside a Flax checkpoint: a bare
                    # .msgpack/.flax file cannot run without the model's Python
                    # code, so _init_flax_model without a caller-provided module
                    # (model=) fails with a diagnosis pointing at the two load
                    # options instead of importing code from disk on its own
                    # (importing model code = weights_only=False, opt-in only).
                    self._init_flax_model(model_path, scale)
                    return
                model, meta = load_sr_model(model_path, arch_hint=arch, device='cpu', use_extra_arches=use_extra_arches)

            if scale is None:
                if meta.get('scale') is None:
                    backend_name = meta.get('backend')
                    arch_name = meta.get('arch')
                    raise ValueError(f'Could not infer scale from checkpoint (backend={backend_name}, '
                                     f'arch={arch_name}). Pass scale= explicitly.')
                self.scale = meta['scale']
            else:
                self.scale = scale
            self._load_meta = meta  # kept for introspection / logging by callers

        model.eval()
        self.model = model.to(self.device)
        if self.half:
            self.model = self.model.half()
        if self.cooperative and self.half:
            raise ValueError('cooperative=True requires fp32: the validated JIT dispatch is fp32-only and fp16 AOT '
                             'artifacts are converted execution, so cooperative fp16 would run silently slow '
                             'while claiming acceleration. Re-run with half=False.')

    def _init_onnx_model(self, model_path, scale, gpu_id, onnx_providers=None, onnx_threads=None, onnx_graph_opt=None):
        """Route a .onnx checkpoint through ONNXRuntime instead of torch.

        The universal loader (spandrel / archs2) only consumes PyTorch
        state_dicts; .onnx files are graph+weights for a different runtime.
        This path exists precisely so a user-facing ONNX URL no longer
        crashes torch.load with "invalid load key, '\\x08'": the session is
        wrapped in ONNXSRModelAdapter, so the whole RealESRGANer pipeline
        (tile, tile_pad, pre_pad, alpha, finalize) works unchanged, while
        ONNXRuntime owns provider/device selection and the input dtype.
        """
        from .universal_loader import ONNXSRModelAdapter, load_onnx_model

        session_options = {}
        if onnx_threads:
            session_options['intra_op_num_threads'] = int(onnx_threads)
        if onnx_graph_opt:
            session_options['graph_opt'] = onnx_graph_opt
        provider_options = None
        if onnx_providers is not None and gpu_id is not None:
            requested = [onnx_providers] if isinstance(onnx_providers, str) else list(onnx_providers)
            if 'CUDAExecutionProvider' in requested:
                # put device_id exactly where the caller asked for it, aligned per provider
                provider_options = [{
                    'device_id': int(gpu_id)
                } if p == 'CUDAExecutionProvider' else {} for p in requested]

        try:
            session, meta = load_onnx_model(
                model_path,
                providers=onnx_providers,
                session_options=session_options or None,
                provider_options=provider_options)
        except ImportError as e:
            raise ValueError('ONNX models need the onnxruntime package, which is not installed. '
                             'Install it with: pip install onnxruntime (CPU) or onnxruntime-gpu (CUDA). '
                             f'Original import error: {e}') from e

        if scale is None:
            if not meta.get('scale'):
                raise ValueError(f'Could not infer the upscale factor from {model_path} (the ONNX graph uses '
                                 f'dynamic dimensions and the probe run failed). Pass it explicitly with '
                                 f'--scale / scale=. Note: --outscale only controls the final image size.')
            scale = meta['scale']
        self.scale = scale
        # ONNXRuntime picks its own device via providers; self.device stays a
        # torch device only for dtype/canvas bookkeeping inside this class.
        self.device = torch.device('cpu')
        self.half = False  # precision is dictated by the session's declared input type
        self.model = ONNXSRModelAdapter(session, meta)
        self._load_meta = dict(meta, backend='onnxruntime', scale=scale)
        if 'CUDAExecutionProvider' not in meta.get('providers', []) and torch.cuda.is_available():
            logger.warning('[RealESRGANer] torch sees a CUDA device but onnxruntime will run this model '
                           f'on CPU (providers: {meta.get("providers")}). Install onnxruntime-gpu for '
                           'GPU inference of ONNX models.')
        logger.info(f'[RealESRGANer] ONNX model loaded via ONNXRuntime: scale={self.scale}, '
                    f'providers={meta.get("providers")}')

    def _init_tf_model(self, model_path, scale, gpu_id):
        """Route a Keras/TF checkpoint (.h5 file or SavedModel directory)
        through TensorFlow instead of torch.

        Mirrors _init_onnx_model: the TFSRModelAdapter replaces only the
        forward call, so tiling/padding/alpha/finalize behave exactly as for
        torch models. gpu_id is accepted for signature parity but unused -
        the TF runtime owns device placement (tensorflow-cpu runs on CPU;
        full tensorflow picks its own device), and self.device stays a torch
        CPU device only for dtype/canvas bookkeeping inside this class.
        """
        from .tf_backend import load_tf_sr_model

        try:
            wrapper = load_tf_sr_model(model_path)
        except ImportError as e:
            raise ValueError('Keras/TF models need the tensorflow package, which is not installed. '
                             'Install it with: pip install tensorflow-cpu (CPU) or tensorflow (GPU). '
                             f'Original import error: {e}') from e

        meta = wrapper.meta
        if scale is None:
            if not meta.get('scale'):
                raise ValueError(f'Could not infer the upscale factor from {model_path} (a Keras/TF graph does '
                                 f'not expose a trustworthy input/output size pair - the declared shape is the '
                                 f'author\'s sample spec, not a size contract). Pass it explicitly with '
                                 f'--scale / scale=. Note: --outscale only controls the final image size.')
            scale = meta['scale']
        self.scale = scale
        self.device = torch.device('cpu')
        self.half = False  # precision is TF's business; half is a torch flag
        self.model = wrapper
        self._load_meta = dict(meta, backend='tensorflow', scale=scale)
        logger.info(f'[RealESRGANer] TF model loaded via TensorFlow ({meta.get("format")}): '
                    f'scale={self.scale}, input_shape={meta.get("input_shape")}')

    def _init_flax_model(self, model_path, scale, module=None):
        """Route a Flax/JAX checkpoint (.msgpack/.flax file or flax checkpoint
        directory) through flax.linen + jax instead of torch.

        Mirrors _init_onnx_model/_init_tf_model: the FlaxSRModelAdapter
        replaces only the forward call, so tiling/padding/alpha/finalize
        behave exactly as for torch models. Two trust-boundary differences
        from those paths, both documented in realesrgan/jax_backend.py:

          - a Flax checkpoint stores parameter trees only, no executable
            graph - so `module=` (a pre-built flax.linen Module instance,
            the safe path) is REQUIRED here; with module=None this method
            refuses with a diagnosis instead of importing model code from
            disk (that would be weights_only=False, opt-in via
            load_flax_sr_model(module_path=..., class_name=...))
          - scale is REQUIRED: a parameter tree encodes no input/output
            sizes to infer or probe

        JAX owns device selection (default backend), so self.device stays a
        torch CPU device only for dtype/canvas bookkeeping inside this
        class, and self.half is pinned False - the model's precision is
        whatever dtypes its parameters carry, not a torch flag.
        """
        from .jax_backend import FlaxSRModelAdapter, load_flax_sr_model

        if isinstance(model_path, list):
            raise ValueError('dni (a list model_path) is not supported for Flax checkpoints - '
                             'a parameter tree has no shared architecture to interpolate against '
                             'without the model code, and dni cannot verify it here.')

        if scale is None:
            raise ValueError(f'Could not infer the upscale factor from {model_path} (a Flax checkpoint stores '
                             f'parameter trees only - there is no graph to probe and no static shape to read). '
                             f'Pass it explicitly with --scale / scale=. Note: --outscale only controls the '
                             f'final image size.')

        if isinstance(module, FlaxSRModelAdapter):
            # pre-built via load_flax_sr_model (option (a) already imported its
            # code by the caller's explicit request) - params are already loaded
            adapter = module
        elif module is not None:
            # option (b): caller-provided flax.linen Module instance - the safe
            # path; this backend imports no model code from disk
            adapter = load_flax_sr_model(module=module, params_path=model_path)
        else:
            raise ValueError(f'{model_path} is a Flax checkpoint (parameter tree only - no executable graph, '
                             f'unlike ONNX or Keras files). It cannot run without the model\'s Python code; '
                             f'pass EITHER model=<a pre-built flax.linen Module instance> (the safe path) OR '
                             f'load it explicitly with realesrgan.jax_backend.load_flax_sr_model('
                             f'module_path=<.py file defining the Module>, class_name=..., params_path=...) '
                             f'- the latter executes that file\'s code, equivalent to '
                             f'torch.load(..., weights_only=False), and is opt-in by design.')

        adapter.scale = scale
        self.scale = scale
        self.device = torch.device('cpu')
        self.half = False  # precision is fixed by the params' dtypes; half is a torch flag
        self.model = adapter
        self._load_meta = dict(
            backend='flax', scale=scale, arch=type(adapter.module).__name__, module_source=adapter.module_source)
        logger.info(f'[RealESRGANer] Flax model loaded via JAX: scale={self.scale}, '
                    f'module={self._load_meta["arch"]}, source={adapter.module_source}')

    def dni(self, net_a, net_b, dni_weight, key='params', loc='cpu'):
        """Deep network interpolation.

        ``Paper: Deep Network Interpolation for Continuous Imagery Effect Transition``
        """
        try:
            net_a = torch.load(net_a, map_location=torch.device(loc), weights_only=True)
            net_b = torch.load(net_b, map_location=torch.device(loc), weights_only=True)
        except Exception as e:
            logger.warning(f'[dni] weights_only=True load failed ({e}); retrying with '
                           f'weights_only=False. Only do this for checkpoints from a source you '
                           f'trust - full unpickling can execute arbitrary code.')
            net_a = torch.load(  # nosec B614 - deliberate fallback for legacy dni checkpoints, trust is the user's call
                net_a,
                map_location=torch.device(loc),
                weights_only=False)
            net_b = torch.load(  # nosec B614 - deliberate fallback for legacy dni checkpoints, trust is the user's call
                net_b,
                map_location=torch.device(loc),
                weights_only=False)
        for k, v_a in net_a[key].items():
            net_a[key][k] = dni_weight[0] * v_a + dni_weight[1] * net_b[key][k]
        return net_a

    def pre_process(self, img):
        """Pre-process, such as pre-pad and mod pad, so that the images can be divisible
        """
        img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
        self.img = img.unsqueeze(0).to(self.device)
        if self.half:
            self.img = self.img.half()

        # pre_pad
        if self.pre_pad != 0:
            self.img = F.pad(self.img, (0, self.pre_pad, 0, self.pre_pad), 'reflect')
        # mod pad for divisible borders
        if self.scale == 2:
            self.mod_scale = 2
        elif self.scale == 1:
            self.mod_scale = 4
        if self.mod_scale is not None:
            self.mod_pad_h, self.mod_pad_w = 0, 0
            _, _, h, w = self.img.size()
            if (h % self.mod_scale != 0):
                self.mod_pad_h = (self.mod_scale - h % self.mod_scale)
            if (w % self.mod_scale != 0):
                self.mod_pad_w = (self.mod_scale - w % self.mod_scale)
            self.img = F.pad(self.img, (0, self.mod_pad_w, 0, self.mod_pad_h), 'reflect')

    def process(self):
        # model inference
        self.output = self.model(self.img)

    def tile_process(self, out_dtype=None, max_range=1.0, to_gray=False):
        """It will first crop input images to tiles, and then process each tile.
        Finally, all the processed tiles are merged into one images.

        Modified from: https://github.com/ata4/esrgan-launcher

        OOM handling: if a tile is too large for available VRAM, this
        automatically retries that tile at half size (recursively, down to
        a minimum) instead of silently corrupting the output or crashing
        with an unrelated UnboundLocalError on the next line.

        When out_dtype is given, each tile is converted straight to the final
        dtype/color order right after upscaling and pasted into a numpy canvas
        of the output size, and padded borders are cropped here, instead of
        accumulating float32 tiles in a device-resident tensor canvas for a
        full-image finalization later. On CPU this matters because the OOM
        retry above can never fire (the OS kills the process before torch
        sees an exception, so it must be prevented rather than recovered): a
        high-scale model on a large input then peaks at one out_dtype canvas
        plus per-tile temporaries instead of a float32 canvas plus several
        full-output float64 copies. Without out_dtype the original tensor
        canvas behavior is kept for backward compatibility.
        """
        batch, channel, height, width = self.img.shape
        output_height = height * self.scale
        output_width = width * self.scale
        if self.cooperative:
            self.cooperative_telemetry = {
                'tile_paths': [],
                'jit_tiles': 0,
                'aot_tiles': 0,
                'eager_tiles': 0,
                'drift_max': 0.0,
                'parity_verified_tiles': 0,
                'parity_skipped_tiles': 0,
                'error_kinds': [],
                'decisions': 0,
                'tile_latencies': [],
            }

        direct = out_dtype is not None
        if direct:
            if to_gray:
                self.output = np.empty((output_height, output_width), dtype=out_dtype)
            else:
                self.output = np.empty((output_height, output_width, channel), dtype=out_dtype)
        else:
            output_shape = (batch, channel, output_height, output_width)
            # start with black image
            self.output = self.img.new_zeros(output_shape)
        tiles_x = math.ceil(width / self.tile_size)
        tiles_y = math.ceil(height / self.tile_size)

        # loop over all tiles
        for y in range(tiles_y):
            for x in range(tiles_x):
                # extract tile from input image
                ofs_x = x * self.tile_size
                ofs_y = y * self.tile_size
                # input tile area on total image
                input_start_x = ofs_x
                input_end_x = min(ofs_x + self.tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + self.tile_size, height)

                # input tile area on total image with padding
                input_start_x_pad = max(input_start_x - self.tile_pad, 0)
                input_end_x_pad = min(input_end_x + self.tile_pad, width)
                input_start_y_pad = max(input_start_y - self.tile_pad, 0)
                input_end_y_pad = min(input_end_y + self.tile_pad, height)

                # input tile dimensions
                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y
                tile_idx = y * tiles_x + x + 1
                input_tile = self.img[:, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad]

                # upscale tile, with automatic OOM recovery (retry at reduced
                # sub-tile size) instead of silently continuing with no output_tile
                output_tile = self._process_tile_with_oom_retry(input_tile)
                if self.show_tile_progress:
                    print(f'\tTile {tile_idx}/{tiles_x * tiles_y}')
                else:
                    logger.debug(f'Tile {tile_idx}/{tiles_x * tiles_y}')

                # output tile area on total image
                output_start_x = input_start_x * self.scale
                output_end_x = input_end_x * self.scale
                output_start_y = input_start_y * self.scale
                output_end_y = input_end_y * self.scale

                # output tile area without padding
                output_start_x_tile = (input_start_x - input_start_x_pad) * self.scale
                output_end_x_tile = output_start_x_tile + input_tile_width * self.scale
                output_start_y_tile = (input_start_y - input_start_y_pad) * self.scale
                output_end_y_tile = output_start_y_tile + input_tile_height * self.scale

                # put tile into output image
                if direct:
                    self._paste_tile_final(output_tile, output_start_y, output_end_y, output_start_x, output_end_x,
                                           output_start_y_tile, output_end_y_tile, output_start_x_tile,
                                           output_end_x_tile, out_dtype, max_range, to_gray)
                else:
                    self.output[:, :, output_start_y:output_end_y,
                                output_start_x:output_end_x] = output_tile[:, :, output_start_y_tile:output_end_y_tile,
                                                                           output_start_x_tile:output_end_x_tile]

        if direct:
            if self.mod_scale is not None:
                self.output = self.output[0:output_height - self.mod_pad_h * self.scale,
                                          0:output_width - self.mod_pad_w * self.scale]
            if self.pre_pad != 0:
                self.output = self.output[0:self.output.shape[0] - self.pre_pad * self.scale,
                                          0:self.output.shape[1] - self.pre_pad * self.scale]

    def _ensure_cooperative_executor(self):
        """Build the cooperative executor lazily on the first tile (V1.5.9).

        One executor lives for the whole RealESRGANer lifetime so the AOT
        session and the bounded JIT cache stay warm across tiles and across
        enhance() calls; assembly mirrors realesrgan.exec.run_cooperative.
        An atexit hook joins the async JIT warm-up (bounded) so a compile
        still running at interpreter finalization cannot segfault the
        process - measured exit 139 without the join, 0 with it.
        """
        if self._cooperative_executor is not None:
            return self._cooperative_executor
        import atexit

        from .exec.api import ArtifactRegistry, CooperativeExecutor
        from .exec.pipeline import default_cache_dir

        cache_dir = self.cooperative_cache_dir or default_cache_dir()
        registry = ArtifactRegistry(cache_dir=cache_dir)
        self._cooperative_executor = CooperativeExecutor(
            self.model,
            registry,
            cache_dir,
            graph_id=f'tile-{self.model.__class__.__name__}',
            arch_name=self.model.__class__.__name__,
            tile=self.tile_size or 128,
            parity=True,
            parity_sample=self.cooperative_parity_sample)
        atexit.register(self._cooperative_executor.close)
        return self._cooperative_executor

    def _cooperative_forward(self, input_tile):
        """Run one padded tile through the cooperative engine (V1.5.9, Gap S1).

        The engine classifies its own backend failures and falls back to the
        eager forward internally; only an exception that escapes that
        contract is caught here, recorded as an explicit eager fallback, and
        answered with the plain eager forward so the tile pipeline (padding,
        OOM retry, pasting) keeps its semantics unchanged. Every per-tile
        decision lands in ``cooperative_telemetry`` - never swallowed.
        """
        executor = self._ensure_cooperative_executor()
        try:
            output, tile_telemetry = executor.execute_tile(input_tile, dtype_key='fp32', device_class='cpu')
        except Exception as error:
            agg = self.cooperative_telemetry
            if agg is not None:
                agg['tile_paths'].append('eager')
                agg['eager_tiles'] += 1
                agg['error_kinds'].append(f'eager_fallback_after_engine_error: {error}')
            with torch.no_grad():
                return self.model(input_tile)
        agg = self.cooperative_telemetry
        if agg is not None:
            agg['tile_paths'].extend(tile_telemetry.get('tile_paths', []))
            agg['jit_tiles'] += tile_telemetry.get('jit_tiles', 0)
            agg['aot_tiles'] += tile_telemetry.get('aot_tiles', 0)
            agg['eager_tiles'] += tile_telemetry.get('eager_tiles', 0)
            agg['drift_max'] = max(agg['drift_max'], tile_telemetry.get('drift_max', 0.0))
            agg['parity_verified_tiles'] += tile_telemetry.get('parity_verified_tiles', 0)
            agg['parity_skipped_tiles'] += tile_telemetry.get('parity_skipped_tiles', 0)
            agg['error_kinds'].extend(tile_telemetry.get('error_kinds', []))
            agg['decisions'] += len(tile_telemetry.get('decisions', []))
            agg['tile_latencies'].append(tile_telemetry.get('tile_latency'))
        return output

    def _paste_tile_final(self, output_tile, output_start_y, output_end_y, output_start_x, output_end_x,
                          output_start_y_tile, output_end_y_tile, output_start_x_tile, output_end_x_tile, out_dtype,
                          max_range, to_gray):
        """Convert one upscaled tile to the final dtype/color order and paste
        it, cropped to the unpadded region, into the numpy canvas created by
        tile_process(out_dtype=...).
        """
        tile = output_tile[0][:, output_start_y_tile:output_end_y_tile, output_start_x_tile:output_end_x_tile]
        tile = tile.float().clamp_(0, 1).cpu().numpy()
        tile = np.transpose(tile, (1, 2, 0))
        if to_gray:
            tile = _bgr_to_gray(tile)
        else:
            tile = tile[..., [2, 1, 0]]
        tile = denormalize_from_unit_float(tile, max_range, out_dtype)
        self.output[output_start_y:output_end_y, output_start_x:output_end_x] = tile

    def _process_tile_with_oom_retry(self, input_tile, _depth=0):
        """Run the model on one tile. On CUDA OOM, free cached memory and
        retry the SAME tile split into 4 quadrants processed separately,
        halving effective memory pressure per forward pass. Recurses up to
        _MAX_OOM_RETRY_DEPTH times before giving up with a clear error -
        this never silently drops a tile or corrupts the output.
        """
        try:
            if self.cooperative:
                return self._cooperative_forward(input_tile)
            with torch.no_grad():
                return self.model(input_tile)
        except RuntimeError as error:
            is_oom = isinstance(error, torch.cuda.OutOfMemoryError) if hasattr(torch.cuda, 'OutOfMemoryError') \
                else 'out of memory' in str(error).lower()
            if not is_oom:
                raise  # not an OOM - a real bug, don't swallow it into the retry path
            torch.cuda.empty_cache()
            if _depth >= self._MAX_OOM_RETRY_DEPTH:
                raise RuntimeError(f'CUDA out of memory after {_depth} automatic retries at reduced sub-tile '
                                   f'size. This tile still does not fit in available VRAM even at the smallest '
                                   f'retry size. Reduce --tile further, use --fp32 off (fp16) if not already, '
                                   f'or use a GPU/runtime with more VRAM. Original error: {error}') from error

            _, _, h, w = input_tile.shape
            if h <= 32 or w <= 32:
                # Too small to usefully quarter further - fail clearly rather
                # than loop toward a degenerate 0-size tensor.
                raise RuntimeError(f'CUDA out of memory on a tile already reduced to {h}x{w} pixels - cannot '
                                   f'reduce further. This model/precision combination does not fit in available '
                                   f'VRAM even at minimal tile size. Original error: {error}') from error

            logger.warning(f'[tile_process] CUDA OOM on a {h}x{w} tile (retry {_depth + 1}/'
                           f'{self._MAX_OOM_RETRY_DEPTH}) - splitting into quadrants and retrying. '
                           f'This will be slower for this tile; consider lowering --tile to avoid '
                           f'triggering this automatically next time.')
            mid_h, mid_w = h // 2, w // 2
            quadrants_in = [
                input_tile[:, :, :mid_h, :mid_w],
                input_tile[:, :, :mid_h, mid_w:],
                input_tile[:, :, mid_h:, :mid_w],
                input_tile[:, :, mid_h:, mid_w:],
            ]
            quadrants_out = [self._process_tile_with_oom_retry(q, _depth=_depth + 1) for q in quadrants_in]
            top = torch.cat([quadrants_out[0], quadrants_out[1]], dim=3)
            bottom = torch.cat([quadrants_out[2], quadrants_out[3]], dim=3)
            return torch.cat([top, bottom], dim=2)

    _MAX_OOM_RETRY_DEPTH = 3

    def post_process(self):
        # remove extra pad
        if self.mod_scale is not None:
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0:h - self.mod_pad_h * self.scale, 0:w - self.mod_pad_w * self.scale]
        # remove prepad
        if self.pre_pad != 0:
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0:h - self.pre_pad * self.scale, 0:w - self.pre_pad * self.scale]
        return self.output

    @torch.no_grad()
    def enhance(self, img, outscale=None, alpha_upsampler='realesrgan'):
        h_input, w_input = img.shape[0:2]
        # img: numpy
        img, max_range, out_dtype = normalize_to_unit_float(img)
        if len(img.shape) == 2:  # gray image
            img_mode = 'L'
            img = np.repeat(img[..., None], 3, axis=2)
        elif img.shape[2] == 4:  # RGBA image with alpha channel
            img_mode = 'RGBA'
            alpha = img[:, :, 3]
            img = img[:, :, 0:3]
            img = img[:, :, [2, 1, 0]]
            if alpha_upsampler == 'realesrgan':
                alpha = np.repeat(alpha[..., None], 3, axis=2)
        else:
            img_mode = 'RGB'
            img = img[:, :, [2, 1, 0]]

        # ------------------- process image (without the alpha channel) ------------------- #
        to_gray = img_mode == 'L'
        if self.device.type == 'cpu' and self.tile_size == 0:
            estimated = h_input * self.scale * w_input * self.scale * 3 * out_dtype.itemsize
            if estimated > _CPU_NO_TILE_WARN_BYTES:
                logger.warning(f'[enhance] CPU run without tiling will allocate a ~{estimated / 2 ** 30:.1f} GB '
                               f'output canvas plus full-image processing copies - pass --tile (e.g. 256) to '
                               f'bound the per-tile memory, or the OS may kill the process before any Python '
                               f'OOM handler can run.')
        self.pre_process(img)
        if self.tile_size > 0:
            self.tile_process(out_dtype=out_dtype, max_range=max_range, to_gray=to_gray)
            output_img = self.output
        else:
            self.process()
            output_img = _finalize_tensor_to_numpy(self.post_process(), out_dtype, max_range, to_gray=to_gray)

        # ------------------- process the alpha channel if necessary ------------------- #
        if img_mode == 'RGBA':
            if alpha_upsampler == 'realesrgan':
                self.pre_process(alpha)
                if self.tile_size > 0:
                    self.tile_process(out_dtype=out_dtype, max_range=max_range, to_gray=True)
                    output_alpha = self.output
                else:
                    self.process()
                    output_alpha = _finalize_tensor_to_numpy(self.post_process(), out_dtype, max_range, to_gray=True)
            else:  # use the cv2 resize for alpha channel
                h, w = alpha.shape[0:2]
                output_alpha = cv2.resize(alpha, (w * self.scale, h * self.scale), interpolation=cv2.INTER_LINEAR)

            # merge the alpha channel
            output_img = np.concatenate([output_img, output_alpha[..., None]], axis=2)

        # ------------------------------ return ------------------------------ #
        output = output_img

        if outscale is not None and outscale != float(self.scale):
            dsize = (int(w_input * outscale), int(h_input * outscale))
            if self.resize_filter == 'smart':
                # section 8.1.4 resolver: auto-select the reconstruction filter
                # from the scale direction + optional noise advisory (auditable
                # via filter_resolver.explain())
                from .filter_resolver import resolve_and_resize
                output = resolve_and_resize(output, dsize[1], dsize[0], purpose='general')
            elif self.resize_filter:
                # section 8.1.1 reconstruction filters - the explicit-scale
                # accounting lives here: the model's native output is resized
                # to the requested final size with the chosen kernel
                from .jax_math import resize as math_resize
                output = math_resize(output, (dsize[1], dsize[0]), method=self.resize_filter)
            else:
                output = safe_resize(output, dsize)

        # Free cached (but no-longer-referenced) CUDA memory between calls to
        # enhance(). This does NOT reduce peak memory during a single image's
        # tile processing (that's handled by _process_tile_with_oom_retry
        # above) - it prevents fragmentation from accumulating across many
        # enhance() calls in one process (e.g. batch-processing a folder of
        # images), which otherwise can make a later image OOM at a tile size
        # that worked fine for earlier images in the same run.
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

        return output, img_mode


class PrefetchReader(threading.Thread):
    """Prefetch images.

    Args:
        img_list (list[str]): A image list of image paths to be read.
        num_prefetch_queue (int): Number of prefetch queue.
    """

    def __init__(self, img_list, num_prefetch_queue):
        super().__init__()
        self.que = queue.Queue(num_prefetch_queue)
        self.img_list = img_list

    def run(self):
        for img_path in self.img_list:
            img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            self.que.put(img)

        self.que.put(None)

    def __next__(self):
        next_item = self.que.get()
        if next_item is None:
            raise StopIteration
        return next_item

    def __iter__(self):
        return self


class IOConsumer(threading.Thread):

    def __init__(self, opt, que, qid):
        super().__init__()
        self._queue = que
        self.qid = qid
        self.opt = opt

    def run(self):
        while True:
            msg = self._queue.get()
            if isinstance(msg, str) and msg == 'quit':
                break

            output = msg['output']
            save_path = msg['save_path']
            cv2.imwrite(save_path, output)
        logger.debug(f'IO worker {self.qid} is done.')
