import argparse
import cv2
import glob
import logging
import os
import time

try:
    import numpy as np
except ImportError:
    np = None

from realesrgan import RealESRGANer
from realesrgan.io_safe import save_image_atomic, write_json_atomic
from realesrgan.telemetry import StageTimer, log_preflight, log_summary
from realesrgan.utils import normalize_to_unit_float, safe_resize
from realesrgan.version import __version__

# Built-in official model registry - kept ONLY for the convenience -n flag
# (download-by-name for the original 6 official checkpoints). Any other
# model, from OpenModelDB/HuggingFace/anywhere, is loaded via --model_path
# through the universal loader (spandrel primary, archs2/ fallback) and
# does NOT need an entry here.
_OFFICIAL_MODELS = {
    'RealESRGAN_x4plus': (4, ['https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth']),
    'RealESRNet_x4plus': (4, ['https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth']),
    'RealESRGAN_x4plus_anime_6B':
    (4, ['https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth']),
    'RealESRGAN_x2plus': (2, ['https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth']),
    'realesr-animevideov3':
    (4, ['https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth']),
    'realesr-general-x4v3': (4, [
        'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth',
        'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth',
    ]),
}


def _read_image(path):
    """Read an image with cv2, correcting color modes cv2 mishandles.

    cv2 decodes CMYK files as raw 4-channel data without converting to RGB,
    so a CMYK JPEG/TIFF upscaled and saved as-is comes out with inverted,
    swapped colors. For those files only, Pillow is used to convert CMYK ->
    RGB first. Palette (P), grayscale+alpha (LA), bilevel (1), 16-bit gray
    (I;16) and float (F) files are all decoded correctly by cv2 itself and
    keep the cv2 path (preserving native dtypes). Formats OpenCV ships no
    codec for (TGA is the proven case - cv2.imread returns None) fall
    through to Pillow via _read_image_pillow(). Returns None when neither
    reader can decode the file.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return _read_image_pillow(path)
    try:
        from PIL import Image

        with Image.open(path) as pil_img:
            mode = pil_img.mode
    except Exception:
        return img
    if mode != 'CMYK':
        return img
    with Image.open(path) as pil_img:
        rgb = np.asarray(pil_img.convert('RGB'))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _read_image_pillow(path):
    """Decode with Pillow when OpenCV has no codec for the format.

    Only reached after cv2.imread returns None - OpenCV builds ship without
    a TGA codec, so a TGA file is the proven case. Palette (P) images are
    flattened to RGBA when the palette carries transparency and to RGB
    otherwise, bilevel (1) becomes L and CMYK becomes RGB; every other mode
    keeps its native dtype (L, LA, I;16, I, F, RGB, RGBA). 3-channel data
    is reordered RGB -> BGR and 4-channel RGBA -> BGRA so the pipeline sees
    the same channel order the cv2 decoders produce. Returns None when
    Pillow cannot decode the file either (e.g. EXR - no codec on either
    side without an extra dependency).
    """
    try:
        from PIL import Image

        with Image.open(path) as pil_img:
            mode = pil_img.mode
            if mode == 'P':
                pil_img = pil_img.convert('RGBA' if 'transparency' in pil_img.info else 'RGB')
            elif mode == '1':
                pil_img = pil_img.convert('L')
            elif mode == 'CMYK':
                pil_img = pil_img.convert('RGB')
            arr = np.asarray(pil_img)
    except Exception:
        return None
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, [2, 1, 0, 3]]
    elif arr.ndim == 3 and arr.shape[2] == 3:
        arr = arr[:, :, [2, 1, 0]]
    return arr


def _composite_over_white(img):
    """Flatten a 2/4-channel image over white, keeping every other layout.

    Alpha is applied in the normalized [0, 1] domain (img * alpha +
    (1 - alpha) * white) so 16-bit and float alpha stay proportional to
    the sample values. 2D grayscale and 3-channel BGR pass through
    unchanged; the result is always 3-channel. Expects a normalized float
    image and returns one.
    """
    if img.ndim == 2:
        return img[:, :, None]
    if img.shape[2] == 2:
        return img[:, :, :1] * img[:, :, 1:2] + (1.0 - img[:, :, 1:2])
    if img.shape[2] == 4:
        return img[:, :, :3] * img[:, :, 3:4] + (1.0 - img[:, :, 3:4])
    return img


def _to_uint8_bgr(img):
    """Convert any supported dtype/color layout to 8-bit BGR.

    GFPGAN (and the side-by-side comparison writer) assume 8-bit BGR with
    3 channels: 16-bit or float inputs would overflow or crash its cv2
    code paths, and an alpha channel is not carried through face
    restoration. Values are rescaled through normalize_to_unit_float()
    (so 16-bit and float images keep their brightness) and then scaled
    straight to the 8-bit range in the normalized domain - rescaling via
    denormalize_from_unit_float() would map back to the input's own scale
    and clip, not to 255. Alpha (LA/RGBA) is composited over white before
    it is dropped.
    """
    norm, _, _ = normalize_to_unit_float(img)
    norm = _composite_over_white(norm)
    img = np.clip(np.rint(norm * 255.0), 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = img[:, :, None]
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    return img


def _compare_image(original, upscaled):
    """Build a side-by-side before/after image for human comparison.

    The original is resized to the upscaled height with safe_resize()
    (aspect ratio preserved), both sides are converted to 8-bit BGR with
    _to_uint8_bgr() (alpha composited over white, 16-bit/float rescaled),
    and the two are stacked horizontally with a white separator column so
    viewers can zoom the same detail on both sides. Returns a uint8
    3-channel array of shape (upscaled_height, original_width + 3 +
    upscaled_width, 3).
    """
    before = _to_uint8_bgr(original)
    after = _to_uint8_bgr(upscaled)
    new_w = max(1, int(round(before.shape[1] * after.shape[0] / before.shape[0])))
    before = safe_resize(before, (new_w, after.shape[0]))
    separator = np.full((after.shape[0], 3, 3), 255, dtype=np.uint8)
    return np.concatenate([before, separator, after], axis=1)


def _save_image(save_path, output, jpg_quality=None, webp_quality=None):
    """Save with cv2, falling back to Pillow for dtypes/formats it cannot write.

    The encoding lives in realesrgan.io_safe._encode_image (single source of
    truth shared with the transactional writer): cv2.imwrite silently returns
    False for combinations it does not support (e.g. 32-bit int or 64-bit
    float data in a PNG) and raises for formats the build has no writer codec
    for (TGA in the same builds that cannot read it), so Pillow takes over -
    casting 64-bit float to 32-bit float (PIL mode F) and 32-bit unsigned to
    32-bit signed (PIL mode I) when the target format demands it. jpg_quality
    (JPEG) and webp_quality (WebP) are forwarded to whichever writer handles
    the file; None keeps each writer's default. Returns False when neither
    writer can save. This writes the final path directly (legacy behavior for
    callers like cog_predict.py); the inference loop itself saves through
    save_image_atomic() so partial outputs are never published.
    """
    from realesrgan.io_safe import _encode_image

    return _encode_image(save_path, output, jpg_quality, webp_quality)


def classify_runtime_error(error):
    """Classify a RuntimeError caught around the inference call (ROADMAP 16.4).

    torch.cuda.OutOfMemoryError (a RuntimeError subclass) and messages naming
    the allocation failure both map to 'CUDA OOM'; everything else maps to
    'runtime error: <first line>' - a short, greppable reason for the record.
    """
    import torch

    if isinstance(error, torch.cuda.OutOfMemoryError):
        return 'CUDA OOM'
    text = str(error).strip()
    if 'out of memory' in text.lower():
        return 'CUDA OOM'
    first_line = text.splitlines()[0] if text else '<empty error message>'
    return f'runtime error: {first_line}'


def _apply_exif_orientation(img, path):
    """Rotate img into the EXIF display orientation when the file asks for it.

    cv2.imread returns raw pixel order and ignores the EXIF Orientation tag,
    so a phone photo shot in portrait (Orientation=6) is upscaled and saved
    sideways even though every viewer shows it upright. Only the tag is read
    through Pillow (lazy, header-only); the pixel data stays the numpy array
    from cv2.imread, preserving 16-bit depth and channel order. Returns
    (img, rotated).
    """
    try:
        from PIL import Image

        with Image.open(path) as pil_img:
            orientation = pil_img.getexif().get(274, 1)
    except Exception:
        return img, False
    if orientation == 2:
        return cv2.flip(img, 1), True
    if orientation == 3:
        return cv2.rotate(img, cv2.ROTATE_180), True
    if orientation == 4:
        return cv2.flip(img, 0), True
    if orientation == 5:
        return cv2.transpose(img), True
    if orientation == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), True
    if orientation == 7:
        return cv2.flip(cv2.transpose(img), -1), True
    if orientation == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), True
    return img, False


def main():
    """Inference demo for Real-ESRGAN - universal architecture edition.

    Three ways to pick a model:
      -n / --model_name   : one of the 6 official checkpoints (auto-downloaded)
      --model_path         : ANY local .pth/.ckpt/.pt/.safetensors file, from
                              OpenModelDB, HuggingFace, or your own training.
                              Architecture is auto-detected (spandrel, then
                              the archs2/ fallback). Use --arch to hint/force
                              it if auto-detection is ambiguous.
      --model_url           : download a model from a link (Google Drive share
                              links are auto-converted to direct downloads),
                              cached locally, then handled the same as --model_path.
      --no_extra_arches     : guarantee the spandrel_extra_arches registry
                              (non-commercial / restrictively licensed
                              architectures) never activates this run, even
                              if the package is installed.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', type=str, default='inputs', help='Input image or folder')
    parser.add_argument(
        '-n',
        '--model_name',
        type=str,
        default=None,
        help=('Official model name (auto-downloaded): ' + ' | '.join(_OFFICIAL_MODELS.keys()) +
              '. Ignored if --model_path is given.'))
    parser.add_argument('-o', '--output', type=str, default='results', help='Output folder')
    parser.add_argument(
        '-dn',
        '--denoise_strength',
        type=float,
        default=0.5,
        help=('Denoise strength. 0 for weak denoise (keep noise), 1 for strong denoise ability. '
              'Only used for the realesr-general-x4v3 model'))
    parser.add_argument('-s', '--outscale', type=float, default=4, help='The final upsampling scale of the image')
    parser.add_argument(
        '--model_path',
        type=str,
        default=None,
        help=('Path to ANY local model checkpoint (.pth / .ckpt / .pt / .safetensors) - '
              'e.g. a model downloaded from OpenModelDB or HuggingFace. Architecture is '
              'auto-detected. Overrides --model_name if both are given.'))
    parser.add_argument(
        '--model_url',
        '--dfl',
        '-dfl',
        dest='model_url',
        type=str,
        default=None,
        help=('Download a model from a URL instead of pointing at a local file. Accepts '
              'direct download links (GitHub releases, HuggingFace resolve/ URLs) as well '
              'as share links that are auto-converted: Google Drive '
              '(drive.google.com/file/d/<ID>/view...), HuggingFace blob pages, CivitAI '
              'model pages (honors ?modelVersionId=), GitHub/GitLab blob pages, OneDrive '
              '/ SharePoint / 1drv.ms shares, and MediaFire file pages. Downloads are '
              'cached under weights/from_url/ so re-running with the same URL reuses the '
              'cached file. Overrides --model_path and --model_name if given. --dfl is a '
              'short alias for this flag.'))
    parser.add_argument(
        '--arch',
        type=str,
        default=None,
        help=('Optional architecture hint/override, used only if --model_path is given AND '
              'spandrel cannot auto-detect the architecture (falls back to the archs2/ '
              'registry: rrdbnet | srvgg_compact | realcugan | carn | msrn | edsr | mdsr | srcnn | fsrcnn | espcn | '
              'vdsr | drrn | lapsrn | rdn | ddbpn | ecbsr | srfbn | metasr | rfdn | imdn | wdsr | drln). Run with '
              '--list_archs to see '
              'all archs2/ fallback names. For the 25+ architectures spandrel supports '
              'natively (SPAN, OmniSR, SAFMN, HAT, DAT, SwinIR, etc.), this is not needed - '
              'spandrel detects them automatically.'))
    parser.add_argument(
        '--scale',
        type=int,
        default=None,
        help=('Network upsampling scale (2, 3, 4...). Usually auto-detected from the checkpoint '
              'when using --model_path; only needed if detection fails.'))
    parser.add_argument(
        '--list_archs',
        action='store_true',
        help='List architecture names known to the archs2/ fallback registry and exit.')
    parser.add_argument(
        '--no_extra_arches',
        action='store_true',
        help=('Guarantee the spandrel_extra_arches registry (architectures under non-commercial '
              '/ restrictive licenses) never activates this run, even if the package is '
              'installed. By default the universal loader simply uses it when it finds it '
              'installed - see the licensing notes in ATTRIBUTIONS.md.'))
    parser.add_argument('--suffix', type=str, default='out', help='Suffix of the restored image')
    parser.add_argument('-t', '--tile', type=int, default=0, help='Tile size, 0 for no tile during testing')
    parser.add_argument('--tile_pad', type=int, default=10, help='Tile padding')
    parser.add_argument('--pre_pad', type=int, default=0, help='Pre padding size at each border')
    parser.add_argument(
        '--face_enhance',
        action='store_true',
        help=('Use GFPGAN to enhance faces. The input is converted to 8-bit BGR first '
              '(16-bit/float rescaled, alpha composited over white). Requires the '
              'gfpgan and facexlib packages.'))
    parser.add_argument(
        '--fp32', action='store_true', help='Use fp32 precision during inference. Default: fp16 (half precision).')
    parser.add_argument(
        '--alpha_upsampler',
        type=str,
        default='realesrgan',
        help='The upsampler for the alpha channels. Options: realesrgan | bicubic')
    parser.add_argument(
        '--ext',
        type=str,
        default='auto',
        help='Image extension. Options: auto | jpg | png, auto means using the same extension as inputs')
    parser.add_argument(
        '--jpg_quality',
        type=int,
        default=None,
        help='JPEG quality 1-100 for .jpg/.jpeg outputs. Default: the writer default (95).')
    parser.add_argument(
        '--webp_quality',
        type=int,
        default=None,
        help=('WebP quality 1-100 for .webp outputs; values above 100 mean lossless. '
              'Default: the writer default (101, lossless).'))
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Also save a side-by-side before/after comparison image (<name>_compare.png) per input.')
    parser.add_argument(
        '-g', '--gpu-id', type=int, default=None, help='gpu device to use (default=None) can be 0,1,2 for multi-gpu')
    parser.add_argument(
        '--log_level',
        type=str,
        default='info',
        choices=['debug', 'info', 'warning', 'error'],
        help=('Logging verbosity for internal diagnostics (arch detection scores, OOM retry '
              'attempts, cache hits/misses, backend selection, etc). Default: info.'))
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Shortcut for --log_level debug - show every internal decision, useful for troubleshooting.')
    parser.add_argument(
        '--model_info',
        type=str,
        default=None,
        metavar='MODEL',
        help=('Inspect a checkpoint through the universal loader and exit - prints the backend, '
              'auto-detected architecture, upsampling scale and parameter count without running '
              'inference. Accepts a local path or a URL (cached like --model_url).'))

    parser.add_argument(
        '--run_manifest',
        type=str,
        default=None,
        metavar='PATH',
        help=('Write a JSON run manifest to PATH after the batch finishes: run-level counts '
              '(completed / skipped / failed / unresolved) plus one processing record per input '
              '(status, reason, output path, output dimensions, per-image seconds). Written '
              'atomically; a manifest write failure only logs a warning (ROADMAP 16.5).'))

    args = parser.parse_args()

    from realesrgan.logging_setup import setup_logging
    setup_logging(level=args.log_level, verbose=args.verbose)
    logger = logging.getLogger('realesrgan.cli')

    if args.list_archs:
        from realesrgan.universal_loader import spandrel_arch_names

        spandrel_names = spandrel_arch_names(use_extra_arches=False if args.no_extra_arches else None)
        if spandrel_names:
            print(f'spandrel primary backend - {len(spandrel_names)} architectures '
                  '(auto-detected from the checkpoint, tried first):')
            for name in spandrel_names:
                print(f'  - {name}')
        else:
            print('spandrel is not installed - only the archs2/ fallback registry is available. '
                  'pip install spandrel to unlock its full architecture registry.')
        print()
        from realesrgan.archs2 import carn_arch  # noqa: F401
        from realesrgan.archs2 import ddbpn_arch  # noqa: F401
        from realesrgan.archs2 import drln_arch  # noqa: F401
        from realesrgan.archs2 import drrn_arch  # noqa: F401
        from realesrgan.archs2 import ecbsr_arch  # noqa: F401
        from realesrgan.archs2 import edsr_arch  # noqa: F401
        from realesrgan.archs2 import espcn_arch  # noqa: F401
        from realesrgan.archs2 import fsrcnn_arch  # noqa: F401
        from realesrgan.archs2 import imdn_arch  # noqa: F401
        from realesrgan.archs2 import lapsrn_arch  # noqa: F401
        from realesrgan.archs2 import mdsr_arch  # noqa: F401
        from realesrgan.archs2 import metasr_arch  # noqa: F401
        from realesrgan.archs2 import msrn_arch  # noqa: F401
        from realesrgan.archs2 import rdn_arch  # noqa: F401
        from realesrgan.archs2 import realcugan_arch  # noqa: F401
        from realesrgan.archs2 import rfdn_arch  # noqa: F401
        from realesrgan.archs2 import rrdbnet_arch  # noqa: F401
        from realesrgan.archs2 import srcnn_arch  # noqa: F401
        from realesrgan.archs2 import srfbn_arch  # noqa: F401
        from realesrgan.archs2 import srvgg_arch  # noqa: F401
        from realesrgan.archs2 import vdsr_arch  # noqa: F401
        from realesrgan.archs2 import wdsr_arch  # noqa: F401
        from realesrgan.archs2.registry import ARCH2_REGISTRY
        print('archs2/ fallback registry (used only when spandrel does not recognize a checkpoint):')
        for name in ARCH2_REGISTRY.names():
            print(f'  - {name}')
        return

    if args.model_info is not None:
        from realesrgan.universal_loader import detect_checkpoint_format, load_sr_model

        source = args.model_info
        if source.startswith(('http://', 'https://')):
            from realesrgan.model_url import resolve_model_url

            source = resolve_model_url(source, os.path.dirname(os.path.abspath(__file__)))
        if detect_checkpoint_format(source) == 'onnx':
            # .onnx files are not torch state_dicts - report the ONNXRuntime
            # view instead of failing the torch loader with a pickle error.
            from realesrgan.universal_loader import load_onnx_model
            try:
                session, meta = load_onnx_model(source)
            except ImportError as e:
                print('onnxruntime is not installed - ONNX models cannot be inspected or run. '
                      'Install it with: pip install onnxruntime (CPU) or onnxruntime-gpu (CUDA).')
                raise SystemExit(1)
            except ValueError as e:
                print(f'ONNX model rejected: {e}')
                raise SystemExit(1)
            print(f'file: {args.model_info}')
            print(f'backend: {meta["backend"]}')
            print('arch: ONNX (graph+weights, not a torch state_dict)')
            print(f'input: {meta["input_name"]} shape={meta["input_shape"]}')
            print(f'scale: {meta["scale"] if meta["scale"] else "unknown (pass --scale at inference)"}')
            print(f'providers: {", ".join(meta["providers"])}')
            return
        model, meta = load_sr_model(
            source, args.arch, device='cpu', use_extra_arches=False if args.no_extra_arches else None)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'file: {args.model_info}')
        print(f'backend: {meta["backend"]}')
        print(f'arch: {meta["arch"]}')
        print(f'scale: {meta["scale"]}')
        print(f'parameters: {n_params:,}')
        return

    dni_weight = None

    # --- Determine model_path + scale ---
    if args.model_url is not None:
        # URL path (--model_url or its short alias --dfl): download (or reuse a
        # cached download of) any model checkpoint from a link, then hand off to
        # the same universal-loader flow as --model_path.
        from realesrgan.model_url import ModelURLError, resolve_model_url
        ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
        logger.info(f'Resolving --model_url: {args.model_url}')
        try:
            model_path = resolve_model_url(args.model_url, ROOT_DIR)
        except ModelURLError as e:
            logger.error(f'--model_url error: {e}')
            raise SystemExit(1)
        netscale = args.scale
        model = None
    elif args.model_path is not None:
        # Universal path: any checkpoint, any of the 25+ archs (spandrel) or
        # the archs2/ fallback. RealESRGANer(model=None, ...) triggers
        # universal_loader internally.
        model_path = args.model_path
        netscale = args.scale  # may be None -> inferred by universal_loader from the checkpoint
        model = None
    else:
        # Official-name path (backward compatible with the original script)
        model_name = (args.model_name or 'RealESRGAN_x4plus').split('.')[0]
        if model_name not in _OFFICIAL_MODELS:
            raise ValueError(f'Unknown --model_name "{model_name}" and no --model_path given. '
                             f'Official names: {", ".join(_OFFICIAL_MODELS.keys())}. '
                             f'For any other model (OpenModelDB/HuggingFace/custom), use --model_path instead.')
        netscale, file_url = _OFFICIAL_MODELS[model_name]
        model_path = os.path.join('weights', model_name + '.pth')
        if not os.path.isfile(model_path):
            from realesrgan.utils import load_file_from_url
            ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
            logger.info(f'Downloading official model "{model_name}"...')
            for url in file_url:
                model_path = load_file_from_url(
                    url=url, model_dir=os.path.join(ROOT_DIR, 'weights'), progress=True, file_name=None)

        if model_name == 'realesr-general-x4v3' and args.denoise_strength != 1:
            wdn_model_path = model_path.replace('realesr-general-x4v3', 'realesr-general-wdn-x4v3')
            model_path = [model_path, wdn_model_path]
            dni_weight = [args.denoise_strength, 1 - args.denoise_strength]

        # official names still resolve to a concrete arch via universal_loader too
        # (model=None), so we don't need to hand-construct RRDBNet/SRVGGNetCompact here.
        model = None

    # restorer
    logger.debug(f'Building RealESRGANer: model_path={model_path}, scale={netscale}, arch={args.arch}, '
                 f'tile={args.tile}, tile_pad={args.tile_pad}, pre_pad={args.pre_pad}, fp32={args.fp32}')
    # stage telemetry accumulates across the whole batch (ROADMAP 16.2)
    run_started = time.strftime('%Y-%m-%dT%H:%M:%S')
    timer = StageTimer(logger)
    with timer.stage('load'):
        upsampler = RealESRGANer(
            scale=netscale,
            model_path=model_path,
            dni_weight=dni_weight,
            model=model,
            arch=args.arch,
            tile=args.tile,
            tile_pad=args.tile_pad,
            pre_pad=args.pre_pad,
            half=not args.fp32,
            gpu_id=args.gpu_id,
            show_tile_progress=(args.log_level != 'debug' and not args.verbose),
            use_extra_arches=False if args.no_extra_arches else None)

    if hasattr(upsampler, '_load_meta'):
        m = upsampler._load_meta
        m_backend = m['backend']
        m_arch = m['arch']
        precision = 'fp32' if args.fp32 else 'fp16'
        logger.info(f'Loaded model - backend: {m_backend}, arch: {m_arch}, scale: {upsampler.scale}, '
                    f'precision: {precision}')

    if args.face_enhance:  # Use GFPGAN for face enhancement
        try:
            from gfpgan import GFPGANer
        except ImportError:
            logger.error('--face_enhance requires the gfpgan package, which is not installed. '
                         'Install it with: pip install gfpgan facexlib (both were removed from '
                         'requirements.txt because only the face-enhance demo path needs them).')
            raise SystemExit(1)
        logger.info('Loading GFPGAN for --face_enhance...')
        face_enhancer = GFPGANer(
            model_path='https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth',
            upscale=args.outscale,
            arch='clean',
            channel_multiplier=2,
            bg_upsampler=upsampler)
    os.makedirs(args.output, exist_ok=True)

    if os.path.isfile(args.input):
        paths = [args.input]
    else:
        paths = sorted(glob.glob(os.path.join(args.input, '*')))
    logger.info(f'Found {len(paths)} file(s) to process in {args.input}')

    n_ok, n_skipped, n_failed = 0, 0, 0
    records = []  # per-input processing records for --run_manifest (ROADMAP 16.5)
    for idx, path in enumerate(paths):
        imgname, extension = os.path.splitext(os.path.basename(path))
        print(f'Testing {idx} {imgname}')
        record = {
            'input': path, 'status': None, 'reason': None, 'output': None,
            'width': None, 'height': None, 'channels': None,
            'seconds': None, 'exif_rotated': False,
        }

        img = _read_image(path)
        if img is None:
            logger.warning(f'Skipping {os.path.basename(path)}: not readable as an image by OpenCV '
                           f'or Pillow (not an image file, or a format with no codec - e.g. video '
                           f'files, some RAW formats, EXR, corrupted files).')
            n_skipped += 1
            record.update(status='skipped', reason='not readable as an image')
            records.append(record)
            continue
        img, exif_rotated = _apply_exif_orientation(img, path)
        record['exif_rotated'] = bool(exif_rotated)
        if exif_rotated:
            logger.info(f'{imgname}: applied EXIF orientation - pixels were stored rotated, '
                        'output will match how viewers display the image')
        if idx == 0:
            # advisory workload estimate once per run (ROADMAP 16.1); per-image
            # stage timings stay at DEBUG level and roll up in the final summary
            log_preflight(img, upsampler.scale, args.tile, logger)
        if len(img.shape) == 3 and img.shape[2] == 4:
            img_mode = 'RGBA'
        else:
            img_mode = None
        if np is not None and img.dtype == np.uint16:
            logger.debug(f'{imgname}: 16-bit input image')

        if args.face_enhance and (img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3):
            logger.info(f'{imgname}: GFPGAN expects 8-bit BGR - converting from '
                        f'{img.dtype}{img.shape} (alpha composited over white if present)')
        try:
            if args.face_enhance:
                infer_start = time.perf_counter()
                _, _, output = face_enhancer.enhance(
                    _to_uint8_bgr(img), has_aligned=False, only_center_face=False, paste_back=True)
                record['seconds'] = time.perf_counter() - infer_start
            else:
                infer_start = time.perf_counter()
                with timer.stage('infer'):
                    output, _ = upsampler.enhance(img, outscale=args.outscale)
                record['seconds'] = time.perf_counter() - infer_start
        except RuntimeError as error:
            reason = classify_runtime_error(error)
            logger.error(f'{imgname}: {error}')
            logger.error('If you encounter CUDA out of memory, try to set --tile with a smaller number.')
            n_failed += 1
            record.update(status='failed', reason=reason)
            records.append(record)
        else:
            if args.ext == 'auto':
                extension = extension[1:]
            else:
                extension = args.ext
            if img_mode == 'RGBA':  # RGBA images should be saved in png format
                extension = 'png'
            if args.suffix == '':
                save_path = os.path.join(args.output, f'{imgname}.{extension}')
            else:
                save_path = os.path.join(args.output, f'{imgname}_{args.suffix}.{extension}')
            with timer.stage('save'):
                saved = save_image_atomic(save_path, output, args.jpg_quality, args.webp_quality)
            if not saved:
                logger.error(f'{imgname}: could not save {save_path} - the write failed validation '
                             '(neither OpenCV nor Pillow supports this dtype/extension combination; '
                             'try --ext png/jpg/tiff), so no partial file was published.')
                n_failed += 1
                record.update(status='failed', reason='save failed validation')
                records.append(record)
                continue
            logger.debug(f'{imgname}: saved to {save_path}')
            if args.compare:
                compare_path = os.path.join(args.output, f'{imgname}_compare.png')
                with timer.stage('save'):
                    compare_saved = save_image_atomic(compare_path, _compare_image(img, output))
                if not compare_saved:
                    logger.warning(f'{imgname}: could not save the comparison image {compare_path}')
                else:
                    logger.info(f'{imgname}: comparison saved to {compare_path}')
            n_ok += 1
            record.update(
                status='completed', output=save_path,
                width=int(output.shape[1]), height=int(output.shape[0]),
                channels=1 if output.ndim == 2 else int(output.shape[2]))
            records.append(record)

    logger.info(f'Done: {n_ok} succeeded, {n_skipped} skipped, {n_failed} failed (out of {len(paths)} total)')
    log_summary(logger, timer.summary(), n_ok)

    if args.run_manifest:
        # run manifest (ROADMAP 16.5): reconcile every discovered input;
        # backend/arch come from the loader's metadata when it kept one
        load_meta = getattr(upsampler, '_load_meta', None) or {}
        backend, arch = load_meta.get('backend'), load_meta.get('arch')
        if backend == 'onnxruntime' and not arch:
            arch = 'ONNX'
        model_source = args.model_url if args.model_url is not None else (
            args.model_path if args.model_path is not None else (args.model_name or 'RealESRGAN_x4plus'))
        manifest = {
            'version': __version__,
            'started': run_started,
            'finished': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'model_source': model_source,
            'backend': backend,
            'arch': arch,
            'scale': upsampler.scale,
            'outscale': args.outscale,
            'tile': args.tile,
            'tile_pad': args.tile_pad,
            'precision': 'fp32' if args.fp32 else 'fp16',
            'inputs_discovered': len(paths),
            'completed': n_ok,
            'skipped': n_skipped,
            'failed': n_failed,
            'unresolved': n_skipped + n_failed,
            'records': records,
        }
        if write_json_atomic(args.run_manifest, manifest):
            logger.info(f'Run manifest written to {args.run_manifest} '
                        f'({n_ok} completed, {n_skipped + n_failed} unresolved)')
        else:
            logger.warning(f'Could not write the run manifest to {args.run_manifest} - '
                           'the inference results above are unaffected.')


if __name__ == '__main__':
    main()
