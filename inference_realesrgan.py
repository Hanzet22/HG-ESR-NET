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


def resolve_precision(requested=None, fp32_flag=False, capability=None):
    """Resolve the CLI precision request through SPM into engine settings.

    SPM decides, the adapter executes (ROADMAP 11.8): the returned dict
    carries the full SPM resolution (or None when no explicit request was
    made and the legacy --fp32 switch rules), the ``half`` flag the PyTorch
    adapter can honor, and the precision the engine will actually execute.
    A request whose SPM effective precision is not fp16/fp32 still runs -
    as fp32 - with an explicit warning; nothing is ever silently promoted
    or downgraded.
    """
    result = {
        'requested': 'fp32' if fp32_flag else 'fp16',
        'engine_executed': 'fp32' if fp32_flag else 'fp16',
        'half': not fp32_flag,
        'spm': None,
        'warnings': [],
    }
    if requested is None:
        return result
    try:
        from realesrgan.spm.resolver import resolve as spm_resolve
    except ImportError:
        legacy = requested if requested in ('fp16', 'fp32') else ('fp32' if fp32_flag else 'fp16')
        result['warnings'].append('realesrgan.spm is unavailable; the precision request falls back to the '
                                  f'legacy fp16/fp32 switch and runs as {legacy}')
        result['requested'] = result['engine_executed'] = legacy
        result['half'] = legacy == 'fp16'
        return result
    resolution = spm_resolve(requested, capability)
    result['spm'] = resolution.to_dict()
    result['warnings'].extend(resolution.warnings)
    engine = resolution.effective if resolution.effective in ('fp16', 'fp32') else 'fp32'
    if resolution.effective not in ('fp16', 'fp32'):
        result['warnings'].append(f'the PyTorch adapter executes fp16/fp32 only; SPM effective precision '
                                  f'{resolution.effective} executes as fp32 here and both are recorded')
    if resolution.execution_path == 'unavailable':
        result['warnings'].append('SPM found no execution path for this request on this stack; the run '
                                  'continues on the legacy fp16/fp32 switch only if the loader allows it')
        engine = 'fp32'
    result['engine_executed'] = engine
    result['half'] = engine == 'fp16'
    return result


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


def _process_video_with_vfi(upsampler,
                            input_path,
                            output_path,
                            outscale=None,
                            vfi_factor=2,
                            progress_every=30,
                            log=None,
                            vfi_engine=None):
    """process_video() with an interpolate_stream() stage before inference.

    The engine's loop is a fixed 1:1 read -> enhance -> write stream, so the
    --vfi path - which changes the frame COUNT: N source frames become
    (N-1)*factor + 1 output frames - runs here as the same sequential loop
    with interpolate_stream(LinearBlendVFI(), ...) spliced between decode
    and inference, and the writer opened at source_fps * factor. Everything
    else mirrors process_video(): the same result-dict contract, the same
    KeyboardInterrupt -> partial / exception -> failed handling, and the
    same reopen-the-just-encoded-output baseline validation. cv2.VideoCapture
    exposes no PTS, so source frames enter the stream as (frame, None) pairs
    and synthesized timestamps are None too (the CFR baseline convention).
    """
    from realesrgan.video_engine import DEFAULT_ENCODER_CHAIN, SUPPORTED_CONTAINERS, VideoEncodeError, _open_writer
    from realesrgan.video_vfi import LinearBlendVFI, interpolate_stream

    log = log or logging.getLogger('realesrgan.video_engine')
    engine = vfi_engine or LinearBlendVFI()
    log.info(f'VFI engine: {engine.name}')
    ext = os.path.splitext(output_path)[1].lower()
    if ext not in SUPPORTED_CONTAINERS:
        raise ValueError(f'Unsupported output container {ext!r} for {output_path}. '
                         f'This cv2-scoped engine writes {list(SUPPORTED_CONTAINERS)} only.')
    if os.path.abspath(input_path) == os.path.abspath(output_path):
        raise ValueError('input_path and output_path must differ - the source is '
                         'decoded while the output is written.')

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f'cv2.VideoCapture could not open {input_path} - the file is missing, '
                         f'unreadable, or has no decodable video stream.')
    fps_in = float(cap.get(cv2.CAP_PROP_FPS))
    meta_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not (0.0 < fps_in < float('inf')):
        cap.release()
        raise ValueError(f'Could not determine a valid frame rate for {input_path} '
                         f'(CAP_PROP_FPS={fps_in}); this CFR baseline cannot proceed.')
    fps_out = fps_in * vfi_factor
    log.info(f'media inventory: {input_path} @ {fps_in:g} fps, --vfi {vfi_factor}: '
             f'writing {fps_out:g} fps, ~{meta_frames} source frames -> (N-1)*{vfi_factor}+1 '
             f'output frames (container metadata, not ground truth)')

    started = time.monotonic()
    frames_read = 0
    frames_written = 0
    writer = None
    encoder = None
    frame_size = None
    status = 'failed'
    error = None

    def decoded_frames():
        nonlocal frames_read
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_read += 1
            yield frame, None

    try:
        stream = interpolate_stream(engine, decoded_frames(), factor=vfi_factor)
        for frame, _pts in stream:
            out, _ = upsampler.enhance(frame, outscale=outscale)
            if writer is None:
                if not (isinstance(out, np.ndarray) and out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8):
                    raise ValueError(f'The upsampler returned {type(out).__name__} with dtype '
                                     f'{getattr(out, "dtype", None)} - cv2.VideoWriter needs a '
                                     f'uint8 HxWx3 (BGR) array.')
                frame_size = (out.shape[1], out.shape[0])
                writer, encoder = _open_writer(output_path, frame_size, fps_out, DEFAULT_ENCODER_CHAIN)
            elif (out.shape[1], out.shape[0]) != frame_size:
                raise ValueError(f'upsampler output size changed mid-stream: first frame was '
                                 f'{frame_size[0]}x{frame_size[1]}, source frame {frames_read} is '
                                 f'{out.shape[1]}x{out.shape[0]}.')
            writer.write(out)
            frames_written += 1
            if progress_every > 0 and frames_written % progress_every == 0:
                log.info(f'progress: {frames_read} source frames decoded / '
                         f'{frames_written} written, {time.monotonic() - started:.1f}s elapsed')
        if frames_written == 0:
            raise ValueError(f'No frames could be decoded from {input_path} '
                             f'(container metadata claimed ~{meta_frames}).')
        status = 'completed'
    except KeyboardInterrupt:
        status = 'partial'
        log.warning(f'interrupted after {frames_written} written / {frames_read} read '
                    f'frames - writer closed cleanly, partial output kept at {output_path}')
    except VideoEncodeError:
        raise  # codec selection failure is a caller-facing configuration error
    except Exception as e:  # noqa: BLE001 - reported in the result, not raised
        status = 'failed'
        error = f'{type(e).__name__}: {e}'
        log.error(f'video processing failed after {frames_written} written / '
                  f'{frames_read} read frames: {error}')
    finally:
        if writer is not None:
            writer.release()
        cap.release()
    elapsed = time.monotonic() - started

    if status == 'completed':
        check = cv2.VideoCapture(output_path)
        if not check.isOpened():
            status = 'failed'
            error = f'just-encoded output {output_path} cannot be reopened by cv2.VideoCapture'
        else:
            reported = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
            check.release()
            if reported > 0 and reported != frames_written:
                log.warning(f'output container reports {reported} frames for '
                            f'{frames_written} written - container metadata can '
                            f'disagree with the stream; decode-verify the output '
                            f'for ground truth')

    throughput = (frames_written / elapsed) if elapsed > 0 else 0.0
    result = {
        'status': status,
        'frames_read': frames_read,
        'frames_written': frames_written,
        'elapsed': elapsed,
        'fps_in': fps_in,
        'fps_out': fps_out,
        'encoder': encoder,
        'throughput_fps': throughput,
    }
    if error is not None:
        result['error'] = error
    log.info(f'video {status}: {frames_read} source frames in, {frames_written} out, '
             f'{elapsed:.2f}s wall, throughput {throughput:.1f} fps, '
             f'container fps {fps_in:g}, output fps {fps_out:g}, encoder {encoder}')
    return result


def _resolve_video_transport(av_transport, logger):
    """Pick the video transport for --video jobs (ROADMAP 15.3).

    'cv2' is the default CFR baseline. 'av' requires the PyAV package and
    preserves per-frame PTS (VFR sources keep their timing), stream-copies
    audio and carries rotation; it still drops subtitles and decodes 10/12-bit
    sources to 8-bit. 'auto' picks av when PyAV is importable, else cv2 with an
    info line. Returns 'av' or 'cv2'; raises ValueError when 'av' is requested
    but PyAV is missing.
    """
    if av_transport == 'cv2':
        return 'cv2'
    import importlib.util

    if importlib.util.find_spec('av') is None:
        if av_transport == 'av':
            raise ValueError('--av_transport av requires the PyAV package, which is not '
                             'installed. Install it with: pip install av (PyAV bundles its '
                             'own ffmpeg libraries).')
        logger.info('video transport: cv2 baseline (--av_transport auto: PyAV not installed)')
        return 'cv2'
    logger.info('video transport: PyAV (per-frame PTS, VFR preservation, audio stream copy)')
    return 'av'


def _run_video_jobs(upsampler, args, paths, records, timer, logger):
    """Run every discovered input through the native video engine (--video).

    A file input goes straight to the video path; a folder input runs each
    non-image file as a separate video job, skipping files _read_image can
    decode (images - the image loop owns them) and files cv2.VideoCapture
    cannot open (not videos). Each job appends ONE record to `records`
    ({input, status, reason, output, frames_read, frames_written, seconds,
    mode, transport, vfi_factor, vfr_preserved, audio_copied, validation});
    'partial' is the engine's own status and
    is NOT a skip. Returns {'completed', 'partial', 'failed',
    'validated-with-errors'} counts - main() adds 'failed' to the shared
    n_failed counter, the rest surface only in the Videos summary line.
    """
    from realesrgan.video_engine import SUPPORTED_CONTAINERS, process_video, process_video_exec, process_video_pipelined

    counts = {'completed': 0, 'partial': 0, 'failed': 0, 'validated-with-errors': 0}
    transport = _resolve_video_transport(args.av_transport, logger)
    if transport == 'av':
        from realesrgan.video_av_transport import process_video_av
        if args.vfi is not None:
            logger.warning('--vfi runs on the cv2 decode loop - with --vfi the PyAV transport is '
                           'not available; running the cv2 transport (records name the transport used).')
        if args.video_mode == 'pipelined':
            logger.warning('--video_mode pipelined applies to the cv2 transport only - the PyAV '
                           'transport runs its own sequential pipeline; records name the transport used.')
    if args.video_mode == 'pipelined' and args.vfi is not None:
        # the VFI stream loop runs on the sequential engine (it owns the
        # decode loop); do not silently run a different mode than requested
        logger.warning('--video_mode pipelined does not support --vfi yet - running '
                       'the sequential engine for this run; records name the mode used.')
    if args.exec and args.vfi is not None:
        # the exec engine optimizes the SR model's tile execution; the VFI
        # stream loop (interpolation BEFORE inference) runs on the native
        # sequential engine - do not silently run a different mode than requested
        logger.warning('--exec does not apply to --vfi runs: VFI interpolation happens BEFORE the '
                       'exec engine, and the exec engine optimizes the SR model\'s tile execution, '
                       'not VFI - the VFI stream loop runs per-frame on the native engine for this '
                       'run (records name the mode used).')
    if args.exec and args.video_mode == 'pipelined':
        # --exec is an explicit engine selection and takes precedence over the
        # pipelined mode; do not silently run a different mode than requested
        logger.warning('--video_mode pipelined is ignored with --exec - the cooperative exec engine '
                       'owns this run; records name the mode used.')
    vfi_engine = None
    if args.vfi is not None:
        from realesrgan.video_vfi import FilmOnnxVFI, LinearBlendVFI, RifeOnnxVFI

        if args.vfi_engine == 'linear-blend':
            vfi_engine = LinearBlendVFI()
            logger.info(f'--vfi {args.vfi}: interpolating the decoded stream with LinearBlendVFI '
                        'before inference (deterministic cross-fade baseline, no motion estimation)')
        else:
            if not args.vfi_model:
                if args.vfi_engine == 'film':
                    raise ValueError('--vfi_engine film requires --vfi_model PATH_OR_URL - the FILM '
                                     'ONNX export (x0/x1/time NHWC signature); URLs download+cache '
                                     'like --model_url. Weights are NOT shipped with this repo.')
                raise ValueError('--vfi_engine rife requires --vfi_model PATH_OR_URL - the RIFE '
                                 'ONNX export (img0/img1/timestep signature); URLs download+cache '
                                 'like --model_url. Weights are NOT shipped with this repo.')
            if args.vfi_engine == 'film':
                vfi_engine = FilmOnnxVFI(args.vfi_model, providers=None)
            else:
                vfi_engine = RifeOnnxVFI(args.vfi_model, providers=None)
            logger.info(f'--vfi {args.vfi}: interpolating with {vfi_engine.name} '
                        f'({args.vfi_model} - neural synthesis, quality is the model\'s own)')

    for path in paths:
        imgname = os.path.splitext(os.path.basename(path))[0]
        print(f'Testing {imgname}')
        if os.path.isdir(args.input):
            # folder-mode screening: images belong to the image loop and
            # undecodable files are not videos - skip both, keep a record so
            # every discovered input is reconciled in the manifest
            if _read_image(path) is not None:
                logger.warning(f'Skipping {os.path.basename(path)}: an image file - '
                               '--video processes videos only (run without --video '
                               'to upscale it as an image)')
                records.append({'input': path, 'status': 'skipped', 'reason': 'image file (skipped in --video mode)'})
                continue
            probe = cv2.VideoCapture(path)
            openable = probe.isOpened()
            probe.release()
            if not openable:
                logger.warning(f'Skipping {os.path.basename(path)}: not readable as a '
                               'video by cv2.VideoCapture')
                records.append({'input': path, 'status': 'skipped', 'reason': 'not readable as a video'})
                continue

        extension = os.path.splitext(path)[1].lower()
        if extension not in SUPPORTED_CONTAINERS:
            extension = '.mp4'  # the engine writes .mp4/.avi only
            logger.debug(f'{imgname}: output container defaults to .mp4 '
                         '(the engine writes .mp4/.avi only)')
        if args.suffix == '':
            out_path = os.path.join(args.output, f'{imgname}{extension}')
        else:
            out_path = os.path.join(args.output, f'{imgname}_{args.suffix}{extension}')

        record = {
            'input': path,
            'status': None,
            'reason': None,
            'output': None,
            'frames_read': None,
            'frames_written': None,
            'seconds': None,
            'mode': 'sequential',
            'transport': transport,
            'vfi_factor': args.vfi,
            'vfr_preserved': None,
            'audio_copied': None,
            'validation': [],
        }
        try:
            with timer.stage('infer'):
                if transport == 'av' and args.vfi is None:
                    result = process_video_av(upsampler, path, out_path, outscale=args.outscale)
                elif args.vfi is not None:
                    result = _process_video_with_vfi(
                        upsampler, path, out_path, outscale=args.outscale, vfi_factor=args.vfi, vfi_engine=vfi_engine)
                elif args.exec:
                    result = process_video_exec(upsampler, path, out_path, outscale=args.outscale, tile=args.tile)
                elif args.video_mode == 'pipelined':
                    result = process_video_pipelined(upsampler, path, out_path, outscale=args.outscale)
                else:
                    result = process_video(upsampler, path, out_path, outscale=args.outscale)
        except (ValueError, OSError) as error:
            # pre-flight failures raise from the engines (undecodable source, bad
            # container, codec chain exhausted); one bad job must not stop the batch
            logger.error(f'{imgname}: video job failed: {error}')
            record.update(status='failed', reason=f'{type(error).__name__}: {error}')
            counts['failed'] += 1
            records.append(record)
            continue
        record.update(
            status=result['status'],
            reason=result.get('error'),
            output=out_path if os.path.isfile(out_path) else None,
            frames_read=result['frames_read'],
            frames_written=result['frames_written'],
            seconds=result['elapsed'],
            mode=result.get('mode', 'sequential'),
            vfr_preserved=result.get('vfr_preserved'),
            audio_copied=result.get('audio_copied'))
        if result.get('exec_mode'):
            # only exec runs carry the key - native records stay byte-identical
            # to their pre-change shape (no exec_mode field at all)
            record['exec_mode'] = True
        if args.check_output and record['frames_written']:
            from realesrgan.video_validation import validate_video

            failed_names = []
            for check_result in validate_video(out_path):
                if check_result.passed is False:
                    logger.error(f'{check_result.name}: {check_result.detail}')
                    failed_names.append(check_result.name)
                elif check_result.severity == 'warning':
                    logger.warning(f'{check_result.name}: {check_result.detail}')
                else:
                    logger.debug(f'{check_result.name}: {check_result.detail}')
            logger.info(f'validation of {os.path.basename(out_path)}: '
                        f'{len(failed_names)} check(s) failed' +
                        (f': {", ".join(failed_names)}' if failed_names else ''))
            record['validation'] = failed_names
            if failed_names and record['status'] == 'completed':
                record['status'] = 'validated-with-errors'
                logger.error(f'{imgname}: validation errors reported above - the output '
                             f'is KEPT at {out_path} (section 15.8: report, do not destroy)')
        if args.stabilize and record['status'] in ('completed', 'validated-with-errors') and out_path:
            try:
                from realesrgan.video_metrics import temporal_stabilize
                cap_s = cv2.VideoCapture(out_path)
                frames_out = []
                while True:
                    ok_rd, fr = cap_s.read()
                    if not ok_rd:
                        break
                    frames_out.append(fr)
                fps_s = cap_s.get(cv2.CAP_PROP_FPS) or 24
                cap_s.release()
                if len(frames_out) > 1:
                    stabilized = temporal_stabilize(frames_out, strength=args.stabilize_strength)
                    writer_s = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps_s,
                                               (stabilized[0].shape[1], stabilized[0].shape[0]))
                    for fr in stabilized:
                        writer_s.write(fr)
                    writer_s.release()
                    logger.info(f'[stabilize] {os.path.basename(out_path)}: '
                                f'{len(stabilized)} frames re-encoded (strength {args.stabilize_strength})')
            except Exception as stab_err:
                logger.warning(f'--stabilize post-pass failed for {out_path}: {stab_err}')
        counts[record['status']] += 1
        records.append(record)
    return counts


def main():
    """Inference demo for Real-ESRGAN - universal architecture edition.

    Three ways to pick a model:
      -n / --model_name   : one of the 6 official checkpoints (auto-downloaded)
      --model_path         : ANY local .pth/.ckpt/.pt/.bin/.pkl/.safetensors/.npz
                              file (or a .onnx/.ort graph), from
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
        help=('Path to ANY local model checkpoint (.pth / .ckpt / .pt / .bin / .pkl / '
              '.safetensors / .npz, or a .onnx / .ort graph) - e.g. a model downloaded from '
              'OpenModelDB or HuggingFace. Architecture is auto-detected. Overrides --model_name '
              'if both are given.'))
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
        '--onnx_providers',
        type=str,
        default=None,
        metavar='LIST',
        help=('Comma-separated ONNXRuntime execution providers, e.g. '
              '"CUDAExecutionProvider,CPUExecutionProvider". Default: CUDA when available '
              'else CPU; CPUExecutionProvider is always kept as a fallback. Unknown names '
              'are rejected with the list of available providers instead of being silently '
              'demoted by ORT. ONNX models only.'))
    parser.add_argument(
        '--onnx_threads',
        type=int,
        default=None,
        metavar='N',
        help=('ONNXRuntime intra_op_num_threads for .onnx sessions. Default: ORT-managed '
              '(usually one thread per core). ONNX models only.'))
    parser.add_argument(
        '--onnx_graph_opt',
        type=str,
        default=None,
        choices=['disable', 'basic', 'extended', 'all'],
        help=('ONNXRuntime graph optimization level for .onnx sessions. Default: the ORT '
              'default (all). Useful for debugging suspected misoptimizations - '
              '--onnx_graph_opt disable runs the raw graph. ONNX models only.'))
    parser.add_argument(
        '--cooperative',
        action='store_true',
        help=('OPT-IN: dispatch every tile through the cooperative JIT/AOT execution engine '
              '(torch checkpoints only, fp32 only). Each tile runs JIT when the compiled '
              'artifact is warm and its shape matches, else AOT, else eager, with sampled '
              'parity verification; the pipeline (padding, OOM retry, tiling) is unchanged '
              'and every decision is reported in the summary telemetry. Default: eager.'))
    parser.add_argument(
        '--cooperative_parity_sample',
        type=int,
        default=1,
        metavar='N',
        help=('When --cooperative is on: verify every N-th tile against the eager shadow '
              'forward (1 = every tile, the default). Higher values trade verification '
              'cost for speed on trusted artifacts.'))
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
    try:
        from realesrgan.spm.formats import list_formats as _spm_list_formats
        _precision_choices = _spm_list_formats()
    except ImportError:
        _precision_choices = None
    parser.add_argument(
        '--precision',
        type=str,
        default=None,
        choices=_precision_choices,
        help=('SPM precision request by registry key (fp32, fp16, bf16, fp8e4m3, nvfp4, ...). '
              'Resolved against this machine before load; the full resolution is recorded in '
              'the run manifest and overrides --fp32 when both are given.'))
    parser.add_argument(
        '--spm-report',
        action='store_true',
        help=('Print the SPM capability/precision report for this machine (the '
              'python -m realesrgan.spm report) and exit - pure inspection, no model '
              'or input needed.'))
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
        '--stabilize',
        action='store_true',
        help=('V4 temporal stabilization prototype (ROADMAP 15.5.3, approach (a)): '
              'after --video processing, blend each output frame with a flow-warped '
              'previous frame to reduce framewise flicker. PROTOTYPE - no quality '
              'claim; the TWE benchmark must measure before trusting. Ghosting on '
              'fast motion is expected.'))
    parser.add_argument(
        '--stabilize_strength',
        type=float,
        default=0.3,
        help=('Blend weight for --stabilize (0.0 = passthrough, 1.0 = full '
              'replacement with the warped previous frame). Default: 0.3.'))
    parser.add_argument(
        '--spm_audit',
        action='store_true',
        help=('ROADMAP 3.3: audit the checkpoint storage dtypes before loading '
              'and log the disclosure (per-dtype tensor counts, mixed-dtype '
              'detection). Works with --model_path only.'))
    parser.add_argument(
        '--run_manifest',
        type=str,
        default=None,
        metavar='PATH',
        help=('Write a JSON run manifest to PATH after the batch finishes: run-level counts '
              '(completed / skipped / failed / unresolved) plus one processing record per input '
              '(status, reason, output path, output dimensions, per-image seconds). Written '
              'atomically; a manifest write failure only logs a warning (ROADMAP 16.5).'))

    parser.add_argument(
        '--video',
        action='store_true',
        help=('Treat -i as a video file (or a folder whose non-image files are each run as a '
              'separate video job; files _read_image can decode are skipped) and run the native '
              'video engine (cv2 decode -> framewise SR on in-memory frames -> cv2 encode, '
              'realesrgan/video_engine.py) instead of the image loop. Output is a video named '
              'like the image outputs (<name>_<suffix>.mp4, or .avi when the source is .avi; '
              'the engine writes .mp4/.avi only). Without this flag image behavior is unchanged.'))
    parser.add_argument(
        '--video_mode',
        type=str,
        default='sequential',
        choices=['sequential', 'pipelined'],
        help=('Video engine mode. sequential: process_video() decodes, enhances and encodes '
              'one frame at a time (in-flight window <= 2 frames) - the frozen reference '
              'path. pipelined: process_video_pipelined() runs the same stages on dedicated '
              'threads over bounded UMRS channels (adaptive in-flight window, memory ledger, '
              'OOM shrink-and-retry, cooperative cancellation) with pixel-identical output; '
              'pipelined does not support --vfi yet. Default: sequential.'))
    parser.add_argument(
        '--exec',
        action='store_true',
        help=('Run --video jobs through the cooperative execution engine (realesrgan/exec, '
              'ROADMAP 18) instead of the native eager tile loop: the video engine\'s per-tile '
              'inference goes through process_video_exec() (realesrgan/video_engine.py), which '
              'routes every tile through CooperativeExecutor - JIT/AOT path selection with '
              'per-tile parity verification, a deterministic adaptive execution policy, and '
              'bounded-memory scheduling. Output pixels are identical to the native path '
              '(asserted max|diff| == 0 against a native run in test_exec_video.py); --tile '
              'sets the exec tile size (0 = one tile per frame). Not applied to --vfi runs: '
              'VFI interpolation happens before the exec engine, and the exec engine optimizes '
              'the SR model\'s tile execution, not VFI.'))
    parser.add_argument(
        '--av_transport',
        type=str,
        default='cv2',
        choices=['cv2', 'av', 'auto'],
        help=('Video transport for --video. cv2 (default): the CFR baseline - audio, '
              'subtitles and container metadata are dropped and VFR sources are re-timed '
              'at the average fps. av: the PyAV transport - per-frame PTS preserved '
              '(VFR sources keep their timing), audio stream-copied, rotation carried; '
              'requires pip install av. auto: av when PyAV is importable, else cv2. '
              '--vfi still runs on the cv2 decode loop.'))
    parser.add_argument(
        '--vfi',
        type=int,
        default=None,
        metavar='FACTOR',
        help=('Frame interpolation factor (frame-rate multiplier) applied to the decoded stream '
              'BEFORE inference via interpolate_stream(LinearBlendVFI(), ...): a source stream of '
              'N frames yields exactly (N-1)*FACTOR + 1 output frames (N source frames plus '
              '(N-1)*(FACTOR-1) synthesized in-betweens), and the output fps is source fps * '
              'FACTOR - e.g. --vfi 2 doubles the frame rate: 12 source frames -> 23 output '
              'frames at 2x fps. LinearBlendVFI is the deterministic cross-fade baseline: no '
              'motion estimation, so real motion shows ghosting (realesrgan/video_vfi.py). '
              'Scene cuts are detected and not blended across. Requires --video.'))
    parser.add_argument(
        '--vfi_engine',
        type=str,
        default='linear-blend',
        choices=['linear-blend', 'rife', 'film'],
        help=('VFI backend used with --vfi. linear-blend (default): the deterministic '
              'cross-fade baseline. rife: a neural RIFE ONNX export via --vfi_model '
              '(img0/img1/timestep signature). film: Google FILM (Frame Interpolation '
              'for Large Motion) as a TF-style NHWC ONNX export via --vfi_model '
              '(x0/x1/time signature). Both are neural synthesis - quality is the '
              'model\'s own, measured through the benchmark, not claimed here.'))
    parser.add_argument(
        '--vfi_model',
        type=str,
        default=None,
        metavar='PATH_OR_URL',
        help=('ONNX model for the neural --vfi_engine backends (rife, film). Accepts '
              'a local path or a URL (downloaded+cached like --model_url; direct '
              'GitHub/HuggingFace release links, Drive, MediaFire and other share '
              'links are auto-resolved).'))
    parser.add_argument(
        '--resize_filter',
        type=str,
        default=None,
        help=('Reconstruction filter for the final --outscale resize (section 8.1.1 '
              'registry, realesrgan/jax_math.py): box | triangle | hermite | catmullrom '
              '| mitchell | bicubic | bspline | robidoux | robidouxsharp | lanczos2 | '
              'lanczos3 | lanczos5 | gaussian | nearest | smart. Default: cv2 Lanczos4 '
              '(safe_resize, unchanged behavior). "smart" uses the section 8.1.4 resolver '
              '(realesrgan/filter_resolver.py) to auto-select from the scale direction. '
              'Applies to image and video jobs; alpha channels keep bicubic.'))
    parser.add_argument(
        '--check-output',
        action='store_true',
        help=('After encoding each video, run realesrgan.video_validation.validate_video() on '
              'the output and log every CheckResult (failures: ERROR with the check name, '
              'advisories: WARNING, info: DEBUG). Validation errors flip the video record '
              'status to "validated-with-errors" in the summary and manifest, but the file is '
              'KEPT - section 15.8 reports, it does not destroy. Requires --video.'))
    parser.add_argument(
        '--diffusion',
        action='store_true',
        help=('Route IMAGE inputs through the optional diffusion SR adapter '
              '(realesrgan.diffusion.DiffusionUpsampler) instead of RealESRGANer. Mutually exclusive '
              'with --video and --model_name. The torch-path flags --fp32/--tile/--face_enhance are '
              'ignored here (the pipeline owns its steps/dtype/device contract; a note is logged when '
              'they are set). Requires the diffusers stack: pip install .[diffusion].'))
    parser.add_argument(
        '--diffusion_model',
        type=str,
        default='stabilityai/stable-diffusion-x4-upscaler',
        metavar='ID_OR_PATH',
        help=('Diffusion checkpoint for --diffusion: a HuggingFace model id or a local directory holding '
              'a StableDiffusionUpscalePipeline checkpoint. Default: stabilityai/stable-diffusion-x4-upscaler '
              '(~5+ GB of weights, downloaded to the HF cache on first use).'))
    parser.add_argument(
        '--diffusion_prompt',
        type=str,
        default='',
        help=('Text prompt steering the regenerated texture (only used with --diffusion). '
              'Default: \'\' - the model then conditions on the low-res image only.'))
    parser.add_argument(
        '--diffusion_steps',
        type=int,
        default=20,
        help=('Denoising steps per image (only used with --diffusion). More steps = slower. Default: 20.'))
    parser.add_argument(
        '--diffusion_guidance',
        type=float,
        default=None,
        help=('Classifier-free guidance strength (only used with --diffusion). Default: the pipeline\'s '
              'own default (9.0 for the x4-upscale checkpoint).'))

    args = parser.parse_args()

    from realesrgan.logging_setup import setup_logging
    setup_logging(level=args.log_level, verbose=args.verbose)
    logger = logging.getLogger('realesrgan.cli')

    if args.spm_report:
        # pure inspection (ROADMAP 3.1): print the SPM report for this machine
        # and exit - no model flags required, nothing is loaded or run
        import json as _spm_json

        from realesrgan.spm.__main__ import build_report
        print(_spm_json.dumps(build_report(), indent=2, default=str))
        return

    # SPM precision resolution happens BEFORE any model resolution (ROADMAP
    # 3.4): requested vs effective vs accumulation, disclosed via warnings and
    # the INFO line, recorded in the run manifest
    precision_info = resolve_precision(args.precision, args.fp32)
    for warning in precision_info['warnings']:
        logger.warning(f'precision: {warning}')
    if precision_info['spm'] is not None:
        spm_res = precision_info['spm']
        logger.info(f'SPM precision: requested {precision_info["requested"]} -> effective '
                    f'{spm_res["effective"]} (accumulation {spm_res.get("accumulation")}, '
                    f'execution path {spm_res.get("execution_path")}) - '
                    f'engine executes: {precision_info["engine_executed"]}')

    if args.vfi is not None and args.vfi < 1:
        parser.error(f'--vfi must be >= 1 (1 = passthrough), got {args.vfi}.')
    if args.vfi_engine in ('rife', 'film') and not args.vfi_model:
        if args.vfi_engine == 'film':
            parser.error('--vfi_engine film requires --vfi_model PATH_OR_URL (a FILM ONNX '
                         'export with the x0/x1/time NHWC signature).')
        parser.error('--vfi_engine rife requires --vfi_model PATH_OR_URL (a RIFE ONNX export '
                     'with the img0/img1/timestep signature).')

    if args.diffusion and args.video:
        parser.error('--diffusion and --video are mutually exclusive - the diffusion backend runs the '
                     'image loop only (one pipeline call per image; video is out of its scope).')
    if args.diffusion and args.model_name:
        parser.error(f'--diffusion and --model_name are mutually exclusive - "-n {args.model_name}" names '
                     'a torch checkpoint from the official registry. Pass a diffusers checkpoint id or '
                     'directory with --diffusion_model instead (default: '
                     'stabilityai/stable-diffusion-x4-upscaler).')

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
        if detect_checkpoint_format(source) in ('onnx', 'ort'):
            # .onnx files are not torch state_dicts - report the ONNXRuntime
            # view instead of failing the torch loader with a pickle error.
            from realesrgan.universal_loader import load_onnx_model
            try:
                session, meta = load_onnx_model(source)
            except ImportError:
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
    upsampler = None
    diffusion_upsampler = None

    # --- Determine model_path + scale ---
    if args.diffusion:
        # diffusion SR backend: the image loop runs unchanged, but instead of
        # a RealESRGANer every enhance() goes through DiffusionUpsampler.
        from realesrgan.diffusion import DiffusionUpsampler

        ignored = [
            name for name, given in (('--fp32', args.fp32), ('--precision', bool(args.precision)),
                                     ('--tile', bool(args.tile)), ('--face_enhance', args.face_enhance),
                                     ('--model_path', args.model_path is not None), ('--model_url',
                                                                                     args.model_url is not None))
            if given
        ]
        if ignored:
            logger.info(f'--diffusion ignores {", ".join(ignored)} for this run - the diffusion '
                        'pipeline owns its own model/step/dtype/device contract '
                        '(realesrgan/diffusion.py).')
        # stage telemetry accumulates across the whole batch (ROADMAP 16.2)
        run_started = time.strftime('%Y-%m-%dT%H:%M:%S')
        timer = StageTimer(logger)
        with timer.stage('load'):
            # construction validates the diffusers stack but never touches the
            # network - weights load (and download, ~5+ GB for the default hub
            # id) at the first enhance() call
            diffusion_upsampler = DiffusionUpsampler(
                args.diffusion_model,
                prompt=args.diffusion_prompt,
                num_inference_steps=args.diffusion_steps,
                guidance_scale=args.diffusion_guidance)
        logger.info(f'diffusion backend ready: {diffusion_upsampler.pipeline_id_or_path} '
                    f'({diffusion_upsampler.pipeline_type}), steps={diffusion_upsampler.num_inference_steps}, '
                    f'guidance={diffusion_upsampler.guidance_scale}, device={diffusion_upsampler.device}, '
                    f'dtype={diffusion_upsampler.torch_dtype} - no weights loaded yet; the pipeline '
                    'loads/downloads at the first enhance() call')
    elif args.model_url is not None:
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

    # exec AOT → image path (ROADMAP 18, finding B1: AOT is 1.44x faster
    # than eager): when --exec is set on an IMAGE input with a .pth model,
    # export to ONNX once and route all images through the cached ORT path.
    # This is the "AOT compile once, run many times" pattern.
    if args.exec and not args.video and not args.diffusion \
            and model_path and isinstance(model_path, str) \
            and model_path.endswith(('.pth', '.pt', '.ckpt', '.bin', '.pkl', '.safetensors', '.npz')):
        from realesrgan.universal_loader import detect_checkpoint_format
        if detect_checkpoint_format(model_path) != 'onnx':
            exec_cache = os.path.join(os.path.dirname(os.path.abspath(model_path)), 'exec_cache')
            os.makedirs(exec_cache, exist_ok=True)
            import hashlib
            model_hash = hashlib.sha256(open(model_path, 'rb').read()).hexdigest()[:16]
            onnx_cache_path = os.path.join(exec_cache, f'{model_hash}_exec.onnx')
            if os.path.isfile(onnx_cache_path):
                logger.info(f'[exec AOT] cached ONNX artifact: {onnx_cache_path}')
                model_path = onnx_cache_path
            else:
                logger.info(f'[exec AOT] exporting {os.path.basename(model_path)} to ONNX '
                            f'(B1: AOT 1.44x faster than eager warm) ...')
                import torch as _exec_torch

                from realesrgan.universal_loader import load_sr_model as _exec_load
                _model, _meta = _exec_load(model_path, device='cpu')
                _model.eval()
                _sample = _exec_torch.rand(1, 3, 64, 64)
                try:
                    _exec_torch.onnx.export(
                        _model,
                        _sample,
                        onnx_cache_path,
                        input_names=['input'],
                        output_names=['output'],
                        dynamic_axes={
                            'input': {
                                0: 'batch',
                                2: 'height',
                                3: 'width'
                            },
                            'output': {
                                0: 'batch',
                                2: 'height',
                                3: 'width'
                            }
                        },
                        opset_version=17,
                        dynamo=False)
                except TypeError:
                    _exec_torch.onnx.export(
                        _model,
                        _sample,
                        onnx_cache_path,
                        input_names=['input'],
                        output_names=['output'],
                        dynamic_axes={
                            'input': {
                                0: 'batch',
                                2: 'height',
                                3: 'width'
                            },
                            'output': {
                                0: 'batch',
                                2: 'height',
                                3: 'width'
                            }
                        },
                        opset_version=17)
                logger.info(f'[exec AOT] ONNX artifact cached: {onnx_cache_path} '
                            f'({os.path.getsize(onnx_cache_path) / 1e6:.1f} MB)')
                model_path = onnx_cache_path
            netscale = args.scale  # ONNX scale may need explicit --scale

    # restorer
    logger.debug(f'Building RealESRGANer: model_path={model_path}, scale={netscale}, arch={args.arch}, '
                 f'tile={args.tile}, tile_pad={args.tile_pad}, pre_pad={args.pre_pad}, '
                 f'precision={precision_info["engine_executed"]}')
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
            half=precision_info['half'],
            gpu_id=args.gpu_id,
            show_tile_progress=(args.log_level != 'debug' and not args.verbose),
            use_extra_arches=False if args.no_extra_arches else None,
            onnx_providers=args.onnx_providers,
            onnx_threads=args.onnx_threads,
            onnx_graph_opt=args.onnx_graph_opt,
            cooperative=args.cooperative,
            cooperative_parity_sample=args.cooperative_parity_sample)

    if args.spm_audit and args.model_path and not args.diffusion:
        # ROADMAP 3.3: inspect what the checkpoint actually stores
        import torch as _audit_torch

        from realesrgan.spm.validation import audit_checkpoint
        try:
            sd = _audit_torch.load(args.model_path, map_location='cpu', weights_only=True)
            if isinstance(sd, dict) and all(hasattr(v, 'dtype') for v in sd.values()):
                audit = audit_checkpoint(sd)
                logger.info(f'SPM checkpoint audit: dtypes={audit.get("dtypes", {})} '
                            f'mixed={audit.get("mixed", False)}')
        except Exception as audit_err:
            logger.debug(f'SPM checkpoint audit skipped: {audit_err}')

    # restorer (torch/ONNX path - skipped entirely for --diffusion)
    if not args.diffusion:
        logger.debug(f'Building RealESRGANer: model_path={model_path}, scale={netscale}, arch={args.arch}, '
                     f'tile={args.tile}, tile_pad={args.tile_pad}, pre_pad={args.pre_pad}, fp32={args.fp32}')
        # --- SPM precision resolution (ROADMAP 3.4) ---
        # requested vs effective vs accumulation stay distinguishable: the raw
        # half flag is applied to the torch path only when the resolver confirms
        # fp16 actually executes there (torch-cpu fp16 is the documented
        half = precision_info['half']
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
                half=half,
                gpu_id=args.gpu_id,
                show_tile_progress=(args.log_level != 'debug' and not args.verbose),
                use_extra_arches=False if args.no_extra_arches else None,
                onnx_providers=args.onnx_providers,
                onnx_threads=args.onnx_threads,
                onnx_graph_opt=args.onnx_graph_opt,
                resize_filter=args.resize_filter)

        if hasattr(upsampler, '_load_meta'):
            m = upsampler._load_meta
            m_backend = m['backend']
            m_arch = m['arch']
            precision = precision_info['engine_executed']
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
    video_counts = None
    if args.vfi is not None and not args.video:
        logger.warning('--vfi only applies with --video - it is ignored for this image run.')
    if args.exec and not args.video:
        logger.warning('--exec only applies with --video - it is ignored for this image run.')
    if args.video:
        # --video: the native video engine owns -i (a file goes straight to the
        # video path; a folder's non-image files each run as a video job). The
        # image loop below is skipped entirely.
        video_counts = _run_video_jobs(upsampler, args, paths, records, timer, logger)
        n_failed += video_counts['failed']  # engine failures share the run-level counter
    if not args.video:
        for idx, path in enumerate(paths):
            imgname, extension = os.path.splitext(os.path.basename(path))
            print(f'Testing {idx} {imgname}')
            record = {
                'input': path,
                'status': None,
                'reason': None,
                'output': None,
                'width': None,
                'height': None,
                'channels': None,
                'seconds': None,
                'exif_rotated': False,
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
                if diffusion_upsampler is not None:
                    logger.info(f'[preflight] diffusion backend: the tile/workload estimate does not apply - '
                                f'{diffusion_upsampler.num_inference_steps} sampling steps per image, '
                                'seconds-to-minutes each (64x64 precondition, realesrgan/diffusion.py)')
                else:
                    log_preflight(img, upsampler.scale, args.tile, logger)
            if len(img.shape) == 3 and img.shape[2] == 4:
                img_mode = 'RGBA'
            else:
                img_mode = None
            if np is not None and img.dtype == np.uint16:
                logger.debug(f'{imgname}: 16-bit input image')

            if (args.face_enhance and not args.diffusion
                    and (img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3)):
                logger.info(f'{imgname}: GFPGAN expects 8-bit BGR - converting from '
                            f'{img.dtype}{img.shape} (alpha composited over white if present)')
            try:
                if diffusion_upsampler is not None:
                    infer_start = time.perf_counter()
                    with timer.stage('infer'):
                        output, _ = diffusion_upsampler.enhance(
                            img, outscale=args.outscale, prompt=args.diffusion_prompt)
                    record['seconds'] = time.perf_counter() - infer_start
                elif args.face_enhance:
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
                    status='completed',
                    output=save_path,
                    width=int(output.shape[1]),
                    height=int(output.shape[0]),
                    channels=1 if output.ndim == 2 else int(output.shape[2]))
                records.append(record)

    logger.info(f'Done: {n_ok} succeeded, {n_skipped} skipped, {n_failed} failed (out of {len(paths)} total)')
    if video_counts is not None:
        videos_summary = (f'Videos: {video_counts["completed"]} completed, '
                          f'{video_counts["partial"]} partial, '
                          f'{video_counts["failed"]} failed')
        if video_counts['validated-with-errors']:
            videos_summary += f', {video_counts["validated-with-errors"]} validated-with-errors'
        logger.info(videos_summary)
    log_summary(logger, timer.summary(), n_ok)

    coop = getattr(upsampler, 'cooperative_telemetry', None)
    if coop is not None:
        latencies = [v for v in coop.get('tile_latencies', []) if v is not None]
        median_latency = sorted(latencies)[len(latencies) // 2] if latencies else 0.0
        logger.info(f'Cooperative engine: {len(coop["tile_paths"])} tiles dispatched '
                    f'(jit={coop["jit_tiles"]}, aot={coop["aot_tiles"]}, eager={coop["eager_tiles"]}), '
                    f'parity verified/skipped {coop["parity_verified_tiles"]}/{coop["parity_skipped_tiles"]}, '
                    f'drift max {coop["drift_max"]:.6f}, median tile {median_latency * 1000:.1f}ms, '
                    f'decisions recorded {coop["decisions"]}' +
                    (f', errors: {coop["error_kinds"]}' if coop['error_kinds'] else ''))

    if args.run_manifest:
        # run manifest (ROADMAP 16.5): reconcile every discovered input;
        # backend/arch come from the loader's metadata when it kept one
        if diffusion_upsampler is not None:
            backend, arch = 'diffusion', diffusion_upsampler.pipeline_type
            scale = None  # native 512x512 pipeline contract; the final size is outscale-driven
            model_source = args.diffusion_model
            precision = 'fp16' if str(diffusion_upsampler.torch_dtype).endswith('float16') else 'fp32'
        else:
            load_meta = getattr(upsampler, '_load_meta', None) or {}
            backend, arch = load_meta.get('backend'), load_meta.get('arch')
            if backend == 'onnxruntime' and not arch:
                arch = 'ONNX'
            model_source = args.model_url if args.model_url is not None else (
                args.model_path if args.model_path is not None else (args.model_name or 'RealESRGAN_x4plus'))
            scale = upsampler.scale
            precision = 'fp32' if args.fp32 else 'fp16'
        manifest = {
            'version': __version__,
            'started': run_started,
            'finished': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'model_source': model_source,
            'backend': backend,
            'arch': arch,
            'scale': scale,
            'outscale': args.outscale,
            'tile': None if diffusion_upsampler is not None else args.tile,
            'tile_pad': None if diffusion_upsampler is not None else args.tile_pad,
            'precision': precision,
            'inputs_discovered': len(paths),
            'completed': n_ok,
            'skipped': n_skipped,
            'failed': n_failed,
            'unresolved': n_skipped + n_failed,
            'records': records,
        }
        if diffusion_upsampler is not None:
            manifest['diffusion'] = {
                'model': args.diffusion_model,
                'prompt': args.diffusion_prompt,
                'num_inference_steps': args.diffusion_steps,
                'guidance_scale': args.diffusion_guidance,
            }
        manifest['precision'] = precision_info['engine_executed']
        manifest['spm_precision'] = {
            'requested': precision_info['requested'],
            'effective':
            precision_info['spm']['effective'] if precision_info['spm'] else precision_info['engine_executed'],
            'accumulation': precision_info['spm']['accumulation'] if precision_info['spm'] else None,
            'execution_path': precision_info['spm']['execution_path'] if precision_info['spm'] else 'legacy',
            'warnings': precision_info['warnings'],
        }
        if write_json_atomic(args.run_manifest, manifest):
            logger.info(f'Run manifest written to {args.run_manifest} '
                        f'({n_ok} completed, {n_skipped + n_failed} unresolved)')
        else:
            logger.warning(f'Could not write the run manifest to {args.run_manifest} - '
                           'the inference results above are unaffected.')


if __name__ == '__main__':
    main()
