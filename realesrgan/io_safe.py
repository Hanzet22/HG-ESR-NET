import json
import logging
import os
import threading

import cv2
import numpy as np

logger = logging.getLogger('realesrgan.io_safe')

_PART_TAG = '.part-'
_counter_lock = threading.Lock()
_part_counter = 0


def _next_part_index():
    """Reserve a process-unique part index so concurrent saves of the same
    output name never share one temp file. The lexists() recheck in
    _temp_path() still guards against leftovers from earlier runs that
    happened to reuse the pid."""
    global _part_counter
    with _counter_lock:
        _part_counter += 1
        return _part_counter - 1


def _temp_path(save_path):
    """Build the temp path for a transactional save.

    Same directory as save_path (so os.replace() stays atomic on one
    filesystem), same extension (cv2 and Pillow both pick the codec from the
    extension), with `<stem>.<pid>.part-<n>` injected before the extension so
    partial artifacts can never be mistaken for completed outputs.
    """
    directory, filename = os.path.split(save_path)
    stem, ext = os.path.splitext(filename)
    n = _next_part_index()
    while True:
        candidate = os.path.join(directory, f'{stem}.{os.getpid()}{_PART_TAG}{n}{ext}')
        if not os.path.lexists(candidate):
            return candidate
        n += 1


def _encode_image(target_path, output, jpg_quality=None, webp_quality=None):
    """Encode and write output to target_path with cv2, falling back to
    Pillow for dtypes/formats it cannot write.

    Same writer approach as inference_realesrgan._save_image, kept identical
    so atomic and non-atomic saves produce the same encodings: cv2 first with
    the jpg/webp quality params forwarded, then Pillow with mode handling
    L/F/I/RGBA/RGB and the float64 -> float32 (PIL mode F) and uint32 ->
    int32 (PIL mode I) casts for formats that demand them. Returns False
    when neither writer can save; unsupported layouts (e.g. a 2-channel
    input) raise, exactly like _save_image does.
    """
    ext = os.path.splitext(target_path)[1].lower()
    params = []
    if ext in ('.jpg', '.jpeg') and jpg_quality is not None:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)]
    elif ext == '.webp' and webp_quality is not None:
        params = [int(cv2.IMWRITE_WEBP_QUALITY), int(webp_quality)]
    try:
        if cv2.imwrite(target_path, output, params):
            return True
    except cv2.error:
        pass
    arr = output
    if arr.ndim == 2:
        mode = 'L'
        if arr.dtype.kind == 'f':
            mode, arr = 'F', arr.astype(np.float32)
        elif arr.dtype == np.uint32:
            mode, arr = 'I', arr.astype(np.int32)
    elif arr.shape[2] == 4:
        mode, arr = 'RGBA', cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
    else:
        mode, arr = 'RGB', cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    save_kwargs = {}
    if ext in ('.jpg', '.jpeg') and jpg_quality is not None:
        save_kwargs['quality'] = int(jpg_quality)
    elif ext == '.webp' and webp_quality is not None:
        save_kwargs['quality'] = int(webp_quality)
    try:
        from PIL import Image

        Image.fromarray(arr, mode=mode).save(target_path, **save_kwargs)
        return True
    except Exception:
        return False


def _decode_image(path):
    """Re-open and decode a written image with cv2, correcting color modes
    cv2 mishandles.

    Mirrors the reader logic of inference_realesrgan._read_image so
    validation sees exactly what the pipeline's own reader would see: cv2
    first (preserving native dtypes), Pillow for formats OpenCV ships no
    codec for (TGA is the proven case) and for CMYK files, which cv2 decodes
    as raw 4-channel data. Returns None when neither reader can decode the
    file.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return _decode_image_pillow(path)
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


def _decode_image_pillow(path):
    """Decode with Pillow when OpenCV has no codec for the format.

    Mirror of inference_realesrgan._read_image_pillow: palette (P) images
    flatten to RGBA when the palette carries transparency and to RGB
    otherwise, bilevel (1) becomes L and CMYK becomes RGB; 3-channel data is
    reordered RGB -> BGR and 4-channel RGBA -> BGRA so the validated array
    matches what the cv2 decoders produce. Returns None when Pillow cannot
    decode the file either.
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


def _passes_validation(temp_path, decoded, output):
    """Check a decoded temp file against the array that was supposed to be
    encoded: readable, non-zero file size, and (when determinable) the same
    height, width and channel count as the output array.

    Dtype and pixel values are deliberately not compared - the legitimate
    Pillow fallbacks recast float64 -> float32 and uint32 -> int32, and
    lossy formats (JPEG, WebP, HDR) change values - but geometry can never
    legitimately change during an encode.
    """
    if output.ndim not in (2, 3) or decoded is None or decoded.ndim not in (2, 3) or decoded.size == 0:
        return False
    try:
        if os.path.getsize(temp_path) <= 0:
            return False
    except OSError:
        return False
    if decoded.shape[0] != output.shape[0] or decoded.shape[1] != output.shape[1]:
        return False
    decoded_channels = 1 if decoded.ndim == 2 else decoded.shape[2]
    output_channels = 1 if output.ndim == 2 else output.shape[2]
    return decoded_channels == output_channels


def _remove_quietly(path):
    """Best-effort temp removal - never masks the original failure."""
    try:
        os.remove(path)
    except OSError:
        pass


def write_json_atomic(path, obj):
    """Serialize obj as JSON and publish it with a single atomic replace.

    Same transactional pattern as save_image_atomic(): temp file in the SAME
    directory (os.replace() stays atomic on one filesystem), flushed and
    fsynced before the replace, temp removed on any failure. Returns True
    only when the final file exists and is complete.
    """
    temp_path = None
    try:
        directory, filename = os.path.split(path)
        stem, ext = os.path.splitext(filename)
        temp_path = os.path.join(directory, f'{stem}.{os.getpid()}.json-part{ext}')
        with open(temp_path, 'w', encoding='utf-8') as f:
            json.dump(obj, f, indent=2, default=str)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)
        return True
    except Exception as e:
        # a bookkeeping write must never raise into the caller or leak a temp
        # file, whatever goes wrong above
        logger.debug(f'write_json_atomic: {path} failed: {e}')
        if temp_path is not None:
            _remove_quietly(temp_path)
        return False


def save_image_atomic(save_path, output, jpg_quality=None, webp_quality=None):
    """Save an image transactionally: temp write, re-open validation, atomic replace.

    Encoding is identical to inference_realesrgan._save_image (cv2 first with
    jpg_quality / webp_quality forwarded, Pillow fallback with the same mode
    handling and dtype casts), but the bytes land in a temp file in the SAME
    directory as save_path, named `<stem>.<pid>.part-<n><ext>` so partial
    artifacts are always distinguishable from completed outputs. The temp
    file is then re-opened and decoded (cv2, falling back to Pillow - the
    reader logic of inference_realesrgan._read_image) and validated:
    readable, non-zero file size, and height/width/channel count matching the
    output array. Only a validated temp file is moved onto save_path with
    os.replace(), which is atomic when source and destination share a
    filesystem (same directory here - see ROADMAP 17.9), so a partially
    written output is never exposed under the final name.

    Returns True only when the final file exists, complete and validated; on
    any failure - encoding error, failed validation, failed replace - the
    temp file is removed, save_path is left untouched (or absent) and False
    is returned.
    """
    temp_path = None
    try:
        temp_path = _temp_path(save_path)
        encoded = False
        try:
            encoded = _encode_image(temp_path, output, jpg_quality, webp_quality)
        except Exception as e:
            logger.debug(f'save_image_atomic: encoding {save_path} failed: {e}')
        if not encoded:
            _remove_quietly(temp_path)
            return False
        try:
            decoded = _decode_image(temp_path)
            valid = _passes_validation(temp_path, decoded, output)
        except Exception:
            valid = False
        if not valid:
            logger.warning(f'save_image_atomic: {save_path} - temp file failed re-open validation '
                           '(undecodable, empty, or wrong geometry); removed without publishing')
            _remove_quietly(temp_path)
            return False
        try:
            os.replace(temp_path, save_path)
        except OSError as e:
            logger.debug(f'save_image_atomic: atomic replace onto {save_path} failed: {e}')
            _remove_quietly(temp_path)
            return False
        return True
    except Exception as e:
        # belt and braces - a save must never raise out of the transaction
        # or leak a temp file, whatever goes wrong above
        logger.debug(f'save_image_atomic: {save_path} failed: {e}')
        if temp_path is not None:
            _remove_quietly(temp_path)
        return False
