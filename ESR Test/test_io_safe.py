"""
Transactional output checks for realesrgan.io_safe.save_image_atomic().

Complements test_image_modes.py (which covers the shared encoding behavior).
save_image_atomic() wraps the same cv2-then-Pillow writer in a transaction:
temp file in the destination directory -> re-open and decode -> validate ->
atomic os.replace() onto the final path. No model checkpoint is needed.

What it checks:

  1. Successful atomic write  - True result, pixel-exact published file, the
     temp file named <stem>.<pid>.part-<n><ext> in the same directory as the
     target, and no leftover .part- artifacts after publish or overwrite
  2. Failure cleanup          - an unwritable target directory, an
     unsupported input layout and a final path occupied by a directory all
     return False leaving neither a final file nor temp leftovers
  3. Corruption detection     - a temp write of garbage bytes (a simulated
     crashed encoder) and a temp write of a valid but wrong-sized image are
     both caught by the re-open validation, cleaned up, never published
  4. Quality pass-through     - jpg_quality / webp_quality reach the writer
     through the transaction (file size responds, WebP 100+ stays lossless)
  5. Wide dtypes and alpha    - RGBA (8-bit), 16-bit color and gray, float32
     and float64, and uint32 (Pillow I-mode int32 cast) all publish with
     geometry preserved
  6. Pillow decode fallback   - a TGA output (no OpenCV codec) validates
     through the Pillow reader, so the fallback writer can still publish

Usage
-----
    python test_io_safe.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import glob
import numpy as np
import tempfile

import realesrgan.io_safe as io_safe
from realesrgan.io_safe import save_image_atomic


def _leftovers(tmp):
    """Every .part- artifact left behind in a directory (temp files must never survive)."""
    return glob.glob(os.path.join(tmp, '*.part-*'))


def check_atomic_write():
    """Check 1: a successful save publishes a validated file and no temp leftovers."""
    print('=== 1. successful atomic write ===')
    tmp = tempfile.mkdtemp()
    ok = True
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (8, 6, 3), dtype=np.uint8)
    save_path = os.path.join(tmp, 'photo_out.png')

    # spy on the encoder to record the temp path actually used, without
    # changing what gets written
    original_encode = io_safe._encode_image
    recorded = {}

    def _spy(path, output, jpg_quality=None, webp_quality=None):
        recorded['path'] = path
        return original_encode(path, output, jpg_quality, webp_quality)

    io_safe._encode_image = _spy
    try:
        result = save_image_atomic(save_path, img)
    finally:
        io_safe._encode_image = original_encode

    temp_path = recorded.get('path', '')
    stem, ext = os.path.splitext(os.path.basename(save_path))
    temp_name = os.path.basename(temp_path)
    if result is not True:
        print(f'  FAIL  returned {result!r}, expected True')
        ok = False
    else:
        print('  OK    returned True for a plain 8-bit BGR save')
    if os.path.dirname(temp_path) != tmp or not temp_name.startswith(f'{stem}.{os.getpid()}.part-') \
            or not temp_name.endswith(ext):
        print(f'  FAIL  temp path not <stem>.<pid>.part-<n><ext> in the target dir: {temp_path}')
        ok = False
    else:
        print(f'  OK    temp file {temp_name} lives in the target dir, distinguishable from the output')
    back = cv2.imread(save_path, cv2.IMREAD_UNCHANGED)
    if back is None or not np.array_equal(back, img):
        print(f'  FAIL  published file missing or pixel-damaged: {None if back is None else back.shape}')
        ok = False
    else:
        print('  OK    published file decodes back pixel-exact (PNG, lossless)')
    if _leftovers(tmp) or sorted(os.listdir(tmp)) != ['photo_out.png']:
        print(f'  FAIL  leftovers after publish: {_leftovers(tmp)} {os.listdir(tmp)}')
        ok = False
    else:
        print('  OK    temp file consumed by the publish - only the final file remains')

    gray = rng.integers(0, 256, (4, 3), dtype=np.uint8)
    gray_path = os.path.join(tmp, 'gray.png')
    if save_image_atomic(gray_path, gray) is not True:
        print('  FAIL  2D grayscale save returned False')
        ok = False
    elif not np.array_equal(cv2.imread(gray_path, cv2.IMREAD_UNCHANGED), gray):
        print('  FAIL  2D grayscale round-trip damaged pixels')
        ok = False
    else:
        print('  OK    2D grayscale save publishes and round-trips exactly')

    if save_image_atomic(save_path, img) is not True \
            or not np.array_equal(cv2.imread(save_path, cv2.IMREAD_UNCHANGED), img) \
            or _leftovers(tmp):
        print('  FAIL  overwrite of an existing final file left damage or leftovers')
        ok = False
    else:
        print('  OK    re-saving over an existing final file stays atomic and clean')
    return ok


def check_failure_cleanup():
    """Check 2: failed saves return False and leave neither final files nor temp leftovers."""
    print('=== 2. failure cleanup ===')
    tmp = tempfile.mkdtemp()
    ok = True
    img = np.full((4, 4, 3), 128, dtype=np.uint8)

    # (a) unwritable target directory. root ignores directory write bits, so
    # under root the path is routed through a regular file instead - the
    # temp write fails either way.
    as_root = hasattr(os, 'geteuid') and os.geteuid() == 0
    if as_root:
        blocker = os.path.join(tmp, 'blocker')
        with open(blocker, 'w'):
            pass
        save_path = os.path.join(blocker, 'out.png')
        how = 'parent path passes through a regular file (running as root)'
    else:
        os.chmod(tmp, 0o500)
        save_path = os.path.join(tmp, 'out.png')
        how = 'target directory chmod 0o500'
    result = save_image_atomic(save_path, img)
    if not as_root:
        os.chmod(tmp, 0o700)
    if result is not False or os.path.exists(save_path) or _leftovers(tmp):
        print(f'  FAIL  unwritable dir ({how}): result={result!r}, final exists={os.path.exists(save_path)}, '
              f'leftovers={_leftovers(tmp)}')
        ok = False
    else:
        print(f'  OK    unwritable target dir ({how}) - False, no final file, no temp leftovers')

    # (b) input layout no writer accepts (2-channel) - the underlying writer
    # raises, and the transaction must contain that instead of crashing
    save_path = os.path.join(tmp, 'two_channel.png')
    result = save_image_atomic(save_path, np.zeros((4, 4, 2), dtype=np.uint8))
    if result is not False or os.path.exists(save_path) or _leftovers(tmp):
        print(f'  FAIL  2-channel input: result={result!r}, final exists={os.path.exists(save_path)}, '
              f'leftovers={_leftovers(tmp)}')
        ok = False
    else:
        print('  OK    2-channel input (writer raises) contained - False, nothing written')

    # (c) final path occupied by a directory - the temp write is fully valid,
    # but the atomic replace cannot go through and must clean up after itself
    save_path = os.path.join(tmp, 'occupied.png')
    os.mkdir(save_path)
    result = save_image_atomic(save_path, img)
    if result is not False or not os.path.isdir(save_path) or _leftovers(tmp):
        print(f'  FAIL  directory-occupied final path: result={result!r}, leftovers={_leftovers(tmp)}')
        ok = False
    else:
        print('  OK    final path occupied by a directory - False, temp removed, directory untouched')
    return ok


def check_validation_rejects_bad_write():
    """Check 3: the re-open validation catches corrupted or wrong-sized temp writes."""
    print('=== 3. corruption detection via re-open validation ===')
    tmp = tempfile.mkdtemp()
    ok = True
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (8, 6, 3), dtype=np.uint8)
    original_encode = io_safe._encode_image

    def _garbage(path, output, jpg_quality=None, webp_quality=None):
        # simulate an encoder that crashed mid-write and left nonsense bytes
        with open(path, 'wb') as f:
            f.write(b'corrupted encoder output - not a decodable image at all')
        return True

    def _wrong_size(path, output, jpg_quality=None, webp_quality=None):
        # a perfectly valid image, but not the one that was handed in
        return original_encode(path, rng.integers(0, 256, (9, 7, 3), dtype=np.uint8), jpg_quality, webp_quality)

    for name, fake in [('garbage bytes', _garbage), ('wrong dimensions', _wrong_size)]:
        save_path = os.path.join(tmp, name.replace(' ', '_') + '.png')
        io_safe._encode_image = fake
        try:
            result = save_image_atomic(save_path, img)
        finally:
            io_safe._encode_image = original_encode
        if result is not False or os.path.exists(save_path) or _leftovers(tmp):
            print(f'  FAIL  {name} temp write was published or not cleaned: result={result!r}, '
                  f'final exists={os.path.exists(save_path)}, leftovers={_leftovers(tmp)}')
            ok = False
        else:
            print(f'  OK    {name} temp write caught by validation - False, temp removed, never published')
    return ok


def check_quality_passthrough():
    """Check 4: jpg_quality / webp_quality reach the writer through the transaction."""
    print('=== 4. quality pass-through ===')
    tmp = tempfile.mkdtemp()
    ok = True
    rng = np.random.default_rng(17)
    noise = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)

    sizes = {}
    for q in (15, 95):
        p = os.path.join(tmp, f'q{q}.jpg')
        if save_image_atomic(p, noise, jpg_quality=q) is not True:
            print(f'  FAIL  jpeg quality {q}: save failed')
            ok = False
            continue
        sizes[q] = os.path.getsize(p)
    if 15 in sizes and 95 in sizes and sizes[15] >= sizes[95]:
        print(f'  FAIL  jpeg q15 ({sizes[15]}B) not smaller than q95 ({sizes[95]}B)')
        ok = False
    elif 15 in sizes and 95 in sizes:
        print('  OK    jpg_quality reaches the writer through the transaction (q15 smaller than q95)')

    p = os.path.join(tmp, 'lossless.webp')
    if save_image_atomic(p, noise, webp_quality=101) is not True:
        print('  FAIL  webp quality 101: save failed')
        ok = False
    else:
        back = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if back is None or not np.array_equal(back, noise):
            print('  FAIL  webp_quality=101 did not stay lossless')
            ok = False
        else:
            print('  OK    webp_quality=101 stays lossless (pixel-identical round trip)')

    p10 = os.path.join(tmp, 'tiny.webp')
    if save_image_atomic(p10, noise, webp_quality=10) is not True:
        print('  FAIL  webp quality 10: save failed')
        ok = False
    elif os.path.getsize(p10) >= os.path.getsize(os.path.join(tmp, 'lossless.webp')):
        print('  FAIL  webp_quality=10 file not smaller than the lossless file')
        ok = False
    else:
        print('  OK    webp_quality=10 compresses (lossy file smaller than lossless)')
    return ok


def check_dtypes_and_alpha():
    """Check 5: RGBA, 16-bit, float and uint32 images publish with geometry intact."""
    print('=== 5. wide dtypes and alpha ===')
    tmp = tempfile.mkdtemp()
    ok = True
    rng = np.random.default_rng(19)
    cases = {
        'rgba8.png': (rng.integers(0, 256, (6, 5, 4), dtype=np.uint8), 'exact'),
        'rgb16.png': (rng.integers(0, 65536, (6, 5, 3), dtype=np.uint64).astype(np.uint16), 'exact'),
        'gray16.tiff': (rng.integers(0, 65536, (6, 5), dtype=np.uint64).astype(np.uint16), 'exact'),
        'float32.tif': (rng.random((6, 5)).astype(np.float32), 'float'),
        'float64.tif': (rng.random((6, 5)), 'float'),
        'uint32.tif': (rng.integers(0, 4000, (6, 5), dtype=np.uint32), 'wideint'),
    }
    for name, (arr, kind) in cases.items():
        p = os.path.join(tmp, name)
        if save_image_atomic(p, arr) is not True:
            print(f'  FAIL  {name}: save failed')
            ok = False
            continue
        back = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if back is None:
            back = io_safe._decode_image_pillow(p)
        if back is None or back.shape != arr.shape:
            print(f'  FAIL  {name}: not readable back with the same geometry '
                  f'({None if back is None else back.shape} vs {arr.shape})')
            ok = False
            continue
        if kind == 'exact' and not np.array_equal(back, arr):
            print(f'  FAIL  {name}: pixels changed ({back.dtype})')
            ok = False
            continue
        if kind == 'float' and not np.allclose(back.astype(np.float64), arr.astype(np.float64), atol=1e-5):
            print(f'  FAIL  {name}: float values drifted')
            ok = False
            continue
        if kind == 'wideint' and (back.dtype.kind not in 'iu'
                                  or not np.allclose(back.astype(np.float64), arr.astype(np.float64))):
            print(f'  FAIL  {name}: wide-int values changed ({back.dtype})')
            ok = False
            continue
        print(f'  OK    {name} published and reads back as {back.dtype} {back.shape}')
    return ok


def check_pillow_decode_fallback():
    """Check 6: TGA output validates through the Pillow reader (no OpenCV codec)."""
    print('=== 6. Pillow decode fallback in validation ===')
    tmp = tempfile.mkdtemp()
    ok = True
    rng = np.random.default_rng(23)
    rgb = rng.integers(0, 256, (4, 3, 3), dtype=np.uint8)
    p = os.path.join(tmp, 'out.tga')
    if save_image_atomic(p, rgb[:, :, [2, 1, 0]]) is not True:
        print('  FAIL  TGA save failed (cv2 cannot write it - Pillow fallback plus validation needed)')
        ok = False
    else:
        from PIL import Image

        back = np.asarray(Image.open(p))
        if not np.array_equal(back, rgb):
            print('  FAIL  TGA saved but pixels differ')
            ok = False
        else:
            print('  OK    TGA output published - validation decoded the temp file via the Pillow reader')
    return ok


def main():
    """Run all checks and exit non-zero on any failure."""
    ok = check_atomic_write()
    ok = check_failure_cleanup() and ok
    ok = check_validation_rejects_bad_write() and ok
    ok = check_quality_passthrough() and ok
    ok = check_dtypes_and_alpha() and ok
    ok = check_pillow_decode_fallback() and ok
    if not ok:
        print('\nio_safe transactional-save checks FAILED')
        sys.exit(1)
    print('\nAll transactional save (io_safe) checks passed.')


if __name__ == '__main__':
    main()
