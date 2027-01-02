"""
Unit checks for the wide-dtype and color-mode image support.

These checks need no model checkpoint - they exercise the pure helpers that
`RealESRGANer.enhance()` and `inference_realesrgan.py` are built on:

  1. Dtype round-trip  - normalize_to_unit_float() + denormalize_from_unit_float()
                         preserve values for 8/16/32-bit integers and
                         16/32/64-bit floats
  2. Regressions       - 16-bit images whose samples stay below 256 are no
                         longer misread as 8-bit; float images in [0, 1] are
                         no longer divided by 255 (nearly-black output)
  3. Color modes       - CMYK is converted to RGB (cv2 alone reads it raw),
                         while palette, LA, bilevel, 16-bit gray and float
                         files decode correctly
  4. Saving            - dtypes cv2.imwrite cannot write (32-bit int,
                         64-bit float) fall back to Pillow and stay readable
  5. Resizing          - safe_resize() handles dtypes cv2.resize rejects
  6. Extra modes       - YCbCr, LAB, PA and 32-bit signed gray (I) decode
                         correctly alongside the modes from check 3
  7. File formats      - multi-page TIFF (first page), 16-bit RGB PNG,
                         16-bit RGBA TIFF, Radiance HDR (.hdr float32),
                         WebP RGBA and TGA (OpenCV ships no codec, so the
                         Pillow fallback decodes it) all load and a TGA
                         output round-trips through the Pillow writer
  8. Output options    - --jpg_quality/--webp_quality reach both writers
                         (file size responds, WebP 100 is lossless), the
                         GFPGAN prep converts any dtype/alpha to 8-bit
                         BGR over white, and the --compare builder
                         stacks before/after at matched height
  9. CPU memory guards - denormalize_from_unit_float() scales in float32
                         (within 1 LSB of the float64 reference, exact for
                         32-bit scales), tiled and non-tiled enhance() agree
                         pixel-exact through the strip/tile finalization, the
                         legacy tile_process() tensor canvas is kept, and the
                         no-tile CPU canvas warning fires

Usage
-----
    python test_image_modes.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import logging
import numpy as np
import tempfile
import torch
from PIL import Image

import realesrgan.utils as utils_module
from inference_realesrgan import _compare_image, _read_image, _save_image, _to_uint8_bgr
from realesrgan.utils import RealESRGANer, denormalize_from_unit_float, normalize_to_unit_float, safe_resize


def check_dtype_roundtrip():
    """Check 1: value-preserving normalize/denormalize for every supported dtype."""
    print('=== 1. dtype round-trip ===')
    samples = {
        np.uint8: np.array([0, 1, 127, 200, 255], dtype=np.uint8),
        np.uint16: np.array([0, 1, 40000, 65535], dtype=np.uint16),
        np.uint32: np.array([0, 1, 3000000000, 4294967295], dtype=np.uint32),
        np.int16: np.array([0, 1, 200, 32767], dtype=np.int16),
        np.int32: np.array([0, 1, 200, 2147483647], dtype=np.int32),
        np.float16: np.linspace(0.0, 1.0, 8, dtype=np.float16),
        np.float32: np.linspace(0.0, 1.0, 8, dtype=np.float32),
        np.float64: np.linspace(0.0, 1.0, 8, dtype=np.float64),
    }
    ok = True
    for dtype, values in samples.items():
        img = values.reshape(1, -1)
        norm, max_range, out_dtype = normalize_to_unit_float(img)
        back = denormalize_from_unit_float(norm, max_range, out_dtype)
        if not (0.0 <= norm.min() and norm.max() <= 1.0):
            print(f'  FAIL {np.dtype(dtype).name:<10} normalized outside [0, 1]: {norm.min()}..{norm.max()}')
            ok = False
            continue
        if out_dtype != np.dtype(dtype):
            print(f'  FAIL {np.dtype(dtype).name:<10} output dtype changed to {out_dtype}')
            ok = False
            continue
        tol = 2.0 if dtype == np.float16 else max(1.0, 1e-6 * float(max_range))
        if not np.allclose(back.astype(np.float64), img.astype(np.float64), atol=tol):
            print(f'  FAIL {np.dtype(dtype).name:<10} round-trip drift: '
                  f'{np.abs(back.astype(np.float64) - img.astype(np.float64)).max()}')
            ok = False
            continue
        print(f'  OK    {np.dtype(dtype).name:<10} (max_range={max_range:g})')
    return ok


def check_regressions():
    """Check 2: the two mis-normalization bugs the old heuristic had."""
    print('=== 2. mis-normalization regressions ===')
    ok = True

    dark16 = np.zeros((4, 4), dtype=np.uint16)
    dark16[0, 0] = 200
    _, max_range, _ = normalize_to_unit_float(dark16)
    if max_range != 65535:
        print(f'  FAIL 16-bit image with dark samples normalized by {max_range}, expected 65535')
        ok = False
    else:
        print('  OK    16-bit image with samples below 256 still normalized by 65535')

    unit_float = np.linspace(0.0, 1.0, 16, dtype=np.float32).reshape(4, 4)
    norm, max_range, out_dtype = normalize_to_unit_float(unit_float)
    back = denormalize_from_unit_float(norm, max_range, out_dtype)
    if max_range != 1.0 or not np.allclose(back, unit_float, atol=1e-6):
        print(f'  FAIL float32 [0, 1] image: max_range={max_range}')
        ok = False
    else:
        print('  OK    float32 [0, 1] image passes through unchanged')
    return ok


def check_color_modes():
    """Check 3: exotic color modes decode into the expected numpy layouts."""
    print('=== 3. color-mode reading ===')
    tmp = tempfile.mkdtemp()
    ok = True

    cmyk = Image.new('CMYK', (2, 1))
    cmyk.putpixel((0, 0), (10, 20, 30, 40))
    cmyk.putpixel((1, 0), (200, 210, 220, 230))
    p = os.path.join(tmp, 'cmyk.tif')
    cmyk.save(p)
    got = _read_image(p)
    ref = cv2.cvtColor(np.asarray(cmyk.convert('RGB')), cv2.COLOR_RGB2BGR)
    if got is None or got.shape != (1, 2, 3) or not np.array_equal(got, ref):
        print(f'  FAIL  CMYK not converted to BGR: {None if got is None else (got.shape, got.dtype)}')
        ok = False
    else:
        print('  OK    CMYK converted to BGR via Pillow')

    pal = Image.new('P', (2, 1))
    pal.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128])
    pal.putpixel((0, 0), 0)
    pal.putpixel((1, 0), 2)
    pal.info['transparency'] = 2
    p = os.path.join(tmp, 'pal.png')
    pal.save(p)
    got = _read_image(p)
    ref = cv2.cvtColor(np.asarray(pal.convert('RGBA')), cv2.COLOR_RGBA2BGRA)
    if got is None or got.shape != (1, 2, 4) or not np.array_equal(got, ref):
        print(f'  FAIL  transparent palette misread: {None if got is None else (got.shape, got[0].tolist())}')
        ok = False
    else:
        print('  OK    palette with transparency keeps colors and alpha')

    la = Image.new('LA', (2, 1))
    la.putpixel((0, 0), (200, 255))
    la.putpixel((1, 0), (10, 0))
    p = os.path.join(tmp, 'la.png')
    la.save(p)
    got = _read_image(p)
    ref = cv2.cvtColor(np.asarray(la.convert('RGBA')), cv2.COLOR_RGBA2BGRA)
    if got is None or got.shape != (1, 2, 4) or not np.array_equal(got, ref):
        print(f'  FAIL  LA misread: {None if got is None else (got.shape, got[0].tolist())}')
        ok = False
    else:
        print('  OK    grayscale + alpha (LA) keeps the alpha channel')

    simple = {
        '1bit': (Image.new('1', (2, 1), 1), '.png', (1, 2), np.uint8),
        'gray16': (Image.new('I;16', (2, 1), 40000), '.png', (1, 2), np.uint16),
        'float32gray': (Image.fromarray(np.linspace(0, 1, 2, dtype=np.float32).reshape(1, 2),
                                        mode='F'), '.tif', (1, 2), np.float32),
    }
    for name, (im, ext, shape, dtype) in simple.items():
        p = os.path.join(tmp, name + ext)
        im.save(p)
        got = _read_image(p)
        if got is None or got.shape != shape or got.dtype != dtype:
            print(f'  FAIL  {name}: {None if got is None else (got.shape, got.dtype)}')
            ok = False
        else:
            print(f'  OK    {name} reads as {got.dtype}')
    return ok


def check_saving():
    """Check 4: dtypes cv2.imwrite rejects still save (via the Pillow fallback)."""
    print('=== 4. saving exotic dtypes ===')
    tmp = tempfile.mkdtemp()
    ok = True
    cases = {
        'uint32gray.tif': np.full((4, 4), 3000000000, dtype=np.uint32),
        'float64gray.tif': np.linspace(0.0, 1.0, 16, dtype=np.float64).reshape(4, 4),
        'uint16color.png': np.full((4, 4, 3), 40000, dtype=np.uint16),
        'uint8color.png': np.full((4, 4, 3), 200, dtype=np.uint8),
    }
    for name, arr in cases.items():
        p = os.path.join(tmp, name)
        if not _save_image(p, arr):
            print(f'  FAIL  {name}: could not save')
            ok = False
            continue
        back = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if back is None or back.dtype.kind not in 'iuf':
            print(f'  FAIL  {name}: saved but not readable back ({back})')
            ok = False
            continue
        print(f'  OK    {name} saved and readable back as {back.dtype}')
    return ok


def check_extra_color_modes():
    """Check 6: YCbCr, LAB, PA and I decode into the expected numpy layouts."""
    print('=== 6. extra color modes ===')
    tmp = tempfile.mkdtemp()
    ok = True
    rng = np.random.default_rng(11)
    rgb_im = Image.fromarray(rng.integers(0, 256, (1, 2, 3), dtype=np.uint8), mode='RGB')
    cases = {
        'YCbCr': (rgb_im.convert('YCbCr'), (1, 2, 3), np.uint8),
        'LAB': (rgb_im.convert('LAB'), (1, 2, 3), np.uint8),
        'PA': (Image.fromarray(rng.integers(0, 256, (1, 2), dtype=np.uint8),
                               mode='L').convert('PA'), (1, 2, 3), np.uint8),
        'int32gray': (Image.fromarray(np.array([[5, 2000000000]], dtype=np.int32), mode='I'), (1, 2), np.int32),
    }
    for name, (im, shape, dtype) in cases.items():
        p = os.path.join(tmp, name.lower() + '.tif')
        im.save(p)
        got = _read_image(p)
        if got is None or got.shape != shape or got.dtype != dtype:
            print(f'  FAIL  {name}: {None if got is None else (got.shape, got.dtype)}')
            ok = False
        else:
            print(f'  OK    {name} reads as {got.dtype} {got.shape}')
    return ok


def check_file_formats():
    """Check 7: multi-page TIFF, 16-bit RGB/RGBA, HDR, WebP and TGA all load."""
    print('=== 7. file formats ===')
    tmp = tempfile.mkdtemp()
    ok = True
    rng = np.random.default_rng(13)

    page1 = Image.fromarray(rng.integers(0, 256, (2, 1, 3), dtype=np.uint8), mode='RGB')
    page2 = Image.fromarray(rng.integers(0, 256, (2, 1, 3), dtype=np.uint8), mode='RGB')
    p = os.path.join(tmp, 'multi.tif')
    page1.save(p, format='TIFF', save_all=True, append_images=[page2])
    got = _read_image(p)
    ref = cv2.cvtColor(np.asarray(page1), cv2.COLOR_RGB2BGR)
    if got is None or got.shape != (2, 1, 3) or not np.array_equal(got, ref):
        print(f'  FAIL  multi-page TIFF: {None if got is None else (got.shape, got.dtype)}')
        ok = False
    else:
        print('  OK    multi-page TIFF loads its first page')

    for name, (arr, ext) in {
            'rgb16': (rng.integers(0, 65536, (2, 1, 3), dtype=np.uint64).astype(np.uint16), '.png'),
            'rgba16': (rng.integers(0, 65536, (2, 1, 4), dtype=np.uint64).astype(np.uint16), '.tiff'),
    }.items():
        p = os.path.join(tmp, name + ext)
        cv2.imwrite(p, arr)
        got = _read_image(p)
        if got is None or got.shape != arr.shape or got.dtype != np.uint16:
            print(f'  FAIL  {name}: {None if got is None else (got.shape, got.dtype)}')
            ok = False
        else:
            print(f'  OK    {name} keeps 16-bit depth and {arr.shape[2]} channels')

    hdr = (rng.random((2, 1, 3)) * 500).astype(np.float32)
    p = os.path.join(tmp, 'img.hdr')
    cv2.imwrite(p, hdr)
    got = _read_image(p)
    if got is None or got.dtype != np.float32 or not np.allclose(got, hdr, atol=2.0):
        print(f'  FAIL  HDR: {None if got is None else (got.shape, got.dtype, got.max())}')
        ok = False
    else:
        _, max_range, _ = normalize_to_unit_float(got)
        if max_range != float(got.max()):
            print(f'  FAIL  HDR normalized by {max_range}, expected own max {got.max()}')
            ok = False
        else:
            print('  OK    Radiance HDR keeps float32 values above 1 at their own scale')

    webp = Image.fromarray(rng.integers(0, 256, (2, 1, 4), dtype=np.uint8), mode='RGBA')
    p = os.path.join(tmp, 'alpha.webp')
    webp.save(p, format='WEBP')
    got = _read_image(p)
    if got is None or got.shape != (2, 1, 4) or got.dtype != np.uint8:
        print(f'  FAIL  WebP RGBA: {None if got is None else (got.shape, got.dtype)}')
        ok = False
    else:
        print('  OK    WebP with alpha keeps the alpha channel')

    tga_rgb = Image.fromarray(rng.integers(0, 256, (2, 1, 3), dtype=np.uint8), mode='RGB')
    p = os.path.join(tmp, 'img.tga')
    tga_rgb.save(p, format='TGA')
    got = _read_image(p)
    ref = np.asarray(tga_rgb)[:, :, [2, 1, 0]]
    if got is None or got.shape != (2, 1, 3) or not np.array_equal(got, ref):
        print(f'  FAIL  TGA RGB via Pillow fallback: {None if got is None else (got.shape, got.dtype)}')
        ok = False
    else:
        print('  OK    TGA decodes via the Pillow fallback (no OpenCV codec)')

    out = os.path.join(tmp, 'out.tga')
    if not _save_image(out, ref):
        print('  FAIL  TGA output could not be saved')
        ok = False
    else:
        back = np.asarray(Image.open(out))
        if not np.array_equal(back, np.asarray(tga_rgb)):
            print('  FAIL  TGA output saved but pixels differ')
            ok = False
        else:
            print('  OK    TGA output round-trips through the Pillow writer')

    p = os.path.join(tmp, 'not_an_image.txt')
    with open(p, 'w') as f:
        f.write('this is not an image')
    if _read_image(p) is not None:
        print('  FAIL  non-image file was not rejected')
        ok = False
    else:
        print('  OK    non-image file still skipped (None from both readers)')
    return ok


def check_output_options():
    """Check 8: quality options, GFPGAN prep and the --compare builder."""
    print('=== 8. output options (quality, face prep, compare) ===')
    tmp = tempfile.mkdtemp()
    ok = True
    rng = np.random.default_rng(17)
    noise = rng.integers(0, 256, (64, 64, 3), dtype=np.uint64).astype(np.uint8)

    sizes = {}
    for q in (15, 95):
        p = os.path.join(tmp, f'q{q}.jpg')
        if not _save_image(p, noise, jpg_quality=q):
            print(f'  FAIL  jpeg quality {q}: could not save')
            ok = False
            continue
        sizes[q] = os.path.getsize(p)
    if 15 in sizes and 95 in sizes and sizes[15] >= sizes[95]:
        print(f'  FAIL  jpeg q15 ({sizes[15]}B) not smaller than q95 ({sizes[95]}B)')
        ok = False
    else:
        print('  OK    --jpg_quality reaches the writer (q15 file smaller than q95)')

    p = os.path.join(tmp, 'lossless.webp')
    if not _save_image(p, noise, webp_quality=101):
        print('  FAIL  webp quality 101: could not save')
        ok = False
    else:
        back = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if back is None or not np.array_equal(back, noise):
            print('  FAIL  webp quality 101 is not lossless')
            ok = False
        else:
            print('  OK    --webp_quality above 100 stays lossless (pixel-identical round trip)')

    p = os.path.join(tmp, 'tiny.webp')
    if not _save_image(p, noise, webp_quality=10):
        print('  FAIL  webp quality 10: could not save')
        ok = False
    elif os.path.getsize(p) >= os.path.getsize(os.path.join(tmp, 'lossless.webp')):
        print('  FAIL  webp quality 10 not smaller than the lossless file')
        ok = False
    else:
        print('  OK    --webp_quality 10 compresses (lossy file smaller than lossless)')

    wide = np.array([[255, 32768], [1, 65535]], dtype=np.uint16)
    got = _to_uint8_bgr(wide)
    if got.shape != (2, 2, 3) or got.dtype != np.uint8 or got[1, 1, 0] != 255 or got[0, 1, 0] not in (127, 128):
        print(f'  FAIL  16-bit GFPGAN prep: {None if got is None else (got.shape, got.dtype, got[1, 1, 0])}')
        ok = False
    else:
        print('  OK    16-bit input rescaled to 8-bit BGR for GFPGAN (65535 -> 255)')

    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[:, :, 2] = 255
    rgba[:, :, 3] = 128
    got = _to_uint8_bgr(rgba)
    px = got[0, 0].tolist()
    if px[0] not in (126, 127, 128) or px[1] not in (126, 127, 128) or px[2] != 255:
        print(f'  FAIL  RGBA GFPGAN prep over white: {px}')
        ok = False
    else:
        print('  OK    RGBA input composited over white for GFPGAN')

    gray = np.array([[0, 128], [255, 64]], dtype=np.uint8)
    got = _to_uint8_bgr(gray)
    if got.shape != (2, 2, 3) or not np.array_equal(got[:, :, 0], gray):
        print(f'  FAIL  grayscale GFPGAN prep: {got.shape}')
        ok = False
    else:
        print('  OK    grayscale input expanded to 3 channels for GFPGAN')

    original = np.array([[1, 65535], [32768, 100]], dtype=np.uint16)
    upscaled = rng.integers(0, 256, (8, 4, 3), dtype=np.uint8)
    got = _compare_image(original, upscaled)
    if got.shape != (8, 8 + 3 + 4, 3) or got.dtype != np.uint8:
        print(f'  FAIL  compare shape: {None if got is None else (got.shape, got.dtype)}')
        ok = False
    elif not (got[:, 8:11] == 255).all():
        print('  FAIL  compare separator column is not white')
        ok = False
    else:
        print('  OK    --compare stacks before/after at matched height with a white separator')
    return ok


def check_safe_resize():
    """Check 5: safe_resize covers dtypes cv2.resize rejects."""
    print('=== 5. resize guard ===')
    ok = True
    cases = {
        np.uint32: np.full((4, 4), 3000000000, dtype=np.uint32),
        np.int32: np.full((4, 4), 2000000000, dtype=np.int32),
        np.float16: np.linspace(0.0, 1.0, 16, dtype=np.float16).reshape(4, 4),
        np.float64: np.linspace(0.0, 1.0, 16, dtype=np.float64).reshape(4, 4),
    }
    for dtype, arr in cases.items():
        out = safe_resize(arr, (8, 8))
        if out.dtype != np.dtype(dtype) or out.shape != (8, 8):
            print(f'  FAIL  {np.dtype(dtype).name}: {out.dtype} {out.shape}')
            ok = False
            continue
        if not np.isfinite(out.astype(np.float64)).all():
            print(f'  FAIL  {np.dtype(dtype).name}: non-finite values after resize')
            ok = False
            continue
        print(f'  OK    {np.dtype(dtype).name} resized with dtype preserved')
    return ok


class _TripleNearestUpscaler(torch.nn.Module):
    """Stub SR model: returns a 3x nearest-neighbor copy of its [0, 1] input,
    enough to drive RealESRGANer.enhance() through every code path without a
    real checkpoint."""

    def forward(self, x):
        return x.repeat_interleave(3, dim=2).repeat_interleave(3, dim=3).clamp(0, 1)


def _make_stub_restorer(tile):
    """Build a RealESRGANer around the stub model, saved as a bare state_dict."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'stub.pth')
        torch.save({'params': _TripleNearestUpscaler().state_dict()}, path)
        return RealESRGANer(
            scale=3,
            model_path=path,
            model=_TripleNearestUpscaler(),
            tile=tile,
            tile_pad=2,
            pre_pad=0,
            half=False,
            device=torch.device('cpu'),
            show_tile_progress=False)


def check_cpu_memory_guards():
    """Check 9: CPU memory behavior of the OOM-recovery redesign - the
    float32 fast path in denormalize_from_unit_float stays within 1 LSB of
    the float64 reference (and exact for integer sources), tiled and non-tiled
    enhance() produce identical final-dtype output through the new per-strip
    / per-tile finalization, the legacy tensor canvas of tile_process() is
    kept, and the no-tile CPU warning fires."""
    print('=== 9. CPU memory guards (float32 denormalize, strip/tile finalization) ===')
    ok = True
    rng = np.random.default_rng(7)
    norms = rng.random(4096).astype(np.float32)
    for max_range, out_dtype in [(255.0, np.dtype(np.uint8)), (65535.0, np.dtype(np.uint16)),
                                 (32767.0, np.dtype(np.int16))]:
        got = denormalize_from_unit_float(norms, max_range, out_dtype)
        reference = np.clip(np.rint(norms.astype(np.float64) * float(max_range)), 0,
                            np.iinfo(out_dtype).max).astype(out_dtype)
        diff = np.abs(got.astype(np.int64) - reference.astype(np.int64))
        if diff.max() > 1:
            print(f'  FAIL  float32 denormalize deviates {diff.max()} LSB from float64 at '
                  f'max_range={max_range:g}')
            ok = False
        else:
            print(f'  OK    float32 denormalize within 1 LSB of float64 at max_range={max_range:g}')
    u32 = denormalize_from_unit_float(norms, 4294967295.0, np.dtype(np.uint32))
    reference = np.clip(np.rint(norms.astype(np.float64) * 4294967295.0), 0, 4294967295).astype(np.uint32)
    if not np.array_equal(u32, reference):
        print('  FAIL  32-bit scale no longer exact (float64 path regressed)')
        ok = False
    else:
        print('  OK    32-bit scale stays exact through the float64 path')

    img = rng.integers(0, 256, (13, 11, 3), dtype=np.uint8)
    tiled, mode_t = _make_stub_restorer(4).enhance(img)
    full, mode_f = _make_stub_restorer(0).enhance(img)
    reference = img[np.arange(39) // 3][:, np.arange(33) // 3, :]
    if mode_t != 'RGB' or mode_f != 'RGB' or tiled.shape != (39, 33, 3) or full.shape != (39, 33, 3):
        print(f'  FAIL  unexpected output shape/mode: tiled {tiled.shape} {mode_t}, full {full.shape} {mode_f}')
        ok = False
    elif not (np.array_equal(tiled, full) and np.array_equal(tiled, reference)):
        print('  FAIL  tiled and non-tiled enhance() disagree (or miss the nearest-neighbor reference)')
        ok = False
    else:
        print('  OK    tiled and non-tiled enhance() are identical and pixel-exact (uint8)')

    img16 = rng.integers(0, 65536, (6, 5, 3), dtype=np.uint16)
    tiled16, _ = _make_stub_restorer(3).enhance(img16)
    full16, _ = _make_stub_restorer(0).enhance(img16)
    if tiled16.dtype != np.uint16 or not np.array_equal(tiled16, full16):
        print(f'  FAIL  16-bit tiled/finalize round-trip broken (dtype {tiled16.dtype})')
        ok = False
    else:
        print('  OK    16-bit input survives tile finalization value-exact (uint16)')

    img_rgba = rng.integers(0, 256, (6, 5, 4), dtype=np.uint8)
    out_rgba, mode_rgba = _make_stub_restorer(3).enhance(img_rgba)
    ref_rgb = img_rgba[np.arange(18) // 3][:, :, :3][:, np.arange(15) // 3, :]
    ref_alpha = img_rgba[np.arange(18) // 3][:, :, 3][:, np.arange(15) // 3]
    if mode_rgba != 'RGBA' or out_rgba.shape != (18, 15, 4) \
            or not (np.array_equal(out_rgba[..., :3], ref_rgb) and np.array_equal(out_rgba[..., 3], ref_alpha)):
        print('  FAIL  RGBA tiled finalization (color or alpha channel) wrong')
        ok = False
    else:
        print('  OK    RGBA tiled finalization keeps color and alpha pixel-exact')

    img_gray = rng.integers(0, 256, (6, 5), dtype=np.uint8)
    out_gray, mode_gray = _make_stub_restorer(3).enhance(img_gray)
    ref_gray = img_gray[np.arange(18) // 3][:, np.arange(15) // 3]
    if mode_gray != 'L' or out_gray.dtype != np.uint8 or not np.array_equal(out_gray, ref_gray):
        print('  FAIL  grayscale tiled finalization wrong')
        ok = False
    else:
        print('  OK    grayscale tiled finalization stays pixel-exact (L mode)')

    restorer = _make_stub_restorer(4)
    restorer.pre_process(np.zeros((6, 5, 3), dtype=np.float32))
    restorer.tile_process()
    if not (isinstance(restorer.output, torch.Tensor) and tuple(restorer.output.shape) == (1, 3, 18, 15)):
        print(f'  FAIL  legacy tile_process() canvas changed: {type(restorer.output)} {restorer.output.shape}')
        ok = False
    else:
        print('  OK    legacy tile_process() keeps the (1, 3, H*scale, W*scale) tensor canvas')

    records = []
    capture = logging.Handler()
    capture.emit = lambda record: records.append(record.getMessage())
    warn_logger = logging.getLogger('realesrgan.utils')
    original_threshold = utils_module._CPU_NO_TILE_WARN_BYTES
    warn_logger.addHandler(capture)
    utils_module._CPU_NO_TILE_WARN_BYTES = 1
    try:
        _make_stub_restorer(0).enhance(np.zeros((4, 4, 3), dtype=np.uint8))
        if not any('CPU run without tiling' in message for message in records):
            print(f'  FAIL  no-tile CPU warning missing (got {records})')
            ok = False
        else:
            print('  OK    no-tile CPU canvas warning fires')
    finally:
        utils_module._CPU_NO_TILE_WARN_BYTES = original_threshold
        warn_logger.removeHandler(capture)
    return ok


def main():
    """Run all checks and exit non-zero on any failure."""
    ok = check_dtype_roundtrip()
    ok = check_regressions() and ok
    ok = check_color_modes() and ok
    ok = check_saving() and ok
    ok = check_safe_resize() and ok
    ok = check_extra_color_modes() and ok
    ok = check_file_formats() and ok
    ok = check_output_options() and ok
    ok = check_cpu_memory_guards() and ok
    if not ok:
        print('\nimage mode checks FAILED')
        sys.exit(1)
    print('\nAll image dtype and color-mode checks passed.')


if __name__ == '__main__':
    main()
