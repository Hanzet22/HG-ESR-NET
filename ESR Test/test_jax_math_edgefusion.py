"""
Section 8.1.3 edge-aware fusion / mask-guided blending conformance for
realesrgan/jax_math.py (ROADMAP 8.1.3 bullet 5, composed on top of the
8.1.2 gradient operators and the 8.1.3 unsharp family).

Validates:

  1. edge_mask     - bright square on dark background: mask is 1.0 on the
                     square's edge band, 0.0 in the flat interior and the
                     background; threshold_pct sweep 50/80/95 strictly
                     decreases coverage on a smooth-gradient fixture;
                     2-D grayscale and 3-channel input accepted; float32
                     {0, 1} output in [0, 1]; HEURISTIC scope documented
  2. guided_fusion - detail values where mask=1, smooth values where
                     mask=0, exact hand-computed values on a 4x4 case;
                     feathered transition strictly between the two paths
                     and monotone across it; dtype preserved; shape/dtype/
                     mask mismatches rejected
  3. adaptive_sharpen - the composed use case: edge gradient magnitude
                     grows while flat-region std stays within +-10%
                     (deep patches bit-identical by default); amount=0 is
                     bit-identical to the input; smooth_amount engages the
                     gaussian flat path
  4. Registry      - FILTER_OPS['edge_fusion'] present and citing 8.1.3

Usage
-----
    python test_jax_math_edgefusion.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

_OK = 0


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


def _square():
    sq = np.zeros((32, 32), dtype=np.uint8)
    sq[8:24, 8:24] = 255
    return sq


def check_edge_mask():
    print('=== 1. section 8.1.3 edge_mask (heuristic percentile mask) ===')
    from realesrgan.jax_math import edge_mask

    sq = _square()
    mask = edge_mask(sq, method='sobel', threshold_pct=80)
    assert mask.shape == sq.shape and mask.dtype == np.float32
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    assert set(np.unique(mask)) <= {0.0, 1.0}
    ok('2-D uint8 accepted: float32 binary mask, shape = grayscale shape, '
       'values in {0.0, 1.0} within [0, 1]')

    # a hard step is nonzero in sobel's 3-px band, so the ideal edge lines
    # AND their neighbours on both sides must all be lit
    edge_px = ([(8, c) for c in range(9, 23)] + [(23, c) for c in range(9, 23)] + [(r, 8) for r in range(9, 23)] +
               [(r, 23) for r in range(9, 23)])
    assert all(mask[r, c] == 1.0 for r, c in edge_px), 'square edge ring must be 1.0'
    ok(f'square edge ring fully lit ({len(edge_px)} px on the 4 ideal edge lines '
       '-> 1.0, band widened by the 3x3 dilation)')

    assert mask[12, 12] == 0.0 and mask[2, 2] == 0.0, 'flat interior/background must stay 0.0'
    cover = float(mask.mean())
    assert cover < 0.35, cover
    ok(f'flat interior (12,12) and background (2,2) stay 0.0; coverage {cover:.1%} '
       'of the image (edges are bands, not blobs)')

    m0 = edge_mask(sq, dilate_px=0)
    m2 = edge_mask(sq, dilate_px=2)
    assert m0.sum() < mask.sum() < m2.sum()
    ok(f'dilate_px widens the band monotonically ({int(m0.sum())} -> {int(mask.sum())} '
       f'-> {int(m2.sum())} lit px at 0/1/2 iterations)')

    c3 = np.stack([sq] * 3, axis=2)
    mask3 = edge_mask(c3, threshold_pct=80)
    assert mask3.shape == sq.shape and mask3.dtype == np.float32
    assert np.array_equal(mask3, mask), 'BGR stack of a gray image must give the same mask'
    f32 = sq.astype(np.float32) / 255.0
    fmask = edge_mask(f32, threshold_pct=80)
    assert fmask.dtype == np.float32 and np.array_equal(fmask, mask)
    ok('3-channel BGR and float32 [0,1] accepted: the mask is the 2-D '
       'grayscale-projection map, identical to the gray result (percentile '
       'threshold is scale-relative)')

    # smooth quadratic ramp: gradient energy spread over the whole image so
    # the percentile sweep separates (the square fixture's magnitude is >90%
    # exact zeros, pinning several percentiles to 0)
    ys, xs = np.mgrid[0:64, 0:64]
    ramp = ((xs * xs + ys * ys) / 31.0).astype(np.float32)
    covers = [float(edge_mask(ramp, threshold_pct=p, dilate_px=0).mean()) for p in (50, 80, 95)]
    assert covers[0] > covers[1] > covers[2], covers
    ok('threshold_pct sweep 50/80/95 strictly decreases coverage: ' + ' -> '.join(f'{c:.1%}' for c in covers) +
       ' (relative percentile threshold)')

    for bad in ({'threshold_pct': -1}, {'threshold_pct': 101}, {'dilate_px': -1}):
        try:
            edge_mask(sq, **bad)
            sys.exit(f'FAIL - edge_mask accepted invalid arg {bad}')
        except ValueError:
            pass
    ok('threshold_pct outside [0, 100] and negative dilate_px rejected')

    assert 'HEURISTIC' in edge_mask.__doc__ and 'segmentation' in edge_mask.__doc__.lower()
    ok('docstring states the honest scope: a HEURISTIC edge mask, NOT a segmentation')


def check_guided_fusion():
    print('=== 2. section 8.1.3 guided_fusion (mask-guided blending) ===')
    from realesrgan.jax_math import guided_fusion

    # 4x4, feather=0 (mask used verbatim): hand-computed expected values.
    # alpha in {0, 0.25, 0.5, 1} and dyadic pixel values keep the blend
    # exact in binary floating point, so the assert below is bit-exact.
    detail = np.tile(np.array([[1.0, 0.75, 1.0, 0.5]], dtype=np.float32), (4, 1))
    smooth = np.tile(np.array([[0.25, 0.0, 0.25, 0.0]], dtype=np.float32), (4, 1))
    mask = np.tile(np.array([[1.0, 0.5, 0.25, 0.0]], dtype=np.float32), (4, 1))
    fused = guided_fusion(detail, smooth, mask, feather=0)
    expected = np.tile(np.array([[1.0, 0.375, 0.4375, 0.0]], dtype=np.float32), (4, 1))
    assert fused.dtype == np.float32 and fused.shape == (4, 4)
    assert np.array_equal(fused, expected), fused
    ok('4x4 feather=0: fused = alpha*detail + (1-alpha)*smooth EXACTLY '
       '(mask 1.0 -> detail 1.0, 0.5 -> 0.375, 0.25 -> 0.4375, 0.0 -> smooth 0.0; '
       'dyadic values, bit-exact equality)')

    rng = np.random.default_rng(11)
    base = rng.uniform(0.2, 0.8, (24, 24)).astype(np.float32)
    det = np.clip(base + rng.uniform(0.0, 0.4, base.shape), 0.0, 1.0).astype(np.float32)
    smo = cv2.GaussianBlur(base, (0, 0), 1.5).astype(np.float32)
    bmask = (rng.random((24, 24)) > 0.5).astype(np.float32)
    out = guided_fusion(det, smo, bmask, feather=0)
    assert np.array_equal(out[bmask == 1.0], det[bmask == 1.0])
    assert np.array_equal(out[bmask == 0.0], smo[bmask == 0.0])
    ok('binary mask, feather=0: mask==1 pixels are EXACTLY the detail path, '
       'mask==0 pixels EXACTLY the smooth path (random 24x24 fixture)')

    # feathered seam: detail=1 left half, smooth=0 right half
    det1 = np.ones((8, 16), dtype=np.float32)
    smo1 = np.zeros((8, 16), dtype=np.float32)
    hmask = np.zeros((8, 16), dtype=np.float32)
    hmask[:, :8] = 1.0
    fout = guided_fusion(det1, smo1, hmask, feather=1.0)
    assert fout.shape == hmask.shape and fout.dtype == np.float32
    assert np.all(fout[:, :4] == 1.0), 'deep detail side must be exact'
    assert np.all(fout[:, 12:] == 0.0), 'deep smooth side must be exact'
    zone = fout[0, 6:10]
    assert np.all((zone > 0.0) & (zone < 1.0)), zone
    assert np.all(np.diff(fout[0]) <= 1e-7), 'feathered alpha must be monotone across the seam'
    ok('feather=1: mask blurred into a continuous alpha - columns 0-3 exactly '
       'detail, 12-15 exactly smooth, the transition strictly between and '
       'monotone (no hard seam, per the 8.1.4 continuous-blend rule)')

    # dtype preservation
    d8 = np.clip(det1 * 255.0, 0, 255).astype(np.uint8)
    s8 = np.clip(smo1 * 255.0, 0, 255).astype(np.uint8)
    f8 = guided_fusion(d8, s8, hmask, feather=0)
    assert f8.dtype == np.uint8 and f8.shape == d8.shape
    f64 = guided_fusion(det1.astype(np.float64), smo1.astype(np.float64), hmask, feather=0)
    assert f64.dtype == np.float64
    ok('uint8 and float64 paths: dtype preserved (uint8 blended in float64 then '
       'round-half-even + clipped back)')

    c3 = guided_fusion(np.stack([d8] * 3, axis=2), np.stack([s8] * 3, axis=2), hmask, feather=0)
    assert c3.shape == (8, 16, 3) and c3.dtype == np.uint8
    assert np.array_equal(c3[..., 0], f8), 'one per-pixel alpha must hit all channels identically'
    ok('3-channel input: one per-pixel alpha applied jointly to all channels '
       '(channel 0 equals the 2-D result exactly - no per-channel seam shift)')

    try:
        guided_fusion(det1, smo1.astype(np.float64), hmask, feather=0)
        sys.exit('FAIL - mixed dtypes accepted')
    except ValueError as e:
        assert 'dtype' in str(e), str(e)
    try:
        guided_fusion(det1, smo1[:6], hmask, feather=0)
        sys.exit('FAIL - shape mismatch accepted')
    except ValueError as e:
        assert 'shape' in str(e), str(e)
    try:
        guided_fusion(det1, smo1, hmask[2:, :], feather=0)
        sys.exit('FAIL - wrong mask shape accepted')
    except ValueError as e:
        assert 'mask' in str(e), str(e)
    try:
        guided_fusion(det1, smo1, hmask * 255.0, feather=0)
        sys.exit('FAIL - out-of-range mask accepted')
    except ValueError as e:
        assert '0, 1' in str(e), str(e)
    try:
        guided_fusion(det1, smo1, hmask, feather=-1.0)
        sys.exit('FAIL - negative feather accepted')
    except ValueError:
        pass
    ok('mixed dtypes / mismatched shapes / wrong mask shape / mask values '
       'outside [0, 1] / negative feather all rejected with ValueError')


def check_adaptive_sharpen():
    print('=== 3. section 8.1.3 adaptive_sharpen (the composed use case) ===')
    from realesrgan.jax_math import adaptive_sharpen, gradient_operators

    def max_grad(a):
        return float(gradient_operators(a, kind='sobel')[0].max())

    # a KNOWN radius-2 blur (soft edges to sharpen) plus weak noise so the
    # flat regions have a real, nonzero variance to preserve. The noise's
    # sobel magnitude (~<=10) sits far below the 80th-percentile threshold
    # (edge-band dominated), so flat pixels are never masked as edges.
    rng = np.random.default_rng(5)
    sq = np.zeros((96, 96), dtype=np.float32)
    sq[24:72, 24:72] = 255.0
    img = cv2.GaussianBlur(sq, (0, 0), 2) + rng.uniform(-1.5, 1.5, (96, 96)) \
        .astype(np.float32)

    out = adaptive_sharpen(img, edge_threshold_pct=80, sharpen_amount=1.0)
    assert out.shape == img.shape and out.dtype == img.dtype
    g_in, g_out = max_grad(img), max_grad(out)
    assert g_out > g_in, (g_in, g_out)
    ok(f'edge gradient magnitude grows under the mask (max sobel {g_in:.0f} -> {g_out:.0f})')

    # deep patches: well beyond the feathered alpha's reach (~10 px around the
    # dilated edge band), so the alpha is EXACTLY 0 there and the flat path
    # (the input itself) comes back verbatim
    interior_in, interior_out = img[44:52, 44:52], out[44:52, 44:52]
    bg_in, bg_out = img[0:6, 0:6], out[0:6, 0:6]
    std_in = float(interior_in.std())
    std_out = float(interior_out.std())
    tol = 0.10 * std_in
    assert std_out <= std_in + tol and std_out >= std_in - tol, (std_in, std_out)
    assert np.array_equal(interior_out, interior_in), 'deep interior must be untouched'
    assert np.array_equal(bg_out, bg_in), 'deep background must be untouched'
    ok(f'flat-region variance stays within +-10% (interior std {std_in:.3f} -> '
       f'{std_out:.3f}) and both deep patches are BIT-IDENTICAL (alpha 0 -> the '
       'flat path = input, verbatim - flat regions are not "less sharpened", '
       'they are untouched)')

    out_s = adaptive_sharpen(img, smooth_amount=1.5)
    assert out_s.dtype == img.dtype and not np.array_equal(out_s, out)
    sm = cv2.GaussianBlur(img, (0, 0), sigmaX=1.5, sigmaY=1.5, borderType=cv2.BORDER_REFLECT_101)
    assert np.array_equal(out_s[44:52, 44:52], sm[44:52, 44:52])
    assert np.array_equal(out_s[0:6, 0:6], sm[0:6, 0:6])
    ok('smooth_amount=1.5 engages the gaussian flat path: deep patches (alpha 0) '
       'equal the pre-smoothed image exactly and the result differs from the '
       'default untouched-flat run')

    out0 = adaptive_sharpen(img, sharpen_amount=0.0)
    assert out0.dtype == img.dtype and np.array_equal(out0, img)
    ok('sharpen_amount=0, smooth_amount=None: EXACT passthrough (bit-identical '
       'to the input)')

    c3 = np.stack([img] * 3, axis=2)
    out3 = adaptive_sharpen(c3, sharpen_amount=1.0)
    assert out3.shape == c3.shape and out3.dtype == c3.dtype
    assert np.array_equal(out3[..., 0], out), 'gray-projection mask must steer all channels alike'
    ok('3-channel end-to-end: shape/dtype preserved and every channel fused '
       'under the same 2-D alpha (channel 0 equals the 2-D result exactly)')


def check_registry():
    print('=== 4. FILTER_OPS registry (edge_fusion) ===')
    from realesrgan.jax_math import FILTER_OPS, adaptive_sharpen, edge_mask, guided_fusion

    assert 'edge_fusion' in FILTER_OPS, 'the 8.1.3 fusion bullet must be registered'
    spec = FILTER_OPS['edge_fusion']
    assert spec.name == 'edge_fusion' and spec.kernel is None
    assert spec.interpolating is False and spec.description and spec.params
    assert '8.1.3' in spec.description
    assert 'Edge-aware fusion' in spec.description and 'mask-guided' in spec.description
    ok('edge_fusion: registered (kernel=None, interpolating=False), cites '
       'section 8.1.3 "Edge-aware fusion and mask-guided blending", '
       'parameters documented')

    for name, fn in (('edge_mask', edge_mask), ('guided_fusion', guided_fusion), ('adaptive_sharpen',
                                                                                  adaptive_sharpen)):
        assert '8.1.3' in fn.__doc__, name
    assert 'HEURISTIC' in edge_mask.__doc__ and 'segmentation' in edge_mask.__doc__.lower()
    assert 'fusion' in adaptive_sharpen.__doc__
    ok('docstrings: all three functions cite 8.1.3; edge_mask declares the '
       'HEURISTIC / not-a-segmentation scope; adaptive_sharpen states it '
       'implements the bullet end to end')


def main():
    check_edge_mask()
    check_guided_fusion()
    check_adaptive_sharpen()
    check_registry()
    print(f'\nALL JAX-MATH EDGE-FUSION CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    main()
