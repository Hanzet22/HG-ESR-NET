"""
Section 8.1.3 filter/morphology conformance for realesrgan/jax_math.py
(ROADMAP 8.1.3, registry style per 8.1.4, cv2-backed per 8.1.5).

Validates:

  1. Morphology  - erode/dilate/open/close on a white square: shrink/grow,
                   1-px speck removal, 1-px hole filling, dtype/shape
                   preservation, monotone iterations, strict argument
                   validation (section 8.1.3 semantics: MASK/shape ops)
  2. Denoise NLM - Non-Local Means output closer to the CLEAN original than
                   the noisy input (PSNR improvement, printed); BM3D is
                   absent and that absence is documented, not hidden (the
                   8.1.3 rule: NLM and BM3D are distinct algorithms, each
                   needing its own validation)
  3. Unsharp     - known blur then unsharp: edge contrast (max Sobel
                   magnitude) grows monotonically with amount; amount=0 is
                   an exact passthrough
  4. Registry    - FILTER_OPS entries all cite section 8.1.3 with kernel=None

Usage
-----
    python test_jax_math_filters.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

_OK = 0


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


def _psnr(a, b):
    mse = ((a.astype(np.float64) - b.astype(np.float64))**2).mean()
    return 100.0 if mse == 0 else 10.0 * np.log10(255.0**2 / mse)


def _white(a):
    return int((np.asarray(a) > 127).sum())


def _square():
    sq = np.zeros((32, 32), dtype=np.uint8)
    sq[8:24, 8:24] = 255
    return sq


def check_morphology():
    print('=== 1. section 8.1.3 morphology ===')
    from realesrgan.jax_math import morphology

    sq = _square()
    base = _white(sq)  # 256
    er = morphology(sq, 'erode')
    di = morphology(sq, 'dilate')
    assert er.shape == sq.shape and er.dtype == sq.dtype
    assert di.shape == sq.shape and di.dtype == sq.dtype
    assert _white(er) < base < _white(di)
    ok(f'erode shrinks / dilate grows the 16x16 square ({_white(er)} / {_white(di)} '
       f'vs {base} white px), shape+dtype preserved')

    noisy = sq.copy()
    noisy[2, 2] = 255  # 1-px speck far from the square
    opened = morphology(noisy, 'open', kernel_size=3)
    assert opened[2, 2] == 0, 'open must remove the 1-px speck'
    assert not (opened.astype(bool) & ~sq.astype(bool)).any(), \
        'open must not put pixels outside the original square'
    kept = _white(opened)
    assert kept >= int(0.9 * base), kept
    ok(f'open removes the 1-px speck and keeps the square ({kept}/{base} white px - '
       'only the 4 corners yield to the plus-shaped 3x3 ellipse)')

    holy = sq.copy()
    holy[15, 15] = 0  # 1-px hole in the middle
    closed = morphology(holy, 'close', kernel_size=3)
    assert closed[15, 15] == 255, 'close must fill the 1-px hole'
    assert _white(closed) >= base
    ok(f'close fills the 1-px hole (square back at {_white(closed)}/{base} white px)')

    f32 = sq.astype(np.float32) / 255.0
    for op in ('erode', 'dilate', 'open', 'close'):
        for arr in (sq, f32):
            out = morphology(arr, op)
            assert out.shape == arr.shape and out.dtype == arr.dtype, (op, out.dtype)
    for op in ('erode', 'dilate'):
        assert np.array_equal(morphology(f32, op), morphology(sq, op) / 255.0), op
    ok('uint8 and float32 handled: dtype/shape preserved, and the float32 result '
       'is EXACTLY the uint8 result / 255 (same min/max operator, not a rescaled '
       'approximation)')

    c3 = np.stack([sq] * 3, axis=2)
    out3 = morphology(c3, 'erode', kernel_size=5)
    assert out3.shape == c3.shape and out3.dtype == c3.dtype
    assert np.array_equal(out3[..., 0], morphology(sq, 'erode', kernel_size=5))
    ok('3-channel input handled per channel (matches the 2-D result exactly)')

    try:
        morphology(sq, 'gradient')
        sys.exit('FAIL - unknown morphology operation accepted')
    except ValueError as e:
        for word in ('erode', 'dilate', 'open', 'close'):
            assert word in str(e), str(e)
        ok('unknown operation rejected with the valid list')

    e1, e2 = (_white(morphology(sq, 'erode', iterations=1)), _white(morphology(sq, 'erode', iterations=2)))
    d1, d2 = (_white(morphology(sq, 'dilate', iterations=1)), _white(morphology(sq, 'dilate', iterations=2)))
    assert e2 < e1 < base < d1 < d2, (e1, e2, base, d1, d2)
    ok(f'iterations=2 strictly stronger than 1 (erode {e2} < {e1} < {base} < '
       f'dilate {d1} < {d2} white px, monotone)')

    for bad in ({'kernel_size': 4}, {'kernel_size': 0}, {'iterations': 0}):
        try:
            morphology(sq, 'erode', **bad)
            sys.exit(f'FAIL - accepted invalid arg {bad}')
        except ValueError:
            pass
    ok('even/zero kernel_size and zero iterations rejected (the elliptical '
       'element needs an odd, centered size)')


def check_denoise():
    print('=== 2. section 8.1.3 denoise (NLM) ===')
    from realesrgan.jax_math import denoise

    rng = np.random.default_rng(7)
    clean = np.tile(np.linspace(30, 220, 64).astype(np.uint8), (48, 1))
    noisy = clean.copy()
    salt = rng.choice(clean.size, clean.size // 20, replace=False)  # 5% salt
    noisy.ravel()[salt] = 255
    p_noisy = _psnr(noisy, clean)
    out = denoise(noisy, method='nlm', strength=30)
    assert out.shape == noisy.shape and out.dtype == noisy.dtype
    p_out = _psnr(out, clean)
    assert p_out > p_noisy and p_out - p_noisy >= 5.0, (p_noisy, p_out)
    ok(f'NLM output closer to the CLEAN original than the noisy input: '
       f'PSNR {p_noisy:.1f} -> {p_out:.1f} dB (5% salt on a gradient, strength 30)')

    f_noisy = noisy.astype(np.float32) / 255.0
    f_out = denoise(f_noisy, 'nlm', strength=30)
    assert f_out.dtype == np.float32 and f_out.max() <= 1.0
    assert _psnr(f_out * 255.0, clean) > p_noisy
    ok(f'float [0,1] input denoised in-range, dtype preserved '
       f'(PSNR {_psnr(f_out * 255.0, clean):.1f} dB vs the same clean reference)')

    assert 'BM3D' in denoise.__doc__, 'docstring must state the BM3D gap honestly'
    try:
        denoise(noisy, method='bm3d')
        sys.exit('FAIL - bm3d must not be registered')
    except ValueError as e:
        assert 'BM3D' in str(e) or 'bm3d' in str(e), str(e)
        ok("method='bm3d' rejected instead of silently substituting NLM "
           '(docstring and error state BM3D is NOT implemented, per the 8.1.3 '
           'distinct-algorithms rule)')
    try:
        denoise(noisy, method='median')
        sys.exit('FAIL - unknown denoise method accepted')
    except ValueError as e:
        assert "'nlm'" in str(e), str(e)
        ok("unknown method rejected with the registered list (only 'nlm')")


def check_unsharp():
    print('=== 3. section 8.1.3 unsharp ===')
    import cv2

    from realesrgan.jax_math import gradient_operators, unsharp

    # a sharp square, blurred by a KNOWN radius-2 gaussian = the unsharp input
    sharp = np.zeros((48, 48), dtype=np.uint8)
    sharp[12:36, 12:36] = 255
    blurred = cv2.GaussianBlur(sharp.astype(np.float32), (0, 0), 2)

    def max_grad(a):
        mag, _, _, _ = gradient_operators(a, kind='sobel')
        return float(mag.max())

    g_blur = max_grad(blurred)
    gs = []
    for amount in (0.5, 1.0, 2.0):
        out = unsharp(blurred, amount=amount, radius=2)
        assert out.shape == blurred.shape and out.dtype == blurred.dtype
        g = max_grad(out)
        assert g > g_blur, (amount, g, g_blur)
        gs.append(g)
    assert gs[0] < gs[1] < gs[2], gs
    ok('edge contrast grows monotonically with amount (max sobel magnitude: '
       f'blur {g_blur:.0f} -> ' + ' -> '.join(f'{g:.0f}' for g in gs) + ')')

    blurred_u8 = cv2.GaussianBlur(sharp, (0, 0), 2)
    out0 = unsharp(blurred_u8, amount=0.0, radius=2)
    assert out0.dtype == np.uint8
    assert np.array_equal(out0, blurred_u8), 'amount=0 must be an exact passthrough'
    assert _psnr(out0, blurred_u8) >= 50.0
    ok(f'amount=0 is an exact passthrough (bit-identical, PSNR vs its input '
       f'{_psnr(out0, blurred_u8):.1f} dB)')

    assert np.array_equal(unsharp(blurred_u8, amount=-5.0), blurred_u8)
    ok('negative amount clamps to the 0 passthrough (documented [0, 10] clamp)')


def check_registry():
    print('=== 4. FILTER_OPS registry ===')
    from realesrgan.jax_math import FILTER_OPS, denoise, morphology, unsharp

    required = {'erode', 'dilate', 'open', 'close', 'nlm', 'unsharp'}
    missing = required - set(FILTER_OPS)
    assert not missing, f'unregistered section 8.1.3 operations: {missing}'
    for name, spec in FILTER_OPS.items():
        assert spec.name == name and spec.description and spec.params, name
        assert spec.kernel is None, f'{name}: FILTER_OPS entries are cv2 operations, not kernels'
        assert spec.interpolating is False
        assert '8.1.3' in spec.description, f'{name} description must cite section 8.1.3'
        ok(f'{name}: registered, cites section 8.1.3, kernel=None, params documented')
    assert 'BM3D' in FILTER_OPS['nlm'].description
    assert ('8.1.3' in morphology.__doc__ and '8.1.3' in denoise.__doc__ and '8.1.3' in unsharp.__doc__)
    ok('all three functions carry section 8.1.3 docstrings; the NLM entry '
       'documents the BM3D gap')


def main():
    check_morphology()
    check_denoise()
    check_unsharp()
    check_registry()
    print(f'\nALL JAX-MATH FILTER CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    main()
