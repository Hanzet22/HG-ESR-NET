"""
JAX Math filter-registry conformance (ROADMAP 8.1.1 / 8.1.2 / 8.1.4 / 8.1.5).

Validates realesrgan/jax_math.py:

  1. Registry          - every section 8.1.1 filter is registered with its
                         definition (B/C params, a, sigma), support radius
                         and honest description
  2. Analytic identity - interpolating filters reproduce the input exactly
                         at identity scale; ALL filters preserve constants
                         (weight normalization); integer box downscale is
                         an exact average
  3. Reference parity  - vs PIL's own Lanczos/Bicubic on real pixels
                         (PSNR >= 40 dB)
  4. JAX parity        - ONLY for the mappings verified exact in this jax
                         build (linear/area/nearest); the lanczos/cubic
                         mappings are deliberately absent because jax 0.12's
                         kernels measurably deviate from the textbook
                         definitions (documented in JAX_METHOD_MAP) - the
                         test asserts those mappings stay None
  5. Edge operators    - Sobel/Prewitt agree exactly with cv2's own
                         operators (cv2-backed by design, 8.1.5)

Usage
-----
    python test_jax_math.py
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


def check_registry():
    print('=== 1. section 8.1.1 registry completeness ===')
    from realesrgan.jax_math import FILTERS, JAX_METHOD_MAP

    required = {
        'triangle', 'catmullrom', 'mitchell', 'bicubic', 'bspline', 'hermite', 'robidoux', 'robidouxsharp', 'lanczos2',
        'lanczos3', 'lanczos5', 'box', 'gaussian'
    }
    missing = required - set(FILTERS)
    assert not missing, f'unregistered section 8.1.1 filters: {missing}'
    for name, spec in FILTERS.items():
        assert spec.name == name and spec.description and spec.support > 0
        assert spec.kernel is not None
        # the Mitchell family must carry its B/C parameters
        if name in ('hermite', 'catmullrom', 'mitchell', 'bspline', 'robidoux', 'robidouxsharp'):
            assert 'B' in spec.params and 'C' in spec.params, name
        if name in ('bicubic', 'keys'):
            assert 'a' in spec.params, name
    assert FILTERS['lanczos3'].params == {'a': 3}
    assert FILTERS['gaussian'].params == {'sigma': 0.5}
    assert FILTERS['gaussian'].interpolating is False, 'gaussian is a blurring kernel'
    ok(f'{len(FILTERS)} filters registered with definitions, support and params')
    # deliberate mappings: only numerically verified ones may map to jax
    for name in ('lanczos3', 'lanczos5', 'catmullrom', 'mitchell', 'bicubic', 'gaussian'):
        assert JAX_METHOD_MAP.get(name) is None, \
            f'{name} must not claim a jax mapping without numeric verification (see JAX_METHOD_MAP)'
    assert JAX_METHOD_MAP['triangle'] == 'linear'
    assert JAX_METHOD_MAP['box'] == 'area'
    assert JAX_METHOD_MAP['nearest'] == 'nearest'
    ok('JAX_METHOD_MAP only maps numerically verified methods (lanczos/cubic = None)')


def check_analytic():
    print('=== 2. analytic invariants ===')
    from realesrgan.jax_math import FILTERS, resize

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    interpolating = [
        n for n, sp in FILTERS.items() if sp.interpolating and abs(float(sp.kernel(np.array([1.0]))[0])) < 1e-12
    ]
    assert set(interpolating) >= {'triangle', 'catmullrom', 'lanczos3', 'keys'}, interpolating
    for name in interpolating:
        out = resize(img, (48, 64), method=name)
        assert np.array_equal(out, img), f'{name} identity is not exact'
    ok(f'identity scale is exact for all {len(interpolating)} kernel-vanishing filters')
    for name in ('mitchell', 'bspline', 'robidoux'):
        assert FILTERS[name].interpolating is False
    ok('smoothing cubics (mitchell/bspline/robidoux) honestly flagged: w(1) != 0, '
       'identity-scale resize is a mild blur by definition')

    constant = np.full((32, 32), 7, dtype=np.uint8)
    for name in FILTERS:
        out = resize(constant, (17, 23), method=name)
        assert (out == 7).all(), f'{name} broke constant preservation'
    ok(f'constants preserved by all {len(FILTERS)} filters (weight normalization)')

    o = resize(np.array([[10, 20], [30, 40]], dtype=np.uint8), (1, 1), method='box')
    assert o.item() == 25, o
    ok('integer box downscale = exact average')

    ramp = np.tile(np.linspace(0, 255, 96, dtype=np.uint8), (16, 1))
    out = resize(ramp, (16, 48), method='triangle')
    assert np.abs(out.astype(int) - np.tile(np.linspace(2, 253, 48, dtype=int), (16, 1))).max() <= 2
    ok('triangle downscale of a linear ramp stays linear within 2 LSB')

    # dtype preservation
    for dtype in (np.uint8, np.uint16, np.float32):
        g = rng.integers(0, 256, (16, 24)).astype(dtype) if dtype != np.float32 \
            else rng.random((16, 24)).astype(np.float32)
        out = resize(g, (32, 48), method='lanczos3')
        assert out.dtype == dtype, (name, out.dtype)
    ok('dtype preserved for uint8/uint16/float32')

    gray = rng.integers(0, 256, (24, 32), dtype=np.uint8)
    assert resize(gray, (48, 64), method='lanczos3').shape == (48, 64)
    ok('2-D grayscale handled (no channel axis)')


def check_pil_parity():
    print('=== 3. reference parity vs PIL ===')
    from PIL import Image

    from realesrgan.jax_math import resize

    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    pil = np.asarray(Image.fromarray(img).resize((128, 96), Image.LANCZOS))
    mine = resize(img, (96, 128), method='lanczos3')
    assert _psnr(pil, mine) >= 40.0, _psnr(pil, mine)
    ok(f'lanczos3 vs PIL LANCZOS: PSNR {_psnr(pil, mine):.1f} dB')
    pil_b = np.asarray(Image.fromarray(img).resize((128, 96), Image.BICUBIC))
    mine_c = resize(img, (96, 128), method='catmullrom')
    assert _psnr(pil_b, mine_c) >= 40.0, _psnr(pil_b, mine_c)
    ok(f'catmullrom vs PIL BICUBIC: PSNR {_psnr(pil_b, mine_c):.1f} dB')
    down_pil = np.asarray(Image.fromarray(img).resize((32, 24), Image.LANCZOS))  # PIL = (W, H)
    down_mine = resize(img, (24, 32), method='lanczos3')
    assert _psnr(down_pil, down_mine) >= 40.0, _psnr(down_pil, down_mine)
    ok(f'lanczos3 downscale vs PIL: PSNR {_psnr(down_pil, down_mine):.1f} dB')


def check_jax_parity():
    print('=== 4. jax backend parity (verified mappings only) ===')
    from realesrgan.jax_math import resize

    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    for method in ('triangle', 'box', 'nearest'):
        mine = resize(img, (96, 128), method=method, backend='jax')
        ref = resize(img, (96, 128), method=method)
        assert np.array_equal(mine, ref), method
        ok(f'{method}: jax backend bit-identical to the numpy reference')
    try:
        resize(img, (96, 128), method='lanczos3', backend='jax')
        sys.exit('FAIL - lanczos3 jax mapping should be absent (unverified kernel)')
    except ValueError as e:
        assert 'no jax.image.resize equivalent' in str(e), str(e)
        ok('lanczos3 via jax is rejected by design (kernel deviates in this jax build)')


def check_edge_operators():
    print('=== 5. section 8.1.2 gradient operators ===')
    import cv2

    from realesrgan.jax_math import gradient_operators

    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    mag, ori, gx, gy = gradient_operators(img, kind='sobel')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx_ref = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_ref = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    assert np.allclose(gx, gx_ref, atol=1e-3) and np.allclose(gy, gy_ref, atol=1e-3)
    ok('sobel responses exactly match cv2.Sobel')
    assert (ori >= 0).all() and (ori < 2 * np.pi).all()
    ok('orientation normalized to [0, 2*pi)')
    ramp = np.tile(np.linspace(0, 255, 64, dtype=np.float32), (16, 1))
    mag_r, _, _, _ = gradient_operators(ramp, kind='sobel')
    expected = 8.0 * (255.0 / 63.0)  # Sobel x-response = 8 * per-pixel slope
    assert np.allclose(mag_r[:, 4:-4], expected, atol=0.5)
    ok(f'sobel on a linear ramp gives constant interior magnitude {expected:.1f} (8 x slope)')
    mag_p, _, gxp, gyp = gradient_operators(img, kind='prewitt')
    px = cv2.filter2D(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_32F, np.array([[-1.0, 0.0, 1.0]] * 3))
    assert np.allclose(gxp, px, atol=1e-3)
    ok('prewitt composed via filter2D matches its kernel definition')
    try:
        gradient_operators(img, kind='sobel-x')
        sys.exit('FAIL - unknown operator accepted')
    except ValueError as e:
        assert 'unknown gradient operator' in str(e)
        ok('unknown operator rejected with the valid list')


def main():
    check_registry()
    check_analytic()
    check_pil_parity()
    check_jax_parity()
    check_edge_operators()
    print(f'\nALL JAX-MATH CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    main()
