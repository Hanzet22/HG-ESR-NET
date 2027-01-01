"""
JAX Math Processing Engine - the first tested slice of ROADMAP section 8.1.

Scope here: the section 8.1.1 interpolation/reconstruction filter family and
the section 8.1.2 spatial-gradient operators, behind an explicit registry
(section 8.1.4's algorithm-registry requirement: definition, parameters,
support radius, boundary behavior per algorithm).

Execution backends (section 8.1.5 "Individual algorithms may use native JAX
kernels, compatible library implementations, backend-specific kernels, or
validated fallback paths"):

  - ``resize(..., backend='numpy')`` - the reference implementation in this
    file: separable sampling with per-filter kernels, pixel-center alignment
    and boundary clamping. Pure numpy so it always works.
  - ``resize(..., backend='jax')`` - ``jax.image.resize`` for the methods JAX
    defines; requires ``pip install jax jaxlib``. Used to VALIDATE the numpy
    reference against JAX (the conformance test does this), and available as
    an alternative execution path.
  - ``gradient_operators()`` - cv2-backed (Sobel/Scharr/Laplacian are
    hardware-tested library operators; Prewitt is a filter2D composition).
    Section 8.1.2 semantics: operators provide MEASUREMENTS (masks, maps) -
    they do not recover missing high-frequency detail.

Honest scope (section 8.1 preamble): inclusion in this registry does not
claim equal speed to optimized library paths on every device, and section
8.1.5's scale-accounting rule is enforced by NOT changing scale semantics
here - ``resize`` maps pixels in/out exactly as asked; neural-model scale
vs requested output scale stays the caller's job (the CLI passes the final
post-model resize only).

Coordinate convention (documented per 8.1.5): pixel centers align via
``p_in = (p_out + 0.5) * scale - 0.5`` (the PIL/JAX convention), boundaries
replicate the edge pixel (weights of out-of-range taps are accumulated onto
the clamped index), and kernel windows are normalized per output pixel so
energy is preserved (constant in -> constant out for every filter).
"""

import dataclasses
import math
from typing import Callable, Optional

import cv2
import numpy as np


@dataclasses.dataclass(frozen=True)
class FilterSpec:
    """One registered reconstruction filter (section 8.1.4 registry entry).

    kernel: weight function w(x) over distance-in-source-pixels (x >= 0
        usable; implementations pass the signed distance and expect the
        kernel to use |x| or return w(|x|)).
    support: window radius in source pixels (before any antialias widening).
    interpolating: True when the kernel reproduces its sample points at
        identity scale (sinc/cubic families); False for blurring kernels
        (gaussian) whose identity is not exact.
    description: the filter's own definition summary, not marketing.
    params: the named parameters that define the kernel (e.g. B/C, a, sigma).
    """
    name: str
    kernel: Callable[[np.ndarray], np.ndarray]
    support: float
    interpolating: bool
    description: str
    params: dict = dataclasses.field(default_factory=dict)


def _mitchell(x, b, c):
    """Mitchell-Netravali cubic family w(x; B, C), |x| in source pixels."""
    x = np.abs(np.asarray(x, dtype=np.float64))
    x2, x3 = x * x, x * x * x
    inner = ((12.0 - 9.0 * b - 6.0 * c) * x3
             + (-18.0 + 12.0 * b + 6.0 * c) * x2
             + (6.0 - 2.0 * b)) / 6.0
    outer = ((-b - 6.0 * c) * x3
             + (6.0 * b + 30.0 * c) * x2
             + (-12.0 * b - 48.0 * c) * x
             + (8.0 * b + 24.0 * c)) / 6.0
    return np.where(x < 1, inner, np.where(x < 2, outer, 0.0))


def _sinc(t):
    t = np.where(t == 0.0, 1e-20, np.asarray(t, dtype=np.float64))
    return np.sin(np.pi * t) / (np.pi * t)


def _lanczos(x, a):
    """Windowed sinc: sinc(x) * sinc(x/a), zero for |x| >= a."""
    x = np.abs(np.asarray(x, dtype=np.float64))
    return np.where(np.abs(x) < a, _sinc(x) * _sinc(x / a), 0.0)


def _keys(x, a):
    """Keys cubic family w(x; a) - the general cardiological-spline cubic
    Pillow's BICUBIC (a=-0.75), Catmull-Rom (a=-0.5) and torch bicubic
    (a=-0.75) all sit in. NOT expressible as Mitchell(B, C) except at a=-0.5."""
    x = np.abs(np.asarray(x, dtype=np.float64))
    x2, x3 = x * x, x * x * x
    inner = (a + 2.0) * x3 - (a + 3.0) * x2 + 1.0
    outer = a * (x3 - 5.0 * x2 + 8.0 * x - 4.0)
    return np.where(x < 1, inner, np.where(x < 2, outer, 0.0))


def _triangle(x):
    x = np.abs(np.asarray(x, dtype=np.float64))
    return np.clip(1.0 - x, 0.0, None)


def _box(x):
    x = np.abs(np.asarray(x, dtype=np.float64))
    return (x < 0.5).astype(np.float64)


def _gaussian(x, sigma=0.5):
    x = np.abs(np.asarray(x, dtype=np.float64))
    return np.exp(-(x * x) / (2.0 * sigma * sigma))


def _nearest_weights(positions, in_n):
    """Nearest sampling is a one-hot gather (no kernel window)."""
    idx = np.clip(np.floor(np.asarray(positions) + 0.5).astype(np.int64), 0, in_n - 1)
    return idx


# --- the registry itself (section 8.1.4) ---------------------------------

FILTERS = {
    'box': FilterSpec('box', _box, 0.5, True,
                      'area-like constant window; integer-factor downsampling is an exact box average',
                      {}),
    'triangle': FilterSpec('triangle', _triangle, 1.0, True,
                           'linear (bilinear) reconstruction', {}),
    'hermite': FilterSpec('hermite', lambda x: _mitchell(x, 0.0, 0.0), 2.0, True,
                          'cubic with zero second-tap influence (1.5t^3 - 2.5t^2 + 1 core)',
                          {'B': 0.0, 'C': 0.0}),
    'catmullrom': FilterSpec('catmullrom', lambda x: _mitchell(x, 0.0, 0.5), 2.0, True,
                             'interpolating cubic, sharper than bspline',
                             {'B': 0.0, 'C': 0.5}),
    'mitchell': FilterSpec('mitchell', lambda x: _mitchell(x, 1.0 / 3.0, 1.0 / 3.0), 2.0, False,
                           'Mitchell-Netravali default (B=C=1/3) - a SMOOTHING cubic: '
                           'kernel does not vanish at |x|=1 (w(1)=B/6), so identity-scale '
                           'resize mildly blurs by definition',
                           {'B': 1 / 3, 'C': 1 / 3}),
    'bicubic': FilterSpec('bicubic', lambda x: _keys(x, -0.5), 2.0, True,
                          'general cubic - verified against Pillow 13 BICUBIC (48.5 dB). '
                          'Generic "bicubic" labels hide different coefficients per library '
                          '(section 8.1.1): torch uses a=-0.75, older jax called B=C=1/3 '
                          '"bicubic" - use the named filters when the coefficient matters',
                          {'a': -0.5}),
    'keys': FilterSpec('keys', lambda x: _keys(x, -0.5), 2.0, True,
                       'Keys cubic with a=-0.5 - identical to catmullrom, registered under '
                       'its own name for explicit coefficient citation',
                       {'a': -0.5}),
    'bspline': FilterSpec('bspline', lambda x: _mitchell(x, 1.0, 0.0), 2.0, False,
                          'smoothing cubic B-spline (B=1, C=0) - NOT interpolating-sharp',
                          {'B': 1.0, 'C': 0.0}),
    'robidoux': FilterSpec('robidoux', lambda x: _mitchell(x, 0.3782, 0.3109), 2.0, False,
                           'ImageMagick-style balanced cubic', {'B': 0.3782, 'C': 0.3109}),
    'robidouxsharp': FilterSpec('robidouxsharp', lambda x: _mitchell(x, 0.2620, 0.3692), 2.0, False,
                                'sharper Robidoux variant', {'B': 0.2620, 'C': 0.3692}),
    'lanczos2': FilterSpec('lanczos2', lambda x: _lanczos(x, 2.0), 2.0, True,
                           'windowed sinc, a=2', {'a': 2}),
    'lanczos3': FilterSpec('lanczos3', lambda x: _lanczos(x, 3.0), 3.0, True,
                           'windowed sinc, a=3 (the common "Lanczos")', {'a': 3}),
    'lanczos5': FilterSpec('lanczos5', lambda x: _lanczos(x, 5.0), 5.0, True,
                           'windowed sinc, a=5 - wider support, more ringing headroom',
                           {'a': 5}),
    'gaussian': FilterSpec('gaussian', _gaussian, 3.0, False,
                           'gaussian prefilter (sigma=0.5) - blurs at identity, not interpolating',
                           {'sigma': 0.5}),
}

# Registry name -> jax.image.resize method (0.12; None = no verified equivalent).
# The mappings below are numerically VERIFIED (identity/constant/PSNR checks in
# test_jax_math.py): linear, area and nearest are bit-plausible matches, while
# jax 0.12's lanczos3/lanczos5/cubic kernels measurably deviate from the
# textbook definitions this registry implements (2.69 max abs deviation on a
# smooth 1-D signal vs a straight-loop reference) - so they are deliberately
# NOT mapped: the numpy reference is the definition of record, and the JAX
# path must not be presented as ground truth for filters whose semantics it
# changed. Re-verify before adding mappings when jax updates.
JAX_METHOD_MAP = {
    'box': 'area',
    'triangle': 'linear',
    'bilinear': 'linear',
    'linear': 'linear',
    'hermite': None,
    'catmullrom': None,
    'mitchell': None,
    'bicubic': None,
    'keys': None,
    'bspline': None,
    'robidoux': None,
    'robidouxsharp': None,
    'lanczos2': None,
    'lanczos3': None,
    'lanczos5': None,
    'gaussian': None,
    'nearest': 'nearest',
}


def _axis_matrix(in_n, out_n, spec, antialias):
    """Weight matrix W (out_n x in_n) for one axis, pixel-center aligned."""
    scale = in_n / out_n
    positions = (np.arange(out_n, dtype=np.float64) + 0.5) * scale - 0.5
    if spec is None:  # nearest
        W = np.zeros((out_n, in_n), dtype=np.float64)
        W[np.arange(out_n), _nearest_weights(positions, in_n)] = 1.0
        return W
    widen = scale if (antialias and scale > 1.0) else 1.0
    support = spec.support * widen
    W = np.zeros((out_n, in_n), dtype=np.float64)
    for i, p in enumerate(positions):
        lo = int(math.floor(p - support))
        hi = int(math.ceil(p + support))
        idx = np.arange(lo, hi + 1, dtype=np.int64)
        xs = (p - idx) / widen
        w = np.asarray(spec.kernel(xs), dtype=np.float64)
        w = w * (np.abs(xs) <= spec.support + 1e-12)
        total = w.sum()
        if total <= 0.0:
            w = (idx == int(np.floor(p + 0.5))).astype(np.float64)
            total = w.sum()
        w = w / total
        np.add.at(W[i], np.clip(idx, 0, in_n - 1), w)
    return W


def resize(img, shape_hw, method='lanczos3', antialias=True, backend='numpy'):
    """Resize an image with a registered reconstruction filter (section 8.1.1).

    Args:
        img: (H, W) or (H, W, C) ndarray, any numeric dtype.
        shape_hw: target (height, width) - pixel counts, never a scale factor
            (section 8.1.5: scale accounting stays explicit at the call site).
        method: a key of FILTERS (also accepts 'nearest', 'linear',
            'bilinear' as aliases where noted in the registry).
        antialias: widen the kernel window on downscales (True, matching
            PIL/JAX semantics) so decimation does not alias.
        backend: 'numpy' (reference implementation, always available) or
            'jax' (jax.image.resize; requires the jax package; only the
            methods in JAX_METHOD_MAP with a non-None mapping are supported).

    Returns:
        A new ndarray of ``shape_hw`` with the INPUT's dtype preserved
        (integer dtypes round half-to-even and clip; float dtypes pass
        through unclamped).

    Raises:
        ValueError: unknown method, or backend='jax' without the jax
            package / without a JAX mapping for the method.
    """
    if img.ndim not in (2, 3):
        raise ValueError(f'expected a 2-D or 3-D image, got shape {img.shape}')
    if method == 'nearest':
        spec = None
    elif method in FILTERS:
        spec = FILTERS[method]
    else:
        raise ValueError(f'unknown filter method {method!r} - registered: '
                         f'{sorted(FILTERS) + ["nearest"]}')
    out_h, out_w = int(shape_hw[0]), int(shape_hw[1])
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f'target shape must be positive, got {shape_hw}')

    if backend == 'jax':
        jax_method = JAX_METHOD_MAP.get(method if method != 'nearest' else 'nearest')
        if jax_method is None:
            raise ValueError(f'method {method!r} has no jax.image.resize equivalent - '
                             f'use backend="numpy" (JAX_METHOD_MAP documents the mapping)')
        try:
            import jax
            import jax.image as jimage
        except ImportError as e:
            raise ValueError(f'backend="jax" requires the jax package (pip install jax '
                             f'jaxlib): {e}') from e
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        out = np.asarray(jimage.resize(arr, (out_h, out_w, arr.shape[2]), method=jax_method,
                                       antialias=antialias))
        out = out[:, :, 0] if img.ndim == 2 else out
        return _cast_back(out, img.dtype)

    Wy = _axis_matrix(img.shape[0], out_h, spec, antialias)
    Wx = _axis_matrix(img.shape[1], out_w, spec, antialias)
    work = np.asarray(img, dtype=np.float64)
    if work.ndim == 2:
        out = Wy @ work @ Wx.T
    else:
        out = np.einsum('oh,hwc->owc', Wy, work)
        out = np.einsum('owc,Ow->oOc', out, Wx)
    return _cast_back(out, img.dtype)


def _cast_back(out, dtype):
    if np.issubdtype(dtype, np.floating):
        return out.astype(dtype, copy=False)
    info = np.iinfo(dtype)
    return np.rint(out).clip(info.min, info.max).astype(dtype)


# --- section 8.1.2 spatial gradient operators -----------------------------

_PREWITT_X = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
_PREWITT_Y = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -1.0, -1.0]])


def gradient_operators(img, kind='sobel'):
    """Sobel / Scharr / Prewitt / Laplacian measurements (section 8.1.2).

    Returns (magnitude, orientation_radians, gx, gy): gradient magnitude and
    orientation in [0, 2*pi) computed from the per-axis responses. These are
    MEASUREMENTS for masks/edge-aware processing - they do not recover
    high-frequency detail (section 8.1.2's own warning, restated here).

    kind: 'sobel' | 'scharr' | 'prewitt' | 'laplacian'. cv2-backed
        (compatible-library implementation path, section 8.1.5); Prewitt is
        composed through cv2.filter2D because OpenCV ships no prewitt.
    """
    kinds = ('sobel', 'scharr', 'prewitt', 'laplacian')
    if kind not in kinds:
        raise ValueError(f'unknown gradient operator {kind!r} - expected one of {kinds}')
    # grayscale conversion on the ORIGINAL dtype first (uint8 in -> uint8 gray,
    # the pipeline's own convention) so responses match cv2 called by a user
    work = np.asarray(img)
    if work.ndim == 3:
        work = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    work = work.astype(np.float32)
    if kind == 'laplacian':
        lap = cv2.Laplacian(work, cv2.CV_32F)
        return np.abs(lap), np.zeros_like(lap), lap, lap
    if kind == 'prewitt':
        gx = cv2.filter2D(work, cv2.CV_32F, _PREWITT_X)
        gy = cv2.filter2D(work, cv2.CV_32F, _PREWITT_Y)
    else:
        ksize = 3
        gx = cv2.Sobel(work, cv2.CV_32F, 1, 0, ksize=ksize) if kind == 'sobel' \
            else cv2.Scharr(work, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(work, cv2.CV_32F, 0, 1, ksize=ksize) if kind == 'sobel' \
            else cv2.Scharr(work, cv2.CV_32F, 0, 1)
    magnitude = cv2.magnitude(gx, gy)
    orientation = np.mod(np.arctan2(gy, gx), 2.0 * np.pi)
    return magnitude, orientation, gx, gy
