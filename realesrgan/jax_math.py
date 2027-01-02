"""
JAX Math Processing Engine - the first tested slice of ROADMAP section 8.1.

Scope here: the section 8.1.1 interpolation/reconstruction filter family, the
section 8.1.2 spatial-gradient operators, and the section 8.1.3
filtering/morphology family, behind explicit registries (section 8.1.4's
algorithm-registry requirement: definition, parameters, support radius,
boundary behavior per algorithm).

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
  - ``morphology()`` / ``denoise()`` / ``unsharp()`` - cv2-backed section
    8.1.3 mask/shape and enhancement operations behind the ``FILTER_OPS``
    registry (erosion/dilation/opening/closing on elliptical elements,
    Non-Local Means, unsharp masking). They reshape or amplify structure
    that is already in the image - none recovers missing high-frequency
    detail. BM3D is deliberately NOT implemented (see denoise()).
  - ``edge_mask()`` / ``guided_fusion()`` / ``adaptive_sharpen()`` - the
    section 8.1.3 "Edge-aware fusion and mask-guided blending" bullet: a
    HEURISTIC percentile-threshold mask over the 8.1.2 gradient magnitude,
    a feathered continuous-alpha blend of two processing paths (per 8.1.4's
    no-hard-seams rule), and the composed use case (unsharp on edge pixels,
    flat regions untouched). cv2-backed like the rest of 8.1.3; no
    segmentation or detail recovery is claimed.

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


# --- section 8.1.3 image filtering and morphology --------------------------
#
# Implements four of the five section 8.1.3 bullets:
#   - "Morphological operations: erosion, dilation, opening, and closing"
#   - "Denoising methods" (Non-Local Means, treated as its own validated
#     algorithm per the section's closing warning)
#   - "Sharpening and unsharp-mask-style operations"
#   - "Edge-aware fusion and mask-guided blending" - edge_mask() /
#     guided_fusion() / adaptive_sharpen() in the next section, composed on
#     top of the 8.1.2 operators; see that section's own honest-scope note
# Remaining honest gap: "Gaussian smoothing and scale-space" is covered only
# as the blur stage inside unsharp() and the optional flat-path smoothing of
# adaptive_sharpen() - there is no standalone scale-space pyramid entry.
#
# All three entry points are cv2-backed (section 8.1.5's compatible-library
# path, same reasoning as the 8.1.2 operators) and operate on structure that
# is ALREADY in the image: they reshape masks, remove noise, or amplify
# existing edges. None of them recovers missing high-frequency detail, so
# none is a super-resolution stage. FILTER_OPS is the section 8.1.4-style
# registry for this family; it reuses FilterSpec with kernel=None because
# these are neighborhood OPERATIONS executed by cv2, not resampling weight
# functions - support is each operation's default neighborhood radius (not
# a resampling support) and interpolating is meaningless here -> False.

_MORPH_OPS = ('erode', 'dilate', 'open', 'close')
_MORPH_CV = {'erode': cv2.MORPH_ERODE, 'dilate': cv2.MORPH_DILATE,
             'open': cv2.MORPH_OPEN, 'close': cv2.MORPH_CLOSE}
_MORPH_CV_NATIVE = (np.uint8, np.uint16, np.int16, np.float32, np.float64)


def morphology(img, operation, kernel_size=3, iterations=1):
    """Erode / dilate / open / close under an elliptical element (the
    section 8.1.3 morphological-operations bullet).

    Section 8.1.3 semantics: these are MASK/SHAPE operations - they reshape
    regions that already exist and are meaningful for binary masks and mask
    cleanup, not for recovering image detail. cv2-backed per section 8.1.5
    (OpenCV's morphology is the hardware-tested library path; the element is
    cv2.getStructuringElement(MORPH_ELLIPSE)).

    operation - one of:
        'erode'  - local minimum: white (high-value) regions shrink by the
            element radius per iteration (a 16x16 white square goes
            256 -> 196 -> 144 white pixels at iterations 1/2 under the
            default 3x3 element - asserted in test_jax_math_filters.py).
        'dilate' - local maximum: white regions grow by the same radius
            (256 -> 320 -> 388 white pixels, monotone asserted).
        'open'   - erode then dilate: structures smaller than the element
            are removed and what survives is restored to shape. The default
            3x3 MORPH_ELLIPSE is the plus-shaped element
            [[0,1,0],[1,1,1],[0,1,0]], so a 1-px speck vanishes while a
            16x16 square survives at 252/256 px (only its 4 corners yield
            to the plus shape) - both asserted.
        'close'  - dilate then erode: holes/gaps smaller than the element
            are filled (a 1-px hole in the square disappears and the square
            comes back at its full 256 px - asserted).

    kernel_size: odd positive size of the elliptical structuring element.
        Even sizes are rejected: an ellipse needs a center pixel, and an
        anchor-less even window shifts every operation by half a pixel.
    iterations: applied to the operation itself (for 'open'/'close' OpenCV
        applies it to both of their phases); the effect is monotone in
        iterations (white-pixel counts strictly shrink/grow - asserted).

    dtypes: uint8/uint16/int16/float32/float64 go straight to cv2 (its
        supported set); bool is read as 0/1 uint8; anything else is computed
        in float32 and cast back with resize's round-half-even + clip rule.
        Shape and dtype are always preserved; on multi-channel input cv2
        applies the element per channel independently (verified equal to the
        2-D result).

    Boundary behavior: OpenCV's morphology default - the constant border is
    +inf for erosion and -inf for dilation, so the image frame never
    manufactures or erases structure at the edges.
    """
    if operation not in _MORPH_OPS:
        raise ValueError(f'unknown morphology operation {operation!r} - expected one '
                         f'of {list(_MORPH_OPS)}')
    k = int(kernel_size)
    if k < 1 or k % 2 == 0:
        raise ValueError(f'kernel_size must be a positive odd integer (the elliptical '
                         f'element needs a center pixel), got {kernel_size!r}')
    it = int(iterations)
    if it < 1:
        raise ValueError(f'iterations must be >= 1, got {iterations!r}')
    orig = np.asarray(img)
    if orig.ndim not in (2, 3):
        raise ValueError(f'expected a 2-D or 3-D image, got shape {orig.shape}')
    work = orig.astype(np.uint8) if orig.dtype == np.bool_ else orig
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if work.dtype in _MORPH_CV_NATIVE:
        out = cv2.morphologyEx(work, _MORPH_CV[operation], kernel, iterations=it)
        return out.astype(orig.dtype, copy=False)
    out = cv2.morphologyEx(work.astype(np.float32), _MORPH_CV[operation], kernel,
                           iterations=it)
    return _cast_back(out, orig.dtype)


def denoise(img, method='nlm', strength=10):
    """Non-Local Means denoising (the section 8.1.3 denoising bullet).

    method='nlm' runs cv2.fastNlMeansDenoising (grayscale) /
    cv2.fastNlMeansDenoisingColored (3-channel, via CIELAB) - the validated
    compatible-library path per section 8.1.5; cv2's NLM IS the validated
    library implementation of the Buades et al. algorithm the roadmap names.
    strength is OpenCV's h: higher removes more noise and more detail (10 is
    the default; the salted-gradient conformance test uses 30 - tune per
    noise level).

    HONEST SCOPE (the section 8.1.3 closing warning): "Methods such as
    Non-Local Means and BM3D must be treated as distinct algorithms. A JAX
    implementation does not automatically make an algorithm differentiable,
    efficient, or suitable for every device; each implementation requires
    its own numerical and performance validation." No JAX NLM is claimed
    here and none is implied by this entry.

    BM3D is NOT implemented: there is no license-clean BM3D dependency in
    this repo's dependency set, and the section's distinct-algorithms rule
    forbids quietly substituting NLM and labelling it BM3D. Requesting
    method='bm3d' raises instead of pretending.

    Validated in test_jax_math_filters.py: on a clean gradient with 5% salt
    noise at strength 30, the output is closer to the clean original than
    the noisy input (PSNR 17.8 dB -> 25.6 dB); float [0,1] inputs are
    denoised in-range with dtype preserved.

    dtypes: uint8 native (cv2's NLM is an 8-bit path); floats are assumed
    [0,1] when max <= 1.0, else [0,255], computed in uint8 and rescaled
    back (output float dtype preserved); other dtypes are rejected rather
    than silently rescaled. 3-channel input is treated as BGR (the pipeline
    convention, same as gradient_operators); 2- or 4+-channel input is
    rejected because the CIELAB conversion behind
    fastNlMeansDenoisingColored is 3-channel (RGBA must drop alpha first).

    Boundary/window behavior: OpenCV defaults - templateWindowSize=7,
    searchWindowSize=21 (search window radius 10 = this entry's support).
    """
    if method != 'nlm':
        raise ValueError(f'unknown denoise method {method!r} - registered: [\'nlm\']. '
                         'BM3D is deliberately NOT implemented (no license-clean '
                         'dependency; see the docstring) and section 8.1.3 requires '
                         'NLM and BM3D to be validated as distinct algorithms rather '
                         'than silently substituted')
    strength = float(strength)
    if strength <= 0.0:
        raise ValueError(f'strength (cv2 h) must be > 0, got {strength!r}')
    orig = np.asarray(img)
    if orig.ndim not in (2, 3) or (orig.ndim == 3 and orig.shape[2] != 3):
        raise ValueError(f'expected a 2-D grayscale or 3-channel BGR image, got shape '
                         f'{orig.shape} - the CIELAB conversion behind '
                         f'fastNlMeansDenoisingColored is 3-channel; RGBA must drop '
                         f'alpha first')
    if orig.dtype == np.uint8:
        work = orig
    elif np.issubdtype(orig.dtype, np.floating):
        lo_scaled = bool(orig.max() <= 1.0) if orig.size else True
        work = np.rint(np.clip(orig * (255.0 if lo_scaled else 1.0), 0.0, 255.0)) \
            .astype(np.uint8)
    else:
        raise ValueError(f'cv2 NLM is an 8-bit path: pass uint8, or floats in '
                         f'[0,1]/[0,255], got dtype {orig.dtype}')
    if work.ndim == 3:
        out = cv2.fastNlMeansDenoisingColored(work, None, strength, strength, 7, 21)
    else:
        out = cv2.fastNlMeansDenoising(work, None, strength, 7, 21)
    if orig.dtype == np.uint8:
        return out
    return (out.astype(np.float32) / 255.0).astype(orig.dtype)


def unsharp(img, amount=1.0, radius=2):
    """Unsharp-mask sharpening (the section 8.1.3 sharpening/unsharp bullet).

    out = img + amount * (img - gaussian(img, sigma=radius)): subtract a
    blurred copy and add the difference back, the classic unsharp mask.
    Like the section 8.1.2 operators, this AMPLIFIES high-frequency content
    that is already in the image - it does not reconstruct detail lost to
    downsampling, and at large amounts it manufactures overshoot halos
    (hence the clamp below).

    amount: clamped into [0, 10]. 0.0 is an exact passthrough (output equals
        the input bit-for-bit - asserted); negative amounts would blur-erase
        detail and clamp to 0; values above 10 are pure halo territory and
        clamp to 10.
    radius: gaussian sigma in pixels (> 0); cv2.GaussianBlur with an
        auto-sized odd window (17 taps at the default sigma 2 in float
        compute -> support radius 8) and OpenCV's default reflect-101
        boundary. Applied per channel, alpha included if present.

    Validated in test_jax_math_filters.py: after a known radius-2 blur, the
    max Sobel gradient magnitude grows monotonically across amounts
    0.5 / 1.0 / 2.0 (383 -> 437 -> 492 -> 607).

    dtypes: computed in float32 (the subtract-add chain would wrap or clip
    catastrophically in uint8); output cast back to the input dtype with
    resize's round-half-even + clip rule (integers) or plain cast (floats,
    unclamped like resize).
    """
    orig = np.asarray(img)
    if orig.ndim not in (2, 3):
        raise ValueError(f'expected a 2-D or 3-D image, got shape {orig.shape}')
    amount = float(np.clip(float(amount), 0.0, 10.0))
    radius = float(radius)
    if radius <= 0.0:
        raise ValueError(f'radius (gaussian sigma in pixels) must be > 0, got {radius!r}')
    work = orig.astype(np.float32)
    blurred = cv2.GaussianBlur(work, (0, 0), sigmaX=radius, sigmaY=radius,
                               borderType=cv2.BORDER_REFLECT_101)
    return _cast_back(work + amount * (work - blurred), orig.dtype)


# --- section 8.1.3 edge-aware fusion and mask-guided blending ---------------
#
# Implements the section 8.1.3 bullet "Edge-aware fusion and mask-guided
# blending" - the family's last bullet without an entry point, composed on
# top of what the module already has: gradient_operators() (8.1.2) provides
# the MEASUREMENT, edge_mask() turns it into a mask, guided_fusion() blends
# two PROCESSING results under that mask, and adaptive_sharpen() is the
# practical composition (unsharp as the detail path, the input or a
# gaussian-smoothed variant as the flat path).
#
# Per section 8.1.4's seam rule the blend is a CONTINUOUS alpha (the mask
# gaussian-feathered into [0, 1]), never hard per-pixel switching.
#
# HONEST SCOPE: edge_mask() is a HEURISTIC edge mask, NOT a segmentation -
# it marks where the image carries gradient energy relative to its own
# magnitude distribution and nothing more. Like everything else in this
# family the fusion composes structure that is already in the two input
# images and recovers no missing high-frequency detail. All three entry
# points are cv2-backed (section 8.1.5's compatible-library path, same
# reasoning as morphology/denoise/unsharp above).


def edge_mask(img, method='sobel', threshold_pct=80, dilate_px=1):
    """Binary edge mask from a gradient-magnitude percentile threshold.

    The measurement->mask half of the section 8.1.3 "Edge-aware fusion and
    mask-guided blending" bullet: the section 8.1.2 gradient magnitude
    (gradient_operators) is thresholded at the ``threshold_pct``-th
    percentile of its own values - pixels strictly ABOVE the percentile
    become edge pixels (1.0), everything else 0.0 - and the binary mask is
    dilated by ``dilate_px`` iterations of a 3x3 element (cv2.dilate) so a
    1-px edge line grows into a 2-4 px wide band, wide enough to steer a
    feathered blend in guided_fusion().

    THIS IS A HEURISTIC EDGE MASK, NOT A SEGMENTATION: it marks where the
    image carries gradient energy, nothing more. The threshold is RELATIVE
    to the image's own magnitude distribution (a completely flat image
    yields an all-zero mask; a textured one lights up everywhere), there is
    no semantic notion of objects or regions, and section 8.1.2's warning
    applies unchanged: measurements and masks, not recovered detail.

    Args:
        img: (H, W) grayscale or (H, W, 3) BGR (the pipeline convention,
            same as gradient_operators), any dtype cv2 accepts there.
        method: gradient operator kind ('sobel' | 'scharr' | 'prewitt' |
            'laplacian'), forwarded to gradient_operators.
        threshold_pct: percentile of the magnitude map in [0, 100]; the
            cut is np.percentile(magnitude, threshold_pct) and pixels
            STRICTLY above it are kept (80 keeps the strongest ~20% of
            gradient responses before dilation).
        dilate_px: dilation iterations with the 3x3 element (0 disables
            the dilation; 1-2 is the intended band width; each iteration
            grows the band by 1 px in every direction).

    Returns:
        (H, W) float32 mask with values in {0.0, 1.0} - always 2-D (the
        grayscale-projection edge map) so guided_fusion() can blend all
        channels of a color image under one alpha.

    Raises:
        ValueError: threshold_pct outside [0, 100], negative dilate_px,
            a non-2-D/3-D image, or an unknown gradient method (forwarded
            from gradient_operators).

    Boundary behavior: OpenCV's dilation default - the constant border
    never manufactures edge pixels at the frame.
    """
    pct = float(threshold_pct)
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f'threshold_pct must be in [0, 100], got {threshold_pct!r}')
    dil = int(dilate_px)
    if dil < 0:
        raise ValueError(f'dilate_px must be >= 0, got {dilate_px!r}')
    orig = np.asarray(img)
    if orig.ndim not in (2, 3):
        raise ValueError(f'expected a 2-D or 3-D image, got shape {orig.shape}')
    magnitude, _, _, _ = gradient_operators(orig, kind=method)
    threshold = float(np.percentile(magnitude, pct))
    mask = (magnitude > threshold).astype(np.float32)
    if dil:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                          iterations=dil)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def guided_fusion(img_detail, img_smooth, mask, feather=2):
    """Fuse two processing results under an edge mask with a feathered alpha.

    The fusion half of the section 8.1.3 "Edge-aware fusion and
    mask-guided blending" bullet: ``img_detail`` is the detail-preserving
    path's result (e.g. unsharp-sharpened), ``img_smooth`` the flat-region
    path's result (e.g. the original or a denoised/smoothed variant) and
    ``mask`` the edge mask from edge_mask(). Where the mask is 1 the output
    takes the detail path, where it is 0 the smooth path, and the
    transition is a CONTINUOUS alpha - the mask is gaussian-blurred with
    sigma ``feather`` and clipped to [0, 1] - so no hard per-pixel seam is
    manufactured (section 8.1.4's "prefer continuous masks or weighted
    blending" rule):

        fused = alpha * img_detail + (1 - alpha) * img_smooth

    Both inputs must already BE processing results: fusion composes
    existing pixel data and recovers nothing on its own (section 8.1.3
    scope).

    Args:
        img_detail, img_smooth: (H, W) or (H, W, C) ndarrays with the SAME
            shape and the SAME dtype - a mismatch raises rather than
            silently casting one path onto the other.
        mask: (H, W) array in [0, 1] (float/bool; integer masks must be
            0/1), same H and W as the images. Values outside [0, 1] are
            rejected: a blend weight is not a free parameter.
        feather: gaussian sigma in pixels for the mask blur (>= 0). 0 uses
            the mask verbatim (only sensible for already-soft masks); the
            default 2 spreads the transition over several pixels (cv2's
            auto odd window at sigma 2 = 17 taps, support radius 8).

    Returns:
        A new ndarray with the inputs' dtype: blended in float64 and cast
        back with resize's round-half-even + clip rule (integers) or plain
        cast (floats, unclamped like resize). For multi-channel images the
        alpha is per-PIXEL and applied jointly to all channels - a
        channel-splitting blend would color-shift the seam.

    Raises:
        ValueError: shape/dtype mismatch between the two paths, a mask
            whose shape is not (H, W) or whose values leave [0, 1], or a
            negative feather.
    """
    detail = np.asarray(img_detail)
    smooth = np.asarray(img_smooth)
    if detail.ndim not in (2, 3):
        raise ValueError(f'expected 2-D or 3-D images, got shape {detail.shape}')
    if detail.shape != smooth.shape:
        raise ValueError(f'the two fusion paths must share one shape, got '
                         f'{detail.shape} vs {smooth.shape}')
    if detail.dtype != smooth.dtype:
        raise ValueError(f'the two fusion paths must share one dtype, got '
                         f'{detail.dtype} vs {smooth.dtype}')
    m = np.asarray(mask)
    if m.ndim != 2 or m.shape != detail.shape[:2]:
        raise ValueError(f'mask must be a 2-D (H, W) map matching the image '
                         f'{detail.shape[:2]}, got shape {m.shape}')
    feather = float(feather)
    if feather < 0.0:
        raise ValueError(f'feather (gaussian sigma in pixels) must be >= 0, got '
                         f'{feather!r}')
    alpha = m.astype(np.float32)
    if m.dtype != np.bool_ and alpha.size and (alpha.min() < 0.0 or alpha.max() > 1.0):
        raise ValueError(f'mask values must be in [0, 1] (it is a blend weight), '
                         f'got range [{alpha.min()}, {alpha.max()}]')
    if feather > 0.0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=feather, sigmaY=feather,
                                 borderType=cv2.BORDER_REFLECT_101)
        alpha = np.clip(alpha, 0.0, 1.0)
    if detail.ndim == 3:
        alpha = alpha[:, :, None]
    alpha = alpha.astype(np.float64)
    out = alpha * detail.astype(np.float64) + (1.0 - alpha) * smooth.astype(np.float64)
    return _cast_back(out, detail.dtype)


def adaptive_sharpen(img, edge_threshold_pct=80, sharpen_amount=1.0, smooth_amount=None):
    """Sharpen edges only, under the edge mask (the composed 8.1.3 use case).

    This function IS the section 8.1.3 "Edge-aware fusion and mask-guided
    blending" bullet, end to end:

        gradient_operators (8.1.2 measurement)
          -> edge_mask (HEURISTIC percentile threshold + 3x3 dilation)
          -> unsharp over the WHOLE image (the 8.1.3 sharpening bullet, as
             the detail path - applied globally because its halos only
             survive where the mask lets them through)
          -> guided_fusion(sharpened, <flat path>, mask)

    so edge pixels take the sharpened result while flat regions keep the
    flat path - sharpening noise in flat areas is exactly the failure mode
    this composition exists to avoid.

    The flat path: ``smooth_amount=None`` uses the INPUT image itself, so
    every pixel the feathered alpha reaches as exactly 0 comes back
    BIT-IDENTICAL - flat regions are not merely "less sharpened", they are
    untouched. A float ``smooth_amount > 0`` pre-smooths that path with a
    gaussian of that sigma (the 8.1.3 gaussian-smoothing blur stage doing
    double duty as flat-region noise suppression). For an NLM-denoised flat
    path, call denoise() first and blend the two results with
    guided_fusion() directly.

    Args:
        img: (H, W) grayscale or (H, W, 3) BGR ndarray.
        edge_threshold_pct: percentile for edge_mask (default 80).
        sharpen_amount: unsharp amount, clamped to [0, 10] by unsharp().
            0 with ``smooth_amount=None`` is an exact passthrough: both
            fusion paths are then the input itself, the blend is the
            identity, and the input is returned as a copy without running
            the pipeline.
        smooth_amount: None (flat path = input) or a gaussian sigma > 0
            for the flat path's pre-smoothing.

    Returns:
        New ndarray, input dtype preserved.

    Raises:
        ValueError: invalid threshold/amount/smoothing arguments, as
            documented in edge_mask / unsharp / guided_fusion.

    Validated in test_jax_math_edgefusion.py: on a blurred-square-plus-noise
    fixture the max Sobel magnitude grows while the deep-interior and
    deep-background patches stay bit-identical (variance unchanged);
    amount=0 returns the input bit-for-bit.
    """
    orig = np.asarray(img)
    if orig.ndim not in (2, 3):
        raise ValueError(f'expected a 2-D or 3-D image, got shape {orig.shape}')
    pct = float(edge_threshold_pct)
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f'edge_threshold_pct must be in [0, 100], got '
                         f'{edge_threshold_pct!r}')
    amount = float(np.clip(float(sharpen_amount), 0.0, 10.0))
    if smooth_amount is not None:
        smooth_amount = float(smooth_amount)
        if smooth_amount <= 0.0:
            raise ValueError(f'smooth_amount must be None or a gaussian sigma > 0, '
                             f'got {smooth_amount!r}')
    if amount == 0.0 and smooth_amount is None:
        return orig.copy()
    mask = edge_mask(orig, method='sobel', threshold_pct=pct)
    sharpened = unsharp(orig, amount=amount, radius=2)
    flat = orig if smooth_amount is None else cv2.GaussianBlur(
        orig, (0, 0), sigmaX=smooth_amount, sigmaY=smooth_amount,
        borderType=cv2.BORDER_REFLECT_101)
    return guided_fusion(sharpened, flat, mask, feather=2)


FILTER_OPS = {
    'nlm': FilterSpec(
        'nlm', None, 10.0, False,
        'section 8.1.3 denoising bullet - Non-Local Means via '
        'cv2.fastNlMeansDenoising[Colored] (search window 21 = support radius '
        '10), the validated library path per 8.1.5; BM3D is NOT implemented '
        '(no license-clean dependency) and is not silently substituted - 8.1.3 '
        'requires NLM and BM3D to be validated as distinct algorithms. '
        'Evidence: 5% salt on a gradient, strength 30: 17.8 -> 25.6 dB vs clean',
        {'strength': 'cv2 h, default 10; tune per noise level (test uses 30)',
         'template_window': 7, 'search_window': 21,
         'dtype': 'uint8 native; float [0,1]/[0,255] scaled; others rejected'}),
    'erode': FilterSpec(
        'erode', None, 1.0, False,
        'section 8.1.3 morphology bullet - erosion: per-pixel local MIN under '
        'an elliptical element; a mask/shape operation that shrinks white '
        'regions and never recovers high-frequency detail (16x16 square: '
        '256 -> 196 white px at kernel_size=3)',
        {'kernel_size': 'odd element size, default 3 (support = (kernel_size-1)/2)',
         'iterations': 'default 1; effect monotone (256 -> 196 -> 144)',
         'element': 'cv2 MORPH_ELLIPSE (3x3 = plus-shaped)'}),
    'dilate': FilterSpec(
        'dilate', None, 1.0, False,
        'section 8.1.3 morphology bullet - dilation: per-pixel local MAX under '
        'an elliptical element; grows white regions, mask/shape semantics only '
        '(16x16 square: 256 -> 320 -> 388 white px at iterations 1/2)',
        {'kernel_size': 'odd element size, default 3 (support = (kernel_size-1)/2)',
         'iterations': 'default 1; effect monotone',
         'element': 'cv2 MORPH_ELLIPSE (3x3 = plus-shaped)'}),
    'open': FilterSpec(
        'open', None, 1.0, False,
        'section 8.1.3 morphology bullet - opening (erode then dilate): removes '
        'structures smaller than the element (a 1-px speck vanishes) and '
        'restores what survives; mask-cleanup semantics, never detail recovery '
        '(16x16 square survives at 252/256 px - only the 4 corners yield to '
        'the plus-shaped 3x3 element)',
        {'kernel_size': 'odd element size, default 3',
         'iterations': 'applied to both phases, default 1',
         'element': 'cv2 MORPH_ELLIPSE'}),
    'close': FilterSpec(
        'close', None, 1.0, False,
        'section 8.1.3 morphology bullet - closing (dilate then erode): fills '
        'holes/gaps smaller than the element (a 1-px hole vanishes, the square '
        'returns at its full 256 px); mask-cleanup semantics',
        {'kernel_size': 'odd element size, default 3',
         'iterations': 'applied to both phases, default 1',
         'element': 'cv2 MORPH_ELLIPSE'}),
    'unsharp': FilterSpec(
        'unsharp', None, 8.0, False,
        'section 8.1.3 sharpening/unsharp-mask bullet - out = img + amount * '
        '(img - gaussian(img, sigma=radius)); amplifies high frequency ALREADY '
        'in the image, never reconstructs lost detail; amount clamped to '
        '[0, 10]. Evidence: known radius-2 blur, max Sobel magnitude 383 -> '
        '437 / 492 / 607 at amounts 0.5 / 1.0 / 2.0',
        {'amount': 'default 1.0, clamped [0, 10] (0 = exact passthrough)',
         'radius': 'gaussian sigma in px, default 2 (cv2 auto odd window = '
                   '17 taps in float compute -> support radius 8)'}),
    'edge_fusion': FilterSpec(
        'edge_fusion', None, 8.0, False,
        'section 8.1.3 "Edge-aware fusion and mask-guided blending" bullet - '
        'edge_mask() thresholds the 8.1.2 gradient magnitude at a percentile '
        'into a 3x3-dilated binary mask (a HEURISTIC edge mask, NOT a '
        'segmentation), guided_fusion() blends a detail path and a flat path '
        'under a feathered gaussian alpha (continuous blending per 8.1.4 - no '
        'hard per-pixel seams), adaptive_sharpen() composes the three so edge '
        'pixels take the unsharp result and flat regions stay untouched. '
        'Composes measurements and existing structure only - recovers no '
        'detail. Evidence: blurred-square-plus-noise fixture, max Sobel '
        'magnitude grows while deep-interior pixels stay bit-identical; '
        'sharpen_amount=0 is an exact passthrough',
        {'threshold_pct': 'edge_mask percentile of the magnitude map, default 80',
         'dilate_px': '3x3 dilation iterations of the binary mask, default 1 '
                      '(2-4 px wide edge bands)',
         'feather': 'guided_fusion gaussian sigma of the alpha blur, default 2 '
                    '(cv2 auto odd window = 17 taps -> support radius 8)',
         'sharpen_amount': 'adaptive_sharpen unsharp amount, default 1.0, '
                           'clamped [0, 10] (0 = exact passthrough)',
         'smooth_amount': 'None = flat path is the input itself; a sigma > 0 '
                          'pre-smooths it with a gaussian'}),
}
