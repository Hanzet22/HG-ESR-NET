"""
Pure numpy/cv2 video-quality metric functions for the section 15.9 benchmark
harness (ROADMAP "Evaluation and Benchmark Plan").

Scope - read this before quoting any number this module produces:

  - What IS here: PSNR and a single-scale SSIM between aligned decoded
    frames, plus two temporal-stability proxies (consecutive-frame mean
    absolute difference) for the section 15.5.3 flicker/texture-boiling
    concern, and a `benchmark_clip` helper that assembles them into one
    metrics dict for a bounded clip comparison.
  - What is NOT here, deliberately: neural perceptual metrics (LPIPS,
    DISTS), VMAF, and any ground-truth-referenced quality score beyond
    PSNR/SSIM. Those need extra model weights or external binaries this
    module does not ship, and a benchmark that silently substitutes a
    proxy for them would be worse than one that admits the gap. Callers
    must label results from this module as PSNR/SSIM/MAD-only.
  - Units: frames are the uint8 HxWx3 BGR arrays every cv2.VideoCapture
    read yields in this repo. Metrics operate on 0-255-scale values
    (PSNR data_range 255 for uint8; MAD in 0-255 gray/pixel units).

Honest approximation notes (kept next to the code so they cannot be
quoted away):

  - `ssim_frames` is a single-scale, global-average SSIM written from
    scratch (no skimage dependency): Gaussian-weighted local statistics
    (11x11 window, sigma 1.5) on luminance, canonical constants
    C1 = 6.5025, C2 = 58.5225, averaged over the full SSIM map. That is
    the classic Wang et al. (2004) single-scale formulation - it is NOT
    the per-window / MS-SSIM standard many benchmark papers report, and
    border handling follows cv2.GaussianBlur's reflect-101 padding, so
    its values are not directly comparable to skimage, MATLAB, or
    MS-SSIM numbers (section 15.9: do not compare scores across
    incompatible protocols).
  - `psnr_frames` returns a capped 100.0 dB for pixel-identical frames
    instead of +inf so per-frame lists, means, and JSON stay finite.
  - `temporal_stability` is a first-order proxy: it rewards adjacent
    frames being similar, which REAL MOTION also produces. It must never
    be reported without `motion_intensity` on the corresponding input
    stream - stability has to be judged relative to motion, never alone
    (the pair is the section 15.5.3-style measurement this module
    provides; a temporal-warping-error or tLPIPS replacement it is not).
"""

import cv2
import logging
import math
import numpy as np

logger = logging.getLogger('realesrgan.video_metrics')

#: PSNR reported for pixel-identical frames. The true value is +inf
#: (log10 of a zero MSE); the cap keeps per-frame lists, means, and JSON
#: finite. Anything at or near the cap means "identical for practical
#: purposes", not "100 dB of quality".
PSNR_CAP = 100.0

#: Canonical single-scale SSIM constants (Wang et al. 2004) on a 0-255
#: scale: C1 = (0.01 * 255)^2, C2 = (0.03 * 255)^2.
SSIM_C1 = 6.5025
SSIM_C2 = 58.5225

#: Gaussian window for the SSIM local statistics (Wang et al. 2004:
#: 11x11, sigma 1.5). cv2.GaussianBlur normalizes the kernel and pads
#: with reflect-101 by default - part of why this SSIM is not
#: bit-comparable to reference implementations with different borders.
SSIM_WINDOW = (11, 11)
SSIM_SIGMA = 1.5


def psnr_frames(ref, test, data_range=None):
    """Peak signal-to-noise ratio between two ALIGNED frames, in dB.

    Args:
        ref: reference frame (HxW or HxWx3 ndarray, any numeric dtype).
        test: candidate frame, same shape as `ref`.
        data_range: dynamic range of the pixels (peak signal level).
            None infers it from the reference dtype: the dtype's maximum
            for integer frames (255 for uint8), 1.0 for float frames
            (the [0, 1] convention - pass an explicit value for any
            other float range).

    Returns:
        PSNR in dB as a Python float: 10 * log10(data_range^2 / MSE)
        with MSE computed in float64. Pixel-identical frames return
        PSNR_CAP (100.0) instead of +inf - documented above the constant.

    Raises:
        ValueError: shape mismatch (PSNR is only defined between
            aligned frames; this module never silently resizes).
    """
    ref_arr = np.asarray(ref)
    test_arr = np.asarray(test)
    if ref_arr.shape != test_arr.shape:
        raise ValueError(f'psnr_frames needs aligned frames (same shape), got {ref_arr.shape} '
                         f'vs {test_arr.shape}. Resize/resample upstream and report it - '
                         'do not let a PSNR be computed across geometries.')
    if data_range is None:
        if np.issubdtype(ref_arr.dtype, np.integer):
            data_range = float(np.iinfo(ref_arr.dtype).max)
        else:
            data_range = 1.0  # float frames: the [0, 1] convention
    diff = ref_arr.astype(np.float64) - test_arr.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 0.0:
        return PSNR_CAP
    return float(10.0 * math.log10((data_range * data_range) / mse))


def _luma_float(frame, label):
    """Luminance of a frame as float32: BGR(A) converted via cv2, 2D
    frames passed through. Shared by `ssim_frames` (PSNR works on the
    raw channels; SSIM is a luminance metric)."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        img = arr
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        code = cv2.COLOR_BGR2GRAY if arr.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        img = cv2.cvtColor(arr, code)
    else:
        raise ValueError(f'{label} must be an HxWx3/HxWx4 (BGR/A) or HxW frame, got ndim='
                         f'{arr.ndim} with shape {arr.shape}.')
    return img.astype(np.float32)


def ssim_frames(ref, test):
    """Single-scale global-average SSIM between two ALIGNED frames.

    From-scratch numpy/cv2 implementation (no skimage dependency):
    luminance only, Gaussian-weighted local means/variances/covariance
    via cv2.GaussianBlur (SSIM_WINDOW x SSIM_SIGMA), canonical constants
    SSIM_C1 / SSIM_C2, and the MEAN of the per-pixel SSIM map.

    Honest approximation statement (section 15.9 protocol care): this is
    the classic single-scale SSIM of Wang et al. (2004) - a GLOBAL
    average over the whole image - NOT the per-window MS-SSIM standard
    many SR/VFI benchmark papers report, and not bit-comparable to
    skimage or MATLAB implementations (different border handling and
    window bookkeeping). Use it for relative comparison inside ONE
    harness with ONE implementation, and say so when quoting the number.

    Returns:
        SSIM as a Python float in [-1, 1] (1.0 = identical luminance).
        For identical inputs the map is exactly 1.0 by construction
        (numerator and denominator are the same expression), so the
        identical-inputs anchor `ssim_frames(f, f) == 1.0` is exact.

    Raises:
        ValueError: the frames' 2D geometry differs after luminance
            conversion.
    """
    a = _luma_float(ref, 'ref')
    b = _luma_float(test, 'test')
    if a.shape != b.shape:
        raise ValueError(f'ssim_frames needs aligned frames (same geometry), got {a.shape} '
                         f'vs {b.shape} after luminance conversion.')

    mu_a = cv2.GaussianBlur(a, SSIM_WINDOW, SSIM_SIGMA)
    mu_b = cv2.GaussianBlur(b, SSIM_WINDOW, SSIM_SIGMA)
    mu_aa = mu_a * mu_a
    mu_bb = mu_b * mu_b
    mu_ab = mu_a * mu_b
    # Gaussian-weighted local variances/covariance (E[x^2] - E[x]^2 form)
    sigma_aa = cv2.GaussianBlur(a * a, SSIM_WINDOW, SSIM_SIGMA) - mu_aa
    sigma_bb = cv2.GaussianBlur(b * b, SSIM_WINDOW, SSIM_SIGMA) - mu_bb
    sigma_ab = cv2.GaussianBlur(a * b, SSIM_WINDOW, SSIM_SIGMA) - mu_ab

    numerator = (2.0 * mu_ab + SSIM_C1) * (2.0 * sigma_ab + SSIM_C2)
    denominator = (mu_aa + mu_bb + SSIM_C1) * (sigma_aa + sigma_bb + SSIM_C2)
    return float(np.mean(numerator / denominator))


class _ConsecutiveMad:
    """Running mean absolute difference between consecutive frames.

    Streams: one frame is held at a time (`prev`), nothing accumulates -
    the bounded-memory shape the section 15.3 pipeline design requires.
    Shared by `temporal_stability` and `motion_intensity`, which are the
    SAME measure applied to different streams (output vs input) - the
    cross-check is by construction, and tests pin it.
    """

    def __init__(self):
        self.prev = None
        self.total = 0.0
        self.pairs = 0

    def push(self, frame):
        arr = np.asarray(frame)
        if self.prev is not None:
            if arr.shape != self.prev.shape:
                raise ValueError(f'consecutive frames must share one shape, got '
                                 f'{self.prev.shape} vs {arr.shape}.')
            diff = arr.astype(np.float32) - self.prev.astype(np.float32)
            self.total += float(np.mean(np.abs(diff)))
            self.pairs += 1
        self.prev = arr

    def value(self):
        """Mean absolute difference over all consecutive pairs so far,
        in the frames' native value units (0-255 for uint8). Fewer than
        two frames seen -> 0.0, the neutral identity, documented as "no
        evidence" - a single frame is neither stable nor unstable."""
        return self.total / self.pairs if self.pairs else 0.0


def temporal_stability(frames):
    """Section 15.5.3-style temporal-stability proxy over a frame stream.

    The mean absolute difference between CONSECUTIVE frames (mean over
    all consecutive pairs and all pixels/channels), in the frames'
    native value units (0-255 for uint8). Lower = the output changes
    less from frame to frame.

    What it does NOT say: whether that change is motion or artifacts.
    Real motion produces large values too - ALWAYS pair this with
    `motion_intensity` over the corresponding INPUT stream and judge
    stability relative to motion (the benchmark harness reports both,
    never one alone). High output-MAD + low input-MAD is the flicker /
    texture-boiling signature the section 15.5.3 framewise-SR caveat
    predicts; low output-MAD alone can equally mean a static scene or a
    smeared, over-smooth pipeline.

    Args:
        frames: iterable of ndarrays (any numeric dtype, consistent
            shape); consumed lazily, one frame held at a time.

    Returns:
        Python float. 0.0 for fewer than two frames (neutral identity,
        not a stability claim - documented in `_ConsecutiveMad.value`).
    """
    acc = _ConsecutiveMad()
    for frame in frames:
        acc.push(frame)
    return acc.value()


def motion_intensity(frames):
    """Motion context for `temporal_stability`: the SAME consecutive-frame
    mean-absolute-difference measure applied to the INPUT stream.

    Exists as a separate name so a metrics dict can never carry one
    without implying the other: `temporal_stability(output_frames)` is
    only interpretable next to `motion_intensity(input_frames)` - the
    same definition cross-checked in test_video_metrics.py. Call it on
    the source/input frames, never on the pipeline output.
    """
    acc = _ConsecutiveMad()
    for frame in frames:
        acc.push(frame)
    return acc.value()


def _resize_to(frame, target_hw):
    """Resize `frame` to a target (height, width) geometry. INTER_AREA
    when shrinking (the anti-aliased downsample), INTER_CUBIC when
    growing. Callers must report that a resample happened - the
    benchmark does (section 15.9: record preprocessing)."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    h, w = frame.shape[0], frame.shape[1]
    interp = cv2.INTER_AREA if th * tw < h * w else cv2.INTER_CUBIC
    return cv2.resize(frame, (tw, th), interpolation=interp)


def benchmark_clip(ref_frames_iter, test_frames_iter, resample_ref=False):
    """Assemble the section 15.9 metric set for one bounded clip comparison.

    Consumes two frame iterators (ref = the clearly defined reference /
    ground-truth-side stream, test = the candidate pipeline output) IN
    LOCKSTEP so memory stays bounded: at most the current frame of each
    stream is alive, plus the running MAD accumulators - nothing
    accumulates except the per-frame scalar metric lists.

    Alignment policy (honest, not silent): streams are compared pairwise
    while BOTH still produce frames. If one side is longer, the surplus
    frames feed the temporal proxies but NOT the PSNR/SSIM lists, and
    the mismatch is reported (`frames_ref`, `frames_test`,
    `frames_compared`, `frame_count_match`) - never silently averaged
    away (section 15.9: record the source and report it). If the streams'
    geometries differ, PSNR/SSIM are undefined across sizes: either pass
    `resample_ref=True` to resize the REFERENCE frames to the test
    geometry (recorded in `ref_resampled` + sizes) or align upstream -
    without it, a geometry mismatch raises.

    Which stream feeds which proxy: `temporal_stability` runs over the
    TEST (output) stream, `motion_intensity` over the REF (input-side)
    stream - stability is judged relative to motion, both are always in
    the dict, never one alone.

    Args:
        ref_frames_iter: iterable of reference frames (ndarrays).
        test_frames_iter: iterable of candidate frames.
        resample_ref: resize reference frames to the test geometry when
            they differ (INTER_AREA down / INTER_CUBIC up), and record
            it. Channel-count mismatches (e.g. 3ch vs 1ch) are NOT
            resampled - PSNR/SSIM luminance conversion handles that
            only when the 2D geometry matches, so this raises.

    Returns:
        dict with:
          frames_ref, frames_test, frames_compared (ints),
          frame_count_match (bool),
          psnr_per_frame, ssim_per_frame (lists of float, one entry per
            compared pair; empty when nothing was compared),
          psnr_mean, psnr_min, ssim_mean, ssim_min (float or None when
            nothing was compared - None, not a fabricated 0),
          temporal_stability (test stream), motion_intensity (ref
            stream) (floats),
          ref_size, test_size ((H, W) tuples as first seen),
          ref_resampled (bool).
    """
    ref_it = iter(ref_frames_iter)
    test_it = iter(test_frames_iter)
    sentinel = object()

    psnr_per_frame = []
    ssim_per_frame = []
    ref_mad = _ConsecutiveMad()
    test_mad = _ConsecutiveMad()
    n_ref = 0
    n_test = 0
    ref_size = None
    test_size = None
    ref_resampled = False

    while True:
        ref_frame = next(ref_it, sentinel)
        test_frame = next(test_it, sentinel)
        if ref_frame is sentinel and test_frame is sentinel:
            break

        ref_arr = None
        if ref_frame is not sentinel:
            n_ref += 1
            ref_arr = np.asarray(ref_frame)
            if ref_size is None:
                ref_size = (int(ref_arr.shape[0]), int(ref_arr.shape[1]))
            ref_mad.push(ref_arr)

        test_arr = None
        if test_frame is not sentinel:
            n_test += 1
            test_arr = np.asarray(test_frame)
            if test_size is None:
                test_size = (int(test_arr.shape[0]), int(test_arr.shape[1]))
            test_mad.push(test_arr)

        if ref_arr is None or test_arr is None:
            # One side exhausted: the surplus frames still feed the
            # temporal proxies (they are real stream content), but there
            # is no aligned pair to score.
            continue

        cmp_ref = ref_arr
        if cmp_ref.shape != test_arr.shape:
            if not resample_ref:
                raise ValueError(f'reference geometry {ref_arr.shape} != test geometry '
                                 f'{test_arr.shape} at compared frame {len(psnr_per_frame)}: '
                                 'PSNR/SSIM are undefined across geometries. Pass '
                                 'resample_ref=True to resize the reference (recorded in '
                                 'the result) or align the streams upstream.')
            cmp_ref = _resize_to(cmp_ref, test_arr.shape[:2])
            ref_resampled = True
        psnr_per_frame.append(psnr_frames(cmp_ref, test_arr))
        ssim_per_frame.append(ssim_frames(cmp_ref, test_arr))

    compared = len(psnr_per_frame)

    def _aggregate(values, fn):
        return float(fn(values)) if values else None

    return {
        'frames_ref': n_ref,
        'frames_test': n_test,
        'frames_compared': compared,
        'frame_count_match': bool(n_ref == n_test and compared == n_ref),
        'psnr_per_frame': psnr_per_frame,
        'ssim_per_frame': ssim_per_frame,
        'psnr_mean': _aggregate(psnr_per_frame, np.mean),
        'psnr_min': _aggregate(psnr_per_frame, np.min),
        'ssim_mean': _aggregate(ssim_per_frame, np.mean),
        'ssim_min': _aggregate(ssim_per_frame, np.min),
        'temporal_stability': test_mad.value(),
        'motion_intensity': ref_mad.value(),
        'ref_size': ref_size,
        'test_size': test_size,
        'ref_resampled': bool(ref_resampled),
    }
