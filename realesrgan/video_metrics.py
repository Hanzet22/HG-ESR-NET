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


# ---------------------------------------------------------------------------
# V4 measurement gate: input-anchored temporal warping error (TWE) with
# scene-cut-aware aggregation (docs/research/V4-TEMPORAL-CONSISTENCY.md
# section 2d; ROADMAP 15.5.3 / 15.9). Appended below the section 15.9 MAD
# pair - the functions above are untouched.
#
# Why this layer exists (V4 note, section 2d): the MAD pair above is a
# smoothness-only proxy. Real motion produces large MAD too, and an
# over-smoothing pipeline DEFLATES MAD (texture boiling looks like
# stability) - "stably wrong" in the ROADMAP 15.5.3 sense. TWE is the
# motion-compensated counterpart: with optical flow u_t and consecutive
# frames O_t, O_{t+1},
#
#     TWE_t = mean over x of | O_{t+1}(x + s*u_t(x/s)) - O_t(x) |
#
# (0-255 units like the MAD pair). The KEY anti-gaming rule of the V4
# note, restated everywhere it matters below: the flow is estimated from
# the INPUT/reference stream, NEVER from the output stream. Flow between
# outputs lets over-smoothing zero the metric (self-referential gaming);
# input-anchored flow cannot be defeated by smoothing alone - smoothing
# the output cannot reduce TWE unless the content actually matches after
# motion compensation. test_video_metrics_twe.py pins this: gaussian
# blur deflates the MAD pair on a moving-textured clip while TWE stays
# put.
#
# Before any temporal aggregate, scene cuts are detected with
# SceneCutDetector (realesrgan/video_vfi.py; 64x36 grayscale MAD,
# default threshold 28.0) and cut-straddling pairs are EXCLUDED from
# every aggregate and reported separately (ROADMAP 15.9: metrics never
# aggregate across cuts).
# ---------------------------------------------------------------------------


def _twe_frame_array(frame, label):
    """Validate one frame for the TWE functions and return a contiguous
    array. Accepted: HxW (grayscale) or HxWx3/x4 (BGR/A) arrays in uint8
    (the dtype every cv2.VideoCapture read yields in this repo) or
    float32. Other dtypes are refused rather than silently rescaled - a
    quiet uint16->uint8 clip would falsify every 0-255 unit this module
    reports."""
    arr = np.asarray(frame)
    if arr.ndim != 2 and not (arr.ndim == 3 and arr.shape[2] in (3, 4)):
        raise ValueError(f'{label} must be an HxW or HxWx3/HxWx4 (BGR/A) frame, got ndim='
                         f'{arr.ndim} with shape {arr.shape}.')
    if arr.dtype not in (np.uint8, np.float32):
        raise ValueError(f'{label} must be uint8 or float32 (this module is validated on '
                         f'the uint8 BGR frames cv2.VideoCapture yields), got {arr.dtype}. '
                         'Rescale upstream and record it (section 15.9: report all '
                         'preprocessing).')
    return np.ascontiguousarray(arr)


def _twe_gray(frame):
    """Single-channel grayscale for flow estimation: 2D frames pass
    through, BGR(A) converted via cv2.cvtColor (channels interpreted as
    BGR, matching every cv2.VideoCapture frame in this repo)."""
    if frame.ndim == 3:
        code = cv2.COLOR_BGR2GRAY if frame.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        frame = cv2.cvtColor(frame, code)
    return frame


def _farneback_flow(gray_prev, gray_next):
    """Default flow estimator for `temporal_warping_error`: OpenCV's
    Farneback dense flow with the parameter set the V4 research note
    names (pyr_scale 0.5, levels 3, winsize 15, iterations 3, poly_n 5,
    poly_sigma 1.2, flags 0). Deterministic and weight-free (OpenCV,
    Apache-2.0 - license-clean per the note, no extra model weights)."""
    return cv2.calcOpticalFlowFarneback(gray_prev, gray_next, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def _segment_pair_ranges(cut_pairs, n_pairs):
    """Maximal runs of consecutive pair indices with no scene cut.

    Pair t joins frames t and t+1 (t in [0, n_pairs-1]). Returns a list
    of (start, end) INCLUSIVE pair-index ranges between cuts: with a cut
    at pair 8 out of 13 pairs the segments are (0, 7) and (9, 12) - the
    cut pair itself belongs to no segment. Shared by
    `temporal_warping_error` and `segmented_temporal_stability` so both
    report the same segmentation of the same stream."""
    cut_set = set(cut_pairs)
    segments = []
    run_start = None
    for t in range(n_pairs):
        if t in cut_set:
            if run_start is not None:
                segments.append((run_start, t - 1))
                run_start = None
        elif run_start is None:
            run_start = t
    if run_start is not None:
        segments.append((run_start, n_pairs - 1))
    return segments


def temporal_warping_error(frames, flow_fn=None):
    """Input-anchored temporal warping error (TWE) over a frame stream -
    the V4 measurement gate (docs/research/V4-TEMPORAL-CONSISTENCY.md 2d).

    THE ANTI-GAMING RULE, first because everything else follows from it:
    the optical flow is estimated from the INPUT/reference stream, never
    from a pipeline's output. The frames you pass here ARE that
    input/reference stream and the flow is estimated on them; when
    scoring a candidate output, anchor `flow_fn` on the input pairs
    (precompute u_t on I_t, I_{t+1} and serve it here) so the flow never
    sees the output. Flow between outputs lets over-smoothing zero the
    metric (self-referential gaming); input-anchored flow cannot be
    defeated by smoothing alone - smoothing the output cannot reduce TWE
    unless the content actually matches after motion compensation.

    Per consecutive pair (t, t+1), with u_t the flow from gray(O_t) to
    gray(O_{t+1}):

        TWE_t = mean over x of | O_{t+1}(x + u_t(x)) - O_t(x) |

    - flow: default `cv2.calcOpticalFlowFarneback(gray_t, gray_{t+1},
      None, 0.5, 3, 15, 3, 5, 1.2, 0)` (the V4 note's parameter set);
      `flow_fn(gray_prev, gray_next) -> HxWx2 float32` replaces it (a
      custom estimator, or the input-anchored flow of a benchmark run).
      This is the same-grid case (s = 1) of the V4 formula
      |O_{t+1}(x + s*u_t(x/s)) - O_t(x)|; flow and frames share one grid
      here. The cross-resolution form (upscaled output, input-resolution
      flow) must resample the flow to the output grid upstream - this
      function does NOT do it, stated plainly rather than silently.
    - warp: `cv2.remap` of O_{t+1} with displacement maps (grid + flow),
      INTER_LINEAR, BORDER_REFLECT - OpenCV's prev(x) ~= next(x + flow(x))
      convention, so the warp is the backward map that aligns O_{t+1}
      onto O_t. Honest approximation vs the V4 proposal: the note masks
      to pixels whose advected coordinate lands inside the frame; this
      implementation is mask-free and BORDER_REFLECT pads by mirroring,
      so a rare out-of-frame coordinate at the borders takes reflected
      border content. Recorded here so it cannot be quoted away.
    - scene cuts: SceneCutDetector (realesrgan/video_vfi.py, default
      threshold 28.0) flags pairs; flagged pairs are EXCLUDED from
      twe_mean / max_twe / segments / flow magnitudes and reported in
      `scene_cuts` (ROADMAP 15.9: metrics never aggregate across cuts).
    - units: 0-255 mean absolute difference per pixel and channel, like
      the MAD pair above. Bounded memory: streaming, at most the current
      frame pair, their grayscale copies, one flow map and one remap
      workspace alive - no whole-video tensor (section 15.3).

    Known failure modes (V4 note, stated, not hidden): Farneback flow
    error on large motion and at occlusions lands IN the metric - TWE
    measures the motion-compensation residual, it is not a flow-quality
    score. That is why the dict also carries mean flow magnitude: report
    TWE WITH it, never TWE alone (a low TWE on a near-static stream and
    a low TWE on a well-compensated one are different claims).

    Args:
        frames: iterable of uint8 (or float32) HxW/HxWx3/HxWx4 frames,
            consumed lazily, one pair held at a time.
        flow_fn: optional callable flow_fn(gray_prev, gray_next) ->
            HxWx2 flow (float, u[..., 0] = dx, u[..., 1] = dy). None
            uses the Farneback default above.

    Returns:
        dict with:
          twe_mean (float mean over NON-cut pairs, None when no usable
            pair - None, never a fabricated 0),
          twe_per_frame (list, ONE ENTRY PER CONSECUTIVE PAIR including
            cut pairs - inspect them, but they never enter aggregates),
          max_twe (max over non-cut pairs, None when none),
          flow_magnitude_mean (mean |u_t| in pixels over non-cut pairs,
            None when none - the V4 note: report TWE with it, never
            alone),
          flow_magnitude_per_frame (list, one per pair),
          scene_cuts (sorted list of cut PAIR indices, empty when none),
          segments (list of {'start', 'end', 'twe_mean'} - inclusive
            PAIR-index ranges between cuts; with a cut at pair 8 the
            segments cover [0..7] and [9..] separately),
          pairs_total, pairs_used, pairs_cut_excluded (ints; V4 note 2d:
          cut pairs are counts, never silently dropped).

    Raises:
        ValueError: inconsistent frame shapes across the stream, an
            unsupported frame dtype, or a `flow_fn` output that is not
            an HxWx2 array for the current frame size.
    """
    # Local import: keeps this module importable without the VFI stack and
    # cycle-safe (video_vfi must not grow a video_metrics dependency).
    from realesrgan.video_vfi import SceneCutDetector

    if flow_fn is None:
        flow_fn = _farneback_flow

    it = iter(frames)
    sentinel = object()
    prev = next(it, sentinel)
    if prev is sentinel:
        return {
            'twe_mean': None,
            'twe_per_frame': [],
            'max_twe': None,
            'flow_magnitude_mean': None,
            'flow_magnitude_per_frame': [],
            'scene_cuts': [],
            'segments': [],
            'pairs_total': 0,
            'pairs_used': 0,
            'pairs_cut_excluded': 0,
        }
    prev = _twe_frame_array(prev, 'frames[0]')
    prev_gray = _twe_gray(prev)

    detector = SceneCutDetector()
    twe_per_frame = []
    flow_mag_per_frame = []
    cut_pairs = []
    grid_x = grid_y = None

    while True:
        cur = next(it, sentinel)
        if cur is sentinel:
            break
        cur = _twe_frame_array(cur, 'frame')
        if cur.shape != prev.shape:
            raise ValueError(f'consecutive frames must share one shape, got '
                             f'{prev.shape} vs {cur.shape}.')
        h, w = prev.shape[:2]
        if grid_x is None or grid_x.shape != (h, w):
            grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

        flow = np.asarray(flow_fn(prev_gray, _twe_gray(cur)), dtype=np.float32)
        if flow.shape != (h, w, 2):
            raise ValueError(f'flow_fn must return an HxWx2 flow array for ({h}, {w}) '
                             f'frames, got shape {flow.shape}.')
        map_x = grid_x + flow[..., 0]
        map_y = grid_y + flow[..., 1]
        warped = cv2.remap(cur, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        diff = warped.astype(np.float32) - prev.astype(np.float32)
        twe_per_frame.append(float(np.mean(np.abs(diff))))
        flow_mag_per_frame.append(float(np.mean(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2))))
        if detector.is_cut(prev, cur):
            cut_pairs.append(len(twe_per_frame) - 1)

        # Shift the one-frame window: only the current pair, the flow and
        # the remap workspace are ever alive (section 15.3 bounded-memory
        # shape - no whole-video tensor).
        prev, prev_gray = cur, _twe_gray(cur)

    n_pairs = len(twe_per_frame)
    cut_set = set(cut_pairs)
    kept = [v for t, v in enumerate(twe_per_frame) if t not in cut_set]
    kept_mag = [v for t, v in enumerate(flow_mag_per_frame) if t not in cut_set]
    segments = [{
        'start': start,
        'end': end,
        'twe_mean': float(np.mean(twe_per_frame[start:end + 1]))
    } for start, end in _segment_pair_ranges(cut_pairs, n_pairs)]
    return {
        'twe_mean': float(np.mean(kept)) if kept else None,
        'twe_per_frame': twe_per_frame,
        'max_twe': float(np.max(kept)) if kept else None,
        'flow_magnitude_mean': float(np.mean(kept_mag)) if kept_mag else None,
        'flow_magnitude_per_frame': flow_mag_per_frame,
        'scene_cuts': sorted(cut_pairs),
        'segments': segments,
        'pairs_total': n_pairs,
        'pairs_used': len(kept),
        'pairs_cut_excluded': len(cut_pairs),
    }


def segmented_temporal_stability(frames, scene_cut_threshold=28.0):
    """The temporal_stability/motion_intensity MAD pair, SEGMENTED at
    scene cuts - the aggregation rule ROADMAP 15.9 requires ("metrics
    never aggregate across cuts", V4 note 2d).

    Scene cuts between consecutive frames are detected with
    SceneCutDetector (realesrgan/video_vfi.py; 64x36 grayscale MAD,
    threshold `scene_cut_threshold`, default 28.0 - that detector's
    default and the V4 note's). A pair straddling a cut is EXCLUDED from
    every aggregate below - never averaged into a segment, never silently
    dropped - and reported in the `cuts` list.

    Returns a dict with:
      temporal_stability (float): the consecutive-frame MAD over all
        NON-cut pairs. On a stream with no cuts this is bit-identical to
        `temporal_stability(frames)` (same accumulation, pinned by the
        tests); with cuts it is the cut-excluded global, NOT the raw
        value the plain function returns - that difference is the point.
      motion_intensity (float): the same measure on this stream. The
        module's invariant is that stability is judged next to motion,
        never alone; on the ONE stream this function takes, the pair
        collapses to one number and both keys carry it so segmented
        reports keep the pair shape. The harness must still run this
        function (or motion_intensity) over the INPUT stream separately -
        this key does not substitute for that cross-check.
      segments (list of {'start', 'end', 'temporal_stability',
        'motion_intensity'}): inclusive PAIR-index ranges between cuts
        (pair t joins frames t and t+1) with each segment's own MAD pair
        values; cut pairs belong to no segment. On a cut stream the
        per-segment values differ from the global mean - that is the
        aggregation the section 15.9 rule demands.
      cuts (sorted list of cut pair indices), pairs_total, pairs_used,
      pairs_cut_excluded (ints), scene_cut_threshold (float, as passed).

    Memory: streaming, one frame held at a time beyond the pair being
    scored, nothing accumulated but per-pair scalars (section 15.3).
    Fewer than two frames -> the neutral 0.0 global with empty segments
    (the `_ConsecutiveMad.value` "no evidence" identity, not a stability
    claim).

    Args:
        frames: iterable of uint8 (or float32) HxW/HxWx3/HxWx4 frames,
            consumed lazily.
        scene_cut_threshold: cut decision boundary in 0-255 MAD units
            passed to SceneCutDetector (a pair is a cut when its
            downscale score >= threshold).

    Raises:
        ValueError: inconsistent frame shapes across the stream, or an
            unsupported frame dtype (validated on uint8 BGR).
    """
    # Local import: keeps this module importable without the VFI stack and
    # cycle-safe (video_vfi must not grow a video_metrics dependency).
    from realesrgan.video_vfi import SceneCutDetector

    detector = SceneCutDetector(float(scene_cut_threshold))
    it = iter(frames)
    sentinel = object()
    prev = next(it, sentinel)
    if prev is sentinel:
        return {
            'temporal_stability': 0.0,
            'motion_intensity': 0.0,
            'segments': [],
            'cuts': [],
            'pairs_total': 0,
            'pairs_used': 0,
            'pairs_cut_excluded': 0,
            'scene_cut_threshold': float(scene_cut_threshold),
        }
    prev = _twe_frame_array(prev, 'frames[0]')

    per_pair_mad = []
    cut_pairs = []
    while True:
        cur = next(it, sentinel)
        if cur is sentinel:
            break
        cur = _twe_frame_array(cur, 'frame')
        if cur.shape != prev.shape:
            raise ValueError(f'consecutive frames must share one shape, got '
                             f'{prev.shape} vs {cur.shape}.')
        # Same expression _ConsecutiveMad.push accumulates, kept per pair
        # so segments can re-aggregate it without re-reading frames.
        diff = cur.astype(np.float32) - prev.astype(np.float32)
        per_pair_mad.append(float(np.mean(np.abs(diff))))
        if detector.is_cut(prev, cur):
            cut_pairs.append(len(per_pair_mad) - 1)
        prev = cur

    cut_set = set(cut_pairs)
    kept = [m for t, m in enumerate(per_pair_mad) if t not in cut_set]
    # Accumulate exactly like _ConsecutiveMad (running total in pair
    # order) so the no-cut global is bit-identical to temporal_stability().
    total = 0.0
    for value in kept:
        total += value
    global_stability = total / len(kept) if kept else 0.0

    segments = []
    for start, end in _segment_pair_ranges(cut_pairs, len(per_pair_mad)):
        values = per_pair_mad[start:end + 1]
        segment_mean = sum(values) / len(values)
        segments.append({
            'start': start,
            'end': end,
            'temporal_stability': segment_mean,
            'motion_intensity': segment_mean,
        })
    return {
        'temporal_stability': global_stability,
        'motion_intensity': global_stability,
        'segments': segments,
        'cuts': sorted(cut_pairs),
        'pairs_total': len(per_pair_mad),
        'pairs_used': len(kept),
        'pairs_cut_excluded': len(cut_pairs),
        'scene_cut_threshold': float(scene_cut_threshold),
    }


# --- section 15.5.3 V4 temporal stabilization prototype -------------------
# (docs/research/V4-TEMPORAL-CONSISTENCY.md, approach (a): stabilization
# post-pass. Everything below is a PROTOTYPE — no quality claim is made.
# The 15.9 benchmark (TWE + segmented MAD) is the measurement tool.)


def temporal_stabilize(frames, strength=0.3, scene_cut_threshold=28.0, flow_fn=None):
    """Reduce framewise flicker by blending each frame with a warped
    version of the previous ENHANCED frame (V4 approach (a) prototype).

    NOT joint reconstruction (15.12 rule 7) and NOT a temporal model —
    it is a post-pass over already-enhanced frames. The optical flow is
    estimated from the ENHANCED sequence (unlike TWE, which uses the
    input), so this function CHANGES content: ghosting increases with
    strength and fast motion produces visible trails.

    Args:
        frames: list of uint8 BGR ndarrays (the enhanced output sequence).
        strength: blend weight for the warped previous frame, [0, 1].
            0 = passthrough (bit-identical), 1 = full replacement with the
            warped previous frame (extreme — never useful). Default 0.3.
        scene_cut_threshold: SceneCutDetector threshold; a cut resets the
            blend chain (the first frame after a cut is passed through
            unmodified — 15.9: metrics and stabilization never aggregate
            across cuts).
        flow_fn: optional callable (prev_gray, next_gray) -> flow map.
            Default: cv2.calcOpticalFlowFarneback.

    Returns:
        list of stabilized frames, same shapes/dtypes as the inputs.
        Bit-identical to the input when strength == 0.

    Honest limitations (all from V4-TEMPORAL-CONSISTENCY.md):
        - ghosting on fast motion / occlusion (inherent to the approach)
        - no occlusion reasoning, no learned synthesis
        - the flow is estimated on the ENHANCED sequence, so enhancement
          artifacts propagate through the flow estimate
        - the 15.9 benchmark (TWE + segmented MAD) must be run before and
          after to measure whether stabilization actually helped — no
          blanket claim is made here
    """
    if not frames:
        return list(frames)
    strength = max(0.0, min(1.0, float(strength)))
    if strength <= 0.0:
        return [f.copy() for f in frames]

    from realesrgan.video_vfi import SceneCutDetector

    detector = SceneCutDetector(scene_cut_threshold)
    out = [frames[0].copy()]
    prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY) \
        if frames[0].ndim == 3 else frames[0]

    for i in range(1, len(frames)):
        frame = frames[i]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) \
            if frame.ndim == 3 else frame
        if detector.is_cut(prev_gray, gray):
            out.append(frame.copy())
            prev_gray = gray
            continue
        flow = flow_fn(prev_gray, gray) if flow_fn \
            else cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        h, w = frame.shape[:2]
        grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = grid[0] - flow[:, :, 0]
        map_y = grid[1] - flow[:, :, 1]
        warped_prev = cv2.remap(frames[i - 1], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        blended = ((1.0 - strength) * frame.astype(np.float32) + strength * warped_prev.astype(np.float32))
        if np.issubdtype(frame.dtype, np.floating):
            out.append(blended.astype(frame.dtype, copy=False))
        else:
            info = np.iinfo(frame.dtype)
            out.append(np.rint(blended).clip(info.min, info.max).astype(frame.dtype))
        prev_gray = gray
    return out
