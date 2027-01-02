"""
Space-Time Video Reconstruction Engine (STRE) contract plus the honest
deterministic chained baseline - the V5 research-prototype slice of ROADMAP
section 15.6.

Contract
--------
`STRERequest` is the request side of the contract: a list of (frame,
pts_seconds | None) source pairs - exactly the record shape the decode side
already streams (`realesrgan/video_av_transport.py` carries the same pairs as
FramePacket.pts_seconds; the cv2 transport feeds the same pairs with
pts_seconds=None) - plus the section 15.6.1 controls as fields:

  - spatial_scale:  the spatial upscaling factor the SR stage contributes
  - temporal_scale: the temporal upsampling factor the temporal stage
    contributes (whole number; the VFI emit rule applies - see below)
  - output_scale:   the declared output geometry relative to the source
    frames (for chained engines it must equal spatial_scale)
  - output_fps:     the target output frame rate (source_fps *
    temporal_scale) - used by the 'monotonic' timestamp policy when source
    timestamps are missing, and recorded for the encoder stage
  - window_size:    frames of temporal context the caller budgets for
  - overlap:        temporal overlap between consecutive windows (< window)
  - boundary_policy: 'replicate' | 'zero' - how a windowed engine pads the
    stream boundaries
  - timestamp_policy: 'monotonic' | 'source' - whether the output must carry
    a strictly increasing timestamp sequence (synthesizing one when the
    source side cannot provide it, disclosed - never silently) or follows
    the source timeline as-is (missing source timestamps stay missing)

`STREngine` is the interface every STRE backend implements:

  - `reconstruct(request)`: consume the temporally sparse timestamped
    observations, return a list of (frame, pts_seconds | None) pairs in
    playback order - the reconstructed fixed-grid video. Implementations
    must honor the declared scales and policies, keep outputs deterministic
    where the backend allows it (the section 15.4.1 deterministic-mode
    requirement carries over), and disclose any quality-affecting
    adjustment instead of applying it silently.
  - `name`: short stable identifier (a future --stre option value).
  - `is_joint`: True ONLY for true joint space-time reconstruction.
    Chaining VFI and image SR sequentially is a pipeline, not a joint
    engine (section 15.12 rule 7), so a chain declares False no matter
    what its docstring says; `audit_joint_claim()` checks the claim
    against the class hierarchy so the rule is enforceable, not prose.
  - `paradigm`: supervised / self-supervised / event-guided / implicit /
    generative / hybrid per section 15.6.1 ("Track whether the method is
    supervised, self-supervised, event-guided, implicit, generative, or
    hybrid") - or 'pipeline', the honest extra category for a non-learned
    sequential chain, which is none of those families.
  - `window_size`: how many source frames of temporal context the engine
    consumes per output (1 = framewise, 2 = pairwise, N = windowed).
  - `supports_arbitrary_timestamps`: whether the engine can reconstruct at
    timestamps other than the fixed output grid (section 15.6.1 "where the
    architecture permits, continuous-time or arbitrary-timestamp
    reconstruction"; section 15.12 rule 9 forbids assuming every STVSR
    method supports it).

Like `video_vfi.InterpolationEngine`, the interface is deliberately
representation-agnostic: no torch or framework import happens here, no
optical-flow assumption is baked in (section 15.4.1's rule carries over),
and flow-based, INR-based, Fourier-field, and Gaussian-splatting backends
all fit behind the same ABC. Frames are numpy ndarrays in this repo's cv2
convention (HxWx3 BGR, or HxW grayscale).

Frame-count semantics: a fixed-grid reconstruction with temporal_scale = T
over N source frames yields exactly (N-1)*T + 1 frames - the same emit rule
the V3 stream documents (N sources plus (N-1)*(T-1) synthesized ones,
endpoints shared between intervals, never duplicated). Spatial scale multiplies
GEOMETRY, never frame count (section 15.12 rule 5's temporal-only analog
applies per stage). `expected_frame_count()` and `validate_stre_output()`
encode this formula so engines are checked against it, not against prose.

What this satisfies from ROADMAP section 15.6.1
-----------------------------------------------
  - reconstruct spatial and temporal detail from temporally sparse
    observations: the contract itself; whether a given engine does it
    JOINTLY is declared by `is_joint`, never inferred from behavior
  - temporal context windows and boundary / missing-frame /
    irregular-timestamp handling: window_size, overlap, boundary_policy,
    timestamp_policy request fields, validated on construction and
    honored-or-disclosed by engines
  - expose spatial scale, temporal scale, timestamp queries, and limits:
    output_scale / spatial_scale / temporal_scale on the request;
    supports_arbitrary_timestamps on the engine
  - fixed-grid output: reconstruct() returns a fixed grid; engines that can
    also query arbitrary timestamps declare
    supports_arbitrary_timestamps = True
  - track supervised / self-supervised / event-guided / implicit /
    generative / hybrid: the `paradigm` member
  - distinguish true joint reconstruction from a sequential VFI + ImageSR
    pipeline: `is_joint` + `audit_joint_claim()` (section 15.12 rule 7)
  - explicit memory estimates and window/patch controls: window_size /
    overlap ride on the request; the materialized-list return is the
    honest clip-scale scope of this research prototype - bounded-memory
    streaming stays the job of the integration layer (section 15.3/15.7),
    and a real windowed engine must bound its own window, not this list

Honest baseline statement
-------------------------
`ChainedSTREBaseline` chains the existing V3 stages: LinearBlendVFI (factor
= temporal_scale) FIRST, then framewise image SR (the caller's enhancer
callable) SECOND. This is NOT joint reconstruction - it is a sequential VFI
+ ImageSR pipeline (section 15.12 rule 7: do not call a sequential VFI +
ImageSR chain joint space-time reconstruction). It exists to validate the
STRE contract, the request validation, the timestamp policies, and the
section 15.9 benchmark plumbing with a fully deterministic, bit-reproducible
reference - NOT to claim STVSR quality, and its output must never be cited
as joint space-time reconstruction.

Honest scope: no real STVSR model exists here. No STARnet / VideoINR /
MoTIF / BF-STVSR / V3 / GS-STVSR weights, exports, or inference code ships
with this repository, so no joint-reconstruction quality claim is possible
or made. Quality measurement is future work on the section 15.9 benchmark
(the space-time reconstruction track: Vid4 / Vimeo-90K-class sources,
spatial and temporal reconstruction metrics, timestamp correctness). What
this module DOES deliver is the interface those models slot into plus a
validator the benchmark harness can call on any engine's output.

Future STREngine implementations named by section 15.6.2
--------------------------------------------------------
All of the following are candidate adapters BEHIND this same interface -
none is implemented here:
  - STARnet (2020) and Zooming Slow-Mo: joint spatiotemporal reconstruction
    from a single low-resolution, low-frame-rate input
  - VideoINR (2022) and MoTIF (2023): implicit continuous space-time
    representations - the natural first family to declare
    supports_arbitrary_timestamps = True
  - BF-STVSR (2025): B-spline and Fourier continuous representations
  - V3 / Video Fourier Fields (2026) and GS-STVSR (2026): Fourier-field and
    Gaussian-splatting representations (their representation and memory
    costs differ from raster SR - section 15.6.3 keeps them optional
    architecture adapters, not universal prerequisites)
  - TMNet (2021) / SAFA (2024) class: windowed multi-frame reconstruction -
    the natural first window_size > 2 family, consuming the request's
    overlap / boundary_policy fields for real

Each declares is_joint = True only when it genuinely reconstructs space and
time in one model; each discloses its paradigm; and none of them exists in
this repository yet.
"""

import abc
import dataclasses
import logging
import math

import numpy as np

from .video_validation import SEVERITY_ERROR, SEVERITY_INFO
from .video_vfi import LinearBlendVFI, interpolate_stream

logger = logging.getLogger('realesrgan.video_stre')

#: Legal values of STRERequest.boundary_policy (section 15.6.1: define how
#: boundaries are handled). 'replicate' repeats the first/last source frame
#: into the padding; 'zero' zero-fills it. Which one an engine uses is the
#: engine's own documented choice; the request carries the caller's budget.
BOUNDARY_POLICIES = ('replicate', 'zero')

#: Legal values of STRERequest.timestamp_policy (section 15.8: preserve or
#: intentionally transform frame timestamps).
TIMESTAMP_POLICIES = ('monotonic', 'source')

#: Legal values of STREngine.paradigm: the six section 15.6.1 categories plus
#: 'pipeline' for a non-learned sequential chain (which is none of them).
PARADIGMS = (
    'supervised', 'self-supervised', 'event-guided', 'implicit',
    'generative', 'hybrid', 'pipeline',
)


def expected_frame_count(n_source_frames, temporal_scale):
    """The fixed-grid frame-count formula: (N-1)*T + 1.

    N source frames at temporal_scale T yield N source frames plus
    (N-1)*(T-1) synthesized ones - the same emit rule the V3
    interpolate_stream documents (endpoints shared between intervals,
    never duplicated). Temporal scale=1 is a passthrough (N frames).
    """
    return (int(n_source_frames) - 1) * int(temporal_scale) + 1


@dataclasses.dataclass
class STRERequest:
    """One space-time reconstruction request (section 15.6.1).

    Attributes:
        source_frames: list of (frame, pts_seconds | None) pairs in playback
            order - the temporally sparse observations. Frames are numpy
            ndarrays in the repo's cv2 convention (HxWx3 BGR or HxW
            grayscale, any numeric dtype); pts_seconds is the decode side's
            presentation timestamp in seconds, or None when the container
            carries none (the cv2 transport's case). All source frames must
            share one shape and dtype.
        output_fps: target output frame rate in frames per second (the
            source rate times temporal_scale, typically), or None when the
            caller makes no rate promise. Used by the 'monotonic' timestamp
            policy to synthesize a uniform grid when source timestamps are
            missing or non-monotonic (step 1.0 s when None).
        output_scale: declared output geometry relative to the source
            frames (whole number >= 1). The validator checks reconstructed
            frames against it. Chained engines must keep it equal to
            spatial_scale (they cannot reconcile a difference).
        spatial_scale: the spatial upscaling factor the SR stage contributes
            (whole number >= 1) - section 15.5.1 keeps this separate from
            the temporal scale.
        temporal_scale: the temporal upsampling factor the temporal stage
            contributes (whole number >= 1): each source interval is
            subdivided into temporal_scale sub-intervals, so the output
            frame RATE is multiplied by it while the count follows the
            (N-1)*T + 1 formula.
        window_size: frames of temporal context the caller budgets for
            (>= 1). Engines consume what they consume (their own
            window_size member) and must disclose any difference.
        overlap: temporal overlap between consecutive windows
            (0 <= overlap < window_size).
        boundary_policy: 'replicate' | 'zero' - how a windowed engine pads
            the stream boundaries (section 15.6.1: define how boundaries
            are handled).
        timestamp_policy: 'monotonic' | 'source'. 'source' follows the
            source timeline as-is: synthesized frames receive linearly
            interpolated pts between their neighbor sources (the V3 policy),
            and sources without timestamps stay without. 'monotonic'
            requires a strictly increasing output timestamp sequence: when
            the source side cannot provide one (missing pts, duplicates,
            going backwards), the engine synthesizes a uniform grid at
            output_fps (step 1.0 s when output_fps is None) and DISCLOSES
            the substitution - never silent (section 15.8: preserve or
            intentionally transform frame timestamps).
    """

    source_frames: list
    output_fps: float | None = None
    output_scale: int = 1
    spatial_scale: int = 1
    temporal_scale: int = 1
    window_size: int = 2
    overlap: int = 0
    boundary_policy: str = 'replicate'
    timestamp_policy: str = 'monotonic'

    def __post_init__(self):
        # whole-number fields: reject 1.5, '2', inf, nan ... up front with a
        # caller-facing message (same shape as the V3 factor validation)
        for field_name in ('output_scale', 'spatial_scale', 'temporal_scale',
                           'window_size', 'overlap'):
            value = getattr(self, field_name)
            try:
                integral = int(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(
                    f'{field_name} must be a whole number, got {value!r}.') from None
            if value != integral:
                raise ValueError(
                    f'{field_name} must be a whole number, got {value!r}.')
            setattr(self, field_name, integral)

        for field_name, minimum in (('output_scale', 1), ('spatial_scale', 1),
                                    ('temporal_scale', 1), ('window_size', 1),
                                    ('overlap', 0)):
            if getattr(self, field_name) < minimum:
                raise ValueError(
                    f'{field_name} must be >= {minimum}, got '
                    f'{getattr(self, field_name)}.')

        if self.overlap >= self.window_size:
            raise ValueError(
                f'overlap ({self.overlap}) must be < window_size '
                f'({self.window_size}) - a window cannot overlap itself '
                f'entirely.')

        if self.boundary_policy not in BOUNDARY_POLICIES:
            raise ValueError(
                f'boundary_policy must be one of {BOUNDARY_POLICIES}, got '
                f'{self.boundary_policy!r}.')
        if self.timestamp_policy not in TIMESTAMP_POLICIES:
            raise ValueError(
                f'timestamp_policy must be one of {TIMESTAMP_POLICIES}, got '
                f'{self.timestamp_policy!r}.')

        if self.output_fps is not None:
            fps = float(self.output_fps)
            if not math.isfinite(fps) or fps <= 0.0:
                raise ValueError(
                    f'output_fps must be a finite positive number or None, '
                    f'got {self.output_fps!r}.')
            self.output_fps = fps

        self.source_frames = list(self.source_frames)
        if not self.source_frames:
            raise ValueError(
                'source_frames must contain at least one (frame, pts) pair.')
        reference = None
        for index, item in enumerate(self.source_frames):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(
                    f'source_frames[{index}] must be a (frame, pts_seconds) '
                    f'pair, got {type(item).__name__}.')
            frame, pts = item
            if not isinstance(frame, np.ndarray):
                raise ValueError(
                    f'source_frames[{index}] frame must be a numpy ndarray '
                    f'(HxWx3 BGR or HxW grayscale), got {type(frame).__name__}.')
            if pts is not None and (isinstance(pts, bool)
                                    or not isinstance(pts, (int, float))):
                raise ValueError(
                    f'source_frames[{index}] pts_seconds must be a number or '
                    f'None, got {type(pts).__name__}.')
            if reference is None:
                reference = (frame.shape, frame.dtype)
            elif (frame.shape, frame.dtype) != reference:
                raise ValueError(
                    f'source_frames[{index}] shape/dtype {frame.shape}/'
                    f'{frame.dtype} differs from source_frames[0] '
                    f'{reference[0]}/{reference[1]} - all source frames must '
                    f'share one shape and dtype.')


class STREngine(abc.ABC):
    """Contract every STRE backend implements (ROADMAP section 15.6).

    The V5 counterpart of video_vfi.InterpolationEngine: instead of two
    frames in / one synthesized frame out, an engine consumes a whole
    STRERequest (temporally sparse timestamped observations plus the
    section 15.6.1 controls) and returns the reconstructed fixed grid.

    Warning (section 15.12 rule 7): implementations that chain VFI and
    image SR sequentially MUST declare is_joint = False. Claiming joint
    space-time reconstruction for a sequential VFI + ImageSR chain is a
    documentation violation that audit_joint_claim() detects against the
    class hierarchy - the flag and the structure must agree.
    """

    @property
    @abc.abstractmethod
    def name(self):
        """Short stable identifier (a future --stre option value)."""

    @property
    @abc.abstractmethod
    def is_joint(self):
        """True ONLY for true joint space-time reconstruction.

        Section 15.6.1: "Distinguish true joint reconstruction from a
        pipeline that simply applies VFI and image SR sequentially." A
        sequential chain declares False - always, regardless of docstring
        wording (section 15.12 rule 7, enforced by audit_joint_claim()).
        """

    @property
    @abc.abstractmethod
    def paradigm(self):
        """One of PARADIGMS (section 15.6.1 method tracking).

        'pipeline' is the honest category for a non-learned sequential
        chain - it is NOT one of the six learned families.
        """

    @property
    @abc.abstractmethod
    def window_size(self):
        """Source frames of temporal context consumed per output.

        1 = framewise, 2 = pairwise, N > 2 = windowed (such engines consume
        the request's overlap and boundary_policy fields for real).
        """

    @property
    @abc.abstractmethod
    def supports_arbitrary_timestamps(self):
        """Whether timestamps other than the fixed grid can be queried.

        False for fixed-grid engines (section 15.12 rule 9: do not assume
        every STVSR method supports arbitrary timestamps); True for
        continuous-time representations (the VideoINR / MoTIF / BF-STVSR
        class) - such engines expose the query API themselves.
        """

    @abc.abstractmethod
    def reconstruct(self, request):
        """Reconstruct the fixed-grid video from the sparse observations.

        Args:
            request: STRERequest - validated source pairs plus the
                section 15.6.1 controls.

        Returns:
            A list of (frame, pts_seconds | None) pairs in playback order:
            frame - numpy ndarray honoring the declared output_scale
                geometry and the source dtype; freshly allocated (never a
                mutated source frame).
            pts_seconds - timestamps per the request's timestamp_policy
                ('source': interpolated where sources carry pts, None where
                they do not; 'monotonic': strictly increasing, synthesized
                at output_fps when the source side cannot provide it - with
                the substitution disclosed, never silent).

        Raises:
            ValueError: on a request the engine cannot honor honestly
                (declared scales it cannot reconcile, an enhancer/stage
                violating the geometry contract) - fail loudly, never
                degrade silently (section 15.7: a fallback that changes
                output must be disclosed).
        """


class ChainedSTREBaseline(STREngine):
    """Deterministic chained baseline: LinearBlendVFI THEN framewise SR.

    Honest baseline - read this before citing the class for anything: this
    is NOT joint reconstruction - it is a sequential VFI + ImageSR pipeline
    (section 15.12 rule 7: do not call a sequential VFI + ImageSR chain
    joint space-time reconstruction). It exists to validate the STRE
    contract, the request validation, the timestamp policies, and the
    section 15.9 benchmark plumbing with a bit-reproducible reference - NOT
    to claim STVSR quality, and its output must never be cited as joint
    space-time reconstruction or as evidence of reconstruction fidelity
    (section 15.12 rule 8: temporal smoothness proves nothing about
    reconstructed detail).

    Structure: stage 1 runs the V3 interpolate_stream with LinearBlendVFI
    at factor = temporal_scale (scene cuts detected and not blended across,
    synthesized timestamps placed linearly between source pts, source
    frames preserved); stage 2 runs the caller's enhancer callable on every
    temporal-stage frame. Because stage 1 is LinearBlendVFI, real motion
    produces the documented ghosting/blending artifacts; because stage 2 is
    framewise, independent frames flicker (section 15.5.3's framewise
    configuration). The chain validates PLUMBING, not quality.

    Determinism: pure arithmetic end to end (blend + the enhancer's own
    determinism) - identical request and enhancer give bit-identical
    outputs.

    Args:
        enhancer: callable frame -> frame for the SR stage. Must return a
            freshly allocated ndarray with the source dtype, the same
            channel count, and spatial dims scaled by spatial_scale
            (cv2.resize, RealESRGANer.enhance, a tiny ONNX session - all
            fit; the engine checks the output and raises ValueError
            otherwise).
        vfi_engine: optional InterpolationEngine for stage 1; defaults to
            LinearBlendVFI(). Duck-typed the same way interpolate_stream
            does (interpolate(frame_a, frame_b, t) honoring the shape/dtype
            contract).
        scene_cut_threshold: passed to the V3 SceneCutDetector (0-255 MAD
            units); across a detected cut the chain replicates the source
            frame instead of blending unrelated scenes.
    """

    def __init__(self, enhancer, vfi_engine=None, scene_cut_threshold=28.0):
        if not callable(enhancer):
            raise ValueError(
                f'enhancer must be a callable frame -> frame (the SR stage), '
                f'got {type(enhancer).__name__}.')
        if vfi_engine is None:
            vfi_engine = LinearBlendVFI()
        if not callable(getattr(vfi_engine, 'interpolate', None)):
            raise ValueError(
                f'vfi_engine must provide interpolate(frame_a, frame_b, t) '
                f'(an InterpolationEngine), got '
                f'{type(vfi_engine).__name__}.')
        self._enhancer = enhancer
        self._vfi_engine = vfi_engine
        self._scene_cut_threshold = scene_cut_threshold

    @property
    def name(self):
        return 'chained-vfi-sr'

    @property
    def is_joint(self):
        # section 15.12 rule 7 - the flag is False BY STRUCTURE: the class
        # chains two stages. audit_joint_claim() checks that no docstring
        # claim can contradict this.
        return False

    @property
    def paradigm(self):
        # not supervised / self-supervised / event-guided / implicit /
        # generative / hybrid - it is a non-learned sequential chain
        return 'pipeline'

    @property
    def window_size(self):
        # stage 1 (VFI) consumes exactly two adjacent source frames per
        # interval; stage 2 is framewise. No window sliding, so the
        # request's overlap / boundary_policy fields are inert here (a
        # difference from the request's window_size is logged, not silent).
        return 2

    @property
    def supports_arbitrary_timestamps(self):
        # fixed grid only: the V3 stream emits t = k/factor positions
        return False

    def reconstruct(self, request):
        """Run the VFI stage, then the SR stage, then the timestamp policy.

        Stage 1 - temporal: interpolate_stream(self._vfi_engine, ...,
        factor=request.temporal_scale) - (N-1)*T + 1 frames at the SOURCE
        geometry, scene cuts replicated not blended, synthesized pts placed
        linearly between source pts (None stays None).

        Stage 2 - spatial: the enhancer callable on every frame; each
        output must match the source dtype/channels with dims scaled by
        spatial_scale, else ValueError (fail loudly, never degrade).

        Timestamps: 'source' passes stage 1's timestamps through as-is;
        'monotonic' verifies strictly-increasing and, when the source side
        cannot provide that (missing pts, duplicates, going backwards),
        replaces the whole sequence with a uniform grid at output_fps
        (step 1.0 s when output_fps is None) - logged as a warning, never
        silent (section 15.8: an intentional timestamp transform must be
        disclosed).

        Honored-or-disclosed request fields: window_size differences from
        this engine's pairwise window, nonzero overlap, and non-default
        boundary_policy are logged at debug level - the chain is pairwise
        and never pads, so those controls are inert here (real windowed
        engines consume them for real).

        Returns a materialized list - the honest clip-scale scope of this
        prototype; bounded streaming stays the integration layer's job
        (section 15.3/15.7).
        """
        if not isinstance(request, STRERequest):
            raise ValueError(
                f'reconstruct() takes a STRERequest, got '
                f'{type(request).__name__} - build one from the decode '
                f'side\'s (frame, pts_seconds) pairs.')
        if request.output_scale != request.spatial_scale:
            raise ValueError(
                f'{self.name} cannot reconcile output_scale '
                f'({request.output_scale}) != spatial_scale '
                f'({request.spatial_scale}) - the chain\'s output geometry is '
                f'exactly the SR stage\'s; a reconciling engine is future '
                f'work.')
        if request.window_size != self.window_size:
            logger.debug(
                '%s: request window_size=%d noted; this engine consumes '
                '%d-frame windows (pairwise VFI) - the difference is '
                'disclosed here, not silently ignored',
                self.name, request.window_size, self.window_size)
        if request.overlap:
            logger.debug(
                '%s: request overlap=%d is inert (no window sliding in a '
                'pairwise chain)', self.name, request.overlap)
        if request.boundary_policy != 'replicate':
            logger.debug(
                '%s: request boundary_policy=%r is inert (pairwise stages '
                'never pad beyond the two sources)', self.name,
                request.boundary_policy)

        # stage 1: temporal (the V3 stream owns scene cuts, the emit rule,
        # and the rule-5 shape/dtype check on every synthesized frame)
        temporal = list(interpolate_stream(
            self._vfi_engine, iter(request.source_frames),
            factor=request.temporal_scale,
            scene_cut_threshold=self._scene_cut_threshold, logger=logger))

        # stage 2: spatial, framewise
        src0 = request.source_frames[0][0]
        h, w = int(src0.shape[0]), int(src0.shape[1])
        expected_shape = (h * request.spatial_scale, w * request.spatial_scale) \
            + tuple(src0.shape[2:])
        output = []
        for index, (frame, pts) in enumerate(temporal):
            enhanced = self._enhancer(frame)
            if not isinstance(enhanced, np.ndarray) \
                    or enhanced.shape != expected_shape \
                    or enhanced.dtype != frame.dtype:
                got = (f'{type(enhanced).__name__} '
                       f'{getattr(enhanced, "shape", None)} '
                       f'{getattr(enhanced, "dtype", None)}')
                raise ValueError(
                    f'{self.name} SR stage output {got} for input shape '
                    f'{frame.shape} dtype {frame.dtype}: expected ndarray '
                    f'{expected_shape} dtype {frame.dtype} (dims scaled by '
                    f'spatial_scale={request.spatial_scale}, same dtype and '
                    f'channels) - the enhancer callable violates the '
                    f'contract at output frame {index}.')
            output.append([enhanced, pts])

        # timestamps: honor or disclose
        pts_values = [pts for _, pts in output]
        if request.timestamp_policy == 'monotonic' \
                and not _strictly_increasing(pts_values):
            step = 1.0 / request.output_fps if request.output_fps else 1.0
            grid = [k * step for k in range(len(output))]
            logger.warning(
                '%s: timestamp_policy=monotonic but the source side cannot '
                'provide a strictly increasing sequence (missing pts, '
                'duplicates, or going backwards) - replacing the output '
                'timestamps with a uniform grid at %.6g s steps. This '
                're-times the output and is disclosed here, not silent '
                '(section 15.8).', self.name, step)
            for entry, pts in zip(output, grid):
                entry[1] = pts

        return [(frame, pts) for frame, pts in output]


def validate_stre_output(request, output_frames):
    """Validate a reconstructed STRE output against its request (section 15.8).

    Checks, in order:
      frame_count   - got == (N-1)*temporal_scale + 1 (the fixed-grid emit
                      rule; spatial scale multiplies geometry, never count)
      frame_geometry - every frame is an ndarray of the expected scaled
                      shape (source dims * output_scale) and one shared dtype
      frame_content - no None frames, no NaN/Inf (float dtypes), no
                      all-zero (degenerate) frames. Bias, stated so it is
                      falsifiable: a legitimately black scene false-fails
                      the all-zero guard - a reconstruction engine emitting
                      pure black for non-black sources is treated as the
                      likelier explanation.
      timestamps    - every pts_seconds present and strictly increasing
                      (section 15.8: detect missing, duplicated, reordered,
                      or incorrectly timestamped frames; a None timestamp
                      cannot be validated, so it fails rather than passes)

    Args:
        request: the STRERequest the engine was given.
        output_frames: the engine's return value - a list of (frame,
            pts_seconds | None) pairs.

    Returns:
        A dict aligned with video_validation.CheckResult's vocabulary:
          name     'stre_output'
          passed   bool - every check passed
          severity 'error' when any check failed, 'info' otherwise
          detail   one-line human summary naming the failures
          metrics  JSON-safe counters/shapes/flags for manifests
          checks   list of per-check dicts {name, passed, severity, detail}
    """
    def _add(name, passed, detail):
        checks.append({
            'name': name,
            'passed': bool(passed),
            'severity': SEVERITY_INFO if passed else SEVERITY_ERROR,
            'detail': detail,
        })

    checks = []
    n_src = len(request.source_frames)
    expected_count = expected_frame_count(n_src, request.temporal_scale)
    pairs = list(output_frames)
    got_count = len(pairs)

    _add('frame_count', got_count == expected_count,
         f'expected (N-1)*temporal_scale + 1 = ({n_src}-1)*'
         f'{request.temporal_scale}+1 = {expected_count} frames, got '
         f'{got_count}.')

    # unpack defensively: a malformed item fails geometry/content, not the
    # whole validator
    frames, pts_values, malformed = [], [], []
    for index, item in enumerate(pairs):
        if isinstance(item, (tuple, list)) and len(item) == 2:
            frames.append(item[0])
            pts_values.append(item[1])
        else:
            frames.append(None)
            pts_values.append(None)
            malformed.append(index)

    src0 = request.source_frames[0][0]
    h, w = int(src0.shape[0]), int(src0.shape[1])
    expected_shape = (h * request.output_scale, w * request.output_scale) \
        + tuple(src0.shape[2:])

    geometry_ok = not malformed
    geometry_detail = []
    for index in malformed:
        geometry_detail.append(
            f'output_frames[{index}] is not a (frame, pts) pair.')
    shared_shape = shared_dtype = None
    uniform = True
    for index, frame in enumerate(frames):
        if not isinstance(frame, np.ndarray):
            uniform = False
            geometry_detail.append(
                f'output_frames[{index}] is not an ndarray (None or a '
                f'foreign type).')
            continue
        if shared_shape is None:
            shared_shape, shared_dtype = frame.shape, frame.dtype
        elif frame.shape != shared_shape or frame.dtype != shared_dtype:
            uniform = False
            geometry_detail.append(
                f'output_frames[{index}] shape/dtype {frame.shape}/'
                f'{frame.dtype} differs from output_frames[0] '
                f'{shared_shape}/{shared_dtype}.')
    if shared_shape is None:
        geometry_ok = False
        geometry_detail.append('no ndarray frames found in the output.')
    else:
        if shared_shape != expected_shape:
            geometry_ok = False
            geometry_detail.append(
                f'output geometry {shared_shape} != expected '
                f'{expected_shape} (source dims * output_scale='
                f'{request.output_scale}).')
        if not uniform:
            geometry_ok = False
    if geometry_detail:
        _add('frame_geometry', geometry_ok,
             ' '.join(geometry_detail[:4])
             + (' ...' if len(geometry_detail) > 4 else ''))
    else:
        _add('frame_geometry', True,
             f'all {got_count} frames share shape {expected_shape} and dtype '
             f'{shared_dtype}.')

    finite_ok = nonzero_ok = True
    content_detail = []
    for index, frame in enumerate(frames):
        if frame is None:
            nonzero_ok = False
            content_detail.append(f'output_frames[{index}] is None.')
            continue
        if not isinstance(frame, np.ndarray):
            continue  # already reported by the geometry check
        if np.issubdtype(frame.dtype, np.floating) \
                and not np.isfinite(frame).all():
            finite_ok = False
            content_detail.append(
                f'output_frames[{index}] contains NaN/Inf.')
        if not frame.any():
            nonzero_ok = False
            content_detail.append(
                f'output_frames[{index}] is all-zero (degenerate).')
    _add('frame_content', finite_ok and nonzero_ok,
         ' '.join(content_detail[:4]) + (' ...' if len(content_detail) > 4 else '')
         if content_detail else 'no None / NaN/Inf / all-zero frames.')

    increasing = True
    first_bad = None
    prev = None
    for index, pts in enumerate(pts_values):
        if pts is None:
            increasing = False
            first_bad = f'output_frames[{index}] carries no timestamp.'
            break
        if prev is not None and not pts > prev:
            increasing = False
            first_bad = (f'output_frames[{index}] pts {pts!r} does not '
                         f'increase on {prev!r}.')
            break
        prev = pts
    _add('timestamps', increasing, first_bad
         if first_bad else 'all pts_seconds present and strictly increasing.')

    passed = all(check['passed'] for check in checks)
    failed_names = [check['name'] for check in checks if not check['passed']]
    got_shape = list(shared_shape) if shared_shape is not None else None
    metrics = {
        'frames_source': n_src,
        'temporal_scale': request.temporal_scale,
        'output_scale': request.output_scale,
        'spatial_scale': request.spatial_scale,
        'frames_expected': expected_count,
        'frames_got': got_count,
        'expected_shape': list(expected_shape),
        'got_shape': got_shape,
        'timestamp_policy': request.timestamp_policy,
        'pts_strictly_increasing': bool(increasing),
        'all_frames_finite': bool(finite_ok),
        'all_frames_nonzero': bool(nonzero_ok),
    }
    return {
        'name': 'stre_output',
        'passed': passed,
        'severity': SEVERITY_INFO if passed else SEVERITY_ERROR,
        'detail': (
            f'{sum(c["passed"] for c in checks)}/{len(checks)} checks passed'
            + (f'; failed: {", ".join(failed_names)}' if failed_names else '')),
        'metrics': metrics,
        'checks': checks,
    }


#: Docstring sentence fragments that CLAIM joint space-time reconstruction.
#: Matching is a case-insensitive substring scan - a heuristic lint, not a
#: semantic parser (the same honest framing as SceneCutDetector's biases).
_JOINT_CLAIM_PATTERNS = (
    'joint space-time reconstruction',
    'joint reconstruction',
    'jointly reconstruct',
    'performs joint',
    'is joint',
)

#: Negation guards: a sentence containing one of these is read as a
#: disclaimer, not a claim ("this is NOT joint reconstruction ..."). Substring
#: matching is deliberately generous ('not' matches 'nothing'), so the lint
#: can under-report claims but does not false-positive on disclaimers - the
#: safe direction for a rule whose purpose is catching overclaims.
_JOINT_CLAIM_NEGATIONS = ('not', 'never', "n't", 'cannot')


def _resolve_is_joint(cls):
    """Resolve the is_joint flag of a class (or None when unresolvable).

    Handles the three shapes the flag takes: an abstract property (None -
    cannot be verified), a concrete property (invoke its fget with a dummy
    self - baseline implementations return a constant), and a plain class
    attribute override (a subclass pinning is_joint = True).
    """
    raw = getattr(cls, 'is_joint', None)
    if isinstance(raw, property):
        fget = raw.fget
        if fget is None or getattr(fget, '__isabstractmethod__', False):
            return None
        try:
            return bool(fget(None))
        except Exception:
            return None
    if raw is None:
        return None
    return bool(raw)


def audit_joint_claim(engine):
    """Check an engine class against the section 15.12 rule 7 obligation.

    Rule 7: "Do not call a sequential VFI + ImageSR chain joint space-time
    reconstruction." Two failure shapes are detected:

      documentation violation - the class docstring CLAIMS joint
        reconstruction (a claim pattern in a non-negated sentence) while
        its is_joint flag is not True;
      structural violation - the class inherits the ChainedSTREBaseline
        chaining structure while declaring is_joint = True (the flag and
        the class hierarchy disagree; the hierarchy wins).

    Scope and biases, stated honestly: this scans CLASS docstrings only
    (this module's own docstring describes the roadmap and mentions 'joint'
    freely); it is a substring heuristic, so it can under-report unusually
    worded claims (negation guards are generous) - it never rewrites a
    flag. A class with is_joint = True that is NOT the chaining class is
    trusted: the point of the audit is chains, not policing every claim.

    Args:
        engine: an STREngine instance or a class.

    Returns:
        A dict: class (qualified name), is_joint (resolved flag or None),
        chained_structure (bool), claim_sentences (the non-negated
        docstring sentences found, if any), rule7_violation (bool),
        detail (human-readable verdict).
    """
    cls = engine if isinstance(engine, type) else type(engine)
    doc = cls.__doc__ or ''
    sentences = []
    for raw_sentence in doc.replace('!', '.').replace('?', '.').split('.'):
        lowered = raw_sentence.lower()
        if any(pattern in lowered for pattern in _JOINT_CLAIM_PATTERNS) \
                and not any(neg in lowered for neg in _JOINT_CLAIM_NEGATIONS):
            sentences.append(' '.join(raw_sentence.split()))
    try:
        chained = issubclass(cls, ChainedSTREBaseline)
    except TypeError:
        chained = False
    flag = _resolve_is_joint(cls)
    structural_violation = chained and flag is True
    documentation_violation = bool(sentences) and flag is not True
    if structural_violation:
        detail = (
            f'{cls.__name__} inherits the ChainedSTREBaseline chaining '
            f'structure but declares is_joint={flag!r} - a sequential VFI + '
            f'ImageSR chain is NOT joint reconstruction (section 15.12 '
            f'rule 7); the hierarchy wins, fix the flag.')
    elif documentation_violation:
        detail = (
            f'{cls.__name__} docstring claims joint reconstruction while its '
            f'is_joint flag is {flag!r} (section 15.12 rule 7): '
            f'{sentences[0][:120]}')
    elif sentences:
        detail = (
            f'{cls.__name__} declares is_joint={flag!r}; its docstring '
            f'mentions joint reconstruction only in negated or descriptive '
            f'contexts - no violation.')
    else:
        detail = (
            f'{cls.__name__} declares is_joint={flag!r} with no claiming '
            f'docstring sentence - no violation.')
    return {
        'class': f'{cls.__module__}.{cls.__qualname__}',
        'is_joint': flag,
        'chained_structure': chained,
        'claim_sentences': sentences,
        'rule7_violation': bool(structural_violation or documentation_violation),
        'detail': detail,
    }


def _strictly_increasing(values):
    """True when every value is present (not None) and strictly increasing."""
    prev = None
    for value in values:
        if value is None:
            return False
        if prev is not None and not value > prev:
            return False
        prev = value
    return True
