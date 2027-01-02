"""
Frame interpolation (VFI) engine contract plus a deterministic linear-blend
baseline - the V3 slice of ROADMAP section 15.4 (Frame Interpolation Engine).

Contract
--------
`InterpolationEngine` is the interface every VFI backend implements:

  - `interpolate(frame_a, frame_b, t)`: synthesize the frame at temporal
    position t in [0, 1] between two source frames (0.0 = frame_a,
    1.0 = frame_b). The result has exactly the shape and dtype of the
    inputs - interpolation is TEMPORAL only, never spatial (section 15.12
    rule 5; see below).
  - `name`: short stable identifier for logs and the future --vfi option.

The interface is deliberately representation-agnostic (section 15.4.1:
"Avoid assuming optical flow is mandatory for every architecture") -
flow-based, kernel-based, and space-time feature backends all fit behind
it. Engines are duck-typed by `interpolate_stream` exactly the way
`video_engine.process_video` duck-types the RealESRGANer upsampler: only
the two members above are required, no torch or framework import happens
here.

`interpolate_stream` is the streaming API the engine integration (B-wave
--vfi option) consumes: an iterator of (frame, pts_seconds | None) pairs
in, a lazy generator of (frame, pts_seconds | None) pairs out, with
(factor - 1) synthesized in-between frames per source interval, scene-cut
handling, linearly interpolated synthesized timestamps, and bounded
memory (section 15.3: at most one source frame plus one synthesized frame
alive beyond the engine's own window; nothing accumulates).

What this module satisfies from ROADMAP section 15.4.1
-------------------------------------------------------
  - accept two timestamped source frames and synthesize intermediate
    temporal samples (the per-pair `interpolate` call; multi-frame
    windows with overlap/padding are future engines' freedom)
  - configurable interpolation factor (`interpolate_stream(factor=...)`)
  - scene cuts are detected and NOT blended across (SceneCutDetector +
    `interpolate_stream`; section 15.4.1 "Detect or handle scene cuts so
    interpolation does not blend unrelated scenes")
  - original frames are preserved: every source frame is passed through
    by reference and never overwritten, and the synthesized-timestamp
    policy is defined (linear placement between the source pts)
  - a deterministic mode: LinearBlendVFI is pure arithmetic, no RNG, no
    global state, bit-identical outputs for identical inputs
  - no optical-flow assumption (see Contract above)

Honest baseline statement
--------------------------
`LinearBlendVFI` is a deterministic cross-fade: t*frame_b + (1-t)*frame_a
computed in float32 and cast back to the input dtype. It performs NO
motion estimation, NO occlusion/disocclusion reasoning, and NO learned
synthesis. On real motion it produces ghosting / double-exposure and
motion-blend artifacts, and it cannot reconstruct genuinely new content.
Its role is to validate the ENGINE contract, the stream plumbing,
scene-cut handling, and the benchmark harness (section 15.9) with a fully
reproducible reference - it does NOT demonstrate neural-VFI quality, and
no claim is made that its output is temporally correct (section 15.12
rule 8). The neural adapters named by the roadmap - RIFE, FILM, AMT
(sections 15.4.2 / 15.4.3) - are future `InterpolationEngine`
implementations behind this same interface; nothing in this module loads
weights or imports torch at module load.

Spatial invariant (section 15.12 rule 5)
-----------------------------------------
Interpolation changes TEMPORAL resolution only, never spatial resolution:
every synthesized frame has exactly the shape and dtype of its inputs.
The contract states it, `LinearBlendVFI` guarantees it by construction,
and `interpolate_stream` checks every synthesized frame and raises
ValueError on violation. A sequential VFI + ImageSR chain remains two
independent stages - it is NOT joint space-time reconstruction (rule 7),
and temporal smoothness alone proves nothing about reconstructed detail
(rule 8).
"""

import abc
import cv2
import logging
import numpy as np
import os

logger = logging.getLogger('realesrgan.video_vfi')


class InterpolationEngine(abc.ABC):
    """Contract every VFI backend implements (ROADMAP section 15.4).

    Implements the section 15.4.1 requirements that concern a per-pair
    engine: synthesize an intermediate temporal sample from two (or more,
    for future multi-frame-window engines) timestamped source frames,
    expose the model choice (`name`), support a deterministic/reproducible
    mode where the backend allows it, and avoid assuming optical flow is
    mandatory for every architecture (the interface never asks for flow,
    only for frames and t). Factor/timestamp/scene-cut policy live at the
    stream level (`interpolate_stream`), not here.

    Warning (section 15.12 rule 5): interpolation changes TEMPORAL
    resolution only, never spatial resolution. Implementations must
    return a frame with exactly the shape and dtype of the inputs - an
    engine that resizes is broken, and any spatial scaling belongs to the
    separate ImageSR stage (section 15.5.1 keeps the two scales apart).
    """

    @property
    @abc.abstractmethod
    def name(self):
        """Short stable identifier (a future --vfi option value)."""

    @abc.abstractmethod
    def interpolate(self, frame_a, frame_b, t):
        """Synthesize the frame at temporal position t between two frames.

        Args:
            frame_a: source frame at t=0 (HxWx3 BGR or HxW grayscale
                ndarray, any numeric dtype; the convention of every
                cv2.VideoCapture frame in this repo).
            frame_b: source frame at t=1, same shape and dtype.
            t: temporal position in [0, 1]; 0.0 = frame_a, 1.0 = frame_b.
                t=0.0/1.0 must return the exact source pixels without
                blending (endpoints are original frames, never blended).

        Returns:
            A new ndarray with the same shape and dtype as the inputs.
            Freshly allocated - engines must not return a view the caller
            could mutate into aliasing the sources.

        Raises:
            ValueError: on t outside [0, 1], or shape/dtype mismatch
                between the inputs.
        """


class LinearBlendVFI(InterpolationEngine):
    """Deterministic cross-fade baseline: t*frame_b + (1-t)*frame_a.

    Honest baseline - read before using the output for anything:
    this engine blends pixels with fixed weights and does not estimate
    motion, so real motion produces ghosting/double-exposure and
    motion-blend artifacts; it cannot handle occlusion, disocclusion, or
    fast motion better than a camera cross-fade would. It exists to
    validate the InterpolationEngine contract, the stream plumbing,
    scene-cut handling, and the benchmark harness (section 15.9) with a
    bit-reproducible reference - NOT to claim neural-VFI quality. Neural
    adapters (RIFE, FILM, AMT per sections 15.4.2/15.4.3) are future
    InterpolationEngine implementations behind the same interface.

    Determinism (section 15.4.1 "deterministic or reproducible mode"):
    pure arithmetic on the two inputs - no RNG, no global state, no
    backend version drift - so identical inputs give bit-identical
    outputs on every run and platform that implements IEEE-754 float32.

    Rounding for integer dtypes: the float32 blend is rounded with
    numpy.rint, i.e. IEEE-754 round-half-to-even ("banker's rounding"):
    10.5 -> 10, 11.5 -> 12. Half-way cases are the only places this
    differs from round-half-away-from-zero; the behavior is fixed and
    documented so bit-exact expectations are possible. The result is then
    clipped to the dtype range before the cast (a no-op for in-range
    integer inputs, kept as a safety net so a cast can never wrap around).
    Float dtypes are neither rounded nor clipped (HDR-style float frames
    may legitimately exceed 1.0; a [0, 255]-scaled float frame keeps its
    range). The blend itself always computes in float32 per the contract,
    then casts back - a float64 input therefore loses precision beyond
    float32, which is accepted and documented.

    t=0.0 / t=1.0 short-circuit: the exact source frame is returned as a
    fresh copy - no blend arithmetic, no float32 conversion, and the
    original frames are never blended with anything (section 15.4.1
    "Preserve original frames when the selected mode requires it").
    """

    @property
    def name(self):
        return 'linear-blend'

    def interpolate(self, frame_a, frame_b, t):
        _check_pair(frame_a, frame_b)
        t = float(t)
        if not (0.0 <= t <= 1.0):  # also rejects NaN (every comparison False)
            raise ValueError(f't must be in [0, 1] (0.0 = frame_a, 1.0 = frame_b), got {t!r}.')
        if t <= 0.0:
            return frame_a.copy()
        if t >= 1.0:
            return frame_b.copy()

        # float32 workspace regardless of input dtype (contract-level
        # precision policy; Python-float t keeps numpy in float32 under
        # both legacy and NEP 50 scalar promotion rules).
        a = frame_a.astype(np.float32, copy=False)
        b = frame_b.astype(np.float32, copy=False)
        out = t * b + (1.0 - t) * a

        if np.issubdtype(frame_a.dtype, np.floating):
            return out.astype(frame_a.dtype, copy=False)
        # integer dtypes: round half-to-even, clip to range, cast back
        info = np.iinfo(frame_a.dtype)
        return np.rint(out).clip(info.min, info.max).astype(frame_a.dtype)


class RifeOnnxVFI(InterpolationEngine):
    """Neural RIFE adapter (ROADMAP sections 15.4.2/15.4.3) over an ONNX export.

    Accepts the common RIFE export signature - two image inputs
    ``img0/img1`` shaped [1, 3, H, W] (float, 0-1 samples) plus a scalar
    ``timestep`` (and, in newer exports, a scalar ``scale`` tiling
    parameter) - and satisfies the InterpolationEngine contract on top:
    t=0/t=1 return the exact source frames, every other t runs the network.
    Frames are padded to the RIFE architecture's /32 spatial requirement
    and cropped back, BGR<->RGB is converted around the session (the repo's
    cv2 convention vs RIFE's RGB training data), and the input dtype is
    preserved on output.

    Honest scope: this adapter wires a user-supplied RIFE ONNX export
    behind the contract; it makes NO quality claim (the synthesis quality
    is the model's own, measurable through the 15.9 benchmark). The
    session is created DIRECTLY rather than through
    ``universal_loader.load_onnx_model`` - that loader's strict single-
    image NCHW contract rightly rejects multi-input SR models, and a VFI
    model is a different contract, validated here instead (>= 2 image
    inputs plus >= 1 scalar, with actionable errors otherwise). Model
    files are NOT shipped with this repo - point --vfi_model at a RIFE
    ONNX export you trust; URLs download+cache like --model_url.
    """

    _PAD_MULTIPLE = 32  # RIFE's IFNet requires spatial dims divisible by 32

    def __init__(self, model_path, providers=None):
        self._model_path = str(model_path)
        # fail fast on local paths (URLs resolve lazily - construction must
        # not touch the network)
        if not self._model_path.startswith(('http://', 'https://')) \
                and not os.path.isfile(self._model_path):
            raise FileNotFoundError(f'RIFE ONNX model not found: {self._model_path}. Point --vfi_model at '
                                    f'a RIFE ONNX export (img0/img1/timestep signature), or pass a URL to '
                                    f'download+cache it like --model_url.')
        self._providers = providers
        self._session = None
        self.session = None
        if not self._model_path.startswith(('http://', 'https://')):
            # local file: validate the export signature eagerly so a wrong
            # model fails at construction, not at the first frame
            self._ensure_session()

    def _ensure_session(self):
        """Create the ORT session lazily so construction never touches the network."""
        if self._session is not None:
            return
        import onnxruntime as ort

        path = self._model_path
        if path.startswith(('http://', 'https://')):
            from .model_url import resolve_model_url
            from .utils import ROOT_DIR
            path = resolve_model_url(path, ROOT_DIR)
        self.session = ort.InferenceSession(path, providers=self._providers) \
            if self._providers else ort.InferenceSession(path)
        image_inputs, scalar_inputs = [], []
        for inp in self.session.get_inputs():
            shape = list(inp.shape)
            if len(shape) == 4:
                image_inputs.append(inp)
            elif len(shape) <= 1:
                scalar_inputs.append(inp)
        if len(image_inputs) < 2 or not scalar_inputs:
            got = [(i.name, list(i.shape)) for i in self.session.get_inputs()]
            raise ValueError(f'{path} does not look like a RIFE VFI export: expected at least two '
                             f'image inputs [1, 3, H, W] plus a scalar timestep input, got {got}. '
                             f'Point --vfi_model at a RIFE ONNX export (img0/img1/timestep[, scale]).')
        self.img0_name = image_inputs[0].name
        self.img1_name = image_inputs[1].name
        self.t_name = scalar_inputs[0].name
        self.scale_name = scalar_inputs[1].name if len(scalar_inputs) > 1 else None
        self._output_name = self.session.get_outputs()[0].name
        self._session = self.session

    def close(self):
        self._session = None

    @property
    def name(self):
        return 'rife-onnx'

    def interpolate(self, frame_a, frame_b, t):
        _check_pair(frame_a, frame_b)
        t = float(t)
        if not (0.0 <= t <= 1.0):
            raise ValueError(f't must be in [0, 1] (0.0 = frame_a, 1.0 = frame_b), got {t!r}.')
        if t <= 0.0:
            return frame_a.copy()
        if t >= 1.0:
            return frame_b.copy()
        self._ensure_session()

        if frame_a.ndim != 3 or frame_a.shape[2] != 3:
            raise ValueError(f'RifeOnnxVFI feeds an RGB model - expected HxWx3 BGR frames, '
                             f'got shape {frame_a.shape}. Grayscale engines stay with the '
                             f'linear-blend baseline.')
        h, w = frame_a.shape[:2]
        pad_h = (-h) % self._PAD_MULTIPLE
        pad_w = (-w) % self._PAD_MULTIPLE
        a8 = np.pad(frame_a, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        b8 = np.pad(frame_b, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        # cv2 convention is BGR; RIFE is trained on RGB
        a = np.ascontiguousarray(a8[:, :, [2, 1, 0]].astype(np.float32) / 255.0)
        b = np.ascontiguousarray(b8[:, :, [2, 1, 0]].astype(np.float32) / 255.0)
        feed = {
            self.img0_name: np.transpose(a, (2, 0, 1))[None],
            self.img1_name: np.transpose(b, (2, 0, 1))[None],
            self.t_name: np.array([t], dtype=np.float32),
        }
        if self.scale_name:
            feed[self.scale_name] = np.array([1.0], dtype=np.float32)
        out = self.session.run([self._output_name], feed)[0]
        out = np.clip(out[0].transpose(1, 2, 0), 0.0, 1.0)[:, :, [2, 1, 0]]  # RGB -> BGR
        out = out[:h, :w]
        return np.rint(out * 255.0).astype(frame_a.dtype)


class FilmOnnxVFI(InterpolationEngine):
    """Neural FILM adapter (ROADMAP sections 15.4.2/15.4.3) over an ONNX export.

    Accepts the TF-style FILM (Frame Interpolation for Large Motion, Reda
    et al. 2022) export signature - two channel-last image inputs
    ``x0/x1`` shaped [batch, H, W, 3] (float, 0-1 samples, NHWC) plus a
    ``time`` input [batch, 1] - as published by the ailia-models
    conversion (tf2onnx, opset 12; verified signature and probe evidence
    in docs/research/FILM-ADAPTER.md) - and satisfies the
    InterpolationEngine contract on top: t=0/t=1 return the exact source
    frames, every other t runs the network. FILM's time semantics match
    this repo's t exactly (0.0 = x0/frame_a, 1.0 = x1/frame_b; probe-
    verified: MAE-to-x0 rises and MAE-to-x1 falls monotonically with t).

    Frames are padded to the export's working size - the FILM pyramid is
    designed on /32 tiles, and probe runs additionally showed the raw
    export CRASHES (ONNXRuntime gather out-of-bounds inside
    dense_image_warp) on odd sizes and on small near-square frames
    (every square below 64 failed; every /32-multiple >= 64 ran) - so
    each side is padded up to max(64, next /32 multiple) and cropped
    back. Padding uses SYMMETRIC mirroring, matching FILM's own TF
    preprocessing (tf.pad SYMMETRIC) and staying valid for pads larger
    than the frame, which reflect does not allow. BGR<->RGB is converted
    around the session (the repo's cv2 convention vs FILM's RGB training
    data), the [0, 1]-range output is clipped (the export can overshoot
    slightly outside [0, 1]) and cast back to the input dtype.

    Honest scope: this adapter wires a user-supplied FILM ONNX export
    behind the contract; it makes NO quality claim (the synthesis quality
    is the model's own, measurable through the 15.9 benchmark). The
    session is created DIRECTLY rather than through
    ``universal_loader.load_onnx_model`` - that loader's strict single-
    image NCHW contract rightly rejects multi-input SR models, and a VFI
    model is a different contract, validated here instead (two channel-
    last image inputs plus a time input, with actionable errors
    otherwise: a channels-first NCHW export - e.g. a RIFE checkpoint or a
    plain SR model - is named as such instead of producing garbage). The
    export carries 27 outputs (flow/residual pyramids, warped images and
    the fused image); only the named ``image`` output is consumed. Model
    files are NOT shipped with this repo - point --vfi_model at a FILM
    ONNX export you trust; URLs download+cache like --model_url.
    """

    _PAD_MULTIPLE = 32  # FILM's 5-level flow pyramid is built on /32 tiles
    _MIN_DIM = 64  # probe-derived floor: smaller frames crash the warp gather

    def __init__(self, model_path, providers=None):
        self._model_path = str(model_path)
        # fail fast on local paths (URLs resolve lazily - construction must
        # not touch the network)
        if not self._model_path.startswith(('http://', 'https://')) \
                and not os.path.isfile(self._model_path):
            raise FileNotFoundError(f'FILM ONNX model not found: {self._model_path}. Point --vfi_model at '
                                    f'a FILM ONNX export (x0/x1/time NHWC signature), or pass a URL to '
                                    f'download+cache it like --model_url.')
        self._providers = providers
        self._session = None
        self.session = None
        if not self._model_path.startswith(('http://', 'https://')):
            # local file: validate the export signature eagerly so a wrong
            # model fails at construction, not at the first frame
            self._ensure_session()

    def _ensure_session(self):
        """Create the ORT session lazily so construction never touches the network."""
        if self._session is not None:
            return
        import onnxruntime as ort

        path = self._model_path
        if path.startswith(('http://', 'https://')):
            from .model_url import resolve_model_url
            from .utils import ROOT_DIR
            path = resolve_model_url(path, ROOT_DIR)
        self.session = ort.InferenceSession(path, providers=self._providers) \
            if self._providers else ort.InferenceSession(path)
        image_inputs, nchw_inputs, time_inputs = [], [], []
        for inp in self.session.get_inputs():
            shape = list(inp.shape)
            if len(shape) == 4:
                # the TF-style FILM export pins channels LAST (NHWC): the
                # static dim at index 3 is 3. A channels-first NCHW export
                # (RIFE, SR models) pins index 1 instead - a different
                # contract that must not be fed NHWC-style.
                if shape[3] == 3:
                    image_inputs.append(inp)
                else:
                    nchw_inputs.append(inp)
            elif len(shape) <= 2:
                time_inputs.append(inp)
        if len(image_inputs) < 2 or not time_inputs:
            got = [(i.name, list(i.shape)) for i in self.session.get_inputs()]
            if nchw_inputs:
                raise ValueError(f'{path} looks like a channels-first (NCHW, PyTorch-style) export - '
                                 f'FilmOnnxVFI consumes the TF-style NHWC FILM export '
                                 f'(x0/x1 [batch, H, W, 3] + time [batch, 1], output "image"), got {got}. '
                                 f'Point --vfi_model at a FILM ONNX export (NHWC x0/x1 + time).')
            if len(image_inputs) < 2:
                raise ValueError(f'{path} does not look like a FILM VFI export: expected two channel-'
                                 f'last image inputs x0/x1 [batch, H, W, 3] plus a time input '
                                 f'[batch, 1], got {got}. Point --vfi_model at a FILM ONNX export '
                                 f'(NHWC x0/x1 + time).')
            raise ValueError(f'{path} has image inputs but no time input: a FILM export takes '
                             f'x0/x1 [batch, H, W, 3] plus time [batch, 1] (0.0 = x0, 1.0 = x1), '
                             f'got {got}. Point --vfi_model at a FILM ONNX export '
                             f'(NHWC x0/x1 + time).')
        # bind x0/x1 by name when the export names them, so a reordered
        # graph cannot silently swap the two source frames
        if len(image_inputs) == 2 and {i.name for i in image_inputs} == {'x0', 'x1'}:
            image_inputs.sort(key=lambda i: i.name)
        self.x0_name = image_inputs[0].name
        self.x1_name = image_inputs[1].name
        self.t_name = time_inputs[0].name
        self._t_rank = len(list(time_inputs[0].shape))
        # consume only the fused image output - the export also publishes
        # flow/residual pyramids and warped intermediates never used here
        outs = self.session.get_outputs()
        named = [o for o in outs if o.name == 'image']
        if not named:
            named = [o for o in outs if len(list(o.shape)) == 4 and list(o.shape)[3] == 3]
        if not named:
            got = [o.name for o in outs]
            raise ValueError(f'{path} publishes no image output: FilmOnnxVFI expects the fused '
                             f'"image" output [batch, H, W, 3], got outputs {got}. Point '
                             f'--vfi_model at a FILM ONNX export (NHWC x0/x1 + time).')
        self._output_name = named[0].name
        self._session = self.session

    def close(self):
        self._session = None

    @property
    def name(self):
        return 'film-onnx'

    def interpolate(self, frame_a, frame_b, t):
        _check_pair(frame_a, frame_b)
        t = float(t)
        if not (0.0 <= t <= 1.0):
            raise ValueError(f't must be in [0, 1] (0.0 = frame_a, 1.0 = frame_b), got {t!r}.')
        if t <= 0.0:
            return frame_a.copy()
        if t >= 1.0:
            return frame_b.copy()
        self._ensure_session()

        if frame_a.ndim != 3 or frame_a.shape[2] != 3:
            raise ValueError(f'FilmOnnxVFI feeds an RGB model - expected HxWx3 BGR frames, '
                             f'got shape {frame_a.shape}. Grayscale engines stay with the '
                             f'linear-blend baseline.')
        h, w = frame_a.shape[:2]
        th = max(self._MIN_DIM, -(-h // self._PAD_MULTIPLE) * self._PAD_MULTIPLE)
        tw = max(self._MIN_DIM, -(-w // self._PAD_MULTIPLE) * self._PAD_MULTIPLE)
        # SYMMETRIC mirroring matches FILM's own TF preprocessing (tf.pad
        # SYMMETRIC) and, unlike reflect, stays valid for pads wider than
        # the frame (tiny frames need a 64-px floor here)
        a8 = np.pad(frame_a, ((0, th - h), (0, tw - w), (0, 0)), mode='symmetric')
        b8 = np.pad(frame_b, ((0, th - h), (0, tw - w), (0, 0)), mode='symmetric')
        # cv2 convention is BGR; FILM is trained on RGB
        a = np.ascontiguousarray(a8[:, :, [2, 1, 0]].astype(np.float32) / 255.0)
        b = np.ascontiguousarray(b8[:, :, [2, 1, 0]].astype(np.float32) / 255.0)
        feed = {
            self.x0_name: a[None],  # NHWC: frames are already HWC
            self.x1_name: b[None],
            self.t_name: np.array([[t]], dtype=np.float32) if self._t_rank == 2 else np.array([t], dtype=np.float32),
        }
        out = self.session.run([self._output_name], feed)[0]
        out = np.clip(out[0], 0.0, 1.0)[:, :, [2, 1, 0]]  # RGB -> BGR
        out = out[:h, :w]
        return np.rint(out * 255.0).astype(frame_a.dtype)


class SceneCutDetector:
    """Heuristic hard-cut detector for the section 15.4.1 scene-cut
    requirement ("Detect or handle scene cuts so interpolation does not
    blend unrelated scenes").

    Method: mean absolute difference (MAD) of the two frames downsampled
    to 64x36 grayscale. Honest framing: histogram-based cut detection is
    the classic research family for this problem and the roadmap's
    scene-cut cases live in the section 15.9 benchmark plan; MAD on
    downsampled grayscale is a first-cut proxy for it - cheap,
    deterministic, and direction-free, but biased. Known biases, stated
    so they are falsifiable in the benchmark harness: it fires on
    full-field luminance flashes and fast fades, and it can miss a cut
    between scenes whose downsampled gray layout is near-identical. The
    default threshold is calibrated for hard cuts (typically MAD > 40 on
    real cuts) versus motion within a scene (typically MAD < 10 at this
    downscale); tune per source and judge on section 15.9's scene-cut
    cases, not on this default alone.

    Score units: 0-255 grayscale units regardless of input depth - other
    integer depths are rescaled by 255/max so a uint16 source and a uint8
    source share one threshold scale; float frames are taken at face
    value in 0-255 units (a [0, 1]-range float stream will never trip the
    default threshold - documented limitation, not silently fixed).
    Channels are interpreted as BGR, matching every cv2.VideoCapture
    frame in this repo (video_engine.py); 2D frames pass through as
    grayscale already. Validated on uint8; 16U/32F rely on OpenCV's
    cvtColor support for those depths.
    """

    #: Downscale target (width, height) for the grayscale MAD.
    DOWNSCALE = (64, 36)

    def __init__(self, threshold=28.0):
        """
        Args:
            threshold: cut decision boundary in 0-255 MAD units. A pair
                is declared a cut when score >= threshold. Default 28.0
                sits between typical in-scene motion (< 10) and hard cuts
                (> 40) at the 64x36 downscale - a heuristic, falsifiable
                in benchmarks.
        """
        self.threshold = float(threshold)

    def score(self, frame_a, frame_b):
        """Mean absolute difference of the downsampled grayscale frames,
        in 0-255 units. Deterministic and side-effect free."""
        _check_pair(frame_a, frame_b)
        ga = self._downscaled_gray(frame_a)
        gb = self._downscaled_gray(frame_b)
        mean = float(cv2.absdiff(ga, gb).mean())
        if np.issubdtype(frame_a.dtype, np.integer) and frame_a.dtype != np.uint8:
            # rescale to the shared 0-255 threshold scale (uint16 and up)
            mean *= 255.0 / float(np.iinfo(frame_a.dtype).max)
        return mean

    def is_cut(self, frame_a, frame_b):
        """True when the pair should be treated as a scene cut
        (score >= threshold)."""
        return self.score(frame_a, frame_b) >= self.threshold

    def _downscaled_gray(self, frame):
        img = frame
        if img.ndim == 3:
            channels = img.shape[2]
            if channels == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            elif channels == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            else:
                raise ValueError(f'expected a 3- or 4-channel BGR(A) frame or a 2D grayscale '
                                 f'frame, got {channels} channels with shape {img.shape}.')
        elif img.ndim != 2:
            raise ValueError(f'expected an HxWx3/HxWx4 or HxW frame, got ndim={img.ndim} '
                             f'with shape {img.shape}.')
        return cv2.resize(img, self.DOWNSCALE, interpolation=cv2.INTER_AREA)


def interpolate_stream(engine, frames_iter, factor=2, scene_cut_threshold=28.0, logger=None):
    """Lazily synthesize in-between frames for a timestamped frame stream.

    The stream API the engine integration (B-wave --vfi option) consumes.
    Lazy generator: bounded memory by construction (section 15.3) - at
    most one source frame plus one synthesized frame alive beyond the
    engine's own window, nothing accumulates, and the next source frame
    is pulled only after the consumer asks for the following output.

    Args:
        engine: duck-typed InterpolationEngine - anything with
            interpolate(frame_a, frame_b, t) honoring the shape/dtype
            contract (and optionally a `name` for logs), exactly the way
            video_engine duck-types the upsampler.
        frames_iter: iterable of (frame, pts_seconds | None) pairs, in
            playback order. pts_seconds is whatever timestamp the decode
            stage provides (None is legal and propagates as None).
        factor: interpolation factor >= 1 (whole number). Each source
            interval is subdivided and yields factor-1 synthesized
            in-between frames at t = k/factor, k = 1..factor-1, so a
            stream of N source frames yields exactly
            (N-1)*factor + 1 frames - N sources plus (N-1)*(factor-1)
            synthesized ones (endpoints are shared between intervals, not
            duplicated). The frame RATE is multiplied by `factor` because
            each source interval becomes `factor` sub-intervals;
            factor=1 is a pure passthrough (scene-cut detection is
            skipped - nothing is blended, so nothing needs protecting).
        scene_cut_threshold: passed to SceneCutDetector (0-255 MAD
            units). A source pair at or above it is NOT blended: the
            in-between frames replicate frame_a as fresh copies and a
            debug line is logged - section 15.4.1 "Preserve original
            frames when the selected mode requires it" and "Detect or
            handle scene cuts so interpolation does not blend unrelated
            scenes".
        logger: optional logging.Logger; defaults to the module logger
            ('realesrgan.video_vfi'). Nothing prints unless that logger
            is configured; scene cuts log one debug line each.

    Yields:
        (frame, pts_seconds | None) pairs, playback order:
        frame - source frames pass through by reference (never copied,
            never overwritten); synthesized in-between frames are fresh
            arrays (blends from the engine, or copies of frame_a across
            a scene cut). Every synthesized frame is checked against the
            section 15.12 rule 5 invariant (same shape and dtype as the
            source frames) and a violation raises ValueError naming the
            engine.
        pts_seconds - for synthesized frames: linear interpolation between
            the two source pts when both are present (the defined
            timestamp placement policy, monotonic: strictly increasing
            when the source pts are strictly increasing; equal-timestamp
            sources yield equal synthesized pts - repeated-frame handling
            is the caller's), else None.

    Raises:
        ValueError: factor < 1 or non-integral, or an engine violating
            the shape/dtype contract on a synthesized frame.
    """
    log = logger if logger is not None else logging.getLogger('realesrgan.video_vfi')
    try:
        integral = int(factor)
    except (TypeError, ValueError, OverflowError):
        # a non-numeric or non-finite factor (None, '3', inf, nan, ...) must
        # surface as the documented caller-facing ValueError - int() alone
        # would escape as OverflowError for inf, or as a bare ValueError
        # ('cannot convert float NaN to integer') that does not name the fix
        raise ValueError(f'factor must be a whole number, got {factor!r}.') from None
    if factor != integral:
        raise ValueError(f'factor must be a whole number, got {factor!r}.')
    factor = integral
    if factor < 1:
        raise ValueError(f'factor must be >= 1 (1 = passthrough), got {factor}.')
    engine_name = getattr(engine, 'name', type(engine).__name__)
    detector = SceneCutDetector(scene_cut_threshold) if factor > 1 else None

    it = iter(frames_iter)
    sentinel = object()
    first = next(it, sentinel)
    if first is sentinel:
        return  # empty stream yields nothing
    prev_frame, prev_pts = first

    while True:
        # original frame passed through by reference, untouched
        yield prev_frame, prev_pts
        nxt = next(it, sentinel)  # pulled only when the consumer advances
        if nxt is sentinel:
            return  # the last source frame was just yielded
        frame_b, pts_b = nxt

        if factor > 1:
            score = detector.score(prev_frame, frame_b)
            if score >= detector.threshold:
                log.debug(
                    'scene cut detected (score %.2f >= threshold %.2f) between '
                    'sources at pts %s -> %s: replicating the source frame '
                    'instead of blending unrelated scenes (engine %s)', score, detector.threshold, prev_pts, pts_b,
                    engine_name)
                for k in range(1, factor):
                    yield prev_frame.copy(), _mid_pts(prev_pts, pts_b, k, factor)
            else:
                for k in range(1, factor):
                    t = k / factor
                    out = engine.interpolate(prev_frame, frame_b, t)
                    if out.shape != prev_frame.shape or out.dtype != prev_frame.dtype:
                        raise ValueError(f'{engine_name}.interpolate() returned shape '
                                         f'{out.shape} dtype {out.dtype} for inputs of shape '
                                         f'{prev_frame.shape} dtype {prev_frame.dtype} - the '
                                         f'contract requires the same shape and dtype as the '
                                         f'inputs (section 15.12 rule 5: interpolation is '
                                         f'temporal-only, never spatial).')
                    yield out, _mid_pts(prev_pts, pts_b, k, factor)

        prev_frame, prev_pts = frame_b, pts_b


def _mid_pts(pts_a, pts_b, k, factor):
    """Synthesized timestamp for t = k/factor: linear placement between
    the source pts (section 15.4.1 "define how synthesized timestamps are
    placed between source timestamps"), or None when either side lacks a
    timestamp."""
    if pts_a is None or pts_b is None:
        return None
    t = k / factor
    return pts_a + (pts_b - pts_a) * t


def _check_pair(frame_a, frame_b):
    """Shared contract validation for frame pairs."""
    for label, frame in (('frame_a', frame_a), ('frame_b', frame_b)):
        if not isinstance(frame, np.ndarray):
            raise ValueError(f'{label} must be a numpy ndarray (HxWx3 BGR or HxW grayscale), '
                             f'got {type(frame).__name__}.')
    if frame_a.shape != frame_b.shape:
        raise ValueError(f'frame_a and frame_b must share one shape - interpolation is '
                         f'temporal-only (section 15.12 rule 5), got {frame_a.shape} vs '
                         f'{frame_b.shape}.')
    if frame_a.dtype != frame_b.dtype:
        raise ValueError(f'frame_a and frame_b must share one dtype, got '
                         f'{frame_a.dtype} vs {frame_b.dtype}.')
