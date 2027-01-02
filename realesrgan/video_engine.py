"""
Native video processing engine - the first tested slice of ROADMAP section 15.

This module is the cv2-scoped successor to the legacy route
(inference_realesrgan_video.py, which shells out to ffmpeg-python): a
decode -> inference -> encode stream built only on cv2.VideoCapture /
cv2.VideoWriter, running the existing image SR model (RealESRGANer.enhance)
framewise on in-memory frames. It corresponds to the V0 "media foundation"
and V1 "ImageSR integration" phases of ROADMAP section 15.11 and - with
process_video_pipelined() - to the V2 "UMRS hardening" phase.

Two modes share one module (section 16.3 "preserve a non-streaming reference
path where useful for correctness comparisons"):

  - process_video()            the SEQUENTIAL reference: a plain
                               read -> enhance -> write loop, kept as the
                               correctness baseline (same signature, same
                               behavior, same result dict); every pipelined
                               run is compared against it pixel-for-pixel in
                               test_video_engine_v2.py. Only its argument /
                               capture pre-flight was factored into helpers
                               shared by both modes.
  - process_video_pipelined()  the V2 pipelined mode: the same three stages
                               on dedicated threads, connected by UMRS
                               BoundedChannels (realesrgan/video_umrs.py),
                               with adaptive scheduling, byte-counted memory
                               accounting, cooperative cancellation and OOM
                               recovery.

Memory design (V0, ROADMAP section 15.3 / section 15.12 rules 3-4)
-----------------------------------------------------------------
The sequential transport is a read -> enhance -> write loop. At most two
frames are alive in Python at any moment: the frame just decoded and its
enhanced result awaiting the write call (both references are dropped as soon
as the write returns). No whole-video tensor is ever materialized and no
per-frame PNG/JPEG files are written - decoded frames go straight from the
capture buffer through inference into the encoder. The loop is inherently
backpressured: frame N+1 is not decoded until frame N has been written, so
the in-flight window stays bounded regardless of video length.

The pipelined mode keeps the same guarantees with EXPLICIT bounds: the two
BoundedChannels cap both the frame count (max_inflight_frames per channel)
and the queued bytes (DEFAULT_MAX_INFLIGHT_BYTES), so a slow downstream
stage blocks its producer instead of growing a queue. A decode-side gate
(the _InflightWindow) additionally realizes runtime window adjustments:
OOM recovery halves the window, and the adaptive scheduler re-sizes it once
after warm-up - growth past the constructed channel maxsize is capped by it.

What this satisfies vs. what it does not (honest limitations)
-------------------------------------------------------------
Satisfied ROADMAP section 15.11 V0/V1/V2 gate items:

  - bounded in-memory buffers (sequential: in-flight window <= 2 frames;
    pipelined: <= max_inflight_frames frames per channel under an explicit
    byte budget - no unbounded queue, no whole-video tensor materialization)
  - no per-frame image-file dependency (section 15.12 rules 3 and 4: frames
    are transported in memory, never as individual PNG/JPEG files)
  - baseline validation: written-vs-read frame-count check and a reopen
    check on the encoded output
  - V1 framewise ImageSR on in-memory frames, reusing RealESRGANer.enhance()
    unchanged, as the preserved baseline mode section 15.5.1 requires
  - V2 UMRS hardening (section 15.7): adaptive buffer scheduling, bounded
    channels with backpressure, per-pool memory accounting, OOM
    shrink-and-retry, and cooperative cancellation/cleanup - with recovery
    that never silently reorders, loses, or duplicates frames (frame indices
    are preserved end to end and decode == infer == write counts are
    reconciled before 'completed' is reported)

NOT satisfied - explicit gaps, do not treat them as done. The pipelined
mode parallelizes the same CFR framewise stream and changes NONE of these:

  - Timestamp side channel (section 15.3): cv2 exposes no PTS access, so
    this is a constant-frame-rate (CFR) baseline. Variable-frame-rate
    sources are silently re-timed at the source's average fps, and the mux
    stage does invent constant frame timing - exactly what section 15.3
    forbids for VFR input. FrameTask.pts_seconds stays None in this engine.
  - Media metadata preservation: audio, subtitles, rotation/display
    metadata, color primaries/transfer/matrix coefficients, and other
    container side data are dropped - cv2.VideoCapture exposes none of them
    and cv2.VideoWriter writes none.
  - A/V sync: there is no audio to keep in sync (audio is dropped above).
  - Temporal consistency (section 15.5.3): each frame is enhanced
    independently by an image SR model, so expect flicker, texture boiling,
    and edge instability on fine detail. Framewise ImageSR does NOT provide
    temporal consistency (section 15.12 rule 6); temporal methods are V4+.
  - Adaptive scope (section 15.7 bullet 2): cv2 read is pull-based and has
    no look-ahead buffer to size, so suggest_prefetch() cannot throttle a
    demuxer here - the honest V2 scope is that adaptive sizing adjusts the
    in-flight window that bounds the CHANNELS (decoder-side gate plus the
    fixed channel maxsize), not a decode-side prefetch buffer.

Result contract: both modes return a dict with keys status
('completed' | 'partial' | 'failed'), frames_read, frames_written, elapsed,
fps_in, fps_out, encoder, throughput_fps - plus 'error' on failure. The
pipelined mode adds 'mode' ('pipelined'), 'scheduler_report'
(AdaptiveScheduler.report()) and 'memory' (MemoryLedger.snapshot()), and -
only when an OOM retry actually happened - 'oom' with the recorded attempts
and adjustments (section 16.4). A KeyboardInterrupt never propagates from
the stream loop in either mode: the writer is closed cleanly and the result
reports status 'partial' with the frames written so far. Pre-flight and
codec errors raise, as in the sequential reference.
"""

import cv2
import logging
import numpy as np
import os
import threading
import time

from .video_umrs import (DEFAULT_MAX_INFLIGHT_BYTES, WAIT_SLICE_SECONDS, AdaptiveScheduler, BoundedChannel,
                         CancellationToken, CancelledError, ChannelClosed, FrameTask, MemoryLedger, OOMGuard)

logger = logging.getLogger('realesrgan.video_engine')

#: Containers this cv2-scoped engine has been validated to write.
SUPPORTED_CONTAINERS = ('.mp4', '.avi')

#: Fourcc tags tried in order; the first whose VideoWriter opens wins.
#: 'mp4v' first because avc1 encoding has no usable device on many Linux
#: OpenCV builds (this box included) - decoding avc1 is broader than
#: encoding it.
DEFAULT_ENCODER_CHAIN = ('mp4v', 'avc1', 'XVID')

#: Default in-flight window (frames per bounded channel) of the pipelined
#: mode. ROADMAP 15.7 "Bounded temporal buffers" wants an explicit frame
#: count per engine; 4 keeps a 1080p uint8 stream under ~25 MB queued per
#: channel while still overlapping decode with inference.
DEFAULT_MAX_INFLIGHT_FRAMES = 4

#: Pipelined mode: stage threads are joined with this timeout on the
#: interrupt path. Every blocking stage wait polls the token in
#: WAIT_SLICE_SECONDS slices, so a clean stage ends far sooner; the timeout
#: only bounds a pathological hang, and its failure is logged, never silent.
_JOIN_TIMEOUT_SECONDS = 5.0

#: Pipelined mode: the adaptive scheduler evaluates the measured decode/infer
#: throughput ratio once the first _ADAPTIVE_WARMUP_FRAMES frames are decoded
#: (section 15.7 "adaptive buffer scheduler") and re-sizes the in-flight
#: window within [_ADAPTIVE_WINDOW_MIN, _ADAPTIVE_WINDOW_MAX].
_ADAPTIVE_WARMUP_FRAMES = 8
_ADAPTIVE_WINDOW_MIN = 1
_ADAPTIVE_WINDOW_MAX = 8


class VideoEncodeError(ValueError):
    """No codec in the chain could open the output for writing."""


def _open_writer(output_path, frame_size, fps, encoder_chain):
    """Try each fourcc tag in order; the first VideoWriter that opens wins."""
    tried = []
    for tag in encoder_chain:
        if len(tag) != 4:
            raise VideoEncodeError(f'fourcc tags must be exactly 4 characters, got {tag!r}.')
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*tag), fps, frame_size)
        if writer.isOpened():
            return writer, tag
        tried.append(tag)
    ext = os.path.splitext(output_path)[1] or 'no extension'
    raise VideoEncodeError(f'OpenCV VideoWriter could not open {output_path} for writing: no usable codec. '
                           f'Tried codecs: {tried if tried else "none - encoder_chain is empty"} '
                           f'(container {ext}, frame size {frame_size[0]}x{frame_size[1]} @ {fps:g} fps). '
                           f'The container, codec, or frame geometry may be unsupported by this OpenCV build.')


def _validate_io_args(input_path, output_path, encoder_chain):
    """Argument pre-flight shared by both engine modes: container allow-list,
    distinct input/output paths, non-empty encoder chain. Same checks, same
    messages, and same raise order as the sequential reference always had."""
    ext = os.path.splitext(output_path)[1].lower()
    if ext not in SUPPORTED_CONTAINERS:
        raise ValueError(f'Unsupported output container {ext!r} for {output_path}. '
                         f'This cv2-scoped engine writes {list(SUPPORTED_CONTAINERS)} only.')
    if os.path.abspath(input_path) == os.path.abspath(output_path):
        raise ValueError('input_path and output_path must differ - the source is '
                         'decoded while the output is written.')
    if not encoder_chain:
        raise VideoEncodeError('No codecs to try: encoder_chain is empty (tried codecs: none). '
                               'Pass fourcc tags such as ' + repr(DEFAULT_ENCODER_CHAIN) + '.')


def _open_source(input_path, log):
    """Open the cv2 capture, log the metadata inventory, and validate the
    stream geometry (same checks and messages as the sequential reference).

    Returns ``(cap, fps_in, width, height, meta_frames)``; the caller owns
    ``cap`` and must release() it. Frame count is container metadata, not
    ground truth (streams commonly report 0 or a lie), so it is logged for
    the inventory and never trusted for control flow."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f'cv2.VideoCapture could not open {input_path} - the file is missing, '
                         f'unreadable, or has no decodable video stream.')

    fps_in = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    meta_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    log.info(f'media inventory: {input_path}: {width}x{height} @ {fps_in:g} fps, '
             f'~{meta_frames} frames per container metadata (not ground truth)')

    if not (0.0 < fps_in < float('inf')):
        cap.release()
        raise ValueError(f'Could not determine a valid frame rate for {input_path} '
                         f'(CAP_PROP_FPS={fps_in}). The stream is corrupted or VFR with unusable '
                         f'average-fps metadata; this CFR baseline cannot proceed.')
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError(f'Could not determine frame dimensions for {input_path} ({width}x{height}).')
    return cap, fps_in, width, height, meta_frames


def process_video(upsampler,
                  input_path,
                  output_path,
                  outscale=None,
                  encoder_chain=DEFAULT_ENCODER_CHAIN,
                  progress_every=30,
                  log=None,
                  fps_override=None):
    """Stream-decode a video, run framewise image SR per frame, and encode.

    V0/V1 baseline of the native video roadmap (see the module docstring for
    the memory design and the honest limitations - read them before
    relying on this for anything with audio, VFR sources, or metadata).
    This function is the preserved SEQUENTIAL reference (section 16.3): the
    V2 pipelined mode (process_video_pipelined) runs the same three stages on
    threads and must match this output pixel-for-pixel; its behavior is
    frozen.

    Args:
        upsampler: any object with the RealESRGANer.enhance(img, outscale=...)
            interface, returning (uint8 HxWx3 BGR array, img_mode). No torch
            or RealESRGANer import happens here - only that duck-typed call.
        input_path: source media file for cv2.VideoCapture.
        output_path: destination file; container comes from the extension
            (.mp4 or .avi). An existing file is overwritten.
        outscale: passed through to enhance(); None means the model's own
            scale factor.
        encoder_chain: fourcc tags tried in order with cv2.VideoWriter; the
            first that opens wins. Empty or all-failing chains raise
            VideoEncodeError listing the tried codecs.
        progress_every: log one progress line every N decoded frames
            (0 disables). Log lines go to the 'realesrgan.video_engine'
            logger at info - nothing prints by default unless that logger
            is configured.
        log: optional logging.Logger; defaults to the module logger.
        fps_override: output frame rate handed to cv2.VideoWriter and
            reported as fps_out; None (default) keeps the source average
            fps, exactly the CFR baseline behavior. A caller that changes
            the frame count upstream (e.g. a --vfi stage multiplying the
            frame rate by its factor) passes the new rate here so the
            container timing matches the stream.

    Returns:
        dict with status ('completed' | 'partial' | 'failed'), frames_read,
        frames_written, elapsed (wall seconds), fps_in, fps_out, encoder,
        throughput_fps, and 'error' when status is 'failed'. 'partial' is
        returned on KeyboardInterrupt (writer closed, partial output kept);
        pre-flight and codec errors raise.
    """
    log = log or logger

    _validate_io_args(input_path, output_path, encoder_chain)
    cap, fps_in, _, _, meta_frames = _open_source(input_path, log)

    if fps_override is not None:
        fps_override = float(fps_override)
        if not (0.0 < fps_override < float('inf')):
            cap.release()
            raise ValueError(f'fps_override must be a positive, finite frame rate, got {fps_override!r}.')
    fps_out = fps_in if fps_override is None else fps_override

    started = time.monotonic()
    frames_read = 0
    frames_written = 0
    writer = None
    encoder = None
    frame_size = None
    status = 'failed'
    error = None
    frame = None
    out = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_read += 1

            # Framewise ImageSR on the in-memory frame (section 15.5.1): the
            # model sees this frame alone - no temporal context, no
            # per-frame files. Frames read and written one at a time keep
            # the in-flight window at <= 2 frames.
            out, _ = upsampler.enhance(frame, outscale=outscale)

            if writer is None:
                if not (isinstance(out, np.ndarray) and out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8):
                    raise ValueError(f'The upsampler returned {type(out).__name__} with dtype '
                                     f'{getattr(out, "dtype", None)} - cv2.VideoWriter needs a '
                                     f'uint8 HxWx3 (BGR) array; RealESRGANer.enhance() on 8-bit '
                                     f'BGR frames satisfies this.')
                frame_size = (out.shape[1], out.shape[0])
                writer, encoder = _open_writer(output_path, frame_size, fps_out, encoder_chain)
            elif (out.shape[1], out.shape[0]) != frame_size:
                raise ValueError(f'upsampler output size changed mid-stream: first frame was '
                                 f'{frame_size[0]}x{frame_size[1]}, frame {frames_read} is '
                                 f'{out.shape[1]}x{out.shape[0]}.')

            writer.write(out)
            frames_written += 1
            if progress_every > 0 and frames_read % progress_every == 0:
                log.info(f'progress: {frames_read} frames decoded / {frames_written} '
                         f'written, {time.monotonic() - started:.1f}s elapsed')
            frame = None
            out = None  # drop the in-flight window before reading the next frame

        if frames_written == 0:
            raise ValueError(f'No frames could be decoded from {input_path} '
                             f'(container metadata claimed ~{meta_frames}).')
        status = 'completed'
    except KeyboardInterrupt:
        status = 'partial'
        log.warning(f'interrupted after {frames_written} written / {frames_read} read '
                    f'frames - writer closed cleanly, partial output kept at {output_path}')
    except VideoEncodeError:
        raise  # codec selection failure is a caller-facing configuration error
    except Exception as e:  # noqa: BLE001 - reported in the result, not raised
        status = 'failed'
        error = f'{type(e).__name__}: {e}'
        log.error(f'video processing failed after {frames_written} written / '
                  f'{frames_read} read frames: {error}')
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        frame = None
        out = None  # release the in-flight window whatever happened
    elapsed = time.monotonic() - started

    if status == 'completed':
        if frames_written != frames_read:
            status = 'failed'
            error = (f'internal inconsistency: {frames_read} frames read but '
                     f'{frames_written} written')
        else:
            # Baseline validation: the just-encoded file must at least reopen.
            check = cv2.VideoCapture(output_path)
            if not check.isOpened():
                status = 'failed'
                error = f'just-encoded output {output_path} cannot be reopened by cv2.VideoCapture'
            else:
                reported = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
                check.release()
                if reported > 0 and reported != frames_written:
                    log.warning(f'output container reports {reported} frames for '
                                f'{frames_written} written - container metadata can '
                                f'disagree with the stream; decode-verify the output '
                                f'for ground truth')

    throughput = (frames_written / elapsed) if elapsed > 0 else 0.0
    result = {
        'status': status,
        'frames_read': frames_read,
        'frames_written': frames_written,
        'elapsed': elapsed,
        'fps_in': fps_in,
        'fps_out': fps_out,  # CFR baseline: output timing = source average fps, or fps_override
        'encoder': encoder,
        'throughput_fps': throughput,
    }
    if error is not None:
        result['error'] = error
    log.info(f'video {status}: in={frames_read} out={frames_written} frames, '
             f'{elapsed:.2f}s wall, throughput {throughput:.1f} fps, '
             f'container fps {fps_in:g}, output fps {fps_out:g}, encoder {encoder}')
    return result


class _InflightWindow:
    """The pipelined engine's adjustable in-flight window with a decoder-side
    gate (the decode-side throttle mechanism).

    Why a gate on top of BoundedChannel: the channels enforce the HARD window
    (maxsize), fixed at construction because queue.Queue cannot be resized -
    but ROADMAP 15.7 requires the window itself to be adjustable at runtime
    (OOM recovery halves it, section 15.7 "OOM handling"; the adaptive
    scheduler re-sizes it from measured rates, bullet 2). The gate realizes
    those adjustments: the decoder acquires a slot before every put() and
    blocks while the number of decoded-not-yet-inferred frames is at the
    current window value, polling the token in WAIT_SLICE_SECONDS slices so
    cancel() is honored promptly. With the window at its initial value the
    gate and the channel bound coincide; a shrunk window binds EARLIER than
    the channel (that is the point), and a grown window is still capped by
    the channel maxsize - the honest V2 scope documented in the module
    docstring.

    Thread-safety: acquire() from the decoder thread only, release() from the
    inference thread, set_value()/value from any stage thread.
    """

    def __init__(self, initial, token):
        self._value = max(1, int(initial))
        self._outstanding = 0
        self._cond = threading.Condition()
        self._token = token

    @property
    def value(self):
        """Current window size in frames (always >= 1)."""
        with self._cond:
            return self._value

    def acquire(self):
        """Take one decode slot, blocking while the window is full.

        Raises CancelledError promptly when the token fires (no slot is
        consumed in that case)."""
        with self._cond:
            while True:
                self._token.check()
                if self._outstanding < self._value:
                    self._outstanding += 1
                    return
                self._cond.wait(WAIT_SLICE_SECONDS)

    def release(self):
        """Return one slot (the consumer got the task out of the channel)."""
        with self._cond:
            self._outstanding -= 1
            self._cond.notify_all()

    def set_value(self, new_value):
        """Resize the window (>= 1); wakes a producer waiting on growth."""
        with self._cond:
            self._value = max(1, int(new_value))
            self._cond.notify_all()


def process_video_pipelined(upsampler,
                            input_path,
                            output_path,
                            outscale=None,
                            encoder_chain=DEFAULT_ENCODER_CHAIN,
                            max_inflight_frames=DEFAULT_MAX_INFLIGHT_FRAMES,
                            progress_every=30,
                            logger=None,
                            token=None):
    """Pipelined V2 engine: the sequential reference's three stages on
    dedicated threads, wired with the UMRS primitives (ROADMAP 15.11 V2
    "UMRS hardening" + section 15.7).

    Architecture: a DECODER thread (cv2.VideoCapture.read) feeds a
    BoundedChannel, an INFERENCE thread (upsampler.enhance per frame) feeds a
    second BoundedChannel, and an ENCODER thread (cv2.VideoWriter.write)
    drains it. Frame indices are preserved end to end (FIFO channels), and
    decode == infer == write counts are reconciled before 'completed' is
    reported, so recovery can never silently reorder, lose, or duplicate
    frames. The model is deterministic per frame, so outputs are
    pixel-identical to process_video() - test_video_engine_v2.py asserts
    that parity.

    Scheduling, accounting, and recovery (all from realesrgan/video_umrs.py):

      - BoundedChannel backpressure: both channels take maxsize =
        max_inflight_frames and max_bytes = DEFAULT_MAX_INFLIGHT_BYTES, so a
        slow downstream stage stalls its producer instead of growing a queue.
      - AdaptiveScheduler: decode/infer/encode durations are recorded per
        frame. After the first 8 decoded frames (warm-up) the measured
        decode/infer throughput ratio sizes the in-flight window via
        suggest_prefetch() within [1, 8]; the adjustment is logged once. The
        honest scope: cv2 read is pull-based (no demuxer look-ahead to
        throttle), so adaptive sizing adjusts the window that bounds the
        CHANNELS - growth past the constructed channel maxsize is capped by
        it, and a window already shrunk by OOM recovery is never re-grown
        (a recorded safety adjustment outranks throughput, section 16.4).
      - MemoryLedger pools 'decode' (decoded frame payloads), 'inflight'
        (tasks queued in the two channels) and 'encode' (enhanced payloads
        staged for the writer): bytes are added when a task is produced into
        a pool and subtracted when consumed, so on a clean run every pool's
        current drains to 0 and the snapshot's peaks are the run's high-water
        marks. After a cancellation, currents may retain the bytes of tasks
        abandoned inside the channels; the peaks remain the meaningful
        number.
      - OOMGuard wraps ONLY the inference call: MemoryError /
        RuntimeError('...out of memory...') trigger on_oom(attempt), which
        halves max_inflight_frames (floor 1) and records the adjustment
        (section 16.4 - never silent), then retries the same frame. Every
        attempt OOMing fails the run with a classified OOMError and the
        writer is released.
      - CancellationToken through all three threads and both channels:
        cancel() aborts every blocking wait within ~WAIT_SLICE_SECONDS, the
        writer is closed cleanly and the result is status 'partial' (same
        contract as the sequential reference). A KeyboardInterrupt raised in
        ANY stage thread (e.g. by a wrapped upsampler) or in this function's
        own join loop is funneled into the same partial path.

    Args:
        upsampler: any object with the RealESRGANer.enhance(img, outscale=...)
            interface, returning (uint8 HxWx3 BGR array, img_mode). No torch
            or RealESRGANer import happens here - only that duck-typed call.
        input_path: source media file for cv2.VideoCapture.
        output_path: destination file; container comes from the extension
            (.mp4 or .avi). An existing file is overwritten.
        outscale: passed through to enhance(); None means the model's own
            scale factor.
        encoder_chain: fourcc tags tried in order with cv2.VideoWriter; the
            first that opens wins. Empty or all-failing chains raise
            VideoEncodeError listing the tried codecs.
        max_inflight_frames: the window contract - frames per bounded channel
            AND the initial adaptive in-flight window (>= 1).
        progress_every: log one progress line every N decoded frames from the
            decoder thread (0 disables).
        logger: optional logging.Logger; defaults to the module logger.
        token: optional CancellationToken shared with the caller; one is
            created when omitted.

    Returns:
        dict with the sequential result keys (status, frames_read,
        frames_written, elapsed, fps_in, fps_out, encoder, throughput_fps)
        plus 'mode': 'pipelined', 'scheduler_report': scheduler.report() and
        'memory': ledger.snapshot(); when an OOM retry happened also 'oom'
        with {'attempts_used', 'retries', 'adjustments',
        'inflight_window_final'} (a deliberate new field - the scheduler
        report stays a pure measurement). 'partial' is returned on
        cancellation or KeyboardInterrupt (writer closed, partial output
        kept); 'failed' carries 'error' (OOM errors classify as
        'OOMError: OOM: ...'). VideoEncodeError (no codec opened) raises,
        matching the sequential reference's caller-facing configuration
        errors.
    """
    log = logger or logging.getLogger('realesrgan.video_engine')

    try:
        max_inflight_frames = int(max_inflight_frames)
    except (TypeError, ValueError):
        raise ValueError(f'max_inflight_frames must be an integer >= 1, got '
                         f'{max_inflight_frames!r}.')
    if max_inflight_frames < 1:
        raise ValueError(f'max_inflight_frames must be >= 1, got {max_inflight_frames}.')

    _validate_io_args(input_path, output_path, encoder_chain)
    cap, fps_in, _, _, meta_frames = _open_source(input_path, log)

    started = time.monotonic()
    frames_read = 0  # decoder thread only
    frames_inferred = 0  # inference thread only
    frames_written = 0  # encoder thread only
    encoder = None  # encoder thread only
    error = None  # first stage failure message -> status 'failed'
    interrupted = False  # KeyboardInterrupt seen in any stage or the join loop
    video_exc = None  # VideoEncodeError from the encoder thread, re-raised
    state_lock = threading.Lock()

    token = token if token is not None else CancellationToken()
    scheduler = AdaptiveScheduler()
    ledger = MemoryLedger()
    window = _InflightWindow(max_inflight_frames, token)

    # The window contract made explicit: BOTH channels cap at
    # max_inflight_frames frames AND DEFAULT_MAX_INFLIGHT_BYTES bytes
    # (ROADMAP 15.7 "Bounded temporal buffers" wants a count AND a byte
    # bound; the byte budget is the shared UMRS default).
    chan_decode = BoundedChannel(maxsize=max_inflight_frames, max_bytes=DEFAULT_MAX_INFLIGHT_BYTES, token=token)
    chan_encode = BoundedChannel(maxsize=max_inflight_frames, max_bytes=DEFAULT_MAX_INFLIGHT_BYTES, token=token)

    oom_attempts = 0  # OOMGuard.attempts_used summed over all enhance calls
    oom_retries = 0  # OOM retries that actually fired on_oom
    oom_adjustments = []  # adjustment descriptions, in order (section 16.4)

    def _on_oom_shrink_window(attempt):
        """OOM adjustment (section 16.4): halve the in-flight window, floor 1.
        OOMGuard logs this description together with the retry - never
        silent."""
        previous = window.value
        shrunk = max(1, previous // 2)
        window.set_value(shrunk)
        return (f'halved the in-flight window max_inflight_frames '
                f'{previous} -> {shrunk} (attempt {attempt}; window floor 1)')

    oom_guard = OOMGuard(max_retries=2, on_oom=_on_oom_shrink_window, log=log)

    def _record_failure(message):
        """First stage failure wins; later failures never overwrite it."""
        nonlocal error
        with state_lock:
            if error is None:
                error = message

    def _mark_interrupted():
        nonlocal interrupted
        with state_lock:
            interrupted = True

    def _maybe_adapt_window():
        """One-shot adaptive sizing after warm-up (section 15.7 bullet 2).

        Returns True when the evaluation happened (or was deliberately
        skipped), False when it must be retried on a later decoded frame
        (the inference stage has no measurement yet). cv2 read is pull-based,
        so there is no decode-side prefetch buffer to size - the window this
        adjusts is the one bounding the channels (documented honest V2
        scope)."""
        decode_tput = scheduler.throughput('decode')
        infer_tput = scheduler.throughput('infer')
        if decode_tput is None or infer_tput is None:
            return False  # defer until the inference stage has at least one sample
        if oom_retries > 0:
            # An OOM adjustment already shrank the window; adaptive growth
            # must not silently undo a recorded safety adjustment (16.4).
            log.info(f'adaptive scheduler: warm-up complete, but an OOM adjustment already '
                     f'shrank the in-flight window to {window.value} - adaptive sizing skipped')
            return True
        suggested = AdaptiveScheduler.suggest_prefetch(decode_tput, infer_tput, max_frames=_ADAPTIVE_WINDOW_MAX)
        suggested = max(_ADAPTIVE_WINDOW_MIN, min(_ADAPTIVE_WINDOW_MAX, suggested))
        previous = window.value
        window.set_value(suggested)
        log.info(f'adaptive scheduler: warm-up complete, decode {decode_tput:.1f} fps vs infer '
                 f'{infer_tput:.1f} fps -> in-flight window {previous} -> {suggested} '
                 f'(pull-based cv2 read: prefetch sizing bounds the channels; '
                 f'channel maxsize {max_inflight_frames} caps the effective window)')
        return True

    def _decode_stage():
        """cv2.VideoCapture.read -> FrameTask -> chan_decode (producer)."""
        nonlocal frames_read
        adaptive_done = False
        try:
            while True:
                token.check()
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                frames_read += 1
                scheduler.record('decode', time.perf_counter() - t0)
                # pts_seconds=None is the honest cv2 baseline: VideoCapture
                # exposes no PTS, so the engine stays CFR (module docstring).
                task = FrameTask(frames_read - 1, frame)
                window.acquire()
                try:
                    chan_decode.put(task)
                except BaseException:
                    window.release()
                    raise
                frame_bytes = task.bytes_estimate
                ledger.account('decode', frame_bytes)
                ledger.account('inflight', frame_bytes)
                frame = None
                task = None  # drop the reference; the channel owns the task now
                if not adaptive_done and frames_read >= _ADAPTIVE_WARMUP_FRAMES:
                    adaptive_done = _maybe_adapt_window()
                if progress_every > 0 and frames_read % progress_every == 0:
                    log.info(f'progress: {frames_read} frames decoded, '
                             f'{time.monotonic() - started:.1f}s elapsed (pipelined)')
        except CancelledError:
            pass  # token fired; downstream channel is closed in the finally
        except KeyboardInterrupt:
            _mark_interrupted()
            token.cancel('interrupted')
            log.warning(f'interrupted in the decode stage after {frames_read} read frames '
                        f'- cancelling the pipeline')
        except Exception as e:  # noqa: BLE001 - reported in the result, not raised
            _record_failure(f'{type(e).__name__}: {e}')
            token.cancel('decode stage failed')
            log.error(f'decode stage failed after {frames_read} frames: {type(e).__name__}: {e}')
        finally:
            cap.release()
            # End-of-stream for the inference stage on EVERY exit path - no
            # consumer is ever left waiting on this channel.
            chan_decode.close()

    def _infer_stage():
        """chan_decode -> OOM-guarded upsampler.enhance -> chan_encode."""
        nonlocal frames_inferred, oom_attempts, oom_retries
        expected_size = None
        try:
            while True:
                task = chan_decode.get()  # ChannelClosed = normal end of stream
                window.release()
                task_bytes = task.bytes_estimate
                ledger.account('inflight', -task_bytes)
                ledger.account('decode', -task_bytes)
                token.check()  # abort promptly on cancel, even with a fetched task
                t0 = time.perf_counter()
                try:
                    out, _ = oom_guard.run(upsampler.enhance, task.frame, outscale=outscale)
                finally:
                    # OOM telemetry survives both the success and the failure path
                    oom_attempts += oom_guard.attempts_used
                    if oom_guard.adjustments:
                        oom_retries += len(oom_guard.adjustments)
                        oom_adjustments.extend(oom_guard.adjustments)
                scheduler.record('infer', time.perf_counter() - t0)
                if not (isinstance(out, np.ndarray) and out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8):
                    raise ValueError(f'The upsampler returned {type(out).__name__} with dtype '
                                     f'{getattr(out, "dtype", None)} - cv2.VideoWriter needs a '
                                     f'uint8 HxWx3 (BGR) array; RealESRGANer.enhance() on 8-bit '
                                     f'BGR frames satisfies this.')
                out_size = (out.shape[1], out.shape[0])
                if expected_size is None:
                    expected_size = out_size
                elif out_size != expected_size:
                    raise ValueError(f'upsampler output size changed mid-stream: first frame was '
                                     f'{expected_size[0]}x{expected_size[1]}, frame {task.index} is '
                                     f'{out_size[0]}x{out_size[1]}.')
                out_task = FrameTask(task.index, out)
                chan_encode.put(out_task)
                out_bytes = out_task.bytes_estimate
                ledger.account('encode', out_bytes)
                ledger.account('inflight', out_bytes)
                frames_inferred += 1
                task = None
                out = None
                out_task = None  # drop the in-flight references before the next get
        except ChannelClosed:
            pass
        except CancelledError:
            pass  # cancellation or another stage failed; the token is already fired
        except KeyboardInterrupt:
            _mark_interrupted()
            token.cancel('interrupted')
            log.warning(f'interrupted in the inference stage after {frames_inferred} frames '
                        f'- cancelling the pipeline')
        except Exception as e:  # noqa: BLE001 - includes OOMError from an exhausted guard
            _record_failure(f'{type(e).__name__}: {e}')
            token.cancel('inference stage failed')
            log.error(f'inference stage failed after {frames_inferred} frames: '
                      f'{type(e).__name__}: {e}')
        finally:
            # End-of-stream for the encoder stage on EVERY exit path.
            chan_encode.close()

    def _encode_stage():
        """chan_encode -> cv2.VideoWriter.write; owns the writer's lifetime."""
        nonlocal frames_written, encoder, video_exc
        writer = None
        frame_size = None
        try:
            while True:
                task = chan_encode.get()  # ChannelClosed = normal end of stream
                out_bytes = task.bytes_estimate
                ledger.account('inflight', -out_bytes)
                ledger.account('encode', -out_bytes)
                if writer is None:
                    frame_size = (task.frame.shape[1], task.frame.shape[0])
                    writer, encoder = _open_writer(output_path, frame_size, fps_in, encoder_chain)
                elif (task.frame.shape[1], task.frame.shape[0]) != frame_size:
                    raise ValueError(f'encoder stage saw inconsistent frame geometry: first frame was '
                                     f'{frame_size[0]}x{frame_size[1]}, frame {task.index} is '
                                     f'{task.frame.shape[1]}x{task.frame.shape[0]}.')
                t0 = time.perf_counter()
                writer.write(task.frame)
                scheduler.record('encode', time.perf_counter() - t0)
                frames_written += 1
                task = None
        except ChannelClosed:
            pass
        except CancelledError:
            pass  # cancellation or another stage failed
        except KeyboardInterrupt:
            _mark_interrupted()
            token.cancel('interrupted')
            log.warning(f'interrupted in the encode stage after {frames_written} written '
                        f'frames - cancelling the pipeline')
        except VideoEncodeError as e:
            with state_lock:
                if video_exc is None:
                    video_exc = e
            token.cancel('encode stage failed')
            log.error(f'encode stage could not open the output: {e}')
        except Exception as e:  # noqa: BLE001 - reported in the result, not raised
            _record_failure(f'{type(e).__name__}: {e}')
            token.cancel('encode stage failed')
            log.error(f'encode stage failed after {frames_written} written frames: '
                      f'{type(e).__name__}: {e}')
        finally:
            if writer is not None:
                # Clean close on EVERY path (cancellation included): partial
                # outputs stay decodable, exactly like the sequential reference.
                writer.release()

    threads = [
        threading.Thread(target=_decode_stage, name='umrs-decode', daemon=True),
        threading.Thread(target=_infer_stage, name='umrs-infer', daemon=True),
        threading.Thread(target=_encode_stage, name='umrs-encode', daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        # Unbounded joins on the happy path: every blocking stage wait polls
        # the token or its channel's closure, and each stage closes its
        # downstream channel in a finally, so the pipeline always drains.
        for thread in threads:
            thread.join()
    except KeyboardInterrupt:
        _mark_interrupted()
        token.cancel('interrupted')
        log.warning('interrupted from the main thread - cancelling all pipeline '
                    'stages, joining with timeout')
        for thread in threads:
            thread.join(_JOIN_TIMEOUT_SECONDS)
    finally:
        # Belt and braces: close both channels so a stage still alive after
        # its upstream disappeared wakes up, then one last bounded join.
        chan_decode.close()
        chan_encode.close()
        for thread in threads:
            if thread.is_alive():
                thread.join(_JOIN_TIMEOUT_SECONDS)
            if thread.is_alive():
                log.warning(f'stage thread {thread.name} did not finish within '
                            f'{_JOIN_TIMEOUT_SECONDS:g}s - reporting without it')

    if video_exc is not None:
        # Codec selection failure is a caller-facing configuration error,
        # exactly as in the sequential reference.
        raise video_exc

    elapsed = time.monotonic() - started
    status = 'completed'
    with state_lock:
        failure = error
        was_interrupted = interrupted
    if failure is not None:
        status = 'failed'  # message already recorded
    elif was_interrupted or token.cancelled:
        status = 'partial'
        log.warning(f'processing ended early ({token.reason or "cancelled"}) after '
                    f'{frames_written} written / {frames_read} read frames - writer '
                    f'closed cleanly, partial output kept at {output_path}')
    elif frames_written == 0:
        status = 'failed'
        error = (f'No frames could be decoded from {input_path} '
                 f'(container metadata claimed ~{meta_frames}).')
    elif frames_read != frames_inferred or frames_inferred != frames_written:
        status = 'failed'
        error = (f'internal inconsistency: {frames_read} frames decoded, {frames_inferred} '
                 f'inferred, {frames_written} written - a pipelined run must not '
                 f'silently reorder, lose, or duplicate frames')
    else:
        # Baseline validation: the just-encoded file must at least reopen.
        check = cv2.VideoCapture(output_path)
        if not check.isOpened():
            status = 'failed'
            error = f'just-encoded output {output_path} cannot be reopened by cv2.VideoCapture'
        else:
            reported = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
            check.release()
            if reported > 0 and reported != frames_written:
                log.warning(f'output container reports {reported} frames for '
                            f'{frames_written} written - container metadata can '
                            f'disagree with the stream; decode-verify the output '
                            f'for ground truth')

    throughput = (frames_written / elapsed) if elapsed > 0 else 0.0
    result = {
        'status': status,
        'frames_read': frames_read,
        'frames_written': frames_written,
        'elapsed': elapsed,
        'fps_in': fps_in,
        'fps_out': fps_in,  # CFR baseline: output timing = source average fps (unchanged here)
        'encoder': encoder,
        'throughput_fps': throughput,
        'mode': 'pipelined',
        'scheduler_report': scheduler.report(),
        'memory': ledger.snapshot(),
    }
    if oom_retries > 0:
        result['oom'] = {
            'attempts_used': oom_attempts,
            'retries': oom_retries,
            'adjustments': list(oom_adjustments),
            'inflight_window_final': window.value,
        }
    if error is not None:
        result['error'] = error
    log.info(f'video {status} [pipelined]: in={frames_read} infer={frames_inferred} '
             f'out={frames_written} frames, {elapsed:.2f}s wall, throughput '
             f'{throughput:.1f} fps, container fps {fps_in:g}, encoder {encoder}, '
             f'in-flight window {window.value}')
    return result


#: --tile 0 (no tiling) maps to one whole-frame tile for the exec engine:
#: the coordinator's _tile_bounds() needs a positive step, and a tile larger
#: than any frame dimension yields exactly one crop covering the frame.
EXEC_WHOLE_FRAME_TILE = 1 << 30


def _exec_enhance_frame(executor, upsampler, frame, outscale, dtype_key):
    """Enhance one decoded video frame through the CooperativeExecutor.

    Mirrors RealESRGANer.enhance() for the 8-bit 3-channel BGR frames
    cv2.VideoCapture produces - normalize -> BGR-to-RGB -> pre_process
    (pre-pad / mod-pad) -> model -> post_process (pad crop) -> finalize to
    the source dtype -> optional outscale resize - reusing the upsampler's
    own pre_process/post_process so the padding and finalization math is
    IDENTICAL to the native path. Only the middle is swapped: instead of the
    eager tile loop inside enhance(), the padded tensor goes through
    executor.run(), whose coordinator tiles the frame and dispatches every
    tile through the JIT/AOT/native paths with per-tile parity verification.

    Returns ``(uint8 HxWx3 BGR output, per-frame exec telemetry)``.
    """
    from realesrgan.utils import _finalize_tensor_to_numpy, normalize_to_unit_float, safe_resize

    if not (isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[2] == 3):
        raise ValueError(f'the exec engine supports the 3-channel BGR frames cv2.VideoCapture decodes, got '
                         f'{type(frame).__name__} with shape {getattr(frame, "shape", None)}.')
    h_input, w_input = frame.shape[0:2]
    img, max_range, out_dtype = normalize_to_unit_float(frame)
    img = img[:, :, [2, 1, 0]]  # BGR -> RGB, exactly what enhance() feeds pre_process
    upsampler.pre_process(img)  # sets upsampler.img: the (1, 3, H, W) padded tensor
    output, telemetry = executor.run(upsampler.img, dtype_key=dtype_key)
    upsampler.output = output  # post_process() crops the mod/pre pads from this tensor
    out_img = _finalize_tensor_to_numpy(upsampler.post_process(), out_dtype, max_range)
    if outscale is not None and outscale != float(upsampler.scale):
        dsize = (int(w_input * outscale), int(h_input * outscale))
        out_img = safe_resize(out_img, dsize)
    return out_img, telemetry


def process_video_exec(upsampler,
                       input_path,
                       output_path,
                       outscale=None,
                       tile=0,
                       encoder_chain=DEFAULT_ENCODER_CHAIN,
                       progress_every=30,
                       log=None,
                       fps_override=None,
                       max_workers=2,
                       cache_dir=None):
    """process_video() with the per-tile inference routed through the
    CooperativeExecutor (realesrgan/exec, ROADMAP 18) - the --exec video mode.

    The stream transport is the SEQUENTIAL reference's read -> enhance ->
    write loop (same pre-flight, same in-flight window <= 2 frames, same
    result contract); what changes is the SR model's tile execution: each
    decoded frame is pre-processed exactly like RealESRGANer.enhance() does
    (the upsampler's own pre_process/post_process are reused), then handed to
    a CooperativeExecutor created once for the whole video. The executor
    adds what the native eager loop does not have:

      - JIT/AOT path selection: tiles dispatch to the torch.compile JIT
        artifact when it is ready and the tile's shape signature matches,
        else to the ONNXRuntime AOT artifact, else to the native eager path -
        every decision and error kind recorded, never a silent substitution
        (for ONNX-session models artifact preparation is not applicable - the
        adapter has no torch state_dict to re-export - and tiles execute
        native with the classified fallback decision recorded).
      - per-tile parity: every tile is shadow-checked against the native
        eager output and falls back to it when drift exceeds the tolerance,
        so output pixels match the native path (asserted max|diff| == 0
        against a native run in test_exec_video.py; tiles are exact crops
        here, without RealESRGANer's tile_pad reflection padding, which for
        models with large receptive fields can shift border pixels).
      - a deterministic adaptive execution policy (pressure / recent error
        kinds decide the path, safe recorded fallback to native) and
        bounded-memory scheduling (lazy tile submission through the
        coordinator's bounded queue with counted backpressure).

    Args:
        upsampler: a RealESRGANer-style upsampler exposing .model, .scale,
            pre_process()/post_process() - the cooperative engine reuses the
            native preprocessing/finalization and swaps only the tile
            execution.
        input_path: source media file for cv2.VideoCapture.
        output_path: destination file; container comes from the extension
            (.mp4 or .avi). An existing file is overwritten.
        outscale: passed through to the final resize exactly like enhance();
            None means the model's own scale factor.
        tile: exec tile size from the CLI --tile flag; 0 (no tiling) maps to
            one whole-frame tile (EXEC_WHOLE_FRAME_TILE).
        encoder_chain: fourcc tags tried in order with cv2.VideoWriter; the
            first that opens wins.
        progress_every: log one progress line every N decoded frames
            (0 disables).
        log: optional logging.Logger; defaults to the module logger.
        fps_override: output frame rate handed to cv2.VideoWriter and
            reported as fps_out; None keeps the source average fps (same
            meaning as in process_video).
        max_workers: bounded tile worker pool size for the executor.
        cache_dir: executor artifact cache directory; a fresh TemporaryDirectory
            (cleaned up when the run ends) is used when omitted, so AOT
            artifacts are re-exported per run until a persistent cache flag
            exists.

    Returns:
        dict with the process_video() keys (status, frames_read,
        frames_written, elapsed, fps_in, fps_out, encoder, throughput_fps,
        'error' on failure) plus 'mode': 'exec', 'exec_mode': True and
        'exec': a compact per-run summary (coordinator backend, total tiles,
        drift and classified error kinds observed). 'partial' is returned on
        KeyboardInterrupt (writer closed, partial output kept); pre-flight
        and codec errors raise, as in the sequential reference.
    """
    log = log or logger

    import tempfile

    from realesrgan.exec import AdaptiveExecutionPolicy, ArtifactRegistry, CooperativeExecutor

    model = getattr(upsampler, 'model', None)
    pre_process = getattr(upsampler, 'pre_process', None)
    post_process = getattr(upsampler, 'post_process', None)
    if model is None or pre_process is None or post_process is None or \
            getattr(upsampler, 'scale', None) is None:
        raise ValueError('process_video_exec needs a RealESRGANer-style upsampler exposing .model, .scale, '
                         'pre_process() and post_process() - the cooperative engine reuses the native '
                         'preprocessing/finalization and swaps only the per-tile execution.')

    _validate_io_args(input_path, output_path, encoder_chain)
    cap, fps_in, _, _, meta_frames = _open_source(input_path, log)

    if fps_override is not None:
        fps_override = float(fps_override)
        if not (0.0 < fps_override < float('inf')):
            cap.release()
            raise ValueError(f'fps_override must be a positive, finite frame rate, got {fps_override!r}.')
    fps_out = fps_in if fps_override is None else fps_override

    cache_ctx = None
    if cache_dir is None:
        cache_ctx = tempfile.TemporaryDirectory(prefix='realesrgan_exec_cache_')
        cache_dir = cache_ctx.name
    registry = ArtifactRegistry(cache_dir=cache_dir)
    exec_tile = int(tile) if tile and int(tile) > 0 else EXEC_WHOLE_FRAME_TILE
    meta = getattr(upsampler, '_load_meta', None) or {}
    dtype_key = 'fp16' if getattr(upsampler, 'half', False) else 'fp32'
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir,
        graph_id='video',
        arch_name=meta.get('arch'),
        tile=exec_tile,
        max_workers=max(1, int(max_workers)),
        bounded_memory=True,
        policy=AdaptiveExecutionPolicy(),
    )
    log.info(f'exec engine: CooperativeExecutor tile={exec_tile}, max_workers={executor.max_workers}, '
             f'bounded-memory scheduling, adaptive policy, dtype_key={dtype_key} - per-tile '
             'inference routed through realesrgan/exec (JIT/AOT path selection with per-tile '
             'parity; output pixels match the native path)')

    started = time.monotonic()
    frames_read = 0
    frames_written = 0
    writer = None
    encoder = None
    frame_size = None
    status = 'failed'
    error = None
    frame = None
    out = None
    exec_summary = {'coordinator_backend': None, 'tiles': 0, 'drift_max': 0.0, 'error_kinds': []}
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_read += 1

            # Per-frame cooperative execution: preprocess like enhance(), run
            # every tile through the executor, finalize like enhance(). At most
            # two frames are alive at once, as in the sequential reference.
            out, telemetry = _exec_enhance_frame(executor, upsampler, frame, outscale, dtype_key)

            if writer is None:
                if not (isinstance(out, np.ndarray) and out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8):
                    raise ValueError(f'the exec engine produced {type(out).__name__} with dtype '
                                     f'{getattr(out, "dtype", None)} - cv2.VideoWriter needs a '
                                     f'uint8 HxWx3 (BGR) array.')
                frame_size = (out.shape[1], out.shape[0])
                writer, encoder = _open_writer(output_path, frame_size, fps_out, encoder_chain)
            elif (out.shape[1], out.shape[0]) != frame_size:
                raise ValueError(f'exec engine output size changed mid-stream: first frame was '
                                 f'{frame_size[0]}x{frame_size[1]}, frame {frames_read} is '
                                 f'{out.shape[1]}x{out.shape[0]}.')

            writer.write(out)
            frames_written += 1
            exec_summary['coordinator_backend'] = telemetry.get('coordinator_backend',
                                                                exec_summary['coordinator_backend'])
            exec_summary['tiles'] += int(telemetry.get('tiles_completed', 0))
            exec_summary['drift_max'] = max(exec_summary['drift_max'], float(telemetry.get('drift_max', 0.0)))
            exec_summary['error_kinds'].extend(telemetry.get('error_kinds', []))
            if progress_every > 0 and frames_read % progress_every == 0:
                log.info(f'progress: {frames_read} frames decoded / {frames_written} '
                         f'written, {time.monotonic() - started:.1f}s elapsed (exec)')
            frame = None
            out = None  # drop the in-flight window before reading the next frame

        if frames_written == 0:
            raise ValueError(f'No frames could be decoded from {input_path} '
                             f'(container metadata claimed ~{meta_frames}).')
        status = 'completed'
    except KeyboardInterrupt:
        status = 'partial'
        log.warning(f'interrupted after {frames_written} written / {frames_read} read '
                    f'frames - writer closed cleanly, partial output kept at {output_path}')
    except VideoEncodeError:
        raise  # codec selection failure is a caller-facing configuration error
    except Exception as e:  # noqa: BLE001 - reported in the result, not raised
        status = 'failed'
        error = f'{type(e).__name__}: {e}'
        log.error(f'exec video processing failed after {frames_written} written / '
                  f'{frames_read} read frames: {error}')
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        if cache_ctx is not None:
            cache_ctx.cleanup()
        frame = None
        out = None  # release the in-flight window whatever happened
    elapsed = time.monotonic() - started

    if status == 'completed':
        if frames_written != frames_read:
            status = 'failed'
            error = (f'internal inconsistency: {frames_read} frames read but '
                     f'{frames_written} written')
        else:
            # Baseline validation: the just-encoded file must at least reopen.
            check = cv2.VideoCapture(output_path)
            if not check.isOpened():
                status = 'failed'
                error = f'just-encoded output {output_path} cannot be reopened by cv2.VideoCapture'
            else:
                reported = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
                check.release()
                if reported > 0 and reported != frames_written:
                    log.warning(f'output container reports {reported} frames for '
                                f'{frames_written} written - container metadata can '
                                f'disagree with the stream; decode-verify the output '
                                f'for ground truth')

    throughput = (frames_written / elapsed) if elapsed > 0 else 0.0
    result = {
        'status': status,
        'frames_read': frames_read,
        'frames_written': frames_written,
        'elapsed': elapsed,
        'fps_in': fps_in,
        'fps_out': fps_out,  # CFR baseline: output timing = source average fps, or fps_override
        'encoder': encoder,
        'throughput_fps': throughput,
        'mode': 'exec',
        'exec_mode': True,
        'exec': exec_summary,
    }
    if error is not None:
        result['error'] = error
    log.info(f'video {status} [exec]: in={frames_read} out={frames_written} frames, '
             f'{elapsed:.2f}s wall, throughput {throughput:.1f} fps, '
             f'container fps {fps_in:g}, output fps {fps_out:g}, encoder {encoder}, '
             f'{exec_summary["tiles"]} exec tiles on {exec_summary["coordinator_backend"]}, '
             f'drift max {exec_summary["drift_max"]:g}')
    return result
