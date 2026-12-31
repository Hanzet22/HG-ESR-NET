"""
UMRS - Universal Memory & Recovery System: the shared resource-management core
for the native video engines (ROADMAP section 15.7).

This module is the dependency-free implementation of the ROADMAP 15.7
"Shared Execution, Memory, and Recovery Requirements" for the B-wave
engines. It generalizes the memory design of the V0/V1 sequential baseline
in realesrgan/video_engine.py (whose "at most two frames alive" loop is
inherently backpressured) into an explicit, configurable, multi-stage
pipeline: a bounded producer/consumer transport instead of a hard-coded
read -> enhance -> write coupling, plus the measurement, accounting and
recovery helpers every engine needs.

What lives here (each class cites the ROADMAP 15.7 bullet it implements):

  - FrameTask          the unit of work flowing between pipeline stages
                       (frame index + decoded frame + PTS + metadata).
  - BoundedChannel     bounded temporal buffers + backpressure + graceful
                       cancellation (ROADMAP 15.7 bullets 1, 3 and 9): a
                       queue.Queue(maxsize) wrapper that also bounds total
                       queued bytes and BLOCKS producers while either bound
                       is exceeded, so upstream stages stop before queues
                       grow unbounded.
  - AdaptiveScheduler  the adaptive buffer scheduler (ROADMAP 15.7 bullet 2):
                       rolling per-stage throughput/latency windows plus
                       suggest_prefetch(), the sizing rule for the decode ->
                       inference look-ahead window from measured rates.
  - CancellationToken  cancellation and cleanup (ROADMAP 15.7 bullet 9): one
                       cooperative flag every long wait polls, so a cancel
                       is honored within milliseconds instead of after the
                       next stage finishes.
  - MemoryLedger       memory accounting (ROADMAP 15.7 bullet 6): separate
                       current/peak byte counters per named pool, so decoded
                       frames, in-flight tasks and encoder staging are
                       tracked independently.
  - OOMGuard           OOM handling (ROADMAP 15.7 bullet 4): retry a callable
                       across recoverable out-of-memory failures while the
                       engine's on_oom callback shrinks batch/window; every
                       retry is logged together with the adjustment (never
                       silent - ROADMAP 16.4), and non-OOM errors propagate
                       unchanged.

Module rules (matched to the repo's other engine modules):

  - stdlib only: threading / queue / time / math / collections /
    dataclasses / logging. No torch, numpy or cv2 import happens at module
    load - arrays are touched through ATTRIBUTES only (shape,
    dtype.itemsize), so the module can be imported by tooling that never
    loads a model (same rule as realesrgan/telemetry.py).
  - Nothing here decides engine policy: the channel does not pick window
    sizes, the guard does not decide what "smaller" means (the engine's
    on_oom callback does), the scheduler only suggests. Engines keep their
    distinct temporal needs and quality semantics, which ROADMAP 15.7
    reserves for them.

Sketch of the B-wave wiring this module enables:

    token = CancellationToken()
    channel = BoundedChannel(maxsize=8, token=token)   # bounded + backpressured
    scheduler = AdaptiveScheduler()
    ledger = MemoryLedger()

    def decode_stage():                                # producer thread
        for i, (frame, pts) in enumerate(decode()):
            scheduler.record('decode', elapsed)
            ledger.account('decode', +frame_bytes)
            channel.put(FrameTask(i, frame, pts))      # BLOCKS when window full
        channel.close()

    def infer_stage():                                 # consumer thread
        try:
            while True:
                task = channel.get(token=token)
                ledger.account('inflight', -task.bytes_estimate)
                out = oom_guard.run(infer, task.frame)      # shrinks on OOM
                ...encode...
        except ChannelClosed:
            ...             # clean drain - recovery boundary at task.index
        except CancelledError:
            ...release buffers...   # ROADMAP 15.7 cancellation and cleanup

Thread-safety: every class here is safe to call from multiple stage threads.

Unit tests: test_video_umrs.py (repo root).
"""

import logging
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field

logger = logging.getLogger('realesrgan.video_umrs')

#: Default byte budget of a BoundedChannel: 256 MiB of estimated queued frame
#: payload. ROADMAP 15.7 "Bounded temporal buffers" requires BOTH a frame
#: count and a byte bound per engine; this default keeps a common 1080p
#: uint8 stream (~6 MB/frame) under ~43 queued frames while the frame-count
#: bound stays an explicit constructor argument.
DEFAULT_MAX_INFLIGHT_BYTES = 256 << 20

#: How long any internal wait sleeps before re-checking cancellation and
#: closure. Every blocking wait in BoundedChannel is sliced into polls of
#: this length, so cancel() and close() are noticed within roughly this many
#: seconds even when no explicit wake-up is possible (e.g. a producer blocked
#: on a byte budget nobody is draining).
WAIT_SLICE_SECONDS = 0.05


def _now():
    """Monotonic clock used for every internal timestamp (patchable in tests)."""
    return time.monotonic()


class CancelledError(Exception):
    """A pipeline stage was asked to stop (ROADMAP 15.7 'Cancellation and
    cleanup').

    Raised by CancellationToken.check() and by every blocking BoundedChannel
    wait whose token was cancelled. ``str(exc)`` is the reason passed to
    CancellationToken.cancel(); ``exc.reason`` carries it as an attribute
    for programmatic handling.
    """

    def __init__(self, reason='cancelled'):
        super().__init__(reason)
        self.reason = reason


class ChannelClosed(Exception):
    """A BoundedChannel was closed and its stream has ended.

    Raised by get() once close() was called and no FrameTask remains (the
    internal close sentinel surfaces as this exception, so consumers simply
    catch it to end their drain loop), and by put() immediately once the
    channel is closed. This is the normal end-of-stream signal, not a work
    failure - tasks enqueued before close() are drained first, so recovery
    never silently drops frames (ROADMAP 15.7 'Recovery boundaries').
    """


class _NullToken:
    """Stand-in for 'no CancellationToken configured': check() is always a
    no-op. Lets BoundedChannel call token.check() unconditionally."""

    def check(self):
        return None


_NULL_TOKEN = _NullToken()


@dataclass(eq=False)
class FrameTask:
    """One unit of work flowing between pipeline stages (decode -> inference
    -> reconstruction -> encode).

    Attributes:
        index: 0-based position of the frame in the source stream. Stages
            must preserve this ordering; UMRS relies on it so that recovery
            after cancellation never duplicates or silently drops frames
            (ROADMAP 15.7 'Recovery boundaries').
        frame: the decoded frame array (e.g. a numpy HxWx3 array), or None
            for metadata-only tasks. The module never imports numpy - only
            the array's shape/dtype attributes are read (bytes_estimate).
        pts_seconds: presentation timestamp in seconds when the source
            exposes PTS, else None (the cv2 V0/V1 baseline cannot).
        metadata: arbitrary per-frame dict (codec tags, stream side data,
            quality flags). UMRS never copies or mutates it.

    Note on ``eq=False``: the generated dataclass __eq__ would try to
    boolean-test numpy frames and raise on multi-element arrays, so FrameTask
    keeps identity equality; compare tasks via ``.index`` instead.
    """

    index: int
    frame: object = None
    pts_seconds: float | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def bytes_estimate(self):
        """Formula-based size estimate of ``frame`` in bytes; 0 when unset.

        h * w * channels * itemsize for any array-like frame exposing
        ``shape`` and ``dtype.itemsize`` (2-D frames count one channel).
        Like the estimates in realesrgan/telemetry.py this is ADVISORY, not
        a measurement - it exists so BoundedChannel can bound queued bytes
        (ROADMAP 15.7 'Bounded temporal buffers') without importing numpy.
        """
        frame = self.frame
        if frame is None:
            return 0
        shape = getattr(frame, 'shape', None)
        itemsize = getattr(getattr(frame, 'dtype', None), 'itemsize', None)
        if not shape or len(shape) < 2 or not itemsize:
            return 0
        channels = shape[2] if len(shape) >= 3 else 1
        return int(shape[0] * shape[1] * channels * itemsize)


class BoundedChannel:
    """A bounded producer/consumer channel of FrameTask objects.

    Implements three ROADMAP 15.7 bullets at once:

      - **Bounded temporal buffers** (bullet 1: "configure frame count,
        bytes, and maximum look-ahead per engine"): the channel holds at
        most ``maxsize`` FrameTasks AND at most ``max_bytes`` of estimated
        frame payload (qsize_bytes()). Both bounds are checked before an
        item is admitted; there is no mode in which the channel grows
        without limit, whatever the stages do.
      - **Backpressure** (bullet 3: "stop or slow upstream stages before
        queues become unbounded"): put() BLOCKS while either bound is hit,
        so a producer whose consumers are slow simply stops being scheduled.
        This is the UMRS backpressure mechanism - the explicit, configurable
        generalization of the V0/V1 baseline's built-in "frame N+1 is not
        decoded until frame N has been written" coupling.
      - **Cancellation and cleanup** (bullet 9): every blocking wait accepts
        a CancellationToken and polls it in WAIT_SLICE_SECONDS slices, so
        cancel() aborts a blocked put()/get() promptly (well under a second)
        instead of leaving a stage stuck on a full or empty queue.

    Transport is a real queue.Queue(maxsize) - the frame-count bound is
    enforced by the queue itself; the byte bound and the cancel/close
    wake-ups are layered on top with one shared Condition. All waits are
    sliced into WAIT_SLICE_SECONDS polls with cancellation/closure re-checked
    after every slice, so prompt wake-ups hold by construction without any
    cross-object signaling. Items flow in strict FIFO order; items enqueued
    before close() are drained before the stream ends.

    Args:
        maxsize: maximum number of FrameTasks in flight (queue.Queue
            semantics; 0 = unbounded count, but the byte bound still
            applies - prefer a real bound).
        max_bytes: maximum total bytes_estimate of queued tasks, default
            DEFAULT_MAX_INFLIGHT_BYTES (256 MiB); None disables the byte
            bound (count-only channel).
        token: optional CancellationToken used by every wait when the caller
            does not pass one explicitly.

    Raises:
        CancelledError: put()/get() when the token is (or becomes) cancelled
            while waiting.
        ChannelClosed: put() once close() was called; get() once close() was
            called and everything enqueued before it is drained.
        queue.Full / queue.Empty: put()/get() timed out with no cancel and
            no close (the standard queue.Queue exceptions, kept for
            familiarity; ``timeout=0`` turns put()/get() into non-blocking
            attempts).
        ValueError: put() of a task whose bytes_estimate is negative or
            alone exceeds max_bytes - it could never fit and blocking
            forever would be a disguised deadlock.
    """

    #: Internal end-of-stream marker enqueued by close() ("poison"). Never a
    #: FrameTask, never counted in qsize_bytes(); get() translates it into
    #: ChannelClosed so consumers end their drain loop.
    _SENTINEL = object()

    def __init__(self, maxsize=0, max_bytes=DEFAULT_MAX_INFLIGHT_BYTES, token=None):
        if max_bytes is not None and max_bytes <= 0:
            raise ValueError(f'max_bytes must be positive or None, got {max_bytes!r}.')
        self._queue = queue.Queue(maxsize=maxsize)
        self._max_bytes = None if max_bytes is None else int(max_bytes)
        # NOTE: the attribute is default_token, NOT token - a self.token attribute
        # would shadow the _token() resolver method below (same trap telemetry.py
        # documents for stage_name).
        self._default_token = token
        self._cond = threading.Condition()
        self._queued_bytes = 0
        self._closed = False

    # -- introspection --------------------------------------------------------

    @property
    def max_bytes(self):
        """Configured byte budget (None = byte bound disabled)."""
        return self._max_bytes

    @property
    def closed(self):
        """True once close() was called (draining may still be in progress)."""
        return self._closed

    def qsize_bytes(self):
        """Sum of FrameTask.bytes_estimate over all tasks currently queued.

        This is the quantity the put() byte backpressure enforces. It also
        includes estimates reserved by producers still waiting for a queue
        slot - deliberately conservative: the reservation is rolled back if
        that put is cancelled, closed out, or times out. Thread-safe.
        """
        with self._cond:
            return self._queued_bytes

    # -- wait helpers ---------------------------------------------------------

    def _token(self, token):
        """Resolve the effective token: the per-call one, else the
        channel-level one, else a no-op stand-in (cancellation disabled)."""
        if token is not None:
            return token
        return self._default_token if self._default_token is not None else _NULL_TOKEN

    def _wait_slice(self, deadline):
        """Wait once on self._cond (lock held) for up to WAIT_SLICE_SECONDS
        or until ``deadline`` (None = no deadline). Returns False only when a
        deadline exists and has passed - the caller then raises its own
        timeout exception. Cancel/close wake-ups are observed by the caller
        re-checking after the slice.
        """
        if deadline is not None:
            remaining = deadline - _now()
            if remaining <= 0:
                return False
            self._cond.wait(min(remaining, WAIT_SLICE_SECONDS))
            return True
        self._cond.wait(WAIT_SLICE_SECONDS)
        return True

    # -- producer side --------------------------------------------------------

    def put(self, task, timeout=None, token=None):
        """Enqueue ``task``, blocking while the channel is at either bound.

        The blocking IS the ROADMAP 15.7 backpressure mechanism: a producer
        outrunning its consumers stalls here until headroom appears, so
        queues stay bounded regardless of video length (see the class
        docstring, bullet 3).

        Args:
            task: the FrameTask to enqueue (anything with a bytes_estimate
                property works; the estimate feeds the byte bound).
            timeout: maximum seconds to block; None (default) = block until
                admitted, cancelled or closed; 0 = non-blocking attempt.
            token: CancellationToken for this wait; defaults to the
                channel-level token.

        Returns:
            None (the task is queued).
        """
        token = self._token(token)
        est = int(task.bytes_estimate)
        if est < 0:
            raise ValueError(f'FrameTask {getattr(task, "index", "?")} has a negative bytes_estimate ({est}).')
        if self._max_bytes is not None and est > self._max_bytes:
            raise ValueError(
                f'FrameTask {getattr(task, "index", "?")} needs {est} B but the channel byte budget is '
                f'{self._max_bytes} B - it could never be admitted. Enlarge max_bytes or shrink the frame.')
        deadline = None if timeout is None else _now() + timeout
        reserved = False
        try:
            # Gate 1 - byte budget (ROADMAP 15.7 bounded temporal buffers).
            while True:
                token.check()  # CancelledError, promptly even mid-wait
                with self._cond:
                    if self._closed:
                        raise ChannelClosed(
                            f'BoundedChannel closed - refusing new FrameTask {getattr(task, "index", "?")}.')
                    if self._max_bytes is None or self._queued_bytes + est <= self._max_bytes:
                        self._queued_bytes += est
                        reserved = True
                        break
                    if not self._wait_slice(deadline):
                        raise queue.Full(
                            f'byte budget not relieved within {timeout!r} s '
                            f'(queued {self._queued_bytes} / {self._max_bytes} B, task needs {est} B).')
            # Gate 2 - frame-count bound, enforced by queue.Queue(maxsize).
            # Polled with put_nowait so close()/cancel() stay promptly
            # observable while blocked on a full queue.
            while True:
                token.check()
                with self._cond:
                    if self._closed:
                        raise ChannelClosed(
                            f'BoundedChannel closed while FrameTask {getattr(task, "index", "?")} waited for '
                            f'a slot - refusing it.')
                    try:
                        self._queue.put_nowait(task)
                    except queue.Full:
                        if not self._wait_slice(deadline):
                            raise queue.Full(
                                f'channel full (maxsize={self._queue.maxsize}) within {timeout!r} s - '
                                f'backpressure not relieved.')
                    else:
                        break
        except BaseException:  # noqa: BLE001 - roll back the byte reservation on ANY exit path
            if reserved:
                with self._cond:
                    self._queued_bytes -= est
                    self._cond.notify_all()  # freed reservation -> wake byte-blocked producers
            raise
        with self._cond:
            self._cond.notify_all()  # item available -> wake waiting getters
        return None

    # -- consumer side --------------------------------------------------------

    def get(self, timeout=None, token=None):
        """Dequeue the next FrameTask, blocking while the channel is empty.

        Args:
            timeout: maximum seconds to block; None (default) = block until
                an item arrives, the channel closes, or cancel; 0 =
                non-blocking attempt.
            token: CancellationToken for this wait; defaults to the
                channel-level token.

        Returns:
            the next FrameTask in FIFO order. Tasks enqueued before close()
            are drained first; the poison sentinel only ends the stream
            after them (no silent frame loss on shutdown).

        Raises:
            queue.Empty: timed out with no item, no close and no cancel.
            ChannelClosed: close() was called and the stream has ended.
            CancelledError: the token was (or became) cancelled.
        """
        token = self._token(token)
        deadline = None if timeout is None else _now() + timeout
        while True:
            token.check()
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                with self._cond:
                    if self._closed and self._queue.empty():
                        raise ChannelClosed('BoundedChannel closed and drained - end of stream.')
                    if not self._wait_slice(deadline):
                        raise queue.Empty(f'BoundedChannel stayed empty for {timeout!r} s.')
                continue
            if item is self._SENTINEL:
                # Poison marker from close(): end of stream, nothing behind it.
                with self._cond:
                    self._cond.notify_all()  # let fellow getters observe closure too
                raise ChannelClosed('BoundedChannel closed (close sentinel consumed) - end of stream.')
            with self._cond:
                self._queued_bytes -= int(item.bytes_estimate)
                self._cond.notify_all()  # byte headroom freed -> wake byte-blocked producers
            return item

    def close(self):
        """Close the channel: refuse new puts and end the stream (idempotent).

        A poison sentinel is enqueued so getters blocked right now wake up
        and observe closure immediately; if the queue happens to be full the
        sentinel is skipped and getters finish through the closed-and-drained
        check instead. Tasks already queued are NOT discarded - consumers
        drain them in FIFO order first (ROADMAP 15.7 'Recovery boundaries':
        no silent frame loss on shutdown). Thread-safe.
        """
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()  # wake blocked puts (refuse) and gets (finish)
        try:
            self._queue.put_nowait(self._SENTINEL)
        except queue.Full:
            pass  # getters terminate through the closed-and-empty check instead


class AdaptiveScheduler:
    """Rolling per-stage throughput/latency windows plus prefetch sizing.

    Implements the ROADMAP 15.7 'Adaptive buffer scheduler' bullet: "schedule
    decode, inference, reconstruction, and encode stages according to
    measured throughput and memory pressure". This class only MEASURES and
    SUGGESTS - it never moves work itself, so engines keep their distinct
    temporal needs (the ROADMAP 15.7 preamble rule). The engine calls
    record(stage, seconds) once per completed unit of work; every stage keeps
    a rolling deque of (completion timestamp, duration) samples whose length
    (``window``, default 32) bounds how far back the rate estimate reaches.

    The measurements feed suggest_prefetch(), the sizing rule for the
    decode -> inference look-ahead window: keep the inference stage fed at
    its measured rate without letting the (usually much faster) decode stage
    run unbounded ahead. The chosen window is still enforced by a
    BoundedChannel - this class only decides how big it should be.
    """

    def __init__(self, window=32):
        window = int(window)
        if window < 1:
            raise ValueError(f'window must be >= 1 sample, got {window}.')
        self._window = window
        self._samples = {}  # stage -> deque[(completion timestamp, duration seconds)]
        self._lock = threading.Lock()

    def record(self, stage, seconds):
        """Record one completed run of ``stage`` that took ``seconds`` seconds.

        Call once per finished unit of work (one frame decoded, one frame
        inferred, ...) AFTER the stage finished - the sample timestamp is the
        completion time. Keeps the most recent ``window`` samples per stage.
        Thread-safe.
        """
        with self._lock:
            samples = self._samples.setdefault(stage, deque(maxlen=self._window))
            samples.append((_now(), float(seconds)))

    def throughput(self, stage):
        """Measured throughput of ``stage`` in tasks/sec over the rolling window.

        n / covered_span, where covered_span = (last completion - first
        completion) + the first sample's own duration - i.e. from the first
        retained task's START to the last task's END. Back-to-back uniform
        timing therefore yields the exact true rate (e.g. eight 0.5 s tasks
        -> 2.0 tasks/s). Returns None when the stage has no samples or the
        span is unmeasurable (<= 0, e.g. a frozen clock). Thread-safe.
        """
        with self._lock:
            samples = list(self._samples.get(stage, ()))
        return self._rate(samples)

    def report(self):
        """Per-stage measurement snapshot, thread-safe and isolated.

        Returns::

            {'decode': {'samples': 32, 'throughput': 48.2,
                        'avg_seconds': 0.02, 'max_seconds': 0.09}, ...}

        one entry per stage ever recorded, with None for throughput /
        avg_seconds / max_seconds where unmeasurable. Mutating the returned
        dict never affects the scheduler.
        """
        with self._lock:
            copied = {stage: list(samples) for stage, samples in self._samples.items()}
        report = {}
        for stage, samples in copied.items():
            durations = [duration for _, duration in samples]
            report[stage] = {
                'samples': len(samples),
                'throughput': self._rate(samples),
                'avg_seconds': sum(durations) / len(durations) if durations else None,
                'max_seconds': max(durations) if durations else None,
            }
        return report

    @staticmethod
    def suggest_prefetch(decode_fps, infer_fps, max_frames=8):
        """Size the decode -> inference look-ahead window from measured rates.

        Formula: ``int(round(decode_fps / infer_fps))`` clamped to
        [1, max_frames]. At ratio R, decode produces R frames per inference
        frame, so a window of R keeps the inference stage fed while channel
        backpressure stops decode from running more than R frames ahead
        (bounded buffers outrank throughput guesses - ROADMAP 15.7 bullet 1).
        Concretely: decode 120 fps / infer 30 fps -> 4; infer faster than
        decode -> the floor 1 (still keep one frame ahead to hide decode
        jitter); absurd ratios cap at ``max_frames`` (default 8). Any
        non-finite or non-positive rate means "not measured yet" and yields
        the conservative floor 1 - prefer starving the window over growing it
        on unknown data.

        Args:
            decode_fps: measured decode-stage throughput in tasks/sec.
            infer_fps: measured inference-stage throughput in tasks/sec.
            max_frames: upper clamp in frames, default 8.

        Returns:
            int prefetch window in frames, within [1, max_frames].
        """
        try:
            ratio = float(decode_fps) / float(infer_fps)
        except (TypeError, ValueError, ZeroDivisionError):
            return 1
        if not math.isfinite(ratio) or ratio <= 0:
            return 1
        cap = max(1, int(max_frames))
        return int(max(1, min(cap, round(ratio))))

    @staticmethod
    def _rate(samples):
        """tasks/sec from a [(timestamp, duration), ...] list, or None."""
        if not samples:
            return None
        span = (samples[-1][0] - samples[0][0]) + samples[0][1]
        if span <= 0:
            return None
        return len(samples) / span


class CancellationToken:
    """Cooperative cancellation flag shared across pipeline stage threads.

    Implements the ROADMAP 15.7 'Cancellation and cleanup' bullet: stages
    must be able to STOP promptly and release buffers afterwards. One token
    is set exactly once with cancel(reason) and shared by every stage; long
    operations poll it - compute loops call check() each iteration, and every
    blocking BoundedChannel wait re-checks it every WAIT_SLICE_SECONDS slice,
    so a blocked put()/get() ends within roughly one slice of cancel().
    Reads are cheap and lock-free (an Event); cancellation is one-way.

    Usage: hand one token to every stage thread, pass it to every blocking
    UMRS call, and release buffers in the CancelledError handler.
    """

    def __init__(self):
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason = ''

    def cancel(self, reason=''):
        """Request cancellation; idempotent, first reason wins. Thread-safe.

        An empty reason defaults to 'cancelled' so str(CancelledError) is
        never empty. Wakes every waiter (Event.set) - BoundedChannel polls
        notice it within WAIT_SLICE_SECONDS.
        """
        with self._lock:
            if not self._reason:
                self._reason = reason or 'cancelled'
        self._event.set()

    @property
    def cancelled(self):
        """True once cancel() was called."""
        return self._event.is_set()

    @property
    def reason(self):
        """The reason recorded by the first cancel() call ('' while live)."""
        return self._reason

    def check(self):
        """Raise CancelledError(self.reason) if cancelled, else return None.

        Call this at every loop iteration and before every expensive step in
        stage code so cancellation is honored promptly (ROADMAP 15.7
        'Cancellation and cleanup').
        """
        if self._event.is_set():
            raise CancelledError(self._reason)

    def wait(self, timeout=None):
        """Block until cancelled; True if cancellation happened, False on timeout."""
        return self._event.wait(timeout)


class MemoryLedger:
    """Per-pool current/peak byte accounting, thread-safe.

    Implements the ROADMAP 15.7 'Memory accounting' bullet: "track decoded
    frames, model weights, activations, temporal features, staging buffers,
    and encoder queues separately". A ledger has no fixed pool list - every
    name first seen in account() opens a pool. Engines are expected to use
    the canonical pools 'decode' (decoded frame payloads), 'inflight' (tasks
    queued in bounded channels), 'encode' (encoder staging) plus their own
    names ('weights', 'features', ...) as needed, instead of one blended
    number that hides what actually consumed memory.

    account(stage, delta_bytes) adds the signed delta to the pool's CURRENT
    total and raises the pool's PEAK whenever the new current exceeds it.
    Peaks only ever grow (monotonic), even when current later drops or goes
    negative - a negative current means the engine's accounting is
    unbalanced; the ledger records it faithfully and the engine owns the bug.

    snapshot() returns independent copies: mutating the returned dicts never
    affects the ledger.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._current = {}
        self._peak = {}

    def account(self, stage, delta_bytes):
        """Add signed ``delta_bytes`` to pool ``stage``; grows its peak on a
        new maximum. Pools are created on first use. Thread-safe."""
        with self._lock:
            current = self._current.get(stage, 0) + int(delta_bytes)
            self._current[stage] = current
            if current > self._peak.get(stage, 0):
                self._peak[stage] = current

    def current(self, stage):
        """Current outstanding bytes of pool ``stage`` (0 if never used)."""
        with self._lock:
            return self._current.get(stage, 0)

    def peak(self, stage):
        """Peak bytes ever reached by pool ``stage`` (0 if never used)."""
        with self._lock:
            return self._peak.get(stage, 0)

    def snapshot(self):
        """Return {'current': {stage: bytes}, 'peak': {stage: bytes}} as an
        isolated copy - mutating it never affects the ledger. Thread-safe."""
        with self._lock:
            return {'current': dict(self._current), 'peak': dict(self._peak)}


def is_oom_error(exc):
    """Classify ``exc`` as a recoverable out-of-memory failure (ROADMAP 15.7
    'OOM handling': "catch recoverable allocation failures where the backend
    exposes them").

    True for MemoryError (the backend's own allocation failure) and for
    RuntimeError whose message contains 'out of memory' (case-insensitive) -
    the shape torch / ONNX Runtime use, e.g. 'CUDA out of memory'. Anything
    else (device errors, shape errors, cancellation, KeyboardInterrupt) is
    NOT an OOM and must not trigger a shrink-and-retry cycle.
    """
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, RuntimeError):
        return 'out of memory' in str(exc).lower()
    return False


class OOMError(RuntimeError):
    """An operation exhausted its OOM retry policy: every attempt failed with
    an out-of-memory error. The message classifies the failure as OOM and
    lists every attempt, every adjustment applied between attempts, and the
    last underlying error; raised ``from`` the last OOM so the original
    traceback survives."""


class OOMGuard:
    """Retry a callable across recoverable out-of-memory failures.

    Implements the ROADMAP 15.7 'OOM handling' bullet - "catch recoverable
    allocation failures where the backend exposes them; reduce batch/window
    size, retry with smaller tiles or chunks where semantically valid,
    release safe caches, and report when a retry changes execution behavior" -
    while deliberately staying generic: the guard owns the retry POLICY, the
    engine owns the ADJUSTMENT. run() invokes the engine's on_oom(attempt)
    callback after each failed attempt; whatever shrinking means (smaller
    batch, smaller temporal window, smaller tiles, released caches) is the
    callback's business, not this class's. If a fallback changes quality or
    temporal context it must be disclosed - hence every retry is logged
    together with the adjustment description (never silent, ROADMAP 16.4,
    and the ROADMAP 15.7 closing rule: "Any reduction in temporal window,
    overlap, precision, or scale must be recorded").

    Args:
        max_retries: retries AFTER the initial attempt (default 2, i.e. up
            to 3 calls). 0 = a single attempt; OOMs are then raised
            classified immediately.
        on_oom: callback invoked as ``on_oom(attempt)`` with the 1-based
            number of the attempt that JUST failed, before the retry starts.
            May return a description of the adjustment it applied (any
            value; str()'d into logs and the final OOMError); returning None
            is allowed and logged as 'no adjustment description'. Callback
            exceptions propagate - an engine bug must not be swallowed into
            a retry loop.
        log: logger for the mandatory per-retry WARNING lines (default
            'realesrgan.video_umrs').

    Behavior:
        - run(fn, *args, **kwargs) calls fn and returns its result.
        - MemoryError / RuntimeError('... out of memory ...') (see
          is_oom_error) trigger the on_oom -> retry cycle.
        - ANY other exception propagates immediately, untouched and never
          swallowed (ROADMAP 16.4 'no silent failures').
        - All attempts OOMing -> OOMError raised ``from`` the last OOM.

    After run(), the attributes attempts_used (int) and adjustments (list of
    adjustment descriptions, one per retry) summarize what happened for
    engine telemetry.
    """

    def __init__(self, max_retries=2, on_oom=None, log=None):
        self.max_retries = int(max_retries)
        if self.max_retries < 0:
            raise ValueError(f'max_retries must be >= 0, got {max_retries!r}.')
        self.on_oom = on_oom
        self.log = log if log is not None else logger
        self.attempts_used = 0
        self.adjustments = []

    def run(self, fn, *args, **kwargs):
        """Call ``fn(*args, **kwargs)`` under the OOM retry policy; returns
        fn's result or raises OOMError / the original non-OOM exception."""
        self.attempts_used = 0
        self.adjustments = []
        attempt = 0
        while True:
            attempt += 1
            self.attempts_used = attempt
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - classified below; non-OOM re-raised untouched
                if not is_oom_error(exc):
                    raise  # non-OOM errors are never swallowed or retried (ROADMAP 16.4)
                if attempt > self.max_retries:
                    raise OOMError(self._exhausted_message(attempt, exc)) from exc
                adjustment = self._apply_adjustment(attempt)
                self.log.warning(
                    f'[oom] attempt {attempt}/{self.max_retries + 1} failed with {type(exc).__name__}: {exc} - '
                    f'retrying with adjusted configuration (adjustment: {adjustment})')

    def _apply_adjustment(self, attempt):
        """Invoke the engine's on_oom callback and record the adjustment it
        reports (the engine decides what shrinking means - ROADMAP 15.7)."""
        if self.on_oom is None:
            adjustment = '<no on_oom callback configured>'
        else:
            returned = self.on_oom(attempt)
            adjustment = '<on_oom returned no description>' if returned is None else str(returned)
        self.adjustments.append(adjustment)
        return adjustment

    def _exhausted_message(self, attempt, exc):
        attempted = ', '.join(str(n) for n in range(1, attempt + 1))
        return (f'OOM: operation failed with out-of-memory errors on every attempt '
                f'({attempt} attempts: {attempted}; retry policy max_retries={self.max_retries} exhausted). '
                f'Adjustments applied between attempts: {self.adjustments if self.adjustments else "none"}. '
                f'Last error: {type(exc).__name__}: {exc}')
