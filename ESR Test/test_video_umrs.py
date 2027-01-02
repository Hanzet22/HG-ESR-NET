"""
UMRS unit tests: the ROADMAP 15.7 shared execution/memory/recovery core in
realesrgan/video_umrs.py (FrameTask, BoundedChannel, AdaptiveScheduler,
CancellationToken, MemoryLedger, OOMGuard).

What it checks:

  0. module purity     - loading video_umrs.py pulls in no numpy/cv2/torch
                         (checked in a subprocess via importlib, bypassing
                         the realesrgan package __init__)
  1. FrameTask         - bytes_estimate formula (3-channel, 2-D gray,
                         uint16, frame=None), pts/metadata defaults
  2. BoundedChannel    - qsize_bytes vs hand-computed totals, default byte
                         budget, close()/sentinel semantics, put-after-close,
                         drain-then-end-of-stream
  3. count backpressure- producer's 5th put() does not complete within 0.2s
                         while maxsize=4 queue is full, completes after the
                         consumer gets one item
  4. byte backpressure - producer blocks on max_bytes; oversized task fails
                         fast instead of deadlocking
  5. cancel + timeouts - CancelledError wakes blocked put() and get() in
                         well under 0.5s; pre-cancelled token fails fast;
                         timeouts raise queue.Full / queue.Empty
  6. token             - cancel-before-wait raises with reason; wait()
                         semantics; default reason on bare cancel
  7. scheduler         - rolling-window throughput math on a synthetic
                         clock, report() fields, suggest_prefetch clamps
  8. ledger            - monotonic peaks, independent pools, isolated
                         snapshot copies
  9. OOMGuard          - first-try success; MemoryError -> on_oom(attempt=1)
                         -> retry logged with the adjustment; RuntimeError
                         'out of memory' classified; non-OOM errors
                         propagate immediately (never swallowed); exhausted
                         policy -> OOMError listing attempts, adjustments,
                         and the last error
 10. e2e smoke         - producer -> bounded channel -> consumer with token,
                         scheduler and ledger: 200 frames, ordered exactly
                         once, no deadlock; cancel mid-stream keeps frames
                         0..K-1 exactly (recovery boundary)

Usage
-----
    python test_video_umrs.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import numpy as np
import queue
import subprocess
import threading
import time


class _CaptureHandler(logging.Handler):
    """Collect log records so tests can assert on level and message."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def messages(self, level=None):
        return [r.getMessage() for r in self.records if level is None or r.levelno == level]


def _capture_logger(name):
    test_logger = logging.getLogger(name)
    handler = _CaptureHandler()
    test_logger.addHandler(handler)
    test_logger.setLevel(logging.DEBUG)
    test_logger.propagate = False
    return test_logger, handler


def check_module_purity():
    print('=== 0. video_umrs loads with no numpy/cv2/torch ===')
    code = ('import sys, importlib.util\n'
            'spec = importlib.util.spec_from_file_location("video_umrs_pure", sys.argv[1])\n'
            'module = importlib.util.module_from_spec(spec)\n'
            'spec.loader.exec_module(module)\n'
            'assert module.DEFAULT_MAX_INFLIGHT_BYTES == 256 << 20\n'
            'heavy = [name for name in ("numpy", "cv2", "torch") if name in sys.modules]\n'
            'assert not heavy, f"heavy imports at module load: {heavy}"\n'
            'print("clean")\n')
    module_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'realesrgan', 'video_umrs.py')
    proc = subprocess.run([sys.executable, '-I', '-c', code, module_path], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f'subprocess failed:\n{proc.stdout}\n{proc.stderr}'
    assert 'clean' in proc.stdout, proc.stdout
    print('  OK   module loads standalone without importing numpy/cv2/torch')


def check_frame_task():
    print('=== 1. FrameTask.bytes_estimate formula + field defaults ===')
    from realesrgan.video_umrs import DEFAULT_MAX_INFLIGHT_BYTES, FrameTask

    assert DEFAULT_MAX_INFLIGHT_BYTES == 256 << 20 == 268435456, DEFAULT_MAX_INFLIGHT_BYTES
    print('  OK   DEFAULT_MAX_INFLIGHT_BYTES = 268435456 (256 MiB)')

    frame = np.zeros((4, 3, 3), dtype=np.uint8)
    task = FrameTask(index=0, frame=frame)
    assert task.bytes_estimate == 4 * 3 * 3 * 1 == 36, task.bytes_estimate
    assert FrameTask(index=1, frame=frame.astype(np.uint16)).bytes_estimate == 4 * 3 * 3 * 2 == 72
    gray = np.zeros((4, 3), dtype=np.uint8)
    assert FrameTask(index=2, frame=gray).bytes_estimate == 4 * 3 == 12, '2-D frame counts one channel'
    print('  OK   H*W*C*itemsize: uint8 36 B, uint16 72 B, 2-D gray 12 B')

    empty = FrameTask(index=3)
    assert empty.frame is None and empty.bytes_estimate == 0, (empty.frame, empty.bytes_estimate)
    assert empty.pts_seconds is None and empty.metadata == {}, (empty.pts_seconds, empty.metadata)
    full = FrameTask(index=4, frame=frame, pts_seconds=0.5, metadata={'codec': 'h264'})
    assert full.pts_seconds == 0.5 and full.metadata['codec'] == 'h264'
    assert full is not full.__class__(index=4, frame=frame), 'eq=False: identity equality (numpy-safe)'
    print('  OK   frame=None -> 0 B; pts/metadata defaults and round-trip')


def check_channel_accounting_and_close():
    print('=== 2. BoundedChannel: byte accounting, close/sentinel semantics ===')
    from realesrgan.video_umrs import BoundedChannel, ChannelClosed, FrameTask

    ch = BoundedChannel(maxsize=4)
    assert ch.max_bytes == 268435456, ch.max_bytes
    assert ch.qsize_bytes() == 0
    t1 = FrameTask(
        index=0, frame=np.zeros((4, 3, 3), dtype=np.uint8), pts_seconds=0.033, metadata={'stream': 'v:0'})  # 36 B
    t2 = FrameTask(index=1, frame=np.zeros((4, 3, 3), dtype=np.uint16))  # 72 B
    ch.put(t1)
    assert ch.qsize_bytes() == 36, ch.qsize_bytes()
    ch.put(t2)
    assert ch.qsize_bytes() == 36 + 72 == 108, ch.qsize_bytes()
    got = ch.get(timeout=1)
    assert got.index == 0 and got.pts_seconds == 0.033 and got.metadata == {'stream': 'v:0'}
    assert ch.qsize_bytes() == 72, ch.qsize_bytes()
    print('  OK   qsize_bytes hand totals: 0 -> 36 -> 108 -> 72; pts/metadata preserved')

    ch.put(FrameTask(index=2, frame=None))  # metadata-only task: 0 B
    assert ch.qsize_bytes() == 72
    ch.close()
    ch.close()  # idempotent
    assert ch.closed
    try:
        ch.put(FrameTask(index=3))
        raise AssertionError('put() after close() must raise ChannelClosed')
    except ChannelClosed:
        pass
    print('  OK   close() idempotent; put() after close() refused with ChannelClosed')

    assert ch.get(timeout=1).index == 1, 'items queued before close() drain first'
    assert ch.get(timeout=1).index == 2
    assert ch.qsize_bytes() == 0
    for attempt in range(3):
        try:
            ch.get(timeout=1)
            raise AssertionError(f'get() {attempt} after full drain must raise ChannelClosed')
        except ChannelClosed:
            pass
    print('  OK   drain-then-end-of-stream: sentinel order kept, repeated get() raises ChannelClosed')

    unbounded = BoundedChannel(maxsize=2, max_bytes=None)  # count-only channel escape hatch
    unbounded.put(FrameTask(index=0, frame=np.zeros((4, 3, 3), dtype=np.uint8)))
    unbounded.put(FrameTask(index=1, frame=np.zeros((4, 3, 3), dtype=np.uint8)))
    assert unbounded.qsize_bytes() == 72 and unbounded.max_bytes is None
    assert unbounded.get(timeout=1).index == 0
    print('  OK   max_bytes=None disables the byte bound while accounting continues')


def check_backpressure_count_bound():
    print('=== 3. Backpressure on the frame-count bound (maxsize) ===')
    from realesrgan.video_umrs import BoundedChannel, FrameTask

    ch = BoundedChannel(maxsize=4, max_bytes=1 << 20)  # byte budget big: count bound is the trigger
    tiny = np.zeros((1, 1, 3), dtype=np.uint8)  # 3 B
    for i in range(4):
        ch.put(FrameTask(index=i, frame=tiny))
    assert ch.qsize_bytes() == 4 * 3 == 12

    fifth_done = threading.Event()
    errors = []

    def produce():
        try:
            ch.put(FrameTask(index=4, frame=tiny))
            fifth_done.set()
        except Exception as exc:  # reported below, never expected
            errors.append(exc)

    producer = threading.Thread(target=produce, daemon=True)
    producer.start()
    assert not fifth_done.wait(0.2), '5th put() completed although maxsize=4 queue was full'
    got = ch.get(timeout=1)
    assert got.index == 0
    assert fifth_done.wait(1.0), f'5th put() must complete once the consumer gets: {errors}'
    producer.join(1.0)
    assert errors == [], errors
    assert ch.qsize_bytes() == 4 * 3 == 12, 'after admission the channel is full again'
    print('  OK   5th put blocked > 0.2s, admitted right after the consumer got frame 0')


def check_backpressure_byte_bound():
    print('=== 4. Backpressure on the byte budget (max_bytes) ===')
    from realesrgan.video_umrs import BoundedChannel, FrameTask

    ten = np.zeros((2, 5, 1), dtype=np.uint8)  # 10 B per frame
    ch = BoundedChannel(maxsize=64, max_bytes=25)  # two 10 B tasks fit, three do not
    ch.put(FrameTask(index=0, frame=ten))
    ch.put(FrameTask(index=1, frame=ten))
    assert ch.qsize_bytes() == 20, ch.qsize_bytes()

    third_done = threading.Event()
    errors = []

    def produce():
        try:
            ch.put(FrameTask(index=2, frame=ten))
            third_done.set()
        except Exception as exc:
            errors.append(exc)

    producer = threading.Thread(target=produce, daemon=True)
    producer.start()
    assert not third_done.wait(0.2), '3rd put (10 B) admitted although 20+10 > 25 B budget'
    got = ch.get(timeout=1)
    assert got.index == 0 and ch.qsize_bytes() == 10, (got.index, ch.qsize_bytes())
    assert third_done.wait(1.0), f'byte-blocked put must complete after get() freed headroom: {errors}'
    producer.join(1.0)
    assert errors == [], errors
    assert ch.qsize_bytes() == 20
    print('  OK   25 B budget: 3rd 10 B put blocked > 0.2s, admitted after get() freed 10 B')

    too_big = np.zeros((8, 8, 3), dtype=np.uint8)  # 192 B > whole budget
    started = time.perf_counter()
    try:
        ch.put(FrameTask(index=99, frame=too_big))
        raise AssertionError('oversized put must raise ValueError')
    except ValueError:
        pass
    assert time.perf_counter() - started < 0.2, 'oversized put must fail fast, not block forever'
    assert ch.qsize_bytes() == 20, 'failed put must not leave a byte reservation behind'
    print('  OK   task larger than the whole budget -> immediate ValueError (no disguised deadlock)')


def check_cancellation_and_timeouts():
    print('=== 5. Cancel wakes blocked put/get promptly; timeout semantics ===')
    from realesrgan.video_umrs import BoundedChannel, CancellationToken, CancelledError, FrameTask

    tiny = np.zeros((1, 1, 3), dtype=np.uint8)

    # blocked put() -> cancel
    ch = BoundedChannel(maxsize=1)
    ch.put(FrameTask(index=0, frame=tiny))
    token = CancellationToken()
    outcome = {}

    def blocked_put():
        try:
            ch.put(FrameTask(index=1, frame=tiny), token=token)
            outcome['bug'] = 'put completed although cancelled'
        except CancelledError as exc:
            outcome['error'] = exc

    thread = threading.Thread(target=blocked_put, daemon=True)
    thread.start()
    time.sleep(0.1)  # let it reach the blocked wait
    started = time.perf_counter()
    token.cancel('engine stopped')
    thread.join(0.5)
    elapsed = time.perf_counter() - started
    assert not thread.is_alive(), f'blocked put() must wake on cancel within 0.5s (took {elapsed:.2f}s)'
    assert isinstance(outcome.get('error'), CancelledError), outcome
    assert outcome['error'].reason == 'engine stopped' and elapsed < 0.5, (outcome, elapsed)
    assert ch.qsize_bytes() == 3, 'cancelled put must roll back its byte reservation'
    print(f'  OK   blocked put() woke in {elapsed * 1000:.0f} ms, reservation rolled back')

    # blocked get() -> cancel
    ch2 = BoundedChannel(maxsize=4)
    token2 = CancellationToken()
    outcome2 = {}

    def blocked_get():
        try:
            ch2.get(token=token2)
            outcome2['bug'] = 'get returned an item although the channel was empty'
        except CancelledError as exc:
            outcome2['error'] = exc

    thread2 = threading.Thread(target=blocked_get, daemon=True)
    thread2.start()
    time.sleep(0.1)
    started = time.perf_counter()
    token2.cancel('consumer cancelled')
    thread2.join(0.5)
    elapsed = time.perf_counter() - started
    assert not thread2.is_alive() and elapsed < 0.5, (thread2.is_alive(), elapsed)
    assert isinstance(outcome2.get('error'), CancelledError), outcome2
    print(f'  OK   blocked get() woke in {elapsed * 1000:.0f} ms with CancelledError')

    # pre-cancelled token: put/get fail immediately without blocking
    dead = CancellationToken()
    dead.cancel('upfront')
    started = time.perf_counter()
    for call in (lambda: ch2.put(FrameTask(index=0, frame=tiny), token=dead), lambda: ch2.get(token=dead)):
        try:
            call()
            raise AssertionError('pre-cancelled token must make put/get raise CancelledError')
        except CancelledError as exc:
            assert exc.reason == 'upfront'
    assert time.perf_counter() - started < 0.2, 'pre-cancelled put/get must fail fast'
    print('  OK   pre-cancelled token: put() and get() raise CancelledError immediately')

    # timeouts: queue.Full / queue.Empty, no cancel, no close
    ch3 = BoundedChannel(maxsize=1, max_bytes=1 << 20)
    ch3.put(FrameTask(index=0, frame=tiny))
    started = time.perf_counter()
    try:
        ch3.put(FrameTask(index=1, frame=tiny), timeout=0.15)
        raise AssertionError('put on a full channel with timeout must raise queue.Full')
    except queue.Full:
        pass
    assert 0.1 < time.perf_counter() - started < 1.0
    assert ch3.get(timeout=1).index == 0, 'drain the channel before exercising the empty-get timeout'
    started = time.perf_counter()
    try:
        ch3.get(timeout=0.05)
        raise AssertionError('get on an empty channel with timeout must raise queue.Empty')
    except queue.Empty:
        pass
    assert time.perf_counter() - started < 0.5
    print('  OK   timeout=0.15s put -> queue.Full, 0.05s empty get -> queue.Empty, prompt')


def check_cancellation_token():
    print('=== 6. CancellationToken semantics ===')
    from realesrgan.video_umrs import CancellationToken, CancelledError

    token = CancellationToken()
    assert not token.cancelled and token.reason == ''
    assert token.check() is None, 'check() is a no-op while live'
    assert token.wait(0.05) is False, 'live token must not report cancellation'
    token.cancel('stop requested')
    assert token.cancelled and token.reason == 'stop requested'
    try:
        token.check()
        raise AssertionError('check() after cancel() must raise CancelledError')
    except CancelledError as exc:
        assert str(exc) == 'stop requested' and exc.reason == 'stop requested', (str(exc), exc.reason)
    assert token.wait(0.1) is True, 'cancelled token.wait() returns True immediately'
    token.cancel('different reason')  # idempotent: first reason wins
    assert token.reason == 'stop requested'

    bare = CancellationToken()
    bare.cancel()  # no reason
    try:
        bare.check()
        raise AssertionError('bare cancel must still raise CancelledError')
    except CancelledError as exc:
        assert str(exc) == 'cancelled' and exc.reason == 'cancelled', str(exc)
    print('  OK   cancel-before-wait raises with the reason; idempotent; bare cancel -> "cancelled"')


def check_adaptive_scheduler():
    print('=== 7. AdaptiveScheduler: rolling windows + suggest_prefetch ===')
    import realesrgan.video_umrs as umrs
    from realesrgan.video_umrs import AdaptiveScheduler

    class _Clock:
        """Deterministic monotonic clock replacing umrs._now for this check."""

        def __init__(self):
            self.t = 1000.0

        def __call__(self):
            return self.t

        def advance(self, dt):
            self.t += dt

    clock = _Clock()
    real_now = umrs._now
    umrs._now = clock
    try:
        scheduler = AdaptiveScheduler()
        for _ in range(4):
            clock.advance(0.5)  # 0.5 s of work, then the completion is recorded
            scheduler.record('infer', 0.5)
        rate = scheduler.throughput('infer')
        # 4 back-to-back 0.5 s tasks: span = 3*0.5 (first->last completion) + 0.5 = 2.0 s
        assert abs(rate - 2.0) < 1e-9, rate
        rep = scheduler.report()['infer']
        assert rep['samples'] == 4, rep
        assert abs(rep['avg_seconds'] - 0.5) < 1e-9 and abs(rep['max_seconds'] - 0.5) < 1e-9, rep
        assert abs(rep['throughput'] - 2.0) < 1e-9, rep
        print(f'  OK   4x0.5s infer samples -> throughput exactly {rate:.2f} tasks/s, avg=max=0.5s')

        clock.advance(1.5)
        scheduler.record('infer', 1.5)  # one slower sample moves avg/max, rate recomputed
        rep = scheduler.report()['infer']
        assert rep['samples'] == 5, rep
        assert abs(rep['max_seconds'] - 1.5) < 1e-9, rep
        assert abs(rep['avg_seconds'] - (4 * 0.5 + 1.5) / 5) < 1e-9, rep
        assert abs(rep['throughput'] - 5 / 3.5) < 1e-9, rep
        print(f'  OK   +1.5s sample -> avg {(4 * 0.5 + 1.5) / 5:.2f}s, max 1.5s, rate {rep["throughput"]:.3f}')

        tiny = AdaptiveScheduler(window=3)  # rolling window keeps only the last 3 samples
        for _ in range(5):
            clock.advance(1.0)
            tiny.record('decode', 1.0)
        rep = tiny.report()['decode']
        assert rep['samples'] == 3, rep
        assert abs(tiny.throughput('decode') - 1.0) < 1e-9, tiny.throughput('decode')
        print('  OK   window=3: 5 recordings keep 3 samples, rate recomputed on the window (1.0/s)')

        assert scheduler.throughput('never-recorded') is None
        assert 'never-recorded' not in scheduler.report()
        print('  OK   unknown stage -> throughput None, absent from report()')
    finally:
        umrs._now = real_now

    suggest = AdaptiveScheduler.suggest_prefetch
    assert suggest(120.0, 30.0) == 4, suggest(120.0, 30.0)
    assert suggest(30.0, 120.0) == 1, 'infer faster than decode -> floor 1'
    assert suggest(1000.0, 1.0) == 8, 'absurd ratio clamps to default max_frames=8'
    assert suggest(1000.0, 1.0, max_frames=3) == 3, 'explicit max_frames cap'
    assert suggest(59.0, 30.0) == 2, 'round(1.966) -> 2'
    assert suggest(0.0, 30.0) == 1 and suggest(120.0, 0.0) == 1 and suggest(None, 30.0) == 1, \
        'non-measured rates -> conservative floor 1'
    assert suggest(120.0, 30.0, max_frames=0) == 1, 'degenerate cap clamps to 1'
    print('  OK   suggest_prefetch: 120/30 -> 4; reversed -> 1; 1000x -> cap; invalid rates -> 1')


def check_memory_ledger():
    print('=== 8. MemoryLedger: monotonic peaks, independent pools, isolated snapshots ===')
    from realesrgan.video_umrs import MemoryLedger

    ledger = MemoryLedger()
    ledger.account('decode', 100)
    ledger.account('decode', 50)
    assert ledger.current('decode') == 150 and ledger.peak('decode') == 150, ledger.snapshot()
    ledger.account('decode', -30)  # frame released
    assert ledger.current('decode') == 120 and ledger.peak('decode') == 150, 'peak must not decrease'
    ledger.account('decode', -500)  # unbalanced accounting: negative current is recorded as-is
    assert ledger.current('decode') == -380 and ledger.peak('decode') == 150, ledger.snapshot()
    ledger.account('encode', 64)
    assert ledger.current('encode') == 64 and ledger.peak('encode') == 64, 'pools are independent'
    assert ledger.current('never_used') == 0 and ledger.peak('never_used') == 0
    print('  OK   peaks monotonic (150 survives a -500 delta); decode/encode pools independent')

    snapshot = ledger.snapshot()
    assert snapshot == {'current': {'decode': -380, 'encode': 64}, 'peak': {'decode': 150, 'encode': 64}}, snapshot
    snapshot['current']['decode'] = 999
    snapshot['peak']['encode'] = 999
    snapshot['current']['injected'] = 1
    assert ledger.snapshot() == {
        'current': {
            'decode': -380,
            'encode': 64
        },
        'peak': {
            'decode': 150,
            'encode': 64
        }
    }, 'snapshot must be a copy'
    print('  OK   snapshot is an isolated copy: mutating it cannot corrupt the ledger')


def check_oom_guard():
    print('=== 9. OOMGuard: classify, adjust+retry (logged), never swallow ===')
    from realesrgan.video_umrs import OOMError, OOMGuard, is_oom_error

    assert is_oom_error(MemoryError()) is True
    assert is_oom_error(RuntimeError('CUDA out of memory on device 0')) is True
    assert is_oom_error(RuntimeError('Out of memory')) is True
    assert is_oom_error(RuntimeError('disk full')) is False
    assert is_oom_error(ValueError('out of memory')) is False, 'wrong exception type is not an OOM'
    print('  OK   is_oom_error: MemoryError and "out of memory" RuntimeError; nothing else')

    test_logger, handler = _capture_logger('umrs-test.oom')

    # success on the first try: no retries, no callback, no log lines
    guard = OOMGuard(log=test_logger)
    calls = []

    def plain_success():
        calls.append(1)
        return 'result'

    assert guard.run(plain_success) == 'result'
    assert guard.attempts_used == 1 and guard.adjustments == [], (guard.attempts_used, guard.adjustments)
    assert handler.records == [], 'no log lines without a retry'
    print('  OK   first-try success: 1 attempt, no adjustments, silent')

    # MemoryError then success: on_oom saw attempt=1, retry logged with the adjustment
    handler.records.clear()
    seen_attempts = []

    def shrink_batch(attempt):
        seen_attempts.append(attempt)
        return f'batch 8->{max(1, 8 // (2 ** attempt))}'

    state = {'n': 0}

    def oom_once():
        state['n'] += 1
        if state['n'] == 1:
            raise MemoryError('simulated host OOM')
        return 'recovered'

    guard2 = OOMGuard(max_retries=3, on_oom=shrink_batch, log=test_logger)
    assert guard2.run(oom_once) == 'recovered'
    assert seen_attempts == [1], seen_attempts
    assert guard2.attempts_used == 2 and guard2.adjustments == ['batch 8->4'], guard2.adjustments
    warnings = handler.messages(logging.WARNING)
    assert len(warnings) == 1, warnings
    for expected in ('[oom]', 'attempt 1', 'MemoryError', 'batch 8->4', 'retrying'):
        assert expected in warnings[0], f'"{expected}" missing from: {warnings[0]}'
    print(f'  OK   MemoryError -> on_oom(attempt=1) shrank to "batch 8->4", retry logged: {warnings[0]}')

    # a plain RuntimeError propagates immediately: never swallowed, never retried, never logged
    handler.records.clear()
    bomb = {'n': 0}

    def shape_bug():
        bomb['n'] += 1
        raise RuntimeError('matrix shape mismatch')

    guard3 = OOMGuard(max_retries=5, on_oom=lambda attempt: 'must never be called', log=test_logger)
    try:
        guard3.run(shape_bug)
        raise AssertionError('non-OOM RuntimeError must propagate immediately')
    except RuntimeError as exc:
        assert 'matrix shape mismatch' in str(exc) and not isinstance(exc, OOMError), exc
    assert bomb['n'] == 1, 'non-OOM error must not be retried'
    assert guard3.attempts_used == 1 and guard3.adjustments == []
    assert handler.messages(logging.WARNING) == [], 'non-OOM path must stay silent about OOM retries'
    print('  OK   plain RuntimeError propagates on attempt 1 - not retried, not logged as OOM')

    # exhausted policy: OOMError classified message with attempts, adjustments, last error
    handler.records.clear()
    seen_attempts = []

    def shrink_window(attempt):
        seen_attempts.append(attempt)
        return f'batch/{2 ** attempt}'

    def always_oom():
        raise MemoryError('host RAM exhausted')

    guard4 = OOMGuard(max_retries=2, on_oom=shrink_window, log=test_logger)
    try:
        guard4.run(always_oom)
        raise AssertionError('exhausted retry policy must raise OOMError')
    except OOMError as exc:
        message = str(exc)
        assert 'OOM' in message, message
        assert '3 attempts' in message and '1, 2, 3' in message, message
        assert 'batch/2' in message and 'batch/4' in message, message
        assert 'host RAM exhausted' in message and 'MemoryError' in message, message
        assert isinstance(exc.__cause__, MemoryError), 'OOMError must chain from the last OOM'
    assert seen_attempts == [1, 2], seen_attempts
    assert guard4.attempts_used == 3 and guard4.adjustments == ['batch/2', 'batch/4'], guard4.adjustments
    warnings = handler.messages(logging.WARNING)
    assert len(warnings) == 2, f'every retry must be logged (never silent): {warnings}'
    print('  OK   2-retry policy exhausted: OOMError lists attempts 1, 2, 3 + adjustments; 2 WARNINGs')


def check_end_to_end_smoke():
    print('=== 10. E2E smoke: producer -> bounded channel -> consumer (200 frames) ===')
    from realesrgan.video_umrs import (AdaptiveScheduler, BoundedChannel, CancellationToken, CancelledError,
                                       ChannelClosed, FrameTask, MemoryLedger)

    n_frames = 200
    token = CancellationToken()
    channel = BoundedChannel(maxsize=8, token=token)
    scheduler = AdaptiveScheduler()
    ledger = MemoryLedger()
    produced, consumed = [], []
    errors = {}

    def producer():
        try:
            for i in range(n_frames):
                frame = np.zeros((i % 4 + 1, 2, 3), dtype=np.uint8)  # 6/12/18/24 B
                scheduler.record('decode', 0.001)
                ledger.account('decode', frame.nbytes)
                channel.put(FrameTask(index=i, frame=frame, pts_seconds=i / 30.0))
                ledger.account('inflight', frame.nbytes)
                produced.append(i)
            channel.close()
        except Exception as exc:  # reported below, never expected
            errors['producer'] = exc
            channel.close()

    def consumer():
        try:
            while True:
                task = channel.get(timeout=10)
                ledger.account('inflight', -task.bytes_estimate)
                scheduler.record('infer', 0.0005)
                ledger.account('decode', -task.bytes_estimate)  # decoded payload consumed
                ledger.account('encode', task.bytes_estimate * 2)  # upscaled result staged
                consumed.append(task.index)
        except ChannelClosed:
            pass
        except Exception as exc:
            errors['consumer'] = exc

    threads = [threading.Thread(target=producer, daemon=True), threading.Thread(target=consumer, daemon=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
        assert not thread.is_alive(), 'pipeline deadlock: a stage thread did not finish'
    assert errors == {}, errors
    assert produced == list(range(n_frames)), 'producer must emit every index exactly once'
    assert consumed == list(range(n_frames)), 'no lost, duplicated or reordered frames after recovery'
    expected_encode = sum(2 * ((i % 4 + 1) * 2 * 3) for i in range(n_frames))
    assert ledger.current('decode') == 0, 'all decoded payloads released'
    assert ledger.current('inflight') == 0, 'channel fully drained'
    assert ledger.current('encode') == expected_encode, ledger.snapshot()
    assert ledger.peak('inflight') > 0, 'the ledger must have observed in-flight frames'
    assert scheduler.throughput('decode') is not None and scheduler.throughput('decode') > 0
    assert set(scheduler.report()) == {'decode', 'infer'}
    print(f'  OK   200 frames in order, no deadlock; ledger decode=0 inflight=0 encode={expected_encode} B')

    # cancel mid-stream: the consumer stops at 100 frames and cancels; the producer must
    # wake promptly and frames 0..99 survive in order (recovery boundary, no duplicates).
    token2 = CancellationToken()
    channel2 = BoundedChannel(maxsize=4, token=token2)
    got2, errors2 = [], {}

    def producer2():
        try:
            for i in range(200):
                token2.check()  # engine-style: check even outside channel waits
                channel2.put(FrameTask(index=i, frame=np.zeros((1, 1, 3), dtype=np.uint8)))
        except CancelledError:
            pass
        except Exception as exc:
            errors2['producer'] = exc
        finally:
            channel2.close()

    def consumer2():
        try:
            while len(got2) < 100:
                got2.append(channel2.get(timeout=10).index)
        except Exception as exc:
            errors2['consumer'] = exc
        finally:
            token2.cancel('consumer stopping at 100 frames')

    threads2 = [threading.Thread(target=producer2, daemon=True), threading.Thread(target=consumer2, daemon=True)]
    for thread in threads2:
        thread.start()
    for thread in threads2:
        thread.join(5)
        assert not thread.is_alive(), 'cancel must wake a byte/count-blocked producer within 5s'
    assert errors2 == {}, errors2
    assert got2 == list(range(100)), f'recovery boundary violated: {got2[:5]}...{got2[-5:]}'
    print('  OK   cancel at frame 100: producer woken, frames 0..99 exactly, no duplicates')


def main():
    checks = [
        check_module_purity, check_frame_task, check_channel_accounting_and_close, check_backpressure_count_bound,
        check_backpressure_byte_bound, check_cancellation_and_timeouts, check_cancellation_token,
        check_adaptive_scheduler, check_memory_ledger, check_oom_guard, check_end_to_end_smoke
    ]
    failed = False
    for check in checks:
        try:
            check()
        except AssertionError as error:
            print(f'  FAIL {check.__name__}: {error}')
            failed = True
        except Exception as error:  # report every other failure and exit 1 below
            print(f'  FAIL {check.__name__}: {type(error).__name__}: {error}')
            failed = True
    if failed:
        sys.exit(1)
    print('\nALL UMRS CHECKS PASSED')


if __name__ == '__main__':
    main()
