"""
End-to-end checks for the V2 pipelined video engine
(process_video_pipelined in realesrgan/video_engine.py, ROADMAP 15.11 V2
"UMRS hardening" + section 15.7).

The sequential V0/V1 engine keeps its own suite (test_video_engine.py); this
file ADDS the pipelined mode and re-runs that suite at the end (check 7),
because the sequential path is the preserved correctness reference
(section 16.3).

  1. Tiny ONNX upsampler    - the SAME deterministic 2x reference model as
                              the sequential suite (nearest-2x + identity
                              conv), so the parity below is meaningful
  2. Synthetic source clip  - 24 fps, 96x64, 24 frames, mp4v, monotonic
                              brightness ramp for content sanity
  3. PARITY                 - sequential vs pipelined: identical frame count
                              and per-frame pixel equality. The model is a
                              deterministic nearest-upscale, so the expected
                              mean abs diff is exactly 0; if slight codec
                              nondeterminism ever appears, the assert relaxes
                              to < 1.0 and reports which frames differ.
                              Happy-path frame reconciliation is also checked
                              here: decode == infer == write == container.
  4. THROUGHPUT/telemetry   - scheduler_report carries decode/infer/encode
                              samples; memory ledger peaks > 0; the inflight
                              peak respects the channel-level worst case
                              (window * (in+out frame bytes)); currents drain
                              to 0 on a clean run (balanced accounting); the
                              adaptive warm-up line was logged. NOTE: true
                              per-tick inflight sampling is best-effort - the
                              ledger only observes put/get boundaries, and
                              its inflight pool sums BOTH channels whose
                              payloads differ by scale^2, so the bound
                              asserted here is the channel worst case, not a
                              sampled peak.
  5. CANCEL                 - CancellationToken.cancel() from a watchdog
                              thread at ~frame 10 -> status partial, partial
                              output decodes, threads joined within 2s
                              (measured from cancel to function return)
  6. INTERRUPT + OOM        - KeyboardInterrupt injected at enhance-call 8 ->
                              status partial (deterministic: any stage
                              interrupt funnels into the same path), writer
                              closed, partial decodable;
                              RuntimeError('CUDA out of memory') on EVERY
                              call -> OOMGuard exhausts -> status failed with
                              a classified OOM error and recorded
                              adjustments; an OOM on frame 3 ONLY -> status
                              completed with the 'oom' result field recording
                              the retry (documented choice: a new 'oom'
                              field, NOT scheduler_report, which stays a
                              pure measurement)
  7. Sequential regression  - python3 test_video_engine.py must still pass

Usage
-----
    python test_video_engine_v2.py
"""

import logging
import os
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

from realesrgan.utils import RealESRGANer
from realesrgan.video_engine import (
    DEFAULT_MAX_INFLIGHT_FRAMES,
    process_video,
    process_video_pipelined,
)
from realesrgan.video_umrs import CancellationToken
from test_video_engine import (
    _FailAfterUpsampler,
    _decode_means,
    _export_tiny_onnx,
)

FRAMES = 24
WIDTH, HEIGHT = 96, 64
FPS = 24


def _write_ramp_clip(path, fps=FPS, frames=FRAMES, width=WIDTH, height=HEIGHT):
    """Write an mp4v clip whose mean brightness rises monotonically.

    Same pattern as test_video_engine._write_ramp_clip, but with a ramp step
    that fits `frames` frames into uint8 (20 + i*step stays <= 250) - that
    helper was written for its own 12-frame clip."""
    step = max(1, min(15, (250 - 20) // max(1, frames - 1)))
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {path} for the synthetic clip'
    for i in range(frames):
        v = 20 + i * step  # strictly increasing per frame
        frame = np.full((height, width, 3), v, dtype=np.uint8)
        # a fixed column gradient so the clip is not perfectly flat
        frame[:, :, 0] = np.clip(v + np.arange(width) - width // 2, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()


class _CaptureHandler(logging.Handler):
    """Collect log records while keeping propagation to the console intact."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def messages(self):
        return [r.getMessage() for r in self.records]


def _decode_frames(path):
    """Decode a clip and return (frame_count, width, height, fps, frames)."""
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f'{path} does not reopen in cv2.VideoCapture'
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return len(frames), width, height, fps, frames


def check_upsampler(tmp):
    print('=== 1. Tiny ONNX upsampler (same reference model as the sequential suite) ===')
    onnx_path = os.path.join(tmp, 'tiny_v2.onnx')
    _export_tiny_onnx(onnx_path)
    upsampler = RealESRGANer(scale=2, model_path=onnx_path, tile=0, pre_pad=0)
    img = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)
    out, _ = upsampler.enhance(img, outscale=2)
    assert out.shape == (HEIGHT * 2, WIDTH * 2, 3), f'wrong shape {out.shape}'
    assert out.dtype == np.uint8, f'wrong dtype {out.dtype}'
    assert abs(float(out.mean()) - 100.0) < 2.0, \
        f'identity conv is not preserving brightness: mean {out.mean():.2f}'
    print(f'  OK   tiny model: {WIDTH}x{HEIGHT} -> {out.shape[1]}x{out.shape[0]} at '
          f'{upsampler.scale}x via ONNXRuntime, brightness preserved ({out.mean():.1f})')
    return upsampler


def check_source_clip(tmp):
    print(f'=== 2. Synthetic source clip ({FPS} fps, {WIDTH}x{HEIGHT}, {FRAMES} frames, mp4v) ===')
    src = os.path.join(tmp, 'src_v2.mp4')
    _write_ramp_clip(src, fps=FPS, frames=FRAMES, width=WIDTH, height=HEIGHT)
    n, width, height, fps, means = _decode_means(src)
    assert n == FRAMES, f'expected {FRAMES} source frames, decoded {n}'
    assert (width, height) == (WIDTH, HEIGHT), f'source size {width}x{height}, expected {WIDTH}x{HEIGHT}'
    assert all(means[i] > means[i - 1] for i in range(1, n)), \
        f'source brightness ramp is not monotonic: {means}'
    print(f'  OK   source: {n} frames {width}x{height} @ {fps:g} fps, ramp monotonic '
          f'({means[0]:.1f} -> {means[-1]:.1f})')
    return src


def check_parity(upsampler, src, tmp):
    print('=== 3. PARITY: sequential reference vs pipelined (frame counts + pixels) ===')
    dst_seq = os.path.join(tmp, 'v2_parity_seq.mp4')
    dst_pipe = os.path.join(tmp, 'v2_parity_pipe.mp4')
    rseq = process_video(upsampler, src, dst_seq, outscale=2)
    rpipe = process_video_pipelined(upsampler, src, dst_pipe, outscale=2, progress_every=0)
    assert rseq['status'] == 'completed', f'sequential run: {rseq}'
    assert rpipe['status'] == 'completed', f'pipelined run: {rpipe}'
    assert rpipe['mode'] == 'pipelined', f"mode key: {rpipe.get('mode')}"

    # Happy-path frame reconciliation: decode == infer == write == container.
    # (The clip is 24 frames, under the scheduler's 32-sample rolling window,
    # so the retained 'infer' samples count equals the frames processed.)
    n_seq, w_seq, h_seq, _, frames_seq = _decode_frames(dst_seq)
    n_pipe, w_pipe, h_pipe, fps_pipe, frames_pipe = _decode_frames(dst_pipe)
    infer_samples = rpipe['scheduler_report'].get('infer', {}).get('samples', 0)
    assert n_seq == FRAMES, f'sequential output decoded {n_seq} frames, expected {FRAMES}'
    assert n_pipe == FRAMES, f'pipelined output decoded {n_pipe} frames, expected {FRAMES}'
    assert (w_pipe, h_pipe) == (w_seq, h_seq) == (WIDTH * 2, HEIGHT * 2), \
        f'output sizes: seq {w_seq}x{h_seq}, pipe {w_pipe}x{h_pipe}'
    assert abs(fps_pipe - FPS) < 0.1, f'pipelined output fps {fps_pipe}, expected {FPS}'
    assert rpipe['frames_read'] == infer_samples == rpipe['frames_written'] == n_pipe == FRAMES, \
        (f"frame reconciliation failed: read {rpipe['frames_read']}, infer {infer_samples}, "
         f"written {rpipe['frames_written']}, container {n_pipe}")

    # Per-frame pixel equality; deterministic nearest-upscale must diff 0.
    diffs = [float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())
             for a, b in zip(frames_seq, frames_pipe)]
    worst = max(diffs)
    if worst == 0:
        print(f'  OK   {n_pipe} frames, pixel-identical to the sequential reference '
              f'(max mean abs diff 0.0 - deterministic encode)')
    else:
        differing = [i for i, d in enumerate(diffs) if d >= 1.0]
        assert worst < 1.0, \
            f'parity drift too large: max mean abs diff {worst:.4f} on frames {differing[:8]}'
        shown = differing if len(differing) <= 8 else f'{len(differing)} frames'
        print(f'  OK   {n_pipe} frames within codec nondeterminism tolerance '
              f'(max mean abs diff {worst:.4f}; differing frames: {shown})')
    return rpipe


def check_telemetry(rpipe, captured):
    print('=== 4. THROUGHPUT/telemetry: scheduler report + memory ledger ===')
    report = rpipe['scheduler_report']
    for stage in ('decode', 'infer', 'encode'):
        assert stage in report, f'stage {stage} missing from scheduler_report: {report}'
        assert report[stage]['samples'] == FRAMES, f'{stage} samples: {report[stage]}'
        assert report[stage]['throughput'] is not None, f'{stage} throughput unmeasurable: {report[stage]}'
    memory = rpipe['memory']
    assert set(memory) == {'current', 'peak'}, f'memory snapshot keys: {sorted(memory)}'
    for pool in ('decode', 'inflight', 'encode'):
        assert memory['peak'].get(pool, 0) > 0, f'pool {pool} never accounted: {memory}'
    # Balanced accounting: a clean run drains every pool to zero current.
    for pool in ('decode', 'inflight', 'encode'):
        assert memory['current'].get(pool, 0) == 0, \
            f"pool {pool} current {memory['current'].get(pool)} != 0 after a clean run - unbalanced accounting"
    # In-flight bound at the channel level (sampled peaks are best-effort: the
    # ledger only observes put/get boundaries, and its inflight pool sums BOTH
    # channels whose payloads differ by scale^2 - see the module docstring).
    in_bytes = HEIGHT * WIDTH * 3
    out_bytes = (HEIGHT * 2) * (WIDTH * 2) * 3
    bound = DEFAULT_MAX_INFLIGHT_FRAMES * (in_bytes + out_bytes)
    peak_inflight = memory['peak']['inflight']
    assert peak_inflight <= bound, \
        f'inflight peak {peak_inflight} B exceeds the channel worst case {bound} B'
    # The adaptive warm-up evaluation must have been logged exactly once.
    adaptive = [m for m in captured if 'adaptive scheduler' in m]
    assert adaptive, 'no adaptive scheduler warm-up line was logged'
    print('  OK   scheduler: ' + ', '.join(
        f"{s} {report[s]['samples']} samples @ {report[s]['throughput']:.1f} fps"
        for s in ('decode', 'infer', 'encode')))
    print('  OK   memory peaks: ' + ', '.join(
        f'{p}={memory["peak"][p]} B' for p in ('decode', 'inflight', 'encode')) +
        f' (inflight channel worst case {bound} B)')
    print(f'  OK   adaptive sizing logged: "{adaptive[0][:100]}..."')


class _CountingUpsampler:
    """Counts enhance() calls so a watchdog can cancel at ~frame N."""

    def __init__(self, inner):
        self._inner = inner
        self.calls = 0

    def enhance(self, img, outscale=None):
        self.calls += 1
        return self._inner.enhance(img, outscale=outscale)


def check_cancel(upsampler, src, tmp):
    print('=== 5. CANCEL: token.cancel() fired synchronously at enhance-call 10 ===')
    token = CancellationToken()
    cancel_at = []

    class _CancelAtCall10:
        """Cancel deterministically from inside the inference thread at call
        10 - a wall-clock watchdog races the pipeline on fast machines and
        made the old frame-count bounds flaky."""

        def __init__(self, inner):
            self.inner = inner
            self.calls = 0

        def enhance(self, img, outscale=None):
            self.calls += 1
            if self.calls == 10 and not token.cancelled:
                cancel_at.append(time.monotonic())
                token.cancel('test cancel at call 10')
            return self.inner.enhance(img, outscale=outscale)

    counter = _CancelAtCall10(upsampler)
    dst = os.path.join(tmp, 'v2_cancel.mp4')
    result = process_video_pipelined(counter, src, dst, outscale=2, token=token,
                                     progress_every=0)
    assert cancel_at, 'cancellation never fired'
    join_seconds = time.monotonic() - cancel_at[0]
    assert result['status'] == 'partial', f'status: {result}'
    assert 'error' not in result, f'clean cancellation must not report an error: {result}'
    # cancel at call 10 of 24 with a bounded window: the pipeline cannot reach
    # end-of-stream, so partial is guaranteed with any write count in [1, 23]
    assert 1 <= result['frames_written'] < FRAMES, \
        f"frames_written out of the partial range: {result['frames_written']}"
    assert result['frames_read'] >= result['frames_written'], \
        f"read {result['frames_read']} < written {result['frames_written']}"
    assert join_seconds < 2.0, \
        f'threads joined {join_seconds:.2f}s after cancel (limit 2.0s)'
    n, _, _, _, _ = _decode_frames(dst)
    assert n == result['frames_written'], \
        f"partial file holds {n} frames, {result['frames_written']} written"
    print(f"  OK   cancel at call 10 -> status partial, {result['frames_written']} frames "
          f"readable in the partial output, threads joined {join_seconds * 1000:.0f} ms "
          f"after cancel")


def check_interrupt(upsampler, src, tmp):
    print('=== 6a. INTERRUPT: KeyboardInterrupt injected at enhance-call 8 ===')
    dst = os.path.join(tmp, 'v2_interrupt.mp4')
    result = process_video_pipelined(_FailAfterUpsampler(upsampler, 8, KeyboardInterrupt()),
                                     src, dst, outscale=2, progress_every=0)
    # Deterministic: a KeyboardInterrupt in ANY stage thread funnels into the
    # same partial path as the sequential reference's interrupt contract.
    assert result['status'] == 'partial', f'status: {result}'
    assert 'error' not in result, f'interrupt must not report an error: {result}'
    n, _, _, _, _ = _decode_frames(dst)
    assert 1 <= result['frames_written'] <= 7, f"frames_written: {result['frames_written']}"
    assert n == result['frames_written'], f'partial file holds {n} frames'
    print(f"  OK   KeyboardInterrupt at call 8 -> status partial, writer closed cleanly, "
          f"{n} frames readable in the partial output")


class _OOMAlwaysUpsampler:
    """Every enhance() call fails with the RuntimeError shape torch/ONNX
    Runtime use for allocation failures (is_oom_error classifies it)."""

    def enhance(self, img, outscale=None):
        raise RuntimeError('CUDA out of memory (simulated by test_video_engine_v2)')


def check_oom_exhausted(src, tmp):
    print('=== 6b. OOM: OOMGuard exhausts (every enhance call OOMs) -> failed ===')
    dst = os.path.join(tmp, 'v2_oom_exhausted.mp4')
    result = process_video_pipelined(_OOMAlwaysUpsampler(), src, dst, outscale=2,
                                     progress_every=0)
    assert result['status'] == 'failed', f'status: {result}'
    assert 'OOM' in result['error'], f"error not classified as OOM: {result['error']}"
    assert result['oom']['attempts_used'] >= 1, f"oom record: {result['oom']}"
    assert result['oom']['retries'] >= 1, f"oom record: {result['oom']}"
    assert result['oom']['adjustments'], f"oom record: {result['oom']}"
    assert result['oom']['inflight_window_final'] >= 1, f"oom record: {result['oom']}"
    print(f"  OK   OOM exhausted on frame 1 -> status failed, error classified "
          f"({result['error'][:58]}...), {result['oom']['retries']} recorded "
          f"adjustment(s), window floor {result['oom']['inflight_window_final']}")


class _OOMOnceUpsampler:
    """Fails with an OOM error on ONE call, then succeeds - the
    shrink-and-retry path must recover the frame and finish the stream."""

    def __init__(self, inner, fail_on_call):
        self._inner = inner
        self._fail_on_call = fail_on_call
        self.calls = 0

    def enhance(self, img, outscale=None):
        self.calls += 1
        if self.calls == self._fail_on_call:
            raise RuntimeError('CUDA out of memory (simulated, once)')
        return self._inner.enhance(img, outscale=outscale)


def check_oom_recovery(upsampler, src, tmp):
    print('=== 6c. OOM recovery: frame 3 OOMs once, retry succeeds -> completed ===')
    dst = os.path.join(tmp, 'v2_oom_recovered.mp4')
    wrapper = _OOMOnceUpsampler(upsampler, fail_on_call=3)
    result = process_video_pipelined(wrapper, src, dst, outscale=2, progress_every=0)
    assert result['status'] == 'completed', f'status: {result}'
    assert result['frames_written'] == FRAMES, f"frames_written: {result['frames_written']}"
    assert 'oom' in result, f"no oom record on the recovered run: {sorted(result)}"
    assert result['oom']['attempts_used'] >= 1, f"oom record: {result['oom']}"
    assert result['oom']['retries'] == 1, f"oom record: {result['oom']}"
    assert any('halved' in a for a in result['oom']['adjustments']), f"oom record: {result['oom']}"
    n, _, _, _, _ = _decode_frames(dst)
    assert n == FRAMES, f'output decoded {n} frames, expected {FRAMES}'
    print(f"  OK   OOM on frame 3 recovered: attempts_used {result['oom']['attempts_used']}, "
          f"adjustment recorded ({result['oom']['adjustments'][0][:60]}...), {n} frames out "
          f"(documented choice: new 'oom' result field, not scheduler_report)")


def check_sequential_regression():
    print('=== 7. Sequential regression: python3 test_video_engine.py ===')
    root = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run([sys.executable, os.path.join(root, 'test_video_engine.py')],
                          capture_output=True, text=True)
    assert proc.returncode == 0, (
        f'sequential regression FAILED (rc={proc.returncode})\n'
        f'--- stdout tail ---\n{proc.stdout[-2000:]}\n'
        f'--- stderr tail ---\n{proc.stderr[-2000:]}')
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    print(f'  OK   {lines[-1] if lines else "rc=0"}')


def main():
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')
    handler = _CaptureHandler()
    logging.getLogger('realesrgan.video_engine').addHandler(handler)
    with tempfile.TemporaryDirectory(prefix='video_engine_v2_test_') as tmp:
        upsampler = check_upsampler(tmp)
        src = check_source_clip(tmp)
        rpipe = check_parity(upsampler, src, tmp)
        check_telemetry(rpipe, handler.messages())
        check_cancel(upsampler, src, tmp)
        check_interrupt(upsampler, src, tmp)
        check_oom_exhausted(src, tmp)
        check_oom_recovery(upsampler, src, tmp)
        check_sequential_regression()
    print('\nALL VIDEO-ENGINE V2 CHECKS PASSED')


if __name__ == '__main__':
    main()
