"""
§15.11 V2 stress suite: long clips, constrained memory, OOM churn,
cancellation, and a negative check proving the content-order checker itself
catches corruption (ROADMAP 15.11 V2 gate: "Stress tests across long clips
and constrained memory; recovery does not silently reorder, lose, or
duplicate frames").

Everything runs on the SAME deterministic 2x reference model as the
sequential/pipelined suites (nearest-2x + identity conv, exported to ONNX
with the test_video_engine.py pattern) and on SYNTHETIC clips built with
cv2. Content ordering is checked at the CONTENT level: each frame is an
8x6-block checkerboard whose parity flips per frame, with block values 40/220
(far from any aHash threshold), so the 8x8 aHash of decoded frame i is
bit-stable across mp4v codec generations AND is the exact complement of
frame i±1's hash - a lost, duplicated, or reordered frame then flips bits at
its position, which the positional hash comparison flags.

Scenarios (all times are wall-clock, printed per scenario):

  0. Setup          - tiny ONNX upsampler + 600-frame checkerboard source;
                      the source's own aHash sequence is asserted to have the
                      consecutive-difference property that makes 1-frame
                      shifts detectable
  1. LONG CLIP      - 600 frames @ 24 fps 64x48, pipelined with
                      max_inflight_frames=8: status completed, read ==
                      written == 600 (the result dict does NOT expose the
                      infer count; 'completed' is only reported after the
                      engine's own decode == infer == write reconciliation,
                      video_engine.py: "a pipelined run must not silently
                      reorder, lose, or duplicate frames" - and the
                      scheduler_report sample counts reconcile at the
                      documented 32-sample rolling-window limit), output
                      decodes 600 frames, 8x8 aHash order matches the source
                      exactly, throughput > 100 fps, ledger currents == 0 on
                      all pools, peaks > 0. The SEQUENTIAL engine then runs
                      the same clip: identical frame count + aHash order
                      (cross-mode content parity).
  2. CONSTRAINED    - same clip, max_inflight_frames=1: completed, counts
     MEMORY           match, output decodes 600 frames, aHash order
                      identical, ledger peak inflight <= 2 * (in-frame bytes
                      + out-frame bytes) - the derivation from the actual
                      byte accounting is documented inline at the assert.
  3. OOM CHURN      - upsampler wrapper raising RuntimeError('CUDA out of
                      memory') deterministically on every 5th enhance call
                      (call index counts OOMGuard retries; a single inference
                      thread makes it exact): OOMGuard retries per call ->
                      completed, frames_written == 600, aHash order
                      identical, result['oom'] records retries ==
                      wrapper.oom_raises == the simulation-derived count,
                      attempts_used == frames + OOM'd calls (each OOM'd call
                      spends exactly one extra attempt - its retry at call
                      5k+1 never re-OOMs), adjustments all present, window
                      halved to its floor 1.
  4. CANCEL STRESS  - THREE short runs (60 frames) cancelling synchronously
                      from inside the upsampler wrapper at enhance calls 10,
                      30, 55 (the deterministic pattern of
                      test_video_engine_v2.py - a wall-clock watchdog was
                      removed there for flakiness, so no watchdogs here):
                      each -> status partial, 1 <= written < 60, partial
                      output decodes == frames_written, aHash order of the
                      partial output == the source's FIRST n frames.
  5. NEGATIVE CHECK - corruption is INJECTED and the checker must catch it:
                      the 600-frame pipelined output is re-encoded without
                      frame 300 (loss) and with frame 100 duplicated
                      (duplication) into fresh /tmp clips via cv2; the
                      positional 8x8 aHash comparison against the source
                      must FLAG the loss at exactly index 300 and the
                      duplication at exactly index 101 (and match every
                      position before the corruption). This validates the
                      checker, not the engine.

Usage
-----
    python test_video_stress.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import logging
import numpy as np
import shutil
import tempfile
import time
from test_video_engine import _export_tiny_onnx

from realesrgan.utils import RealESRGANer
from realesrgan.video_engine import process_video, process_video_pipelined
from realesrgan.video_umrs import CancellationToken

# --- scenario geometry -------------------------------------------------------

FRAMES = 600  # long clip
SHORT_FRAMES = 60  # cancel-stress clip
WIDTH, HEIGHT = 64, 48
FPS = 24.0

# Checkerboard block == one 8x8 aHash cell in source geometry (64x48 -> 8x8
# is an exact 8x6 box average). Values are far from the per-frame mean, so
# codec noise cannot flip a hash bit (margins ~90 gray levels).
BLOCK_W, BLOCK_H = 8, 6
BRIGHT, DARK = 220, 40

# AdaptiveScheduler's documented rolling window (realesrgan/video_umrs.py,
# window=32 default): with 600 frames every stage records 600 samples and
# retains exactly the last 32.
SCHEDULER_ROLLING_WINDOW = 32

CANCEL_AT_CALLS = (10, 30, 55)  # scenario 4, one run per call index
OOM_EVERY_N_CALLS = 5  # scenario 3 churn period
DROP_INDEX = 300  # scenario 5 loss injection
DUPLICATE_INDEX = 100  # scenario 5 duplication injection

THROUGHPUT_FLOOR_FPS = 100.0  # scenario 1 gate
TOTAL_BUDGET_SECONDS = 300.0  # whole-suite wall budget (5 minutes)

# --- synthetic content + content-order checker -------------------------------


def _write_checker_clip(path, frames, fps=FPS, width=WIDTH, height=HEIGHT):
    """Write an mp4v clip whose frame i is a checkerboard with parity i % 2.

    Block size 8x6 == one 8x8 aHash cell of the 64x48 source, so every aHash
    cell is a pure 40/220 block: per-frame mean sits strictly between the two
    block values (every frame has both colors) and the > mean decision is
    stable under mp4v quantization. Flipping the parity every frame makes
    consecutive hashes exact complements - the property a 1-frame
    reorder/loss/duplication detector needs."""
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {path} for the synthetic clip'
    cols, rows = width // BLOCK_W, height // BLOCK_H
    bcols = np.arange(cols).reshape(1, cols)
    brows = np.arange(rows).reshape(rows, 1)
    for i in range(frames):
        cell = np.where((bcols + brows + i) % 2 == 1, BRIGHT, DARK).astype(np.uint8)
        block = np.repeat(np.repeat(cell, BLOCK_H, axis=0), BLOCK_W, axis=1)
        frame = np.ascontiguousarray(np.stack([block] * 3, axis=2))  # equal BGR (gray)
        writer.write(frame)
    writer.release()


def _ahash(frame):
    """8x8 average hash as 8 packed bytes (INTER_AREA: 64x48 and its 2x
    upscale both resize to 8x8 with exact integer box factors)."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    return bytes(np.packbits((small > small.mean()).flatten()))


def _hash_sequence(path):
    """Decode a clip and return the list of per-frame 8x8 aHashes."""
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f'{path} does not reopen in cv2.VideoCapture'
    hashes = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        hashes.append(_ahash(frame))
    cap.release()
    return hashes


def _decode_frame_list(path):
    """Decode a clip into a list of frames (scenario 5 re-encoding)."""
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f'{path} does not reopen in cv2.VideoCapture'
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def _first_mismatch(ref_hashes, got_hashes):
    """First index where the two hash sequences differ (pairwise over the
    shorter length), else None."""
    for i in range(min(len(ref_hashes), len(got_hashes))):
        if ref_hashes[i] != got_hashes[i]:
            return i
    return None


def _assert_same_order(src_hashes, out_hashes, label):
    """The full content-order gate: same frame count AND every positional
    8x8 aHash equal to the source's."""
    assert len(out_hashes) == len(src_hashes), (f'{label}: output decodes {len(out_hashes)} frames, '
                                                f'source has {len(src_hashes)} - frame count mismatch')
    bad = _first_mismatch(src_hashes, out_hashes)
    assert bad is None, (f'{label}: CONTENT ORDER BROKEN at index {bad} - the output frame '
                         f'{bad} does not match source frame {bad} (8x8 aHash differs; '
                         f'recovery must not silently reorder, lose, or duplicate frames)')


def _reencode_frames(frames, path, width, height, fps=FPS):
    """Re-encode decoded frames into a fresh mp4v clip (scenario 5)."""
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {path} for the mutated clip'
    for frame in frames:
        writer.write(np.ascontiguousarray(frame))
    writer.release()


# --- upsampler wrappers (all hooks synchronous, deterministic by call index) --


class _CancelAtCall:
    """Cancels the run's token synchronously from inside the inference
    thread at enhance-call N, then still completes that call - the
    deterministic cancel pattern of test_video_engine_v2.py (a wall-clock
    watchdog raced the pipeline and was removed there; keep that lesson)."""

    def __init__(self, inner, token, cancel_at_call):
        self._inner = inner
        self._token = token
        self._cancel_at_call = cancel_at_call
        self.calls = 0
        self.cancel_time = None  # perf_counter anchor for the join-time bound

    def enhance(self, img, outscale=None):
        self.calls += 1
        if self.calls == self._cancel_at_call and not self._token.cancelled:
            self.cancel_time = time.perf_counter()
            self._token.cancel(f'test cancel at enhance call {self._cancel_at_call}')
        return self._inner.enhance(img, outscale=outscale)


class _OOMChurnUpsampler:
    """Raises the RuntimeError shape torch/ONNX Runtime use for allocation
    failures on every Nth enhance call, where the call index counts OOMGuard
    retries too (is_oom_error classifies 'CUDA out of memory'). The retry of
    a failed call lands on index 5k+1, never a multiple of N, so every OOM
    recovers on the first retry - a single inference thread makes the whole
    pattern exact. Raises BEFORE the inner model, so the retried frame is
    untouched and the output stays content-identical."""

    def __init__(self, inner, every_n=OOM_EVERY_N_CALLS):
        self._inner = inner
        self._every_n = every_n
        self.calls = 0
        self.oom_raises = 0

    def enhance(self, img, outscale=None):
        self.calls += 1
        if self.calls % self._every_n == 0:
            self.oom_raises += 1
            raise RuntimeError('CUDA out of memory (simulated constant churn)')
        return self._inner.enhance(img, outscale=outscale)


def _expected_oom_frames(frames, every_n=OOM_EVERY_N_CALLS):
    """Deterministic count of OOM'd frames for the churn pattern above,
    derived by simulating the single-threaded call sequence (one
    oom_guard.run per frame; a failed attempt retries at the next call
    index). Used to pin scenario 3's assertions to exact numbers."""
    call = 0
    ooms = 0
    for _ in range(frames):
        while True:
            call += 1
            if call % every_n == 0:
                ooms += 1
                continue  # OOM -> the guard retries the same frame
            break
    return ooms


# --- scenarios ---------------------------------------------------------------


def scenario_1_long_clip(upsampler, src, src_hashes, tmp):
    print(f'=== 1. LONG CLIP: {FRAMES} frames @ {FPS:g} fps {WIDTH}x{HEIGHT}, '
          f'pipelined max_inflight_frames=8 ===')
    t0 = time.perf_counter()
    dst = os.path.join(tmp, 's1_pipelined.mp4')
    result = process_video_pipelined(upsampler, src, dst, outscale=2, max_inflight_frames=8, progress_every=0)
    assert result['status'] == 'completed', f"status: {result}"
    assert result['mode'] == 'pipelined', f"mode key: {result.get('mode')}"
    assert result['frames_read'] == FRAMES == result['frames_written'], \
        f"counts: read {result['frames_read']}, written {result['frames_written']}"

    # Infer-count reconciliation. The result dict does not expose the infer
    # count, so assert what is actually guaranteed: 'completed' is only
    # reported after the engine's own read == inferred == written gate
    # (video_engine.py: a pipelined run "must not silently reorder, lose, or
    # duplicate frames"), and scheduler_report reconciles at the documented
    # rolling-window limit - every stage records one sample per frame and the
    # 32-sample deque retains exactly min(frames, 32).
    report = result['scheduler_report']
    for stage in ('decode', 'infer', 'encode'):
        assert stage in report, f'stage {stage} missing from scheduler_report: {report}'
        expected = min(FRAMES, SCHEDULER_ROLLING_WINDOW)
        assert report[stage]['samples'] == expected, \
            f"{stage} samples {report[stage]['samples']} != rolling-window {expected}"
        assert report[stage]['throughput'] is not None, \
            f'{stage} throughput unmeasurable: {report[stage]}'

    assert abs(result['fps_in'] - FPS) < 0.1 and abs(result['fps_out'] - FPS) < 0.1, \
        f"fps fields: {result['fps_in']}/{result['fps_out']}"
    assert result['encoder'] == 'mp4v', f"encoder: {result['encoder']}"
    assert result['throughput_fps'] > THROUGHPUT_FLOOR_FPS, (f"wall throughput {result['throughput_fps']:.1f} fps <= "
                                                             f"{THROUGHPUT_FLOOR_FPS:g} fps floor")

    out_hashes = _hash_sequence(dst)
    _assert_same_order(src_hashes, out_hashes, 'scenario 1 (pipelined)')

    memory = result['memory']
    for pool in ('decode', 'inflight', 'encode'):
        assert memory['peak'].get(pool, 0) > 0, f'pool {pool} never accounted: {memory}'
        assert memory['current'].get(pool,
                                     0) == 0, (f"pool {pool} current {memory['current'].get(pool)} != 0 after a clean "
                                               f'run - unbalanced ledger accounting')
    assert all(v == 0 for v in memory['current'].values()), \
        f'nonzero currents after a clean run: {memory["current"]}'
    elapsed = time.perf_counter() - t0
    print(f"  OK   pipelined: completed, read==written=={result['frames_written']} "
          f"(infer reconciled via completed-gate + {SCHEDULER_ROLLING_WINDOW}-sample "
          f"rolling window), output decodes {len(out_hashes)} frames, aHash order exact")
    print(f"  OK   throughput {result['throughput_fps']:.1f} fps (> {THROUGHPUT_FLOOR_FPS:g}), "
          f"ledger currents all 0, peaks " + ', '.join(f'{p}={memory["peak"][p]} B'
                                                       for p in ('decode', 'inflight', 'encode')))
    print(f'  OK   scenario 1a elapsed {elapsed:.2f}s')

    print('=== 1b. Cross-mode content parity: SEQUENTIAL engine on the same clip ===')
    t1 = time.perf_counter()
    dst_seq = os.path.join(tmp, 's1_sequential.mp4')
    rseq = process_video(upsampler, src, dst_seq, outscale=2, progress_every=0)
    assert rseq['status'] == 'completed', f'status: {rseq}'
    assert rseq['frames_read'] == FRAMES == rseq['frames_written'], \
        f"sequential counts: {rseq['frames_read']}/{rseq['frames_written']}"
    seq_hashes = _hash_sequence(dst_seq)
    _assert_same_order(src_hashes, seq_hashes, 'scenario 1b (sequential)')
    elapsed = time.perf_counter() - t1
    print(f"  OK   sequential: completed, {rseq['frames_written']} frames, aHash order "
          f'identical to the pipelined run and the source (cross-mode parity)')
    print(f'  OK   scenario 1b elapsed {elapsed:.2f}s')
    return dst, out_hashes


def scenario_2_constrained_memory(upsampler, src, src_hashes, tmp):
    print('=== 2. CONSTRAINED MEMORY: same clip, max_inflight_frames=1 ===')
    t0 = time.perf_counter()
    dst = os.path.join(tmp, 's2_window1.mp4')
    result = process_video_pipelined(upsampler, src, dst, outscale=2, max_inflight_frames=1, progress_every=0)
    assert result['status'] == 'completed', f'status: {result}'
    assert result['frames_read'] == FRAMES == result['frames_written'], \
        f"counts: read {result['frames_read']}, written {result['frames_written']}"
    out_hashes = _hash_sequence(dst)
    _assert_same_order(src_hashes, out_hashes, 'scenario 2 (window=1)')

    # Ledger bound at max_inflight_frames=1, derived from the actual byte
    # accounting (video_engine.py stages + video_umrs.py BoundedChannel/
    # FrameTask.bytes_estimate). FrameTask.bytes_estimate = h*w*3 for a uint8
    # BGR frame: in = 64*48*3, out = 128*96*3. Each channel's maxsize is 1, so
    # at most ONE in-frame is queued in chan_decode and ONE out-frame in
    # chan_encode. The ledger observes put/get boundaries (producers account
    # +bytes after put(), consumers -bytes after get()), so the peak can
    # exceed raw occupancy by at most one frame of accounting lag per pool:
    # decode-side, put(task k+1) needs the window slot freed by get(task k),
    # and the infer thread's account(-k) precedes its get(k+1) in program
    # order -> at most 2 in-frames unbalanced; encode-side, put(out k+1) needs
    # get(out k) by the encoder, whose account(-k) precedes its next get ->
    # at most 2 out-frames. Hence peak['inflight'] <= 2*(in + out) bytes.
    # (The adaptive scheduler may raise the window after warm-up, but growth
    # past the constructed channel maxsize=1 is capped by it, so the bound
    # holds regardless.)
    in_bytes = HEIGHT * WIDTH * 3
    out_bytes = (HEIGHT * 2) * (WIDTH * 2) * 3
    bound = 2 * (in_bytes + out_bytes)
    memory = result['memory']
    for pool in ('decode', 'inflight', 'encode'):
        assert memory['current'].get(pool,
                                     0) == 0, (f"pool {pool} current {memory['current'].get(pool)} != 0 after a clean "
                                               f'run - unbalanced ledger accounting')
        assert memory['peak'].get(pool, 0) > 0, f'pool {pool} never accounted: {memory}'
    peak_inflight = memory['peak']['inflight']
    assert peak_inflight <= bound, (f'inflight peak {peak_inflight} B exceeds the derived ledger worst case '
                                    f'{bound} B = 2 * ({in_bytes} in + {out_bytes} out) at max_inflight_frames=1')
    assert memory['peak']['decode'] <= 2 * in_bytes, (
        f"decode peak {memory['peak']['decode']} B exceeds 2 * {in_bytes} B")
    assert memory['peak']['encode'] <= 2 * out_bytes, (
        f"encode peak {memory['peak']['encode']} B exceeds 2 * {out_bytes} B")
    elapsed = time.perf_counter() - t0
    print(f"  OK   completed, read==written=={result['frames_written']}, output decodes "
          f'{len(out_hashes)} frames, aHash order exact')
    print(f'  OK   ledger peaks: inflight {peak_inflight} B <= {bound} B (derived worst '
          f'case; raw channel occupancy is {in_bytes + out_bytes} B, the slack is the '
          f'documented one-frame accounting lag per pool), decode '
          f"{memory['peak']['decode']} <= {2 * in_bytes} B, encode "
          f"{memory['peak']['encode']} <= {2 * out_bytes} B, currents all 0")
    print(f'  OK   scenario 2 elapsed {elapsed:.2f}s')


def scenario_3_oom_churn(upsampler, src, src_hashes, tmp):
    print(f'=== 3. RECOVERY UNDER CONSTANT OOM CHURN: RuntimeError("CUDA out of '
          f'memory") on every {OOM_EVERY_N_CALLS}th enhance call ===')
    t0 = time.perf_counter()
    expected_ooms = _expected_oom_frames(FRAMES)
    wrapper = _OOMChurnUpsampler(upsampler)
    dst = os.path.join(tmp, 's3_oom_churn.mp4')
    result = process_video_pipelined(wrapper, src, dst, outscale=2, max_inflight_frames=8, progress_every=0)
    assert result['status'] == 'completed', f'status: {result}'
    assert result['frames_written'] == FRAMES == result['frames_read'], \
        f"counts: read {result['frames_read']}, written {result['frames_written']}"
    out_hashes = _hash_sequence(dst)
    _assert_same_order(src_hashes, out_hashes, 'scenario 3 (OOM churn)')

    oom = result.get('oom')
    assert oom is not None, f"no 'oom' record on a churned run: {sorted(result)}"
    assert wrapper.oom_raises == expected_ooms, (
        f'wrapper raised {wrapper.oom_raises} OOMs, simulation expects {expected_ooms}')
    # The engine sums OOMGuard.attempts_used over every enhance call: one
    # attempt per clean frame, two per OOM'd frame (its retry at call 5k+1
    # never re-OOMs) -> attempts_used == frames + OOM'd calls exactly.
    assert oom['retries'] == wrapper.oom_raises, (f"retries {oom['retries']} != OOM'd calls {wrapper.oom_raises}")
    assert oom['attempts_used'] == FRAMES + wrapper.oom_raises, (
        f"attempts_used {oom['attempts_used']} != {FRAMES} + {wrapper.oom_raises} "
        f'(one extra attempt per recovered OOM)')
    assert oom['adjustments'], f'no adjustments recorded: {oom}'
    assert len(oom['adjustments']) == oom['retries'], \
        f'adjustments {len(oom["adjustments"])} != retries {oom["retries"]}'
    assert all('halved' in a for a in oom['adjustments']), \
        f'adjustments are not the documented window halvings: {oom["adjustments"][:3]}'
    # 149 churns halve the window 8 -> 4 -> 2 -> 1; the floor is 1 and OOM
    # shrinkage is never re-grown by the adaptive scheduler (video_engine.py).
    assert oom['inflight_window_final'] == 1, \
        f'window did not reach its floor: {oom["inflight_window_final"]}'

    memory = result['memory']
    assert all(v == 0 for v in memory['current'].values()), \
        f'nonzero currents after a fully recovered run: {memory["current"]}'
    for pool in ('decode', 'inflight', 'encode'):
        assert memory['peak'].get(pool, 0) > 0, f'pool {pool} never accounted: {memory}'
    elapsed = time.perf_counter() - t0
    print(f"  OK   completed with {wrapper.oom_raises} OOM'd frames recovered: "
          f"attempts_used {oom['attempts_used']} == {FRAMES} + {wrapper.oom_raises}, "
          f"retries {oom['retries']}, {len(oom['adjustments'])} halving adjustments "
          f'recorded (never silent), window floor {oom["inflight_window_final"]}')
    print(f"  OK   output decodes {len(out_hashes)} frames, aHash order exact, ledger "
          f'currents all 0')
    print(f'  OK   scenario 3 elapsed {elapsed:.2f}s')


def scenario_4_cancel_stress(upsampler, short_src, short_hashes, tmp):
    print(f'=== 4. CANCEL STRESS: THREE runs of {SHORT_FRAMES} frames, synchronous '
          f'in-wrapper cancel at calls {list(CANCEL_AT_CALLS)} ===')
    t0 = time.perf_counter()
    for cancel_at in CANCEL_AT_CALLS:
        token = CancellationToken()
        wrapper = _CancelAtCall(upsampler, token, cancel_at)
        dst = os.path.join(tmp, f's4_cancel_at_{cancel_at}.mp4')
        result = process_video_pipelined(wrapper, short_src, dst, outscale=2, progress_every=0, token=token)
        assert wrapper.cancel_time is not None, \
            f'cancel at call {cancel_at} never fired (calls made: {wrapper.calls})'
        assert result['status'] == 'partial', f'cancel at {cancel_at}: {result}'
        assert 'error' not in result, \
            f'clean cancellation must not report an error: {result}'
        written = result['frames_written']
        # Cancel at call N < SHORT_FRAMES: the pipeline cannot reach
        # end-of-stream, so partial is guaranteed; the writer closed cleanly,
        # and the bounded encode channel guarantees at least one frame was
        # written before the encode thread observes the token.
        assert 1 <= written < SHORT_FRAMES, \
            f'cancel at {cancel_at}: frames_written {written} out of the partial range'
        assert result['frames_read'] >= written, \
            f'cancel at {cancel_at}: read {result["frames_read"]} < written {written}'
        join_seconds = time.perf_counter() - wrapper.cancel_time
        assert join_seconds < 5.0, (f'cancel at {cancel_at}: threads joined {join_seconds:.2f}s after the '
                                    f'synchronous cancel (limit 5.0s - cooperative cancel must be prompt)')
        partial_hashes = _hash_sequence(dst)
        assert len(partial_hashes) == written, (
            f'cancel at {cancel_at}: partial file holds {len(partial_hashes)} frames, '
            f'{written} written')
        # No reorder/loss/duplication INSIDE the partial: it must equal the
        # source's FIRST n frames, position for position.
        prefix_bad = _first_mismatch(short_hashes[:written], partial_hashes)
        assert prefix_bad is None, (f'cancel at {cancel_at}: partial output diverges from the source prefix '
                                    f'at index {prefix_bad}')
        print(f'  OK   cancel at call {cancel_at:>2} -> status partial, '
              f'{written:>2}/{SHORT_FRAMES} frames written, partial decodes exactly '
              f'{len(partial_hashes)} frames, prefix aHash order exact, joined '
              f'{join_seconds * 1000:.0f} ms after cancel')
    elapsed = time.perf_counter() - t0
    print(f'  OK   scenario 4 elapsed {elapsed:.2f}s')


def scenario_5_negative_check(src_hashes, pipe_hashes, pipe_out_path, tmp):
    print('=== 5. DUPLICATE/LOSS NEGATIVE CHECK: the checker must FLAG injected '
          'corruption ===')
    t0 = time.perf_counter()
    # Control: the uncorrupted pipelined output is clean (scenario 1 asserted
    # it; restate as the checker's specificity baseline).
    assert _first_mismatch(src_hashes, pipe_hashes) is None and \
        len(pipe_hashes) == len(src_hashes), \
        'control failed: the uncorrupted comparison must be clean'
    frames = _decode_frame_list(pipe_out_path)
    assert len(frames) == FRAMES, \
        f'pipelined output holds {len(frames)} frames, expected {FRAMES}'

    # LOSS: re-encode without frame 300, compare positions against the source.
    dropped = frames[:DROP_INDEX] + frames[DROP_INDEX + 1:]
    drop_path = os.path.join(tmp, 's5_frame300_dropped.mp4')
    _reencode_frames(dropped, drop_path, WIDTH * 2, HEIGHT * 2)
    drop_hashes = _hash_sequence(drop_path)
    assert len(drop_hashes) == FRAMES - 1, \
        f'dropped clip holds {len(drop_hashes)} frames, expected {FRAMES - 1}'
    flagged = _first_mismatch(src_hashes, drop_hashes)
    assert flagged == DROP_INDEX, (f'checker did NOT flag the loss at index {DROP_INDEX} '
                                   f'(first mismatch: {flagged}) - the harness would miss a lost frame')
    before = _first_mismatch(src_hashes[:DROP_INDEX], drop_hashes[:DROP_INDEX])
    assert before is None, f'unexpected mismatch at {before} before the dropped frame'
    mismatched = sum(1 for i in range(len(drop_hashes)) if src_hashes[i] != drop_hashes[i])
    assert mismatched == FRAMES - 1 - DROP_INDEX, (
        f'{mismatched} positions flagged, expected {FRAMES - 1 - DROP_INDEX} '
        f'(every shifted position must mismatch because consecutive source '
        f'hashes are complements)')
    print(f'  OK   LOSS injected (frame {DROP_INDEX} dropped): checker flags exactly '
          f'index {flagged}, all {DROP_INDEX} preceding positions still match, '
          f'{mismatched} shifted positions flagged')

    # DUPLICATION: re-encode with frame 100 present twice.
    duplicated = frames[:DUPLICATE_INDEX + 1] + [frames[DUPLICATE_INDEX]] + \
        frames[DUPLICATE_INDEX + 1:]
    dup_path = os.path.join(tmp, 's5_frame100_duplicated.mp4')
    _reencode_frames(duplicated, dup_path, WIDTH * 2, HEIGHT * 2)
    dup_hashes = _hash_sequence(dup_path)
    assert len(dup_hashes) == FRAMES + 1, \
        f'duplicated clip holds {len(dup_hashes)} frames, expected {FRAMES + 1}'
    flagged_dup = _first_mismatch(src_hashes, dup_hashes)
    assert flagged_dup == DUPLICATE_INDEX + 1, (
        f'checker did NOT flag the duplication at index {DUPLICATE_INDEX + 1} '
        f'(first mismatch: {flagged_dup}) - the harness would miss a duplicated frame')
    print(f'  OK   DUPLICATION injected (frame {DUPLICATE_INDEX} twice): checker flags '
          f'exactly index {flagged_dup}')
    elapsed = time.perf_counter() - t0
    print(f'  OK   scenario 5 elapsed {elapsed:.2f}s '
          f'(validates the checker, not the engine - the corrupted clips came '
          f'from re-encoding the engine output with cv2)')


# --- driver -------------------------------------------------------------------


def main():
    # The engine logs a WARNING per OOM retry (149 in scenario 3) and INFO
    # progress lines; keep the stress report readable without muting errors.
    logging.basicConfig(level=logging.ERROR)

    suite_started = time.perf_counter()
    tmp = tempfile.mkdtemp(prefix='video_stress_')
    try:
        print('=== 0. Setup: tiny ONNX upsampler + checkerboard sources ===')
        onnx_path = os.path.join(tmp, 'tiny_stress.onnx')
        _export_tiny_onnx(onnx_path)
        upsampler = RealESRGANer(scale=2, model_path=onnx_path, tile=0, pre_pad=0)
        img = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)
        out, _ = upsampler.enhance(img, outscale=2)
        assert out.shape == (HEIGHT * 2, WIDTH * 2, 3), f'wrong shape {out.shape}'
        assert out.dtype == np.uint8, f'wrong dtype {out.dtype}'
        print(f'  OK   tiny model: {WIDTH}x{HEIGHT} -> {out.shape[1]}x{out.shape[0]} '
              f'at {upsampler.scale}x via ONNXRuntime')

        src = os.path.join(tmp, 'stress_src_600.mp4')
        _write_checker_clip(src, FRAMES)
        src_hashes = _hash_sequence(src)
        assert len(src_hashes) == FRAMES, \
            f'source decodes {len(src_hashes)} frames, expected {FRAMES}'
        # Checker precondition: consecutive hashes must DIFFER (parity flip).
        # A 1-frame loss/duplication shifts every later position by one and
        # is only detectable when neighbors are not hash-identical.
        neighbors = [src_hashes[i] != src_hashes[i - 1] for i in range(1, FRAMES)]
        assert all(neighbors), \
            'source hash sequence loses the consecutive-difference property - ' \
            'the content-order checker would miss 1-frame shifts'
        short_src = os.path.join(tmp, 'stress_src_60.mp4')
        _write_checker_clip(short_src, SHORT_FRAMES)
        short_hashes = _hash_sequence(short_src)
        assert len(short_hashes) == SHORT_FRAMES, \
            f'short source decodes {len(short_hashes)} frames, expected {SHORT_FRAMES}'
        print(f'  OK   sources: {FRAMES}-frame and {SHORT_FRAMES}-frame mp4v clips, '
              f'per-frame parity-flip checkerboard, aHash sequence has the '
              f'consecutive-difference property')

        pipe_out_path, pipe_hashes = scenario_1_long_clip(upsampler, src, src_hashes, tmp)
        scenario_2_constrained_memory(upsampler, src, src_hashes, tmp)
        scenario_3_oom_churn(upsampler, src, src_hashes, tmp)
        scenario_4_cancel_stress(upsampler, short_src, short_hashes, tmp)
        scenario_5_negative_check(src_hashes, pipe_hashes, pipe_out_path, tmp)

        total = time.perf_counter() - suite_started
        assert total < TOTAL_BUDGET_SECONDS, (
            f'total suite wall {total:.1f}s exceeds the {TOTAL_BUDGET_SECONDS:g}s budget')
        print(f'\nTiming budget: total wall {total:.2f}s < {TOTAL_BUDGET_SECONDS:g}s '
              f'budget (per-scenario elapsed printed above)')
        print('\nALL VIDEO STRESS CHECKS PASSED')
    finally:
        # All clips (sources, outputs, mutated negatives) live under this
        # temp root and every assert has run by now - nothing is needed after
        # the suite, so remove everything.
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    try:
        main()
    except AssertionError as exc:
        print(f'\nFAIL: {exc}')
        sys.exit(1)
