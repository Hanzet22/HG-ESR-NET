"""
Unit checks for the section 15.9 metric functions (realesrgan/video_metrics.py).

Plain-script style (like test_video_engine.py): numbered checks, OK lines,
nonzero exit on any failure, PASS banner at the end.

  1. PSNR                    - identical frames -> the 100.0 cap; a known
                               deterministic noise pattern -> the exact
                               expected dB value; more noise -> lower PSNR
  2. SSIM                    - identical -> exactly 1.0; shifted -> < 1.0;
                               symmetric; flat frames -> 1.0
  3. Temporal proxies        - constant video -> ~0, ramp video -> > 0;
                               motion_intensity is the SAME definition as
                               temporal_stability (cross-check by value)
  4. benchmark_clip          - aligned streams, mismatched frame counts
                               (reported, not averaged), geometry mismatch
                               (refused / resampled-and-recorded)

Usage
-----
    python test_video_metrics.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np

from realesrgan.video_metrics import (PSNR_CAP, benchmark_clip, motion_intensity, psnr_frames, ssim_frames,
                                      temporal_stability)


def _frame(value, h=32, w=48):
    """A constant uint8 BGR test frame."""
    return np.full((h, w, 3), value, dtype=np.uint8)


def _gradient(h=32, w=48):
    """A deterministic horizontal-gradient uint8 frame (non-flat content)."""
    return np.tile(((np.arange(w) * 5) % 256).astype(np.uint8), (h, 1))


def check_psnr():
    print('=== 1. PSNR (psnr_frames) ===')
    ref = _frame(100)

    identical = psnr_frames(ref, ref.copy())
    assert identical == PSNR_CAP == 100.0, \
        f'identical frames must return the {PSNR_CAP} cap, got {identical}'
    print(f'  OK   identical frames -> {identical} (cap documented in the docstring, '
          'not +inf, so aggregates stay finite)')

    # known deterministic "noise": +10 on even columns, -10 on odd ones.
    # uint8, values stay in range, MSE is exactly 100.
    test = ref.copy()
    test[:, ::2, :] += 10
    test[:, 1::2, :] -= 10
    expected = 10.0 * math.log10(255.0**2 / 100.0)
    got = psnr_frames(ref, test)
    assert abs(got - expected) < 1e-6, \
        f'PSNR of the known pattern should be {expected:.6f} dB (MSE 100), got {got:.6f}'
    print(f'  OK   known noise (exact MSE 100) -> {got:.6f} dB, matches '
          f'10*log10(65025/100) = {expected:.6f} dB')

    noisy5 = psnr_frames(ref, np.clip(ref.astype(np.int16) + 5, 0, 255).astype(np.uint8))
    noisy20 = psnr_frames(ref, np.clip(ref.astype(np.int16) + 20, 0, 255).astype(np.uint8))
    assert noisy5 > noisy20, \
        f'more noise must lower PSNR: ±5 -> {noisy5:.2f}, ±20 -> {noisy20:.2f}'
    print(f'  OK   monotonic: constant ±5 noise -> {noisy5:.2f} dB > '
          f'constant ±20 noise -> {noisy20:.2f} dB')

    try:
        psnr_frames(_frame(1, 32, 48), _frame(1, 24, 36))
    except ValueError as e:
        assert 'aligned' in str(e), f'unexpected message: {e}'
        print(f'  OK   mismatched geometry refused with ValueError: {str(e)[:72]}...')
    else:
        sys.exit('FAIL - psnr_frames accepted different geometries')


def check_ssim():
    print('=== 2. SSIM (ssim_frames) ===')
    base = np.stack([_gradient(), np.roll(_gradient(), 4, axis=0), _gradient()], axis=2)

    identical = ssim_frames(base, base.copy())
    assert identical == 1.0, f'identical frames must give exactly 1.0, got {identical!r}'
    print(f'  OK   identical frames -> {identical} (exact: numerator == denominator)')

    flat = _frame(90)
    assert ssim_frames(flat, flat.copy()) == 1.0, 'flat identical frames must be 1.0'
    print('  OK   flat identical frames -> 1.0 (zero-variance degenerate case)')

    shifted = np.roll(base, 3, axis=1)
    value = ssim_frames(base, shifted)
    assert value < 1.0, f'shifted frame must score below 1.0, got {value}'
    print(f'  OK   horizontally shifted frame -> {value:.6f} (< 1.0)')

    swapped = ssim_frames(shifted, base)
    assert abs(swapped - value) < 1e-9, \
        f'SSIM must be symmetric: {value:.9f} vs {swapped:.9f}'
    print(f'  OK   symmetric: ssim(a, b) == ssim(b, a) ({swapped:.6f})')

    worse = np.roll(base, 8, axis=1)
    assert ssim_frames(base, worse) < value, \
        'a larger shift must not score higher'
    print(f'  OK   3-px shift {value:.4f} < 8-px shift {ssim_frames(base, worse):.4f} '
          '(monotone in the perturbation)')


def check_temporal():
    print('=== 3. Temporal proxies (temporal_stability / motion_intensity) ===')
    constant = [_frame(70) for _ in range(8)]
    value_const = temporal_stability(constant)
    assert value_const < 1e-9, f'constant video must be ~0 MAD, got {value_const}'
    print(f'  OK   constant video -> {value_const} (no consecutive-frame change)')

    ramp = [np.full((32, 48, 3), 10 * i, dtype=np.uint8) for i in range(10)]
    value_ramp = temporal_stability(ramp)
    assert value_ramp > 0.0, f'ramp video must have MAD > 0, got {value_ramp}'
    # every pixel moves +10 per step -> the mean abs diff is exactly 10
    assert abs(value_ramp - 10.0) < 1e-6, \
        f'uniform +10 ramp should give MAD 10.0, got {value_ramp}'
    print(f'  OK   uniform +10/frame ramp -> {value_ramp:.4f} (> 0; exactly 10 as '
          'the per-pixel math predicts)')

    cross = motion_intensity(ramp)
    assert cross == value_ramp, \
        'motion_intensity and temporal_stability must be the same definition ' \
        f'({cross} vs {value_ramp})'
    assert motion_intensity(constant) == temporal_stability(constant)
    print(f'  OK   motion_intensity(frames) == temporal_stability(frames) '
          f'({cross:.4f}) - same measure, different stream semantics')

    single = temporal_stability([_frame(1)])
    assert single == 0.0, f'single frame must yield the neutral 0.0, got {single}'
    print('  OK   single frame -> 0.0 (neutral identity, documented as "no '
          'evidence", not "stable")')

    try:
        temporal_stability([_frame(1, 32, 48), _frame(1, 24, 36)])
    except ValueError as e:
        assert 'shape' in str(e), f'unexpected message: {e}'
        print(f'  OK   inconsistent stream shapes refused: {str(e)[:60]}...')
    else:
        sys.exit('FAIL - temporal_stability accepted inconsistent shapes')


def check_benchmark_clip():
    print('=== 4. benchmark_clip (assembly + honest alignment) ===')

    frames = [_frame(60 + 2 * i) for i in range(6)]
    result = benchmark_clip(iter(frames), iter([f.copy() for f in frames]))
    assert result['frames_ref'] == result['frames_test'] == result['frames_compared'] == 6
    assert result['frame_count_match'] is True
    assert result['psnr_mean'] == 100.0 and result['psnr_min'] == 100.0
    assert result['ssim_mean'] == 1.0 and result['ssim_min'] == 1.0
    assert len(result['psnr_per_frame']) == len(result['ssim_per_frame']) == 6
    print('  OK   6 aligned identical pairs -> PSNR 100.0 / SSIM 1.0, 6 per-frame '
          'entries, mean == min')

    # frame-count mismatch: 5 ref vs 7 test - reported, never averaged away
    ref5 = [_frame(60 + 2 * i) for i in range(5)]
    test7 = [_frame(60 + 2 * i) for i in range(7)]
    mismatch = benchmark_clip(iter(ref5), iter(test7))
    assert mismatch['frames_ref'] == 5 and mismatch['frames_test'] == 7
    assert mismatch['frames_compared'] == 5 and mismatch['frame_count_match'] is False
    assert len(mismatch['psnr_per_frame']) == 5
    print('  OK   5-vs-7 streams -> frames_ref=5 frames_test=7 frames_compared=5, '
          'frame_count_match=False (mismatch is a reported metric, section 15.9)')

    # geometry mismatch refused without resample_ref
    small = [_frame(50, 24, 36) for _ in range(4)]
    try:
        benchmark_clip(iter(small), iter(frames[:4]))
    except ValueError as e:
        assert 'geometry' in str(e) and 'resample_ref' in str(e), f'unexpected message: {e}'
        print(f'  OK   geometry mismatch refused: {str(e)[:58]}...')
    else:
        sys.exit('FAIL - benchmark_clip silently compared different geometries')

    # geometry mismatch with resample_ref: works and is recorded
    resampled = benchmark_clip(iter(small), iter(frames[:4]), resample_ref=True)
    assert resampled['frames_compared'] == 4 and resampled['ref_resampled'] is True
    assert resampled['ref_size'] == (24, 36) and resampled['test_size'] == (32, 48)
    assert 0.0 < resampled['ssim_mean'] <= 1.0
    print(f"  OK   resample_ref=True -> ref 24x36 resized to 32x48, recorded "
          f"(ref_resampled=True, ssim_mean {resampled['ssim_mean']:.4f})")

    # proxies wired to the right streams: identical streams -> stability == motion
    moving = [np.full((16, 16, 3), 30 + 5 * i, dtype=np.uint8) for i in range(6)]
    streams = benchmark_clip(iter(moving), iter([f.copy() for f in moving]))
    assert abs(streams['temporal_stability'] - streams['motion_intensity']) < 1e-9, \
        'for identical ref/test streams both proxies must agree (same definition)'
    assert streams['temporal_stability'] > 0.0
    print(f"  OK   proxies: temporal_stability {streams['temporal_stability']:.4f} == "
          f"motion_intensity {streams['motion_intensity']:.4f} on identical streams")

    # empty aggregates are None, never a fabricated 0
    empty = benchmark_clip(iter(ref5), iter(test7))
    del empty  # covered above; explicit None check on a zero-pair case:
    zero = benchmark_clip(iter([]), iter([]))
    assert zero['frames_compared'] == 0 and zero['psnr_mean'] is None
    assert zero['ssim_min'] is None and zero['frame_count_match'] is True
    print('  OK   zero-pair input -> aggregates None (no fabricated numbers)')


def main():
    check_psnr()
    check_ssim()
    check_temporal()
    check_benchmark_clip()
    print('\nALL VIDEO-METRIC CHECKS PASSED')


if __name__ == '__main__':
    main()
