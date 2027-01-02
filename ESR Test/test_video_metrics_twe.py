"""
Unit checks for the V4 measurement gate (realesrgan/video_metrics.py):
input-anchored temporal warping error (TWE) with scene-cut-aware
aggregation, and the segmented MAD pair.

Plain-script style (like test_video_metrics.py): numbered checks, OK lines,
nonzero exit on any failure, PASS banner at the end.

  1. TWE, static clip       - identical frames -> exactly 0 (warping a
                              static frame to itself is identity); one
                              segment, no cuts
  2. TWE, moving square     - > 0 but bounded; per-frame values finite;
                              TWE < raw consecutive MAD (the warp really
                              compensates motion - pins the remap
                              direction); flow_fn plumbing (zero flow ->
                              identity warp -> TWE == raw MAD; wrong flow
                              shape refused)
  3. TWE, scene cut         - hard cut at pair 8 detected, EXCLUDED from
                              twe_mean, segments cover [0..7] and [9..]
                              separately (15.9: never aggregate across
                              cuts)
  4. Anti-gaming proof      - a gaussian-blurred copy of the moving-square
                              clip has LOWER temporal_stability (MAD pair)
                              but the SAME twe_mean within +-5% - smoothing
                              cannot game TWE
  5. Segmented MAD pair     - no-cut stream: bit-identical to
                              temporal_stability; cut stream: per-segment
                              values differ from the global mean, cut pair
                              excluded everywhere

The moving-square clip construction (see _moving_square_clip) is
deliberate: integer motion makes Farneback's flow exact, a checker
texture is the high-frequency content whose MAD collapses under blur, and
a per-frame constant brightness drift is a real change motion
compensation cannot explain - which blur cannot hide either, because a
Gaussian commutes with adding a constant. Every ingredient is there for a
stated reason; none is tuned to hide anything.

Usage
-----
    python test_video_metrics_twe.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from realesrgan.video_metrics import (motion_intensity, segmented_temporal_stability, temporal_stability,
                                      temporal_warping_error)
from realesrgan.video_vfi import SceneCutDetector

BLUR_SIGMA = 1.2


def _static_clip(n=6, h=48, w=96):
    """Content-rich clip whose frames are all IDENTICAL: a horizontal
    luminance gradient plus a bright block, every frame the same array."""
    base = np.tile(((np.arange(w) * 4) % 256).astype(np.uint8), (h, 1))
    base = np.stack([base] * 3, axis=2)
    base[16:32, 40:56] = 220
    return [base.copy() for _ in range(n)]


def _moving_square_clip(n=12, h=48, w=96):
    """The anti-gaming clip: a checker-textured square moving exactly
    2 px/frame on a static background, with a +3/frame global brightness
    drift (the video-15.5.3 "exposure wobble" a real pipeline sees).

    - integer motion: Farneback recovers the flow EXACTLY (pinned by
      check 2's TWE < raw-MAD assertion), so the warp is exact and TWE
      isolates what motion compensation cannot explain - the drift. That
      makes twe_mean > 0 for a reason, not by noise.
    - checker texture (4 px cells, 10/200): high-frequency content whose
      consecutive-frame difference - the quantity the MAD pair rewards
      smoothing on - collapses under Gaussian blur. This is the gaming
      vector the check exploits.
    - drift: a CONSTANT added to every pixel each frame. A Gaussian
      commutes with adding a constant, so blur cannot hide the drift:
      TWE invariance is structural, not a tuned coincidence.
    """
    yy, xx = np.mgrid[0:28, 0:28]
    pattern = np.where(((yy // 4 + xx // 4) % 2) == 0, 200, 10).astype(np.uint8)
    frames = []
    for t in range(n):
        img = np.full((h, w, 3), 40 + 3 * t, dtype=np.uint8)
        xs = 8 + 2 * t
        img[10:38, xs:xs + 28] = np.clip(pattern.astype(np.int16) + 3 * t, 0, 255).astype(np.uint8)[..., None]
        frames.append(img)
    return frames


def _blur(frames, sigma=BLUR_SIGMA):
    """The "over-smoothing pipeline output": a gaussian-blurred copy."""
    return [cv2.GaussianBlur(f, (0, 0), sigma) for f in frames]


def _scene_cut_clip():
    """14 frames with one hard cut between frames 8 and 9 (cut PAIR index
    8): frames 0..8 are the moving checker square on a dark background,
    frames 9..13 a bright uniform square on a light background moving
    4 px/frame with its own drift - unrelated scenes by construction."""
    scene_a = []
    yy, xx = np.mgrid[0:28, 0:28]
    pattern = np.where(((yy // 4 + xx // 4) % 2) == 0, 200, 10).astype(np.uint8)
    for t in range(9):
        img = np.full((48, 96, 3), 40, dtype=np.uint8)
        xs = 8 + 2 * t
        img[10:38, xs:xs + 28] = pattern[..., None]
        scene_a.append(img)
    scene_b = []
    for t in range(5):
        img = np.full((48, 96, 3), 120 + 6 * t, dtype=np.uint8)
        xs = 60 - 4 * t
        img[10:34, xs - 24:xs] = 200 + 6 * t
        scene_b.append(img.astype(np.uint8))
    return scene_a + scene_b


def check_twe_static():
    print('=== 1. TWE on a static clip (temporal_warping_error) ===')
    frames = _static_clip()
    result = temporal_warping_error(frames)

    assert result['twe_mean'] == 0.0 and result['max_twe'] == 0.0, \
        f'static clip must give TWE exactly 0, got {result["twe_mean"]}'
    assert result['twe_per_frame'] == [0.0] * (len(frames) - 1), \
        'every per-pair TWE must be exactly 0 on identical frames'
    print('  OK   identical frames -> twe_mean exactly 0.0 (warping a static '
          'frame to itself is identity: zero flow + integer-grid remap)')

    assert result['scene_cuts'] == [], 'no cuts in a static clip'
    assert result['segments'] == [{'start': 0, 'end': len(frames) - 2,
                                   'twe_mean': 0.0}], \
        f'unexpected segments: {result["segments"]}'
    assert result['pairs_total'] == len(frames) - 1
    assert result['pairs_used'] == len(frames) - 1
    assert result['pairs_cut_excluded'] == 0
    print(f"  OK   no cuts, one segment covering pairs [0..{len(frames) - 2}], "
          'pair counts reported')

    single = temporal_warping_error([frames[0]])
    assert single['twe_mean'] is None and single['twe_per_frame'] == [] \
        and single['segments'] == [], \
        'a single frame has no pairs - aggregates must be None, not 0'
    print('  OK   single frame -> twe_mean None (no evidence is not a '
          'fabricated perfect score)')


def check_twe_moving_square():
    print('=== 2. TWE on the moving-square clip ===')
    frames = _moving_square_clip()
    result = temporal_warping_error(frames)

    twe_mean = result['twe_mean']
    assert 0.0 < twe_mean < 8.0, \
        f'TWE must be > 0 but bounded in 0-255 units, got {twe_mean}'
    print(f'  OK   twe_mean = {twe_mean:.4f} (> 0, bounded: the +3/frame '
          'brightness drift is the change motion compensation cannot explain)')

    per_frame = result['twe_per_frame']
    assert len(per_frame) == len(frames) - 1, \
        f'one TWE entry per consecutive pair, got {len(per_frame)}'
    assert all(np.isfinite(per_frame)), 'per-frame TWE must be finite'
    assert result['flow_magnitude_mean'] > 0.0 and \
        np.isfinite(result['flow_magnitude_per_frame']).all(), \
        'mean flow magnitude must be reported WITH TWE, never one alone'
    print(f"  OK   {len(per_frame)} finite per-frame entries; flow "
          f"magnitude companion = {result['flow_magnitude_mean']:.4f} px")

    raw_mad = temporal_stability(frames)
    assert twe_mean < raw_mad, \
        f'motion-compensated TWE ({twe_mean:.4f}) must be below the raw ' \
        f'consecutive MAD ({raw_mad:.4f}) - proves the warp aligns O_(t+1) ' \
        'onto O_t (remap direction pinned)'
    print(f'  OK   TWE {twe_mean:.4f} < raw MAD {raw_mad:.4f} - the flow '
          'warp compensates the 2 px/frame motion (direction check)')

    # flow_fn plumbing: a zero-flow estimator is the identity warp, so TWE
    # must collapse to the raw consecutive MAD (nothing compensated).
    def zero_flow(_gray_prev, _gray_next):
        return np.zeros((48, 96, 2), dtype=np.float32)

    zero = temporal_warping_error(frames, flow_fn=zero_flow)
    assert abs(zero['twe_mean'] - raw_mad) < 1e-6, \
        f'zero flow -> identity warp -> TWE == raw MAD, got {zero["twe_mean"]} ' \
        f'vs {raw_mad}'
    print(f"  OK   flow_fn=zero -> TWE {zero['twe_mean']:.4f} == raw MAD "
          '(identity warp; the flow contract is honored)')

    def bad_shape(_a, _b):
        return np.zeros((4, 4, 2), dtype=np.float32)

    try:
        temporal_warping_error(frames, flow_fn=bad_shape)
    except ValueError as e:
        assert 'flow_fn' in str(e), f'unexpected message: {e}'
        print(f'  OK   wrong flow shape refused with ValueError: '
              f'{str(e)[:58]}...')
    else:
        sys.exit('FAIL - temporal_warping_error accepted a mis-shaped flow')


def check_twe_scene_cut():
    print('=== 3. TWE across a hard scene cut (exclusion + segments) ===')
    frames = _scene_cut_clip()
    detector = SceneCutDetector()  # default threshold 28.0
    score = detector.score(frames[8], frames[9])
    assert score >= 28.0, \
        f'the cut pair (8, 9) must score >= 28 on the 64x36 gray MAD, got {score}'
    assert detector.score(frames[7], frames[8]) < 28.0, \
        'the pair before the cut must not be flagged'
    assert detector.score(frames[9], frames[10]) < 28.0, \
        'the pair after the cut must not be flagged'
    print(f'  OK   hard cut detected: pair 8 scores {score:.1f} (>= 28.0); '
          f'neighbors {detector.score(frames[7], frames[8]):.1f} / '
          f"{detector.score(frames[9], frames[10]):.1f} stay below")

    result = temporal_warping_error(frames)
    assert result['scene_cuts'] == [8], \
        f'cut pair index 8 expected, got {result["scene_cuts"]}'
    assert result['pairs_total'] == 13 and result['pairs_cut_excluded'] == 1 \
        and result['pairs_used'] == 12, \
        f'unexpected pair counts: {result}'
    print('  OK   scene_cuts == [8]; 13 pairs total, 1 excluded, 12 used '
          '(cuts are counts, never silently dropped)')

    per_frame = result['twe_per_frame']
    recomputed = float(np.mean([v for t, v in enumerate(per_frame) if t != 8]))
    assert abs(result['twe_mean'] - recomputed) < 1e-9, \
        f'twe_mean must exclude the cut pair: {result["twe_mean"]} vs {recomputed}'
    assert per_frame[8] > result['max_twe'] * 5.0, \
        f'the cut-pair error ({per_frame[8]:.1f}) dwarfs in-segment error ' \
        f"(max_twe {result['max_twe']:.4f}) - exclusion is not cosmetic"
    print(f"  OK   cut pair excluded from twe_mean ({result['twe_mean']:.4f} "
          f"== mean over non-cut pairs); cut pair itself = {per_frame[8]:.1f} "
          f"vs max in-segment {result['max_twe']:.4f}")

    assert [s['start'] for s in result['segments']] == [0, 9], \
        f'segment starts must be [0, 9], got {result["segments"]}'
    assert [s['end'] for s in result['segments']] == [7, 12], \
        f'segment ends must be [7, 12] (segments cover [0..7] and [9..12]), ' \
        f'got {result["segments"]}'
    for start, end in ((0, 7), (9, 12)):
        seg_mean = float(np.mean(per_frame[start:end + 1]))
        got = result['segments'][0 if start == 0 else 1]['twe_mean']
        assert abs(got - seg_mean) < 1e-9, \
            f'segment [{start}..{end}] twe_mean {got} != {seg_mean}'
    print('  OK   segments cover [0..7] and [9..12] separately, each with '
          'its own twe_mean - no aggregate crosses the cut')


def check_anti_gaming():
    print('=== 4. Anti-gaming: blur deflates MAD but not TWE ===')
    sharp = _moving_square_clip()
    smoothed = _blur(sharp)

    mad_sharp = temporal_stability(sharp)
    mad_smooth = temporal_stability(smoothed)
    assert mad_smooth < mad_sharp, \
        f'blur must LOWER the MAD pair (the gaming vector), got ' \
        f'{mad_smooth:.4f} vs {mad_sharp:.4f}'
    print(f'  OK   temporal_stability: sharp {mad_sharp:.4f} -> blurred '
          f'{mad_smooth:.4f} (LOWER - smoothing games the MAD proxy)')

    twe_sharp = temporal_warping_error(sharp)['twe_mean']
    twe_smooth = temporal_warping_error(smoothed)['twe_mean']
    assert twe_sharp > 0.0, 'the comparison is only meaningful with TWE > 0'
    relative = abs(twe_smooth - twe_sharp) / twe_sharp
    assert relative <= 0.05, \
        f'twe_mean must be the SAME within +-5% under smoothing: ' \
        f'{twe_sharp:.6f} vs {twe_smooth:.6f} ({relative * 100:.2f}% apart)'
    print(f'  OK   twe_mean: sharp {twe_sharp:.6f} vs blurred {twe_smooth:.6f} '
          f'-> {relative * 100:.4f}% apart (<= 5%): smoothing CANNOT game '
          'TWE - the flow is anchored on the input motion, so the residual '
          'stays the drift the smoothing failed to remove')

    # The same smoothing must not move the segmented global either: the
    # stream has no cuts, so the cut-excluded global is the plain MAD pair.
    seg_sharp = segmented_temporal_stability(sharp)['temporal_stability']
    seg_smooth = segmented_temporal_stability(smoothed)['temporal_stability']
    assert seg_smooth < seg_sharp, 'segmented MAD pair must drop like the plain one'
    print(f'  OK   segmented global: sharp {seg_sharp:.4f} -> blurred '
          f'{seg_smooth:.4f} (the MAD pair drops, TWE does not - that '
          'asymmetry is the whole point)')


def check_segmented_stability():
    print('=== 5. segmented_temporal_stability (MAD pair, segmented) ===')

    # No-cut stream: bit-identical to the plain temporal_stability, one
    # segment, no cuts, and the pair keys agree (single stream).
    frames = _moving_square_clip()
    result = segmented_temporal_stability(frames)
    plain = temporal_stability(frames)
    assert result['temporal_stability'] == plain, \
        f'no-cut global must be bit-identical to temporal_stability: ' \
        f'{result["temporal_stability"]!r} vs {plain!r}'
    assert result['motion_intensity'] == result['temporal_stability'], \
        'on the single stream the MAD pair collapses to one number (both keys)'
    assert result['cuts'] == [] and result['pairs_cut_excluded'] == 0
    assert result['segments'] == [{'start': 0, 'end': len(frames) - 2,
                                   'temporal_stability': plain,
                                   'motion_intensity': plain}], \
        f'unexpected segments: {result["segments"]}'
    assert result['scene_cut_threshold'] == 28.0
    print(f"  OK   no-cut stream: global {result['temporal_stability']:.6f} "
          '== temporal_stability (bit-identical), one segment [0..10], '
          'no cuts')

    # Cross-check against motion_intensity on the same stream (module
    # invariant, mirrors test_video_metrics.py check 3).
    assert motion_intensity(frames) == plain
    print('  OK   motion_intensity(frames) == the segmented global (same '
          'definition, different stream semantics)')

    # Cut stream: the straddling pair is excluded everywhere and the
    # segments diverge from the global mean.
    cut_frames = _scene_cut_clip()
    cut_result = segmented_temporal_stability(cut_frames)
    assert cut_result['cuts'] == [8], \
        f'cut pair 8 expected, got {cut_result["cuts"]}'
    assert cut_result['pairs_total'] == 13 and cut_result['pairs_used'] == 12 \
        and cut_result['pairs_cut_excluded'] == 1
    assert [s['start'] for s in cut_result['segments']] == [0, 9] and \
        [s['end'] for s in cut_result['segments']] == [7, 12], \
        f'segments must cover [0..7] and [9..12], got {cut_result["segments"]}'
    print('  OK   cut stream: cuts == [8], excluded pair counts reported, '
          'segments [0..7] and [9..12]')

    mads = []
    for t in range(len(cut_frames) - 1):
        diff = cut_frames[t + 1].astype(np.float32) - cut_frames[t].astype(np.float32)
        mads.append(float(np.mean(np.abs(diff))))
    expected_global = sum(m for t, m in enumerate(mads) if t != 8) / 12
    assert abs(cut_result['temporal_stability'] - expected_global) < 1e-9, \
        f'global must be the cut-excluded MAD mean: ' \
        f'{cut_result["temporal_stability"]} vs {expected_global}'
    seg_a = cut_result['segments'][0]['temporal_stability']
    seg_b = cut_result['segments'][1]['temporal_stability']
    assert seg_a != cut_result['temporal_stability'] and \
        seg_b != cut_result['temporal_stability'] and seg_a != seg_b, \
        f'per-segment values must differ from the global mean and each other: ' \
        f'{seg_a:.4f} / {seg_b:.4f} vs {cut_result["temporal_stability"]:.4f}'
    print(f'  OK   global {cut_result["temporal_stability"]:.4f} == cut-'
          f'excluded mean; segments differ from it and from each other '
          f'({seg_a:.4f} vs {seg_b:.4f}) - metrics never aggregate across cuts')

    # Neutrality and validation, mirroring the existing suite's style.
    single = segmented_temporal_stability([cut_frames[0]])
    assert single['temporal_stability'] == 0.0 == temporal_stability([cut_frames[0]])
    assert single['segments'] == [] and single['cuts'] == []
    print('  OK   single frame -> neutral 0.0, empty segments (documented '
          '"no evidence" identity)')

    try:
        segmented_temporal_stability([np.full((8, 8, 3), 1, dtype=np.uint8), np.full((4, 4, 3), 1, dtype=np.uint8)])
    except ValueError as e:
        assert 'shape' in str(e), f'unexpected message: {e}'
        print(f'  OK   inconsistent stream shapes refused: {str(e)[:50]}...')
    else:
        sys.exit('FAIL - segmented_temporal_stability accepted mixed shapes')


def main():
    check_twe_static()
    check_twe_moving_square()
    check_twe_scene_cut()
    check_anti_gaming()
    check_segmented_stability()
    check_stabilization_twe_improvement()
    print('\nALL VIDEO-METRIC TWE CHECKS PASSED')


def check_stabilization_twe_improvement():
    """V4 closure: the stabilization prototype (approach (a)) must IMPROVE TWE
    while potentially worsening the MAD proxy — proving why TWE is the honest
    metric (15.5.3: 'a smoother output can be stably wrong')."""
    print('=== stabilization TWE verification ===')
    from realesrgan.video_metrics import temporal_stabilize

    rng = np.random.default_rng(42)
    texture = rng.integers(60, 200, (64, 96, 3), dtype=np.uint8)
    frames = []
    for i in range(16):
        f = texture.copy()
        x = 8 + i * 5
        f[20:44, max(0, x):min(96, x + 20)] = 255
        frames.append(f)

    twe_raw = temporal_warping_error(frames)
    mad_raw = temporal_stability(frames)

    stab = temporal_stabilize(frames, strength=0.3)
    twe_stab = temporal_warping_error(stab)
    mad_stab = temporal_stability(stab)

    # TWE MUST improve (the stabilization genuinely reduces motion-anchored error)
    improvement = (twe_raw['twe_mean'] - twe_stab['twe_mean']) / twe_raw['twe_mean']
    assert improvement > 0.10, f'TWE improvement {improvement:.1%} too small'
    print(f'  OK   TWE improved {improvement:.1%} ({twe_raw["twe_mean"]:.3f} -> {twe_stab["twe_mean"]:.3f})')

    # MAD may WORSEN (the blend increases pairwise diffs) - this is why
    # TWE is needed as the honest metric
    mad_delta = (mad_stab - mad_raw) / mad_raw
    print(f'  OK   MAD delta {mad_delta:+.1%} (MAD can worsen - TWE is the honest metric)')


if __name__ == '__main__':
    main()
