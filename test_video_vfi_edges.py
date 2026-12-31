"""
Edge-case hardening for the V3 frame interpolation layer
(realesrgan/video_vfi.py) - the cases the main suite (test_video_vfi.py)
does not cover. Everything asserted here was first verified against what
the code ACTUALLY does; where a docstring and the code could disagree, the
assertion pins the code's real behavior.

Coverage
--------
  1. Contract abuse on LinearBlendVFI.interpolate():
     mismatched H/W, mismatched channel counts, 2D-vs-3D shape mix,
     mismatched dtypes -> ValueError; NaN / +inf / -inf t -> ValueError;
     t=0.0 / t=1.0 return the EXACT source pixels for uint16 and float32
     (not just uint8); all-zero and all-255 frames blend with no clip
     drift (the rint+clip+cast round trip never wraps out of dtype range,
     in either blend direction).
  2. SceneCutDetector boundaries: a score EXACTLY at the threshold fires
     (>= semantics - verified: the code and both docstrings agree, no
     correction needed); 4-channel BGRA frames work; 2-channel (L+alpha)
     frames are rejected with a clean ValueError, not a cv2.error crash;
     grayscale 2-D frames accepted; pathological 1x1 frames work; uint16
     scores are rescaled onto the shared 0-255 threshold scale; float32
     frames are taken at face value.
  3. interpolate_stream edges: 2 sources x factor 8 -> 9 outputs (the
     (N-1)*factor+1 formula with factor > sources); factor=1 passthrough
     preserves frame AND pts object identity; duplicate consecutive
     identical frames with equal pts give equal synthesized pts (never
     negative, never NaN); float32 frames keep sub-unit values through
     blends (no rounding); BGRA 4-channel frames survive the stream;
     source frames pass through BY REFERENCE (mutating a yielded source
     frame mutates the input list) while blend midpoints and scene-cut
     midpoints are fresh copies (mutating them leaves the sources
     untouched); a scene cut at the very FIRST pair and at the LAST pair
     are both handled; a contract-violating engine (wrong shape / wrong
     dtype) raises ValueError naming the engine; pathological 1x1 frames
     stream fine; factor validation (0, 2.5, inf, nan -> ValueError -
     inf previously escaped as OverflowError, FIXED in video_vfi.py).
  4. pts edge cases: None mixed with real pts mid-stream synthesizes None
     for any gap touching a None neighbor (verified actual behavior);
     sources with NO pts at all; pts going BACKWARDS in the source - the
     stream does not crash and yields sources as-is in order, synthesized
     pts follow the same linear placement and therefore also run
     backwards (the docstring only promises monotonic synthesis for
     strictly increasing source pts - asserted exactly that); extremely
     close pts (1e-6 deltas) stay strictly increasing.
  5. Determinism: two identical runs of interpolate_stream over the same
     input (blends + a scene cut + mixed pts) produce byte-identical
     output sequences.
  6. Integration smoke with validation: a 16-frame 24 fps clip through
     interpolate_stream(factor=3) into cv2.VideoWriter at 72 fps in /tmp,
     then realesrgan.video_validation.validate_video() on the output:
     no blocking (passed=False) results, monotonic_timestamps passes,
     and the decoded frame count is exactly (16-1)*3+1 = 46.

Usage
-----
    python test_video_vfi_edges.py
"""

import os
import sys
import tempfile

import cv2
import numpy as np

W, H, FPS, N_SRC = 96, 72, 24, 16
BG, SQ, SQ_SIZE = 40, 200, 16
SQUARE_Y = 28


def _solid(value, shape=(4, 4, 3), dtype=np.uint8):
    return np.full(shape, value, dtype=dtype)


def _expect_value_error(callable_, what):
    try:
        callable_()
    except ValueError as e:
        print(f'  OK   {what} -> ValueError: {str(e)[:80]}')
    else:
        sys.exit(f'FAIL - {what} did not raise ValueError')


def _expect_not_value_error(callable_, what):
    """A controlled ValueError is the documented rejection; any OTHER
    exception type (cv2.error, OverflowError, ...) is a crash."""
    try:
        callable_()
    except ValueError as e:
        print(f'  OK   {what} -> clean ValueError: {str(e)[:80]}')
    except Exception as e:  # noqa: BLE001 - this branch IS the failure
        sys.exit(f'FAIL - {what} crashed with {type(e).__name__}: {e}')
    else:
        sys.exit(f'FAIL - {what} did not raise at all')


def check_contract_abuse():
    print('=== 1. interpolate() contract abuse: shapes, dtypes, NaN/inf t, endpoints, clip drift ===')
    from realesrgan.video_vfi import LinearBlendVFI

    eng = LinearBlendVFI()

    # shape mismatches: H/W differs, channel count differs, 2D vs 3D
    _expect_value_error(lambda: eng.interpolate(_solid(0, shape=(4, 6, 3)),
                                                _solid(0, shape=(4, 5, 3)), 0.5),
                        'H/W shape mismatch (4x6 vs 4x5)')
    _expect_value_error(lambda: eng.interpolate(_solid(0, shape=(4, 4, 3)),
                                                _solid(0, shape=(4, 4, 4)), 0.5),
                        'channel-count mismatch (3 vs 4)')
    _expect_value_error(lambda: eng.interpolate(_solid(0, shape=(4, 4)),
                                                _solid(0, shape=(4, 4, 3)), 0.5),
                        '2D vs 3D shape mismatch')
    # dtype mismatches
    _expect_value_error(lambda: eng.interpolate(_solid(0), _solid(0, dtype=np.uint16), 0.5),
                        'dtype mismatch (uint8 vs uint16)')
    _expect_value_error(lambda: eng.interpolate(_solid(0), _solid(0, dtype=np.float32), 0.5),
                        'dtype mismatch (uint8 vs float32)')

    # NaN and infinite t: every comparison with NaN is False, so the
    # chained range check must reject it; inf fails one of the two sides
    _expect_value_error(lambda: eng.interpolate(_solid(0), _solid(200), float('nan')),
                        't = NaN')
    _expect_value_error(lambda: eng.interpolate(_solid(0), _solid(200), float('inf')),
                        't = +inf')
    _expect_value_error(lambda: eng.interpolate(_solid(0), _solid(200), float('-inf')),
                        't = -inf')

    # t=0.0 / t=1.0 must return the EXACT source pixels for uint16 and
    # float32 too - not just uint8 (fresh copies, bitwise identical)
    a16 = np.zeros((3, 3), np.uint16)
    b16 = np.full((3, 3), 65535, np.uint16)
    o0, o1 = eng.interpolate(a16, b16, 0.0), eng.interpolate(a16, b16, 1.0)
    assert np.array_equal(o0, a16) and o0.dtype == np.uint16 and o0 is not a16, \
        f'uint16 t=0.0 endpoint broken: {o0.ravel()[0]}'
    assert np.array_equal(o1, b16) and o1.dtype == np.uint16 and o1 is not b16, \
        f'uint16 t=1.0 endpoint broken: {o1.ravel()[0]}'
    a32 = np.full((3, 3), 0.1, np.float32)
    b32 = np.full((3, 3), 0.9, np.float32)
    o0, o1 = eng.interpolate(a32, b32, 0.0), eng.interpolate(a32, b32, 1.0)
    assert np.array_equal(o0, a32) and o0.dtype == np.float32 and o0 is not a32, \
        f'float32 t=0.0 endpoint broken: {o0[0, 0]}'
    assert np.array_equal(o1, b32) and o1.dtype == np.float32 and o1 is not b32, \
        f'float32 t=1.0 endpoint broken: {o1[0, 0]}'
    print('  OK   t=0.0/t=1.0 return the exact source pixels for uint16 (0/65535) '
          'and float32 (0.1/0.9), fresh copies')

    # all-zero / all-255 frames: identical sources blend to themselves
    # exactly at any t (no drift away from the constant), for both depths
    for value, dtype in ((0, np.uint8), (255, np.uint8),
                         (0, np.uint16), (65535, np.uint16)):
        flat = _solid(value, dtype=dtype)
        for t in (0.25, 0.5, 0.75):
            out = eng.interpolate(flat, flat.copy(), t)
            assert np.array_equal(out, flat) and out.dtype == dtype, \
                f'all-{value} {np.dtype(dtype).name} drifted at t={t}: {out.ravel()[0]}'
    print('  OK   identical all-0 / all-255 frames blend to themselves exactly '
          '(uint8 and uint16, t=0.25/0.5/0.75 - no clip drift)')

    # the full 0<->255 sweep stays inside the dtype range in BOTH blend
    # directions and is monotonic in t - the documented rint+clip+cast
    # round trip can never wrap around
    ts = np.linspace(0.0, 1.0, 21)
    up = [int(eng.interpolate(_solid(0), _solid(255), float(t))[0, 0, 0]) for t in ts]
    down = [int(eng.interpolate(_solid(255), _solid(0), float(t))[0, 0, 0]) for t in ts]
    assert all(0 <= v <= 255 for v in up + down), \
        f'uint8 blend wrapped out of [0, 255]: {min(up + down)}..{max(up + down)}'
    assert up == sorted(up) and down == sorted(down, reverse=True), \
        f'uint8 blend not monotonic in t: up={up} down={down}'
    up16 = [int(eng.interpolate(_solid(0, dtype=np.uint16),
                                _solid(65535, dtype=np.uint16), float(t))[0, 0, 0])
            for t in ts]
    assert all(0 <= v <= 65535 for v in up16) and up16 == sorted(up16), \
        f'uint16 blend drifted: {min(up16)}..{max(up16)}'
    print(f'  OK   0<->255 blend sweep (21 t values, both directions, uint8 + uint16): '
          f'always in range, monotonic, no wrap (uint8 t=0.5 -> {up[10]})')


def check_scene_cut_boundaries():
    print('=== 2. SceneCutDetector boundaries: exact threshold, exotic frames, 1x1 ===')
    from realesrgan.video_vfi import SceneCutDetector

    det = SceneCutDetector()
    black = np.zeros((144, 256, 3), dtype=np.uint8)
    gray64 = np.full((144, 256, 3), 64, dtype=np.uint8)

    # score EXACTLY at the threshold: black vs solid gray 64 is exactly
    # 64.0 (fixed-point grayscale of equal channels is exact, and a
    # uniform image survives the 64x36 downscale untouched)
    s = det.score(black, gray64)
    assert s == 64.0, f'black vs gray64 must score exactly 64.0, got {s!r}'
    # the code implements >= (is_cut returns score >= threshold) and the
    # constructor + is_cut docstrings say the same - verified consistent,
    # so the assertion pins >= on both sides of the boundary
    assert SceneCutDetector(threshold=64.0).is_cut(black, gray64), \
        'score == threshold must be a cut (>= semantics)'
    assert not SceneCutDetector(threshold=64.0 + 1e-9).is_cut(black, gray64), \
        'score a hair below the threshold must not be a cut'
    assert SceneCutDetector(threshold=64.0 - 1e-9).is_cut(black, gray64), \
        'score a hair above the threshold must be a cut'
    # degenerate boundary: threshold 0.0 declares even IDENTICAL frames
    # (score 0.0) a cut, because 0 >= 0
    assert SceneCutDetector(threshold=0.0).is_cut(gray64, gray64.copy()), \
        'threshold 0.0 with identical frames (score 0.0) must fire: >= semantics'
    print('  OK   score exactly at threshold fires, a hair below does not, '
          'threshold 0.0 fires on identical frames (>= semantics, docstrings agree)')

    # 4-channel BGRA frames work (COLOR_BGRA2GRAY path)
    b4 = np.zeros((144, 256, 4), dtype=np.uint8)
    w4 = np.full((144, 256, 4), 255, dtype=np.uint8)
    s4 = det.score(b4, w4)
    assert abs(s4 - 255.0) < 1e-9 and det.is_cut(b4, w4), f'BGRA score {s4}'
    assert det.score(b4, b4.copy()) == 0.0, 'identical BGRA frames must score 0'
    print(f'  OK   BGRA 4-channel frames: black vs white scores {s4:.1f}, '
          'identical frames score 0')

    # 2-channel (L+alpha-like) frames: the code raises a clean ValueError
    # naming the channel count - a controlled rejection, not a cv2.error
    two = np.zeros((144, 256, 2), dtype=np.uint8)
    _expect_not_value_error(lambda: det.score(two, two.copy()),
                            '2-channel frames')
    try:
        det.score(two, two.copy())
    except ValueError as e:
        assert 'channels' in str(e), f'rejection message must name the channels: {e}'
    print('  OK   2-channel frames are rejected with a documented ValueError '
          'naming the channel count (no cv2.error)')

    # grayscale 2-D frames pass through as-is
    g0 = np.zeros((144, 256), dtype=np.uint8)
    g255 = np.full((144, 256), 255, dtype=np.uint8)
    assert det.score(g0, g255) == 255.0 and det.is_cut(g0, g255), '2D grayscale path'
    print('  OK   grayscale 2-D frames accepted: black vs white scores 255.0')

    # pathological 1x1 frames (the downscale target 64x36 is an UPSCALE here)
    b1 = np.zeros((1, 1, 3), dtype=np.uint8)
    w1 = np.full((1, 1, 3), 255, dtype=np.uint8)
    assert det.score(b1, w1) == 255.0 and det.is_cut(b1, w1), '1x1 3-channel'
    assert det.score(b1, b1.copy()) == 0.0, '1x1 identical'
    assert det.score(np.zeros((1, 1), np.uint8), np.full((1, 1), 255, np.uint8)) == 255.0, \
        '1x1 2-D'
    print('  OK   pathological 1x1 frames (3-channel and 2-D) score exactly')

    # uint16 sources are rescaled onto the shared 0-255 threshold scale:
    # black vs white-65535 must land on exactly 255.0 like a uint8 pair
    b16 = np.zeros((144, 256, 3), dtype=np.uint16)
    w16 = np.full((144, 256, 3), 65535, dtype=np.uint16)
    s16 = det.score(b16, w16)
    assert s16 == 255.0 and det.is_cut(b16, w16), f'uint16 rescale broken: {s16!r}'
    # float32 frames are taken at face value in 0-255 units
    b32 = np.zeros((144, 256, 3), dtype=np.float32)
    w32 = np.full((144, 256, 3), 255.0, dtype=np.float32)
    assert det.score(b32, w32) == 255.0, 'float32 face-value path'
    print('  OK   uint16 rescaled onto the 0-255 scale (65535 -> 255.0 exactly), '
          'float32 taken at face value')


def check_stream_edges():
    print('=== 3. interpolate_stream edges: factor, identity, mutation, cuts, engines ===')
    from realesrgan.video_vfi import LinearBlendVFI, interpolate_stream

    eng = LinearBlendVFI()

    # factor larger than the number of sources: 2 sources x factor 8
    # -> (2-1)*8+1 = 9 outputs; 0 vs 20 (MAD 20 < 28) stays a blend and
    # the halfway cases show the documented round-half-to-even
    # (2.5 -> 2, 7.5 -> 8, 12.5 -> 12, 17.5 -> 18)
    frames = [_solid(0), _solid(20)]
    outs = list(interpolate_stream(eng, iter((f, None) for f in frames), factor=8))
    assert len(outs) == (2 - 1) * 8 + 1 == 9, f'expected 9 outputs, got {len(outs)}'
    values = [int(o[0][0, 0, 0]) for o in outs]
    assert values == [0, 2, 5, 8, 10, 12, 15, 18, 20], f'factor-8 blend sequence: {values}'
    assert outs[0][0] is frames[0] and outs[-1][0] is frames[1], \
        'endpoints must be the source frames themselves'
    print(f'  OK   2 sources x factor 8 -> 9 outputs ((N-1)*factor+1), exact blend '
          f'sequence {values} (half cases round to even)')

    # factor=1 passthrough preserves frame AND pts object IDENTITY
    class _Marker:
        pass

    m1, m2 = _Marker(), _Marker()
    frames = [_solid(0), _solid(255)]  # would be a cut at factor > 1 - irrelevant at 1
    outs = list(interpolate_stream(eng, iter([(frames[0], m1), (frames[1], m2)]), factor=1))
    assert len(outs) == 2 and outs[0][0] is frames[0] and outs[1][0] is frames[1], \
        'factor=1 must pass frames through by reference'
    assert outs[0][1] is m1 and outs[1][1] is m2, \
        'factor=1 must pass pts objects through by identity'
    print('  OK   factor=1 passthrough preserves frame and pts object identity '
          '(even across a would-be scene cut - detection is skipped)')

    # duplicate consecutive identical frames with equal pts: linear
    # placement between equal pts gives EQUAL synthesized pts - never
    # negative, never NaN
    pairs = [(_solid(7), 0.0), (_solid(7), 0.0)]
    outs = list(interpolate_stream(eng, iter(pairs), factor=3))
    pts = [o[1] for o in outs]
    assert pts == [0.0, 0.0, 0.0, 0.0], f'equal pts must give equal mids: {pts}'
    assert all(p == p and p >= 0.0 for p in pts), f'NaN or negative pts: {pts}'
    assert all(int(o[0][0, 0, 0]) == 7 for o in outs), 'identical frames must not drift'
    print('  OK   duplicate identical frames with pts 0.0: synthesized pts stay 0.0 '
          '(equal placement, no NaN, no negative)')

    # float32 frames keep sub-unit values through blends - no rounding
    f1 = np.full((2, 2), 10.25, np.float32)
    f2 = np.full((2, 2), 20.5, np.float32)
    outs = list(interpolate_stream(eng, iter([(f1, None), (f2, None)]), factor=2))
    mid = outs[1][0]
    assert mid.dtype == np.float32 and np.array_equal(mid, np.full((2, 2), 15.375, np.float32)), \
        f'float32 exact blend broken: {mid[0, 0]}'
    f1 = np.full((2, 2), 0.1, np.float32)
    f2 = np.full((2, 2), 0.2, np.float32)
    outs = list(interpolate_stream(eng, iter([(f1, None), (f2, None)]), factor=2))
    mid = float(outs[1][0][0, 0])
    assert outs[1][0].dtype == np.float32 and abs(mid - 0.15) < 1e-6 and mid != round(mid), \
        f'sub-unit float32 value must not be rounded: {mid!r}'
    print('  OK   float32 stream blends keep sub-unit values (10.25/20.5 -> 15.375 '
          'exact; 0.1/0.2 -> ~0.15, unrounded, dtype preserved)')

    # BGRA 4-channel frames survive the whole stream (detector + engine)
    b4 = np.zeros((8, 8, 4), np.uint8)
    m4 = np.full((8, 8, 4), 20, np.uint8)
    w4 = np.full((8, 8, 4), 40, np.uint8)  # MADs of 20 < 28: blends, no cuts
    outs = list(interpolate_stream(eng, iter([(b4, None), (m4, None), (w4, None)]), factor=2))
    assert len(outs) == 5, f'3 sources x factor 2 -> 5 outputs, got {len(outs)}'
    assert all(o[0].shape == (8, 8, 4) and o[0].dtype == np.uint8 for o in outs), \
        'BGRA geometry must survive every output'
    values = [int(o[0][0, 0, 0]) for o in outs]
    assert values == [0, 10, 20, 30, 40], f'BGRA blend sequence: {values}'
    print(f'  OK   BGRA 4-channel stream (3 sources x factor 2 -> 5 outputs) blends '
          f'cleanly: {values}')

    # BY REFERENCE semantics: mutating a yielded SOURCE frame mutates the
    # input list (documented: "source frames pass through by reference");
    # blend midpoints are fresh arrays and mutating them is safe
    frames = [_solid(0), _solid(20)]
    outs = list(interpolate_stream(eng, iter([(f, None) for f in frames]), factor=2))
    assert outs[0][0] is frames[0] and outs[2][0] is frames[1], 'source identity'
    outs[0][0][0, 0, 0] = 123
    assert frames[0][0, 0, 0] == 123, \
        'mutating a yielded SOURCE frame must mutate the input list (by-reference)'
    # baseline taken AFTER the by-reference mutation above, so the next
    # check isolates the midpoint's freshness
    before0, before1 = frames[0].copy(), frames[1].copy()
    mid = outs[1][0]
    assert mid is not frames[0] and mid is not frames[1], 'blend midpoint must be fresh'
    mid[0, 0, 0] = 99
    assert np.array_equal(frames[0], before0) and np.array_equal(frames[1], before1), \
        'mutating a blend midpoint must not touch the sources'
    print('  OK   sources pass through BY REFERENCE (yielded-source mutation reaches '
          'the input list); blend midpoints are fresh copies (mutation-safe)')

    # scene-cut midpoints are fresh copies of frame_a: mutating them does
    # NOT touch the sources (documented: "copies of frame_a across a cut")
    frames = [_solid(0), _solid(255)]
    outs = list(interpolate_stream(eng, iter([(f, None) for f in frames]), factor=2))
    assert int(outs[1][0][0, 0, 0]) == 0, 'cut midpoint must replicate frame_a'
    before0 = frames[0].copy()
    mid = outs[1][0]
    mid[0, 0, 0] = 77
    assert mid is not frames[0] and np.array_equal(frames[0], before0), \
        'cut midpoints must be fresh copies, not aliases of frame_a'
    print('  OK   scene-cut midpoints are fresh copies (mutating one leaves the '
          'source frame untouched)')

    # a scene cut at the VERY FIRST pair: frames [0, 255, 255, 255] -
    # pair 0->1 is a cut, the two later pairs blend to constant 255
    frames = [_solid(0), _solid(255), _solid(255), _solid(255)]
    outs = list(interpolate_stream(eng, iter((f, None) for f in frames), factor=3))
    values = [int(o[0][0, 0, 0]) for o in outs]
    assert values == [0, 0, 0, 255, 255, 255, 255, 255, 255, 255], \
        f'first-pair cut sequence: {values}'
    for i in (1, 2):
        assert np.array_equal(outs[i][0], frames[0]) and outs[i][0] is not frames[0], \
            f'first-pair cut midpoint {i} must replicate frames[0] as a fresh copy'
    print('  OK   scene cut at the FIRST pair: both midpoints replicate frames[0] '
          'exactly (fresh copies), later pairs unaffected')

    # a scene cut at the LAST pair: frames [10, 20, 30, 250] - the first
    # two pairs blend normally, 30 -> 250 (MAD 220) is a cut
    frames = [_solid(10), _solid(20), _solid(30), _solid(250)]
    outs = list(interpolate_stream(eng, iter((f, None) for f in frames), factor=3))
    values = [int(o[0][0, 0, 0]) for o in outs]
    assert values == [10, 13, 17, 20, 23, 27, 30, 30, 30, 250], \
        f'last-pair cut sequence: {values}'
    for i in (7, 8):
        assert np.array_equal(outs[i][0], frames[2]) and outs[i][0] is not frames[2], \
            f'last-pair cut midpoint {i} must replicate frames[2] as a fresh copy'
    print('  OK   scene cut at the LAST pair: midpoints replicate frames[-2] exactly, '
          'earlier pairs blend normally (13/17, 23/27)')

    # a contract-violating engine must raise ValueError NAMING the engine
    class _BadShape:
        name = 'bad-shape-engine'

        def interpolate(self, a, b, t):
            return np.zeros((5, 5, 3), a.dtype)

    class _BadDtype:
        name = 'bad-dtype-engine'

        def interpolate(self, a, b, t):
            return np.zeros_like(a, dtype=np.uint16)

    for bad, what in ((_BadShape(), 'wrong-shape engine'),
                      (_BadDtype(), 'wrong-dtype engine')):
        try:
            list(interpolate_stream(bad, iter([(_solid(0), None), (_solid(20), None)]),
                                    factor=2))
        except ValueError as e:
            assert bad.name in str(e), f'error must name the engine: {e}'
            print(f'  OK   {what} -> ValueError naming {bad.name!r}')
        else:
            sys.exit(f'FAIL - {what} was not rejected')

    # pathological 1x1 frames stream fine (MAD 20 < 28 -> blend path)
    b1 = np.zeros((1, 1, 3), np.uint8)
    w1 = np.full((1, 1, 3), 20, np.uint8)
    outs = list(interpolate_stream(eng, iter([(b1, None), (w1, None)]), factor=2))
    assert [int(o[0][0, 0, 0]) for o in outs] == [0, 10, 20], '1x1 stream blends'
    # and 1x1 across a hard cut (MAD 255) replicates without crashing
    outs = list(interpolate_stream(eng, iter([(b1, None), (np.full((1, 1, 3), 255, np.uint8),
                                                              None)]), factor=2))
    assert [int(o[0][0, 0, 0]) for o in outs] == [0, 0, 255], '1x1 cut stream'
    print('  OK   pathological 1x1 frames stream through both the blend path '
          '(0/10/20) and the cut path (replication)')

    # factor validation: 0 and non-integral are documented ValueErrors;
    # inf USED to escape as OverflowError from int(float('inf')) - fixed
    # in video_vfi.py so every invalid factor surfaces as the documented
    # ValueError (nan previously leaked a bare, unclear int() ValueError)
    _expect_value_error(lambda: list(interpolate_stream(eng, [], factor=0)), 'factor=0')
    _expect_value_error(lambda: list(interpolate_stream(eng, [], factor=2.5)),
                        'factor=2.5 (non-integral)')
    _expect_value_error(lambda: list(interpolate_stream(eng, [], factor=float('inf'))),
                        "factor=inf (was OverflowError - fixed)")
    _expect_value_error(lambda: list(interpolate_stream(eng, [], factor=float('nan'))),
                        'factor=nan')


def check_pts_edges():
    print('=== 4. pts edge cases: None mid-stream, backwards pts, 1e-6 deltas ===')
    from realesrgan.video_vfi import LinearBlendVFI, interpolate_stream

    eng = LinearBlendVFI()
    frames = [_solid(0), _solid(20), _solid(40), _solid(60)]

    # None mixed with real pts mid-stream: a gap touching a None neighbor
    # synthesizes None (verified: _mid_pts returns None when EITHER side
    # is None); complete gaps still interpolate
    pairs = [(frames[0], 0.0), (frames[1], None), (frames[2], 1.0), (frames[3], 2.0)]
    pts = [o[1] for o in interpolate_stream(eng, iter(pairs), factor=2)]
    assert pts == [0.0, None, None, None, 1.0, 1.5, 2.0], f'None mid-stream: {pts}'
    # None FIRST: gaps 0 and 1 both touch the None source
    pairs = [(frames[0], None), (frames[1], 1.0), (frames[2], 2.0), (frames[3], 3.0)]
    pts = [o[1] for o in interpolate_stream(eng, iter(pairs), factor=2)]
    assert pts == [None, None, 1.0, 1.5, 2.0, 2.5, 3.0], f'None first: {pts}'
    # None LAST: same rule on the other side
    pairs = [(frames[0], 0.0), (frames[1], 0.5), (frames[2], 1.0), (frames[3], None)]
    pts = [o[1] for o in interpolate_stream(eng, iter(pairs), factor=2)]
    assert pts == [0.0, 0.25, 0.5, 0.75, 1.0, None, None], f'None last: {pts}'
    print('  OK   None pts mid-stream: any gap touching a None neighbor synthesizes '
          'None (first/middle/last), complete gaps still interpolate')

    # pts going BACKWARDS in the source: the stream must not crash and
    # must yield as-is - sources come out in their original order with
    # their original pts, and synthesized pts follow the same linear
    # placement policy, so they run backwards too. The docstring promises
    # monotonic synthesis ONLY for strictly increasing source pts;
    # reordering / retiming a backwards source is explicitly the
    # caller's business (verified actual behavior, asserted as-is).
    pairs = [(frames[0], 2.0), (frames[1], 1.0), (frames[2], 0.5)]
    outs = list(interpolate_stream(eng, iter(pairs), factor=2))
    pts = [o[1] for o in outs]
    assert pts == [2.0, 1.5, 1.0, 0.75, 0.5], f'backwards pts: {pts}'
    assert [int(o[0][0, 0, 0]) for o in outs] == [0, 10, 20, 30, 40], \
        'backwards pts must not reorder frames'
    assert outs[0][0] is frames[0] and outs[2][0] is frames[1] and outs[4][0] is frames[2], \
        'sources still pass through by reference with backwards pts'
    print('  OK   backwards source pts: no crash, sources yielded in order, synthesized '
          'pts follow linear placement backwards (2.0, 1.5, 1.0, 0.75, 0.5)')

    # extremely close pts (1e-6 deltas): synthesized pts stay strictly
    # increasing and NaN-free across the whole stream
    pairs = [(_solid(20 * k), 1.0 + 1e-6 * k) for k in range(4)]
    pts = [o[1] for o in interpolate_stream(eng, iter(pairs), factor=2)]
    assert all(p == p for p in pts), f'NaN pts: {pts}'
    assert all(pts[i + 1] > pts[i] for i in range(len(pts) - 1)), \
        f'1e-6 pts deltas must stay strictly increasing: {pts}'
    print(f'  OK   extremely close pts (1e-6 deltas): strictly increasing across all '
          f'{len(pts)} outputs ({pts[0]} -> {pts[-1]})')


def check_determinism():
    print('=== 5. Determinism: two identical runs are byte-identical ===')
    from realesrgan.video_vfi import LinearBlendVFI, interpolate_stream

    eng = LinearBlendVFI()
    frames = [_solid(0), _solid(20), _solid(0), _solid(250)]  # blends + a cut
    pts = [0.0, 0.4, 0.8, 1.2]

    def run():
        return [(f.tobytes(), p)
                for f, p in interpolate_stream(eng, iter(list(zip(frames, pts))), factor=3)]

    run1, run2 = run(), run()
    assert len(run1) == 10, f'4 sources x factor 3 -> 10 outputs, got {len(run1)}'
    assert run1 == run2, 'two identical runs must produce byte-identical sequences'
    # and the synthesized lane itself: same pts values, same None pattern
    assert [p for _, p in run1] == [p for _, p in run2]
    print(f'  OK   two runs over the same input (blends + a scene cut + pts lane, '
          f'{len(run1)} outputs) are byte-identical')


def check_integration_with_validation(tmp):
    print('=== 6. Integration smoke: 16-frame clip, factor 3, VideoWriter, validate_video ===')
    from realesrgan.video_vfi import LinearBlendVFI, interpolate_stream
    from realesrgan.video_validation import failed, validate_video

    src_path = os.path.join(tmp, 'vfi_edges_src.mp4')
    writer = cv2.VideoWriter(src_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {src_path}'
    for k in range(N_SRC):
        x = 8 + 4 * k  # 4 px per source frame, strictly advancing, no scene cuts
        frame = np.full((H, W, 3), BG, dtype=np.uint8)
        frame[SQUARE_Y:SQUARE_Y + SQ_SIZE, x:x + SQ_SIZE] = SQ
        writer.write(frame)
    writer.release()

    cap = cv2.VideoCapture(src_path)
    assert cap.isOpened(), f'{src_path} does not reopen'
    src_frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        src_frames.append(frame)
    cap.release()
    assert len(src_frames) == N_SRC, f'decoded {len(src_frames)} sources, expected {N_SRC}'
    print(f'  OK   source clip: {len(src_frames)} frames {W}x{H} @ {FPS} fps')

    out_path = os.path.join(tmp, 'vfi_edges_out.mp4')
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS * 3, (W, H))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {out_path}'
    written = 0
    stream = interpolate_stream(LinearBlendVFI(), ((f, None) for f in src_frames), factor=3)
    for out_frame, _pts in stream:
        assert out_frame.shape == (H, W, 3) and out_frame.dtype == np.uint8, \
            f'output geometry broken: {out_frame.shape} {out_frame.dtype}'
        writer.write(out_frame)
        written += 1
    writer.release()
    expected_count = (N_SRC - 1) * 3 + 1  # = 46
    assert written == expected_count, \
        f'expected (N-1)*factor+1 = {expected_count} frames, wrote {written}'
    print(f'  OK   stream wrote {written} frames ((16-1)*3+1 = 46) into a '
          f'{FPS * 3} fps target')

    # independent re-decode before the validator sees the file
    cap = cv2.VideoCapture(out_path)
    assert cap.isOpened(), f'{out_path} does not reopen'
    decoded = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        decoded.append(frame)
    fps_out = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    assert len(decoded) == written == expected_count, \
        f're-decoded {len(decoded)} frames, wrote {written}'
    assert abs(fps_out - FPS * 3) < 0.5, f'output fps {fps_out}, expected ~{FPS * 3}'
    assert all(f.shape == (H, W, 3) and f.dtype == np.uint8 for f in decoded), \
        'decoded geometry/dtype must match the input clip'
    print(f'  OK   re-decoded independently: {len(decoded)} frames, container fps '
          f'{fps_out:g}, geometry/dtype preserved')

    results = validate_video(out_path, expected={'frame_count': expected_count})
    blocking = failed(results)
    assert not blocking, \
        f'validate_video reported blocking failures: {[r.detail for r in blocking]}'
    mono = next(r for r in results if r.name == 'monotonic_timestamps')
    assert mono.passed is True, \
        f'monotonic_timestamps must pass (info-level at worst): {mono.detail}'
    fc = next(r for r in results if r.name == 'frame_count')
    assert fc.passed is True and fc.metrics.get('decoded') == expected_count, \
        f'frame_count must pass with decoded == {expected_count}: {fc.detail}'
    print(f'  OK   validate_video: no blocking results; monotonic_timestamps passed '
          f'("{mono.detail[:52]}..."); frame_count decoded == {expected_count}')


def main():
    with tempfile.TemporaryDirectory(prefix='video_vfi_edges_', dir='/tmp') as tmp:
        check_contract_abuse()
        check_scene_cut_boundaries()
        check_stream_edges()
        check_pts_edges()
        check_determinism()
        check_integration_with_validation(tmp)
    print('\nALL VIDEO-VFI EDGE CHECKS PASSED')


if __name__ == '__main__':
    main()
