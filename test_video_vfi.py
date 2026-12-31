"""
Checks for the V3 frame interpolation contract and its deterministic
baseline (realesrgan/video_vfi.py).

  1. LinearBlendVFI unit   - exact blend values on tiny synthetic frames
                             (0 vs 200 at t=0.25/0.5/0.75 -> 50/100/150),
                             documented round-half-to-even on a half case,
                             dtype preservation for uint8/uint16/float32,
                             identical-in -> identical-out, exact endpoints
                             at t=0/t=1, contract errors (t range, shape,
                             dtype mismatch)
  2. SceneCutDetector      - hard cut fires (black vs white, score 255),
                             in-scene motion does not (2 px shifted
                             gradient), score monotonic in color distance,
                             threshold honored both ways
  3. interpolate_stream    - exact count formula (N-1)*factor + 1 (4
                             sources at factor 3 -> 10 frames) with the
                             blend values at every midpoint, scene-cut
                             midpoints replicate the source frame exactly
                             (no blend), pts synthesis strictly increasing
                             / None-safe / mixed, laziness via a counting
                             iterator (5 outputs pulled, 2 inputs consumed),
                             factor validation
  4. End-to-end mini clip  - 10-frame synthetic clip (24 fps, solid
                             background, one moving square) through
                             interpolate_stream(LinearBlendVFI, factor=2)
                             into cv2.VideoWriter at /tmp, re-decoded:
                             19 frames ((N-1)*factor + 1 = 10 sources +
                             9 midpoints; the frame RATE doubles 24 -> 48),
                             geometry/dtype preserved, the square's
                             position advances monotonically, consecutive
                             frame diffs stay bounded (no crash-level
                             flicker)

The stream count formula is the exact consequence of the documented emit
rule (t = k/factor, k = 1..factor-1 per interval, plus every source frame
once, endpoints shared between intervals) - see the module docstring of
realesrgan/video_vfi.py.

Usage
-----
    python test_video_vfi.py
"""

import logging
import os
import sys
import tempfile

import cv2
import numpy as np

W, H, FPS, N_SRC = 96, 72, 24, 10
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


def check_linear_blend():
    print('=== 1. LinearBlendVFI: exact values, dtypes, endpoints, contract errors ===')
    from realesrgan.video_vfi import LinearBlendVFI

    eng = LinearBlendVFI()
    assert eng.name == 'linear-blend', f'unexpected name {eng.name!r}'

    a = np.zeros((2, 2, 3), dtype=np.uint8)
    b = np.full((2, 2, 3), 200, dtype=np.uint8)
    for t, expected in ((0.25, 50), (0.5, 100), (0.75, 150)):
        out = eng.interpolate(a, b, t)
        assert out.dtype == np.uint8, f't={t}: dtype {out.dtype}'
        assert np.array_equal(out, np.full((2, 2, 3), expected, dtype=np.uint8)), \
            f't={t}: got {out.ravel()[0]}, expected {expected}'
    print('  OK   uint8 blend 0 vs 200: t=0.25/0.5/0.75 -> 50/100/150 exactly, '
          'dtype preserved')

    # the documented rounding: IEEE-754 round-half-to-even (numpy.rint)
    half_low = eng.interpolate(_solid(0), _solid(1), 0.5)   # 0.5 -> 0 (even)
    half_high = eng.interpolate(_solid(1), _solid(2), 0.5)  # 1.5 -> 2 (even)
    assert half_low.ravel()[0] == 0 and half_high.ravel()[0] == 2, \
        f'round-half-to-even not honored: {half_low.ravel()[0]}, {half_high.ravel()[0]}'
    print('  OK   half cases round to even (0.5 -> 0, 1.5 -> 2) as documented')

    a16 = np.zeros((2, 2), dtype=np.uint16)
    b16 = np.full((2, 2), 40000, dtype=np.uint16)
    out16 = eng.interpolate(a16, b16, 0.5)
    assert out16.dtype == np.uint16 and np.array_equal(out16, np.full((2, 2), 20000, np.uint16)), \
        f'uint16: dtype {out16.dtype}, value {out16.ravel()[0]}'
    a32 = np.zeros((2, 2), dtype=np.float32)
    b32 = np.full((2, 2), 2.0, dtype=np.float32)
    out32 = eng.interpolate(a32, b32, 0.5)
    assert out32.dtype == np.float32 and np.array_equal(out32, np.full((2, 2), 1.0, np.float32)), \
        f'float32: dtype {out32.dtype}, value {out32.ravel()[0]}'
    sub = eng.interpolate(np.full((2, 2), 0.1, np.float32), np.full((2, 2), 0.2, np.float32), 0.5)
    assert sub.dtype == np.float32 and abs(float(sub[0, 0]) - 0.15) < 1e-6, \
        f'float32 sub-unit values must not be rounded: {sub[0, 0]}'
    print('  OK   dtypes preserved: uint16 (40000/2 = 20000), float32 (2.0/2 = 1.0, '
          'sub-unit values not rounded)')

    c = _solid(77, shape=(3, 4, 3))
    out_c = eng.interpolate(c, c, 0.5)
    assert np.array_equal(out_c, c) and out_c is not c, 'identical-in must give identical-out'
    print('  OK   identical frames in -> identical frames out (fresh array, exact)')

    out0 = eng.interpolate(a, b, 0.0)
    out1 = eng.interpolate(a, b, 1.0)
    assert np.array_equal(out0, a) and out0.dtype == np.uint8 and out0 is not a, 't=0 endpoint'
    assert np.array_equal(out1, b) and out1.dtype == np.uint8, 't=1 endpoint'
    g = eng.interpolate(np.zeros((4, 4), np.uint8), np.full((4, 4), 100, np.uint8), 0.5)
    assert g.shape == (4, 4) and g.dtype == np.uint8 and g.ravel()[0] == 50, '2D grayscale path'
    print('  OK   t=0/t=1 return the exact source frames (no blend arithmetic); '
          '2D grayscale works')

    _expect_value_error(lambda: eng.interpolate(a, b, -0.1), 't=-0.1 out of range')
    _expect_value_error(lambda: eng.interpolate(a, b, 1.5), 't=1.5 out of range')
    _expect_value_error(lambda: eng.interpolate(a, np.zeros((3, 3, 3), np.uint8), 0.5),
                        'shape mismatch')
    _expect_value_error(lambda: eng.interpolate(a, np.zeros((2, 2, 3), np.uint16), 0.5),
                        'dtype mismatch')


def check_scene_cut_detector():
    print('=== 2. SceneCutDetector: hard cuts fire, in-scene motion does not ===')
    from realesrgan.video_vfi import SceneCutDetector

    det = SceneCutDetector()
    assert det.threshold == 28.0, f'default threshold {det.threshold}'

    black = np.zeros((144, 256, 3), dtype=np.uint8)
    white = np.full((144, 256, 3), 255, dtype=np.uint8)
    s_hard = det.score(black, white)
    assert abs(s_hard - 255.0) < 1e-6, f'black vs white score {s_hard}'
    assert det.is_cut(black, white), 'hard cut (black vs white) did not fire'
    print(f'  OK   hard cut: black vs white scores {s_hard:.1f} >= 28.0 -> is_cut True')

    # in-scene motion: a clamped horizontal ramp shifted by 2 pixels
    row = np.minimum(np.arange(256, dtype=np.int64), 220).astype(np.uint8)
    base = np.tile(row, (144, 1))
    shifted = base.copy()
    shifted[:, 2:] = base[:, :-2]
    s_motion = det.score(base, shifted)
    assert not det.is_cut(base, shifted), \
        f'in-scene 2 px motion fired a cut (score {s_motion:.2f})'
    assert 0.0 < s_motion < 10.0, f'motion score {s_motion:.2f} out of the expected band'
    print(f'  OK   in-scene motion: 2 px shifted gradient scores {s_motion:.2f} < 10 '
          '-> is_cut False')

    gray64 = np.full((144, 256, 3), 64, dtype=np.uint8)
    gray128 = np.full((144, 256, 3), 128, dtype=np.uint8)
    s1, s2, s3 = det.score(black, gray64), det.score(black, gray128), det.score(black, white)
    assert abs(s1 - 64.0) < 1e-6 and abs(s2 - 128.0) < 1e-6, f'solid scores {s1}, {s2}'
    assert 0.0 < s1 < s2 < s3, f'score not monotonic in color distance: {s1}, {s2}, {s3}'
    print(f'  OK   score monotonic with color distance: 64 -> {s1:.1f}, 128 -> {s2:.1f}, '
          f'255 -> {s3:.1f}')

    strict = SceneCutDetector(threshold=300.0)
    assert not strict.is_cut(black, white), 'threshold=300 must not fire even on black/white'
    sensitive = SceneCutDetector(threshold=1.0)
    assert sensitive.is_cut(base, shifted), 'threshold=1.0 must fire on the shifted gradient'
    print('  OK   threshold honored both ways (300.0 suppresses a hard cut, '
          '1.0 fires on in-scene motion)')


def check_interpolate_stream():
    print('=== 3. interpolate_stream: count, order, blends, cuts, pts, laziness ===')
    from realesrgan.video_vfi import LinearBlendVFI, interpolate_stream

    eng = LinearBlendVFI()
    frames = [_solid(0), _solid(20), _solid(40), _solid(60)]  # steps of 20: no cut (MAD 20 < 28)
    outs = list(interpolate_stream(eng, iter((f, None) for f in frames), factor=3))
    # exact count formula: N + (N-1)*(factor-1) = 4 + 3*2 = 10
    assert len(outs) == 10, f'expected 10 outputs (4 + 3 gaps x 2 midpoints), got {len(outs)}'
    assert all(o[0].shape == (4, 4, 3) and o[0].dtype == np.uint8 for o in outs), \
        'every synthesized/source frame must keep the source geometry and dtype'
    values = [int(o[0][0, 0, 0]) for o in outs]
    assert values == [0, 7, 13, 20, 27, 33, 40, 47, 53, 60], f'blend sequence: {values}'
    passthrough = [outs[i][0] for i in (0, 3, 6, 9)]
    assert passthrough[0] is frames[0] and passthrough[1] is frames[1] \
        and passthrough[2] is frames[2] and passthrough[3] is frames[3], \
        'source frames must pass through by reference (preserved originals)'
    assert all(o[1] is None for o in outs), 'None pts must stay None'
    print('  OK   4 sources x factor 3 -> 10 frames, midpoints blend exactly '
          '(7/13, 27/33, 47/53), sources pass through by reference')

    # scene cut between source frames 3 and 4 (solid 0 -> solid 255, MAD 255)
    cut_frames = [_solid(0), _solid(20), _solid(0), _solid(255)]
    outs = list(interpolate_stream(eng, iter((f, None) for f in cut_frames), factor=3))
    values = [int(o[0][0, 0, 0]) for o in outs]
    # gaps 1->2 and 2->3 blend normally (13/7 and 7/13); gap 3->4 must NOT blend:
    # a blend at t=1/3 of (0, 255) would be 85 - the replicates are exact 0s instead
    assert values == [0, 7, 13, 20, 13, 7, 0, 0, 0, 255], f'cut sequence: {values}'
    assert outs[6][0] is cut_frames[2], \
        'source frame 3 (first endpoint of the cut gap) must pass through by reference'
    for i in (7, 8):
        assert np.array_equal(outs[i][0], cut_frames[2]), \
            f'cut midpoint {i} must replicate frame 3 exactly'
        assert outs[i][0] is not cut_frames[2], 'cut midpoints must be fresh copies'
    print('  OK   scene cut before the last source: 2 midpoints replicate frame 3 exactly '
          '(no blend, no exception), source endpoint passes through by reference, '
          'neighbors still blend')

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    vlog = logging.getLogger('realesrgan.video_vfi')
    handler = _Capture(level=logging.DEBUG)
    vlog.addHandler(handler)
    old_level = vlog.level
    vlog.setLevel(logging.DEBUG)
    try:
        list(interpolate_stream(eng, iter((f, None) for f in cut_frames), factor=3))
    finally:
        vlog.removeHandler(handler)
        vlog.setLevel(old_level)
    assert any('scene cut' in m for m in records), f'no debug line logged: {records}'
    print(f'  OK   scene cut logged one debug line ("{records[0][:58]}...")')

    # pts synthesis: linear placement, strictly increasing when sources are
    pairs = [(f, p) for f, p in zip(frames, (0.0, 0.5, 1.0, 1.5))]
    pts = [o[1] for o in interpolate_stream(eng, iter(pairs), factor=3)]
    expected = [0.0, 1 / 6, 1 / 3, 0.5, 2 / 3, 5 / 6, 1.0, 7 / 6, 4 / 3, 1.5]
    for got, exp in zip(pts, expected):
        assert got is not None and abs(got - exp) < 1e-9, f'pts {got} != {exp}'
    assert all(pts[i + 1] > pts[i] for i in range(len(pts) - 1)), \
        f'synthesized pts not strictly increasing: {pts}'
    print('  OK   pts synthesized by linear placement, strictly increasing across '
          'all 10 outputs')

    pairs = [(_solid(0), 0.0), (_solid(20), None), (_solid(40), 1.0), (_solid(60), 1.5)]
    pts = [o[1] for o in interpolate_stream(eng, iter(pairs), factor=3)]
    assert pts[0] == 0.0 and pts[3] is None and pts[6] == 1.0 and pts[9] == 1.5, \
        f'mixed pts pass-through broken: {pts}'
    assert all(pts[i] is None for i in (1, 2, 4, 5)), \
        f'gaps touching a None source pts must synthesize None: {pts}'
    assert abs(pts[7] - 7 / 6) < 1e-9 and abs(pts[8] - 4 / 3) < 1e-9, \
        f'pts synthesis in the complete gap broken: {pts[7]}, {pts[8]}'
    print('  OK   None-safe: gaps touching a None source pts yield None midpoints, '
          'complete gaps still interpolate')

    # laziness: a counting iterator - pulling 5 outputs at factor 4 must consume
    # exactly 2 inputs (f0, then f1 which covers 3 midpoints + f1 itself)
    class _Counting:
        def __init__(self, items):
            self._items = list(items)
            self._next_i = 0
            self.consumed = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self._next_i >= len(self._items):
                raise StopIteration
            self.consumed += 1
            item = self._items[self._next_i]
            self._next_i += 1
            return item

    src = _Counting([(_solid(10), None) for _ in range(6)])
    gen = interpolate_stream(eng, src, factor=4)
    pulled = [next(gen) for _ in range(5)]
    assert len(pulled) == 5 and src.consumed == 2, \
        f'pulling 5 outputs consumed {src.consumed} inputs (expected exactly 2)'
    next(gen)
    assert src.consumed == 3, f'sixth output must pull exactly one more input: {src.consumed}'
    assert src.consumed < 6, 'the stream must never consume the whole source upfront'
    print('  OK   lazy: 5 outputs pulled -> exactly 2 inputs consumed (6th output -> 3), '
          'generator never pulls ahead of need')

    _expect_value_error(lambda: list(interpolate_stream(eng, [], factor=0)),
                        'factor=0')
    _expect_value_error(lambda: list(interpolate_stream(eng, [], factor=2.5)),
                        'factor=2.5 (non-integral)')
    assert list(interpolate_stream(eng, [], factor=2)) == [], 'empty stream yields nothing'
    single = [(_solid(9), 0.0)]
    outs = list(interpolate_stream(eng, iter(single), factor=2))
    assert len(outs) == 1 and outs[0][0] is single[0][0], \
        'a single source frame passes through unchanged'
    assert list(interpolate_stream(eng, iter((f, None) for f in frames), factor=1)) \
        == [(f, None) for f in frames], 'factor=1 is a pure passthrough'
    print('  OK   edge streams: empty -> nothing, single -> itself, factor=1 -> passthrough')


def check_end_to_end(tmp):
    print('=== 4. End-to-end mini clip: interpolate_stream -> VideoWriter -> re-decode ===')
    from realesrgan.video_vfi import LinearBlendVFI, interpolate_stream

    src_path = os.path.join(tmp, 'vfi_src.mp4')
    writer = cv2.VideoWriter(src_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {src_path}'
    for k in range(N_SRC):
        x = 8 + 4 * k  # 4 px per source frame, strictly advancing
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
    assert len(src_frames) == N_SRC, f'decoded {len(src_frames)} source frames, expected {N_SRC}'
    print(f'  OK   source clip: {len(src_frames)} frames {W}x{H} @ {FPS} fps, '
          'moving square 4 px/frame')

    dst_path = os.path.join(tmp, 'vfi_out.mp4')
    writer = cv2.VideoWriter(dst_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS * 2, (W, H))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {dst_path}'
    written = 0
    # streamed straight into the encoder - nothing accumulates (the pts lane is
    # None because cv2.VideoCapture exposes no PTS; the None path must hold here)
    stream = interpolate_stream(LinearBlendVFI(), ((f, None) for f in src_frames), factor=2)
    for out_frame, _pts in stream:
        assert out_frame.shape == (H, W, 3) and out_frame.dtype == np.uint8, \
            f'output geometry broken: {out_frame.shape} {out_frame.dtype}'
        writer.write(out_frame)
        written += 1
    writer.release()
    # exact count formula: (N-1)*factor + 1 = 9*2 + 1 = 19 = 10 sources + 9 midpoints;
    # the frame RATE doubles (24 -> 48 fps) because each source interval splits in two
    assert written == 19, f'expected (N-1)*factor + 1 = 19 frames, wrote {written}'
    print(f'  OK   stream wrote {written} frames ((N-1)*factor+1 = 10 sources + 9 '
          f'midpoints) at {FPS * 2} fps target, geometry/dtype preserved on every frame')

    cap = cv2.VideoCapture(dst_path)
    assert cap.isOpened(), f'{dst_path} does not reopen'
    fps_out = float(cap.get(cv2.CAP_PROP_FPS))
    decoded = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        decoded.append(frame)
    cap.release()
    assert len(decoded) == written == 19, \
        f're-decoded {len(decoded)} frames, wrote {written}'
    assert all(f.shape == (H, W, 3) and f.dtype == np.uint8 for f in decoded), \
        'decoded output geometry/dtype must match the input clip'
    assert abs(fps_out - FPS * 2) < 0.5, f'output fps {fps_out}, expected ~{FPS * 2}'
    print(f'  OK   re-decoded: {len(decoded)} frames, all {W}x{H}x3 uint8, '
          f'container fps {fps_out:g}')

    # the square advances monotonically (blends place it at half-steps of 2 px):
    # rightmost column whose distance from the solid background exceeds the mask
    # threshold; decoded sources are lossy (mp4v) so tolerances are generous
    rights = []
    bg_ref = np.full((H, W, 3), BG, dtype=np.uint8)
    for frame in decoded:
        d = cv2.absdiff(frame, bg_ref).max(axis=2)
        cols = np.where((d > 60).any(axis=0))[0]
        assert cols.size > 0, 'moving square lost in a decoded frame'
        rights.append(int(cols.max()))
    assert all(rights[i + 1] >= rights[i] - 1 for i in range(len(rights) - 1)), \
        f'square position not monotonic: {rights}'
    assert rights[-1] - rights[0] >= 24, f'square did not advance: {rights}'
    print(f'  OK   square right edge advances monotonically: {rights[0]} -> {rights[-1]} '
          '(1 px codec tolerance per step, net advance >= 24)')

    diffs = [float(cv2.absdiff(decoded[i], decoded[i + 1]).mean())
             for i in range(len(decoded) - 1)]
    assert max(diffs) < 20.0, \
        f'crash-level flicker: max consecutive MAD {max(diffs):.2f}'
    print(f'  OK   consecutive decoded MADs bounded: max {max(diffs):.2f} < 20.0 '
          '(blend of a 2 px square shift + codec noise, no cut-level jumps)')


def main():
    with tempfile.TemporaryDirectory(prefix='video_vfi_test_', dir='/tmp') as tmp:
        check_linear_blend()
        check_scene_cut_detector()
        check_interpolate_stream()
        check_end_to_end(tmp)
    print('\nALL VIDEO-VFI CHECKS PASSED')


if __name__ == '__main__':
    main()
