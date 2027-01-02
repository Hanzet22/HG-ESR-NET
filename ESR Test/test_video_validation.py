"""
Checks for the section 15.8 media-fidelity validation layer
(realesrgan/video_validation.py).

The validator module is pure cv2 (+ numpy, no torch) with PyAV strictly
optional; this test exercises both worlds:

  1. CheckResult contract    - the exact dataclass fields and the
                               validate_video() signature the C-wave
                               integration test will consume
  2. Healthy clip            - validate_video() on a clean h264 clip: every
                               check passes or skips for the right reason
                               (pix_fmt warning on yuv420p, scene_integrity
                               and av_sync skip without an output/audio)
  3. Expectations wiring     - expected frame_count/duration_seconds/wh/
                               has_audio: matches pass, mismatches error
  4. Container metadata lies - a truncated mp4 whose metadata reports 12
                               frames while 6 decode -> info, not error
  5. Timestamps              - CFR clip clean; a duplicated-timestamp source
                               flags DUPLICATED as error; a VFR source is
                               reported as info 'VFR source', passed True;
                               use_av=False falls back to 'av-missing' info
  6. Duration tolerance      - expected 2.0s vs actual ~1.0s -> error;
                               expected 1.0s within +/-10% -> pass
  7. Dimensions              - expected_wh match and mismatch
  8. Scene integrity         - frames 2 and 3 swapped in a re-written clip ->
                               error with first_bad_frame_index 2; a faithful
                               re-encode passes 1:1; an SR-style 2x output
                               passes via the downscaled-hash path
  9. A/V sync                - no-audio clip -> passed None info; a clip with
                               audio 0.5s shorter than video -> error
 10. Garbage input           - a non-video file yields error/skip results,
                               never an exception, and check-name filtering /
                               unknown names behave

Fixture notes
-------------
Synthetic clips come from cv2 (mp4v writer) and /usr/bin/ffmpeg (h264, audio,
VFR via setpts). The duplicated-timestamp source is the one fixture ffmpeg
cannot produce: with setpts the encoder timebase (1/fps) rounds the duplicate
back into an exact duplicate and either the encoder re-times it or the muxer
silently drops the frame (12 frames in, 11 out, observed). So that fixture is
built through PyAV (mpeg4, no B-frames, DTS==PTS) writing each frame with an
explicit PTS schedule where the last frame lands one timebase tick after its
predecessor - a sub-median delta, the DUPLICATED signature. The VFR clip uses
alternating 1/24 and 2/24 deltas: well past the 20% non-uniformity rule but
with no gap anywhere near the duplicate/missing thresholds, so the only thing
it can trip is the IRREGULAR/'VFR source' classification.

Usage
-----
    python test_video_validation.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import av
import cv2
import dataclasses
import inspect
import numpy as np
import subprocess
import tempfile
import warnings

from realesrgan.video_validation import (DEFAULT_CHECKS, CheckResult, check_av_sync, check_dimensions, check_duration,
                                         check_frame_count, check_monotonic_timestamps, check_opens,
                                         check_scene_integrity, failed, validate_video)

FFMPEG_BIN = '/usr/bin/ffmpeg'
FPS = 24
SIZE = 128  # 16px checker cells -> 8x8 hash cells map 1:1 onto the pattern


def _checker_frames(n, size=SIZE, cell=16):
    """Checkerboard frames whose parity flips per frame: adjacent frames
    differ in every hash cell (a pure brightness ramp would hash identically
    per frame and hide reorders); the large flat cells survive mp4v/h264."""
    yy, xx = np.mgrid[0:size, 0:size]
    base = ((yy // cell + xx // cell) % 2) * 255
    for i in range(n):
        pat = base if i % 2 == 0 else 255 - base
        yield np.stack([pat] * 3, axis=2).astype(np.uint8)


def _write_cv2_clip(path, n_frames):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (SIZE, SIZE))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {path} for the synthetic clip'
    for frame in _checker_frames(n_frames):
        writer.write(frame)
    writer.release()


def _run_ffmpeg(args, what):
    result = subprocess.run([FFMPEG_BIN, '-y', '-loglevel', 'error'] + args, capture_output=True, text=True)
    assert result.returncode == 0, f'ffmpeg failed for {what}: rc={result.returncode} {result.stderr}'


def _write_duplicate_pts_clip(src_path, dst_path, duplicate_index):
    """Re-encode each decoded frame with an explicit PTS schedule in which
    frame `duplicate_index` lands one timebase tick (1/12288s) after its
    predecessor - a sub-median delta, i.e. the DUPLICATED signature.

    /usr/bin/ffmpeg cannot be coaxed into producing this: with setpts the
    encoder timebase rounds the tick back to an exact duplicate, after which
    the encoder re-times it or the muxer drops the frame. PyAV mpeg4 (no
    B-frames, DTS==PTS) writes the pts verbatim.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        src = av.open(src_path)
        dst = av.open(dst_path, 'w')
        stream = dst.add_stream('mpeg4', rate=FPS)
        cc = stream.codec_context
        cc.width = SIZE
        cc.height = SIZE
        cc.pix_fmt = 'yuv420p'
        cc.time_base = __import__('fractions').Fraction(1, 12288)
        cc.options = {'qmin': '4', 'qmax': '6'}
        ticks = [i * 512 for i in range(12)]  # 512 ticks @ 1/12288 = 1/24s
        ticks[duplicate_index] = ticks[duplicate_index - 1] + 1
        idx = 0
        for frame in src.decode(video=0):
            frame.pts = ticks[idx]
            frame.time_base = cc.time_base
            for pkt in stream.encode(frame):
                dst.mux(pkt)
            idx += 1
        for pkt in stream.encode():
            dst.mux(pkt)
        dst.close()
        src.close()
    assert idx == 12, f'duplicate-pts fixture encoded {idx} frames, expected 12'


def _build_fixtures(tmp):
    base12 = os.path.join(tmp, 'base12.mp4')
    base24 = os.path.join(tmp, 'base24.mp4')
    _write_cv2_clip(base12, 12)
    _write_cv2_clip(base24, 24)

    healthy = os.path.join(tmp, 'healthy.mp4')
    _run_ffmpeg(['-i', base12, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', healthy], 'h264 healthy clip')

    # metadata-at-front copy, then byte-truncated: metadata reports 12, ~6 decode
    fast = os.path.join(tmp, 'fast.mp4')
    _run_ffmpeg(['-i', base12, '-c:v', 'copy', '-movflags', '+faststart', fast], 'faststart copy')
    truncated = os.path.join(tmp, 'truncated.mp4')
    with open(fast, 'rb') as f:
        data = f.read()
    with open(truncated, 'wb') as f:
        f.write(data[:int(len(data) * 0.8)])

    # VFR: alternating 1/24 and 2/24 deltas -> non-uniform beyond 20%, no gaps
    vfr = os.path.join(tmp, 'vfr.mp4')
    _run_ffmpeg([
        '-i',
        base12,
        '-vf',
        "setpts='if(mod(N,2),(trunc(N/2)*3+1)/24,trunc(N/2)*3/24)/TB'",
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        vfr,
    ], 'VFR clip')

    duplicated = os.path.join(tmp, 'duplicated.mp4')
    _write_duplicate_pts_clip(base12, duplicated, duplicate_index=11)

    # reordered: decode base12 with cv2, swap frames 2 and 3, rewrite with cv2
    reordered = os.path.join(tmp, 'reordered.mp4')
    cap = cv2.VideoCapture(base12)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    assert len(frames) == 12, f'base decode gave {len(frames)} frames'
    frames[2], frames[3] = frames[3], frames[2]
    writer = cv2.VideoWriter(reordered, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (SIZE, SIZE))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()

    # SR-style output: every frame nearest-2x upscaled, cv2 re-encoded.
    # Built from a fresh decode - `frames` is the swapped list by now.
    sr2x = os.path.join(tmp, 'sr2x.mp4')
    cap = cv2.VideoCapture(base12)
    plain = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        plain.append(frame)
    cap.release()
    writer = cv2.VideoWriter(sr2x, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (SIZE * 2, SIZE * 2))
    assert writer.isOpened()
    for frame in plain:
        writer.write(cv2.resize(frame, (SIZE * 2, SIZE * 2), interpolation=cv2.INTER_NEAREST))
    writer.release()

    # audio 0.5s vs video 1.0s: drift 0.5s > 0.25s tolerance
    avsync_short = os.path.join(tmp, 'avsync_short.mp4')
    _run_ffmpeg([
        '-f',
        'lavfi',
        '-i',
        'sine=frequency=440:duration=0.5',
        '-i',
        base24,
        '-map',
        '1:v',
        '-map',
        '0:a',
        '-c:v',
        'copy',
        '-c:a',
        'aac',
        avsync_short,
    ], 'audio-shorter-than-video clip')

    garbage = os.path.join(tmp, 'garbage.bin')
    with open(garbage, 'wb') as f:
        f.write(b'this is not a video file at all')

    return {
        'base12': base12,
        'base24': base24,
        'healthy': healthy,
        'truncated': truncated,
        'vfr': vfr,
        'duplicated': duplicated,
        'reordered': reordered,
        'sr2x': sr2x,
        'avsync_short': avsync_short,
        'garbage': garbage,
    }


def check_contract():
    print('=== 1. CheckResult contract + validate_video signature ===')
    fields = [f.name for f in dataclasses.fields(CheckResult)]
    assert fields == ['name', 'passed', 'severity', 'detail', 'metrics'], fields
    print(f'  OK   CheckResult fields exactly {fields} (passed: bool|None, severity error|warning|info)')
    params = list(inspect.signature(validate_video).parameters)
    assert params == ['input_path', 'checks', 'expected'], params
    print(f'  OK   validate_video{tuple(params)} -> list[CheckResult]')
    assert DEFAULT_CHECKS == ('opens', 'frame_count', 'monotonic_timestamps', 'duration', 'dimensions', 'pixel_format',
                              'scene_integrity', 'av_sync')
    print(f'  OK   default checklist order: {list(DEFAULT_CHECKS)}')


def check_healthy_clip(fx):
    print('=== 2. Healthy clip: full default checklist ===')
    results = validate_video(fx['healthy'])
    assert len(results) == len(DEFAULT_CHECKS)
    by_name = {r.name: r for r in results}
    for r in results:
        assert isinstance(r, CheckResult)
        assert r.severity in ('error', 'warning', 'info')
    assert not failed(results), [r.detail for r in failed(results)]

    opens = by_name['opens']
    assert opens.passed is True and opens.severity == 'info'
    fc = by_name['frame_count']
    assert fc.passed is True and fc.metrics['decoded'] == 12
    mono = by_name['monotonic_timestamps']
    assert mono.passed is True and mono.metrics['vfr'] is False
    assert mono.metrics['duplicate_frame_indices'] == []
    dur = by_name['duration']
    assert dur.passed is True and abs(dur.metrics['decoded_duration_s'] - 0.5) < 0.02
    dims = by_name['dimensions']
    assert dims.passed is True and dims.metrics['width'] == SIZE and dims.metrics['height'] == SIZE
    pixfmt = by_name['pixel_format']
    assert pixfmt.passed is True and pixfmt.severity == 'warning'
    assert 'yuv420p' in pixfmt.metrics['pix_fmts'], pixfmt.metrics
    assert pixfmt.metrics['chroma_subsampled'] is True
    scene = by_name['scene_integrity']
    assert scene.passed is None and 'no output path' in scene.detail
    sync = by_name['av_sync']
    assert sync.passed is None and 'no audio stream' in sync.detail
    print(f"  OK   8/8 checks ran; errors: none; duration {dur.metrics['decoded_duration_s']:.3f}s, "
          f"pix_fmt {sorted(pixfmt.metrics['pix_fmts'])} (warning), scene_integrity/av_sync skipped "
          f"for the documented reasons")


def check_expectations(fx):
    print('=== 3. expected wiring: frame_count / duration_seconds / wh / has_audio ===')
    results = validate_video(
        fx['healthy'], expected={
            'frame_count': 12,
            'duration_seconds': 0.5,
            'wh': (SIZE, SIZE),
            'has_audio': False
        })
    assert not failed(results), [r.detail for r in failed(results)]
    by_name = {r.name: r for r in results}
    assert by_name['frame_count'].passed is True
    assert by_name['duration'].passed is True
    assert by_name['dimensions'].passed is True
    print('  OK   all four expectations met -> no failed results')

    results = validate_video(fx['healthy'], expected={'frame_count': 99})
    errs = failed(results)
    assert len(errs) == 1 and errs[0].name == 'frame_count'
    assert errs[0].metrics['decoded'] == 12 and errs[0].metrics['expected'] == 99
    print('  OK   expected frame_count=99 vs decoded 12 -> error')

    results = validate_video(fx['healthy'], expected={'wh': (64, 64)})
    errs = failed(results)
    assert len(errs) == 1 and errs[0].name == 'dimensions'
    print('  OK   expected wh=64x64 vs decoded 128x128 -> error')

    results = validate_video(fx['healthy'], expected={'has_audio': True})
    errs = failed(results)
    assert len(errs) == 1 and errs[0].name == 'av_sync'
    print('  OK   expected has_audio=True on a silent clip -> error')

    results = validate_video(fx['healthy'], checks=['frame_count'])
    assert [r.name for r in results] == ['frame_count']
    print('  OK   checks=["frame_count"] runs exactly one check')


def check_metadata_lies(fx):
    print('=== 4. Container metadata lies: truncated mp4 -> info, not error ===')
    result = check_frame_count(fx['truncated'])
    assert result.passed is True, result.detail
    assert result.severity == 'info', result.detail
    assert 'inventory only' in result.detail, result.detail
    assert result.metrics['decoded'] < result.metrics['container_metadata'], result.metrics
    print(f"  OK   metadata says {result.metrics['container_metadata']} frames, "
          f"{result.metrics['decoded']} decode -> passed=True severity=info (inventory only)")


def check_timestamps(fx):
    print('=== 5. Timestamps: CFR clean, DUPLICATED error, VFR info, av-missing fallback ===')
    healthy = check_monotonic_timestamps(fx['healthy'])
    assert healthy.passed is True and healthy.metrics['vfr'] is False
    assert healthy.metrics['missing_frame_indices'] == []
    print(f"  OK   healthy h264 CFR: median delta {healthy.metrics['median_delta_s']:.4f}s, "
          f"no anomalies")

    dup = check_monotonic_timestamps(fx['duplicated'])
    assert dup.passed is False and dup.severity == 'error', dup.detail
    assert 'DUPLICATED' in dup.detail, dup.detail
    assert dup.metrics['duplicate_frame_indices'] == [11], dup.metrics
    print(f"  OK   duplicated-timestamp source -> error: {dup.detail.split(': ', 1)[1]}")

    vfr = check_monotonic_timestamps(fx['vfr'])
    assert vfr.passed is True, vfr.detail
    assert vfr.severity == 'info', vfr.detail
    assert vfr.metrics['vfr'] is True, vfr.metrics
    assert 'VFR source' in vfr.detail, vfr.detail
    assert vfr.metrics['missing_frame_indices'] == [], vfr.metrics
    assert vfr.metrics['duplicate_frame_indices'] == [], vfr.metrics
    print(f"  OK   VFR source -> passed=True severity=info, irregular fraction "
          f"{vfr.metrics['irregular_fraction']:.0%}, no gaps or duplicates flagged")

    fallback = check_monotonic_timestamps(fx['healthy'], use_av=False)
    assert fallback.passed is True and fallback.severity == 'info'
    assert 'av-missing' in fallback.detail and fallback.metrics['mode'] == 'cv2-frame-indices'
    print("  OK   use_av=False -> 'av-missing' info result, mode cv2-frame-indices")


def check_duration_tolerance(fx):
    print('=== 6. Duration tolerance: +/-10% relative ===')
    wrong = check_duration(fx['base24'], expected_seconds=2.0, tolerance=0.1)
    assert wrong.passed is False and wrong.severity == 'error', wrong.detail
    assert wrong.metrics['relative_error'] > 0.1, wrong.metrics
    print(f"  OK   expected 2.0s vs decoded {wrong.metrics['decoded_duration_s']:.3f}s "
          f"(rel err {wrong.metrics['relative_error']:.0%}) -> error")

    right = check_duration(fx['base24'], expected_seconds=1.0, tolerance=0.1)
    assert right.passed is True, right.detail
    assert right.metrics['relative_error'] <= 0.1
    assert right.metrics['decoded_duration_s'] > 0.98, right.metrics
    print(f"  OK   expected 1.0s vs decoded {right.metrics['decoded_duration_s']:.3f}s "
          f"(rel err {right.metrics['relative_error']:.1%}) -> pass within +/-10%")


def check_dimensions_check(fx):
    print('=== 7. Dimensions ===')
    ok = check_dimensions(fx['healthy'], expected_wh=(SIZE, SIZE))
    assert ok.passed is True and ok.metrics['n_distinct_sizes'] == 1
    bad = check_dimensions(fx['healthy'], expected_wh=(64, 64))
    assert bad.passed is False and bad.severity == 'error' and 'expected 64x64' in bad.detail
    print(f"  OK   uniform {SIZE}x{SIZE} passes; expected_wh=(64,64) -> error")


def check_scene_integrity_check(fx):
    print('=== 8. Scene integrity: reorder, faithful re-encode, SR-style 2x ===')
    result = check_scene_integrity(fx['base12'], fx['reordered'])
    assert result.passed is False and result.severity == 'error', result.detail
    assert result.metrics['first_bad_frame_index'] == 2, result.metrics
    assert 'reordered' in result.detail, result.detail
    print(f"  OK   frames 2/3 swapped -> error at first_bad_frame_index="
          f"{result.metrics['first_bad_frame_index']} "
          f"(hamming {result.metrics['hamming_bits_at_first_bad']}/64)")

    faithful = check_scene_integrity(fx['base12'], fx['healthy'])
    assert faithful.passed is True, faithful.detail
    assert faithful.metrics['max_hamming_bits_seen'] <= 16, faithful.metrics
    print(f"  OK   faithful h264 re-encode vs source -> 1:1 order match, max hamming "
          f"{faithful.metrics['max_hamming_bits_seen']}/64")

    sr = check_scene_integrity(fx['base12'], fx['sr2x'])
    assert sr.passed is True, sr.detail
    assert sr.metrics['downscaled_to_wh'] == [SIZE, SIZE], sr.metrics
    print(f"  OK   SR-style 2x output -> hashes compared after downscale to "
          f"{sr.metrics['downscaled_to_wh']}, max hamming {sr.metrics['max_hamming_bits_seen']}/64")

    skipped = check_scene_integrity(fx['base12'])
    assert skipped.passed is None and 'no output path' in skipped.detail


def check_av_sync_check(fx):
    print('=== 9. A/V sync: no-audio info, short-audio error ===')
    silent = check_av_sync(fx['healthy'])
    assert silent.passed is None and silent.severity == 'info'
    assert 'no audio stream' in silent.detail
    print('  OK   silent clip -> passed=None info "no audio stream" (reported, not dropped)')

    short = check_av_sync(fx['avsync_short'])
    assert short.passed is False and short.severity == 'error', short.detail
    drift = short.metrics['drift_s']
    assert drift > 0.25, short.metrics
    print(f"  OK   audio {short.metrics['audio_duration_s']:.3f}s vs video "
          f"{short.metrics['video_duration_s']:.3f}s -> error, drift {drift:.3f}s > 0.25s")


def check_garbage_and_filtering(fx):
    print('=== 10. Garbage input and check filtering ===')
    results = validate_video(fx['garbage'])
    by_name = {r.name: r for r in results}
    assert by_name['opens'].passed is False and by_name['opens'].severity == 'error'
    for name in ('frame_count', 'dimensions'):
        assert by_name[name].passed is None, by_name[name].detail
    print('  OK   non-video file -> opens error, downstream checks skip, no exception')

    opens = check_opens(fx['garbage'])
    assert opens.passed is False and 'could not open' in opens.detail
    print('  OK   check_opens on garbage -> error CheckResult, not an exception')

    try:
        validate_video(fx['healthy'], checks=['nonexistent'])
    except ValueError as e:
        assert 'nonexistent' in str(e)
        print('  OK   unknown check name -> ValueError listing valid checks')
    else:
        raise AssertionError('unknown check name did not raise ValueError')


def main():
    with tempfile.TemporaryDirectory(prefix='video_validation_test_') as tmp:
        fx = _build_fixtures(tmp)
        check_contract()
        check_healthy_clip(fx)
        check_expectations(fx)
        check_metadata_lies(fx)
        check_timestamps(fx)
        check_duration_tolerance(fx)
        check_dimensions_check(fx)
        check_scene_integrity_check(fx)
        check_av_sync_check(fx)
        check_garbage_and_filtering(fx)
    print('\nALL VIDEO-VALIDATION CHECKS PASSED')


if __name__ == '__main__':
    main()
