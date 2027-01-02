"""
End-to-end integration suite for the whole video stack: CLI video path, VFI,
the av transport, the validation layer, and the benchmark harness together -
every scenario asserts on the OUTPUT FILE through realesrgan.video_validation
(decode-verified), not just on decoded shapes.

Every check drives the REAL CLI as a subprocess (or the real module entry
points in-process) against a tiny deterministic 2x ONNX model (export pattern
from test_video_engine.py) and three synthetic clips built in /tmp:

  (a) checker.mp4    - CFR mp4v 64x48 24 fps, 16 frames of an 8px checkerboard
                       whose parity flips every frame (and whose brightness
                       steps per frame), so reorder, duplication, or loss all
                       break the validation layer's 1:1 hash compare
  (b) cfr_audio.mp4  - h264 + aac via /usr/bin/ffmpeg (testsrc + sine, 1s)
  (c) vfr.mp4        - VFR mp4v via ffmpeg setpts: alternating 3/48 s and
                       1/48 s deltas on 16 frames (generated at rate=48 so
                       every PTS is an integer number of input-tb ticks -
                       fractional ticks collide and the muxer drops a frame)

Scenarios:

  1. Baseline fidelity   - CLI --video on (a), --outscale 2: validate_video()
                           with frame_count/wh expectations, plus a
                           check_scene_integrity(source, output) 1:1 hash
                           compare (validate_video's checklist wires only one
                           path - the direct two-path call is the module's
                           supported API for the source-vs-output compare);
                           zero failed() results
  2. VFR through cv2     - CLI --video on (c): the cv2 engine sees no PTS and
                           re-times at the source's average fps (the
                           documented known gap) - the output still validates
                           (monotonic_timestamps passed; an info-level VFR
                           note is acceptable) and its duration stays within
                           0.2s of the source container duration. Then
                           process_video_av on the SAME clip: vfr_preserved
                           True and the re-decoded output PTS deltas are
                           genuinely non-uniform - the cv2-vs-av VFR contrast
                           this stack documents
  3. Audio preservation  - process_video_av on (b): audio_copied True and the
                           output carries an aac stream. The CLI --video path
                           does NOT preserve audio (cv2 has no audio API -
                           the documented reason --av-transport exists);
                           validate_video reports that as an info
                           'no audio stream' result, never a silent drop
  4. Benchmark sanity    - scripts/video_benchmark.py --selftest on (a)
                           --max-frames 16: exit 0, JSON written, metrics keys
                           present, frames_out matching the (N-1)*factor+1
                           contract on the VFI rows
  5. Full-stack manifest - CLI --video --vfi 2 --run_manifest on (a): the
                           manifest record carries vfi_factor 2, frames_read
                           16, frames_written 31, status completed, and the
                           output validates at 31 frames ((16-1)*2+1)

Usage
-----
    python test_video_integration.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CLI = os.path.join(ROOT, 'inference_realesrgan.py')
BENCHMARK = os.path.join(ROOT, 'scripts', 'video_benchmark.py')
FFMPEG_BIN = '/usr/bin/ffmpeg'

import cv2  # noqa: E402  (path shim must run first)
import numpy as np  # noqa: E402
import torch  # noqa: E402

try:
    import av
except ImportError as e:  # the av-transport scenarios are the point of this suite
    raise SystemExit('test_video_integration: PyAV (av) is required for the transport '
                     'scenarios - install it with `pip install av`.') from e

from realesrgan.video_validation import check_scene_integrity  # noqa: E402
from realesrgan.video_validation import check_av_sync, failed, validate_video  # noqa: E402


def _tiny_sr_torch():
    """A deterministic 2x SR model: nearest-2x then an identity conv."""
    upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')
    conv = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, :, 1, 1] = torch.eye(3)  # per-channel identity, not all-ones
    return torch.nn.Sequential(upsample, conv)


def _export_tiny_onnx(path):
    """Export the tiny reference model to ONNX with dynamic spatial dims."""
    try:
        torch.onnx.export(
            _tiny_sr_torch().eval(),
            torch.rand(1, 3, 16, 16),
            path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {
                    0: 'batch',
                    2: 'height',
                    3: 'width'
                },
                'output': {
                    0: 'batch',
                    2: 'height',
                    3: 'width'
                }
            },
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        # older torch builds without the dynamo kwarg
        torch.onnx.export(
            _tiny_sr_torch().eval(),
            torch.rand(1, 3, 16, 16),
            path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {
                    0: 'batch',
                    2: 'height',
                    3: 'width'
                },
                'output': {
                    0: 'batch',
                    2: 'height',
                    3: 'width'
                }
            },
            opset_version=17,
        )


def _write_checker_clip(path, fps=24, frames=16, width=64, height=48):
    """Write a CFR mp4v clip of an 8px checkerboard, parity flipped per frame.

    Frame i flips the checker parity ((x//8 + y//8 + i) % 2) and steps the
    base brightness with i, so every frame differs from its neighbours: the
    mean-hash 1:1 compare in check_scene_integrity sees an adjacent-frame
    swap/duplicate/loss as a hamming blowup instead of a wash.
    """
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {path} for the synthetic clip'
    xs, ys = np.meshgrid(np.arange(width), np.arange(height))
    for i in range(frames):
        checker = (xs // 8 + ys // 8 + i) % 2
        v = 48 + i * 8  # 48..168 - a per-frame brightness step on top of the parity
        frame = np.where(checker == 1, v + 60, v).astype(np.uint8)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()


def _ffmpeg(args):
    """Run /usr/bin/ffmpeg; fail loudly on a missing binary or nonzero exit."""
    assert os.path.isfile(FFMPEG_BIN), f'{FFMPEG_BIN} not found - the h264/VFR clips need it'
    proc = subprocess.run([FFMPEG_BIN] + args, capture_output=True, text=True)
    assert proc.returncode == 0, f'ffmpeg failed: {proc.stderr[-1500:]}'


def _run_cli(args, label):
    """Run the real CLI as a subprocess; fail loudly (nonzero exit) on rc != 0."""
    result = subprocess.run([sys.executable, CLI] + args, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        print(f'  FAIL {label}: CLI exited {result.returncode}')
        print('--- stdout tail ---')
        print(result.stdout[-2500:])
        print('--- stderr tail ---')
        print(result.stderr[-2500:])
        sys.exit(1)
    return result.stdout + result.stderr


def _run_script(script, args, label):
    """Run a repo script as a subprocess; fail loudly (nonzero exit) on rc != 0."""
    result = subprocess.run([sys.executable, script] + args, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        print(f'  FAIL {label}: exited {result.returncode}')
        print('--- stdout tail ---')
        print(result.stdout[-2500:])
        print('--- stderr tail ---')
        print(result.stderr[-2500:])
        sys.exit(1)
    return result.stdout + result.stderr


def _decode(path):
    """Decode a clip with cv2: (frame_count, width, height, fps, frames)."""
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


def _av_frame_times(path):
    """Presentation timestamps (seconds) of every video frame via av re-decode."""
    with av.open(path) as container:
        return [float(fr.time) for fr in container.decode(container.streams.video[0])]


def check_assets(tmp):
    print('=== 1. Assets: tiny 2x ONNX + checkerboard / h264+audio / VFR clips ===')
    onnx_path = os.path.join(tmp, 'tiny.onnx')
    _export_tiny_onnx(onnx_path)
    assert os.path.isfile(onnx_path), 'ONNX export failed'

    checker = os.path.join(tmp, 'checker.mp4')
    _write_checker_clip(checker)
    n, width, height, fps, _ = _decode(checker)
    assert n == 16 and (width, height) == (64, 48) and abs(fps - 24.0) < 0.1, \
        f'checker clip: {n} frames {width}x{height} @ {fps:g} fps'
    print(f'  OK   clip (a) checker.mp4: {n} frames {width}x{height} @ {fps:g} fps, '
          'parity flips every frame')

    cfr_audio = os.path.join(tmp, 'cfr_audio.mp4')
    _ffmpeg([
        '-f', 'lavfi', '-i', 'testsrc=duration=1:size=64x48:rate=24', '-f', 'lavfi', '-i',
        'sine=frequency=440:duration=1', '-c:v', 'libx264', '-c:a', 'aac', '-shortest', '-pix_fmt', 'yuv420p',
        cfr_audio, '-y'
    ])
    n, width, height, _, _ = _decode(cfr_audio)
    assert n == 24 and (width, height) == (64, 48), \
        f'h264+audio clip: {n} frames {width}x{height}'
    print(f'  OK   clip (b) cfr_audio.mp4: h264 {n} frames {width}x{height} + aac (ffmpeg)')

    vfr = os.path.join(tmp, 'vfr.mp4')
    # rate=48 input: (N + 0.5*mod(N,2))/24 s lands on integer 1/48-tb ticks
    # for every N (2N + mod(N,2)), so the deltas are 3 ticks then 1 tick -
    # alternating, with no PTS collision for the muxer to resolve by dropping
    _ffmpeg([
        '-f', 'lavfi', '-i', 'testsrc=duration=1:size=64x48:rate=48', '-vf', "setpts='(N+0.5*mod(N,2))/24/TB'",
        '-frames:v', '16', '-pix_fmt', 'yuv420p', vfr, '-y'
    ])
    n, _, _, _, _ = _decode(vfr)
    assert n == 16, f'VFR clip decoded {n} frames, expected 16'
    src_deltas = np.diff(_av_frame_times(vfr))
    distinct = sorted({round(d, 6) for d in src_deltas})
    assert len(distinct) >= 2, \
        f'the VFR asset collapsed to CFR: deltas {distinct} all uniform'
    print(f'  OK   clip (c) vfr.mp4: {n} frames, alternating deltas '
          f'({distinct[0]:.4f}s / {distinct[-1]:.4f}s) - genuinely VFR at the PTS level')

    from realesrgan.utils import RealESRGANer
    upsampler = RealESRGANer(scale=2, model_path=onnx_path, tile=0, pre_pad=0)
    print('  OK   tiny ONNX wrapped in RealESRGANer for the in-process transport runs')
    return onnx_path, checker, cfr_audio, vfr, upsampler


def check_scenario1_baseline_fidelity(tmp, onnx_path, checker):
    """Scenario 1: CLI --video output passes the full validation layer, and
    the output content matches the SOURCE 1:1 (hash compare after downscale)."""
    started = time.monotonic()
    print('=== 2. Scenario 1: baseline fidelity (CLI --video -> validate_video + '
          'scene_integrity vs source) ===')
    outdir = os.path.join(tmp, 'out_s1')
    _run_cli([
        '-i', checker, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout'
    ], 'scenario1')
    dst = os.path.join(outdir, 'checker_vout.mp4')
    assert os.path.isfile(dst), f'{dst} was not written'

    results = validate_video(dst, expected={'frame_count': 16, 'wh': (128, 96)})
    bad = failed(results)
    assert not bad, f'validate_video failed: {[(r.name, r.detail) for r in bad]}'

    # validate_video() wires scene_integrity with a single path only (the
    # output, nothing to compare against) - the two-path call below is the
    # module's supported API for the source-vs-output 1:1 hash compare.
    scene = check_scene_integrity(checker, dst)
    assert scene.passed is True, f'scene_integrity vs source failed: {scene.detail}'
    print(f"  OK   validate_video: all {len(results)} checks pass, zero failed() "
          f"results (frame_count 16, 128x96); scene_integrity vs source 1:1 "
          f"(max hamming {scene.metrics['max_hamming_bits_seen']}/64 bits) "
          f"[{time.monotonic() - started:.1f}s]")
    return dst


def check_scenario2_vfr(tmp, onnx_path, vfr, upsampler):
    """Scenario 2: the cv2 CLI re-times VFR at average fps (known gap) and the
    output still validates; the av transport preserves the PTS pattern."""
    started = time.monotonic()
    print('=== 3. Scenario 2: VFR through the cv2 CLI, then through process_video_av ===')
    outdir = os.path.join(tmp, 'out_s2')
    _run_cli([
        '-i', vfr, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout'
    ], 'scenario2-cli')
    dst = os.path.join(outdir, 'vfr_vout.mp4')
    assert os.path.isfile(dst), f'{dst} was not written'

    results = validate_video(dst)
    bad = failed(results)
    assert not bad, ('validate_video failed on the cv2 VFR output: '
                     f'{[(r.name, r.detail) for r in bad]}')
    ts = next(r for r in results if r.name == 'monotonic_timestamps')
    # passed=True covers both the CFR retiming and an info-level VFR note;
    # what must never happen is a failed() timestamp check
    assert ts.passed is True, f'monotonic_timestamps not passed: {ts.detail}'

    from realesrgan.video_av_transport import probe_media
    src_dur = probe_media(vfr)['duration']
    out_dur = probe_media(dst)['duration']
    assert src_dur is not None and out_dur is not None, 'container durations unavailable'
    assert abs(out_dur - src_dur) <= 0.2, \
        f'duration drifted: source container {src_dur:.3f}s vs cv2 output {out_dur:.3f}s'
    print(f'  OK   cv2 CLI on VFR: validate_video zero failed(), monotonic_timestamps '
          f"passed ({ts.severity}), duration {out_dur:.3f}s vs source {src_dur:.3f}s "
          f'(within 0.2s) [{time.monotonic() - started:.1f}s]')

    # The contrast: cv2 cannot see PTS, so its output is re-timed at the
    # source's average fps (silent CFR - the documented gap). The av
    # transport keeps the per-frame deltas through decode -> enhance -> mux.
    started = time.monotonic()
    dst_av = os.path.join(tmp, 'out_s2', 'vfr_av.mp4')
    result = _run_av(upsampler, vfr, dst_av)
    assert result['vfr_preserved'] is True, f'vfr_preserved False: {result}'
    out_deltas = np.diff(_av_frame_times(dst_av))
    distinct = sorted({round(d, 6) for d in out_deltas})
    assert len(distinct) >= 2, \
        f'process_video_av output collapsed to CFR - deltas {distinct} all uniform'
    print(f'  OK   process_video_av on the SAME VFR clip: vfr_preserved=True, output '
          f're-decoded with genuinely non-uniform deltas ({distinct[0]:.4f}s / '
          f'{distinct[-1]:.4f}s) - the cv2-vs-av VFR contrast '
          f'[{time.monotonic() - started:.1f}s]')


def _run_av(upsampler, src, dst):
    """process_video_av wrapper that fails loudly on a non-completed status."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)  # av.open('w') makes no parents
    from realesrgan.video_av_transport import process_video_av
    result = process_video_av(upsampler, src, dst, outscale=2, progress_every=0)
    assert result['status'] == 'completed', \
        f"process_video_av {result['status']}: {result.get('error', result)}"
    assert result['frames_read'] == result['frames_written'], \
        f"frame count mismatch: {result['frames_read']} read, {result['frames_written']} written"
    return result


def check_scenario3_audio(tmp, onnx_path, cfr_audio, upsampler):
    """Scenario 3: the av transport stream-copies audio; the cv2 CLI drops it
    and validate_video reports the absence instead of dropping it silently."""
    started = time.monotonic()
    print('=== 4. Scenario 3: audio preservation (process_video_av) vs the cv2 CLI ===')
    dst_av = os.path.join(tmp, 'out_s3', 'cfr_audio_av.mp4')
    result = _run_av(upsampler, cfr_audio, dst_av)
    assert result['audio_copied'] is True, f'audio not copied: {result}'

    from realesrgan.video_av_transport import probe_media
    out_inv = probe_media(dst_av)
    audio = next((s for s in out_inv['streams'] if s['type'] == 'audio'), None)
    assert audio is not None, 'the av-transport output has no audio stream'
    assert audio['codec'] == 'aac', f'output audio codec: {audio["codec"]}'
    print(f"  OK   process_video_av on h264+aac: audio_copied=True, output carries "
          f"an aac stream ({audio['duration']:.3f}s) [{time.monotonic() - started:.1f}s]")

    # The cv2 CLI path has no audio API at all (cv2.VideoCapture/VideoWriter
    # are video-only), so --video output is video-only by construction - that
    # documented limitation is exactly why --av-transport / process_video_av
    # exists. The validation layer must REPORT the absence (info, passed=None,
    # 'no audio stream'), never fail and never drop it silently.
    started = time.monotonic()
    outdir = os.path.join(tmp, 'out_s3_cli')
    _run_cli([
        '-i', cfr_audio, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout'
    ], 'scenario3-cli')
    dst_cli = os.path.join(outdir, 'cfr_audio_vout.mp4')
    assert os.path.isfile(dst_cli), f'{dst_cli} was not written'
    sync = check_av_sync(dst_cli)
    assert sync.passed is None and sync.severity == 'info' \
        and 'no audio stream' in sync.detail, \
        f'av_sync did not report the missing audio as an info skip: {sync}'
    print(f'  OK   CLI --video on the SAME clip: no audio in the output, reported as '
          f"an info 'no audio stream' result (not an error, not silent) "
          f"[{time.monotonic() - started:.1f}s]")


def check_scenario4_benchmark(tmp, checker):
    """Scenario 4: scripts/video_benchmark.py --selftest exits 0, writes JSON,
    and its VFI rows honor the (N-1)*factor+1 frame contract."""
    started = time.monotonic()
    print('=== 5. Scenario 4: benchmark sanity (--selftest, JSON contract) ===')
    json_path = os.path.join(tmp, 'bench_selftest.json')
    _run_script(BENCHMARK, ['--selftest', checker, '--max-frames', '16', '--json', json_path], 'scenario4')
    assert os.path.isfile(json_path), 'the benchmark JSON was not written'
    with open(json_path, encoding='utf-8') as f:
        bench = json.load(f)
    assert bench['mode'] == 'selftest', f"mode: {bench['mode']}"
    assert bench['input_frames'] == 16, f"input_frames: {bench['input_frames']}"
    metric_keys = {'config', 'frames_out', 'wall_s', 'throughput_fps', 'temporal_stability', 'motion_intensity'}
    rows = bench['configs']
    assert len(rows) == 3, f'expected 3 selftest rows: {rows}'
    for row in rows:
        missing = metric_keys - set(row)
        assert not missing, f'row {row.get("config")!r} misses metric keys {missing}'
        assert row['frames_out'] > 0 and row['wall_s'] > 0, \
            f'row {row["config"]!r}: frames_out/wall_s not positive: {row}'
    vfi_rows = [r for r in rows if 'vfi' in r['config'].lower()]
    base_rows = [r for r in rows if 'vfi' not in r['config'].lower()]
    assert len(vfi_rows) == 2 and len(base_rows) == 1, \
        f'unexpected selftest row split: {[r["config"] for r in rows]}'
    for row in vfi_rows:
        assert row['frames_out'] == (16 - 1) * 2 + 1, \
            f"VFI row {row['config']!r}: frames_out {row['frames_out']} != (16-1)*2+1"
    for row in base_rows:
        assert row['frames_out'] == 16, \
            f"baseline row {row['config']!r}: frames_out {row['frames_out']} != 16"
    print(f"  OK   benchmark --selftest: exit 0, JSON written, all metric keys present; "
          f"VFI rows at (16-1)*2+1 = 31 frames, baseline at 16 "
          f"[{time.monotonic() - started:.1f}s]")


def check_scenario5_manifest(tmp, onnx_path, checker):
    """Scenario 5: CLI --video --vfi 2 --run_manifest: the manifest record and
    the validated output honor the full VFI contract."""
    started = time.monotonic()
    print('=== 6. Scenario 5: full-stack manifest (CLI --video --vfi 2 --run_manifest) ===')
    outdir = os.path.join(tmp, 'out_s5')
    manifest_path = os.path.join(tmp, 'manifest_vfi.json')
    _run_cli([
        '-i', checker, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--vfi', '2', '--run_manifest', manifest_path
    ], 'scenario5')
    assert os.path.isfile(manifest_path), 'the run manifest was not written'
    with open(manifest_path, encoding='utf-8') as f:
        manifest = json.load(f)
    video_records = [
        r for r in manifest['records'] if r.get('status') == 'completed' and r.get('frames_read') is not None
    ]
    assert len(video_records) == 1, \
        f'expected exactly 1 completed video record: {manifest["records"]}'
    rec = video_records[0]
    assert rec['vfi_factor'] == 2, f'vfi_factor: {rec}'
    assert rec['frames_read'] == 16, f'frames_read: {rec}'
    assert rec['frames_written'] == 31, f'frames_written: {rec}'
    assert rec['mode'] == 'sequential' and rec['output'].endswith('checker_vout.mp4'), rec

    dst = os.path.join(outdir, 'checker_vout.mp4')
    results = validate_video(dst, expected={'frame_count': 31})
    bad = failed(results)
    assert not bad, f'validate_video failed on the VFI output: {[(r.name, r.detail) for r in bad]}'
    n, _, _, fps, _ = _decode(dst)
    assert n == 31 and abs(fps - 48.0) < 0.1, f'{n} frames @ {fps:g} fps, expected 31 @ 48'
    print(f'  OK   manifest record: vfi_factor 2, frames_read 16, frames_written 31, '
          f'completed; output validates at 31 frames @ {fps:g} fps '
          f'[{time.monotonic() - started:.1f}s]')


def main():
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='video_integration_test_') as tmp:
        onnx_path, checker, cfr_audio, vfr, upsampler = check_assets(tmp)
        check_scenario1_baseline_fidelity(tmp, onnx_path, checker)
        check_scenario2_vfr(tmp, onnx_path, vfr, upsampler)
        check_scenario3_audio(tmp, onnx_path, cfr_audio, upsampler)
        check_scenario4_benchmark(tmp, checker)
        check_scenario5_manifest(tmp, onnx_path, checker)
    print(f'\nTotal elapsed: {time.monotonic() - t0:.1f}s')
    print('ALL VIDEO-INTEGRATION CHECKS PASSED')


if __name__ == '__main__':
    main()
