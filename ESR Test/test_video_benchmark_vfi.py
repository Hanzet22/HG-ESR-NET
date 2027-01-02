"""
Benchmark VFI A/B conformance (ROADMAP 15.9 / 15.4.2): the 15.9 selftest
harness grows TWO RIFE rows next to the LinearBlendVFI baseline rows, so
neural VFI is MEASURED against the deterministic blend baseline instead of
remaining an unmeasured adapter.

What is checked here:

  1. Tiny 2x ONNX          - the benchmark's internal SR model pattern
                             (nearest-2x + identity conv, the
                             test_video_engine.py pattern) exports and runs
                             exactly 2x through onnxruntime
  2. Synthetic source clip - 24 fps, 96x64, 24 frames, mp4v, a 16x16
                             square translating 3 px/frame (continuous
                             motion, no scene cut)
  3. RIFE A/B selftest     - scripts/video_benchmark.py --selftest ...
                             --vfi_engine rife --vfi_model: exit 0, FIVE
                             pipeline rows (a..e), every VFI row at
                             (24-1)*2+1 = 47 frames, the RIFE rows'
                             temporal_stability present and finite; the
                             printed table is echoed verbatim
  4. Baseline-only default - the no-flag invocation still produces exactly
                             the three historical rows (the default path is
                             unchanged)

The RIFE weights (v4.17-lite, MIT-licensed, HuggingFace) are downloaded
ONCE to /tmp and reused from cache on later runs; an offline run SKIPs the
RIFE checks cleanly with a SKIP line and still verifies the baseline path.
This test measures BEHAVIOR (frame counts, wall time, throughput, the
temporal_stability/motion_intensity MAD pair) on one synthetic clip - the
synthesis quality of RIFE is the model's own and is not scored here.

Usage
-----
    python test_video_benchmark_vfi.py [--model /path/rife.onnx]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARK = os.path.join(REPO, 'scripts', 'video_benchmark.py')
RIFE_URL = 'https://huggingface.co/archgod94/tellcue-models/resolve/main/rife-v4.17-lite.onnx'
RIFE_CACHE = os.path.join(tempfile.gettempdir(), 'rife.onnx')
# test_video_vfi_rife.py's cache location - reused so the two suites share
# one download of the same weights
RIFE_ALT_CACHE = os.path.join(tempfile.gettempdir(), 'rife_v417_lite.onnx')

CLIP_FRAMES = 24
CLIP_FPS = 24
CLIP_WIDTH = 96
CLIP_HEIGHT = 64

_OK = 0


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


def _load_benchmark_module():
    """Import scripts/video_benchmark.py by path so the tiny-ONNX export
    under test IS the code the benchmark itself runs."""
    import importlib.util

    spec = importlib.util.spec_from_file_location('video_benchmark', BENCHMARK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_tiny_onnx(tmp):
    print('=== 1. tiny 2x ONNX (the benchmark\'s internal SR pattern) ===')
    import numpy as np
    import onnxruntime as ort

    mod = _load_benchmark_module()
    path = os.path.join(tmp, 'tiny_2x.onnx')
    mod._export_tiny_onnx(path)
    assert os.path.isfile(path) and os.path.getsize(path) > 0, f'{path} not exported'
    session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    rng = np.random.RandomState(0)
    x = rng.rand(1, 3, 16, 16).astype(np.float32)
    out = session.run(None, {'input': x})[0]
    assert out.shape == (1, 3, 32, 32), f'expected 2x output, got {out.shape}'
    # nearest-2x + per-channel identity conv: each output pixel repeats its
    # input pixel exactly
    expected = np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)
    assert np.allclose(out, expected, atol=1e-5), 'tiny ONNX is not a clean nearest-2x'
    ok(f'tiny 2x ONNX exports and runs 2x through onnxruntime ({out.shape[2]}x{out.shape[3]})')


def _write_moving_square_clip(path):
    """24 fps, 96x64, 24 frames: a 16x16 square translating 3 px/frame -
    continuous motion, no scene cut, and every coordinate stays in bounds."""
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), CLIP_FPS, (CLIP_WIDTH, CLIP_HEIGHT))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {path}'
    for i in range(CLIP_FRAMES):
        frame = np.zeros((CLIP_HEIGHT, CLIP_WIDTH, 3), dtype=np.uint8)
        x = 4 + i * 3  # 4..73, so the square [x, x+16) never touches a border
        frame[24:40, x:x + 16] = 255
        writer.write(frame)
    writer.release()
    cap = cv2.VideoCapture(path)
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    cap.release()
    assert decoded == CLIP_FRAMES, f'{path}: wrote {CLIP_FRAMES} frames, decoded back {decoded}'
    return path


def _acquire_model(path=None):
    """Mirror test_video_vfi_rife.py's _acquire_model: provided -> /tmp caches
    -> ONE download of the MIT-licensed v4.17-lite export -> None offline."""
    if path and os.path.isfile(path):
        return path, 'provided'
    if os.path.isfile(RIFE_CACHE) and os.path.getsize(RIFE_CACHE) > 1_000_000:
        return RIFE_CACHE, 'cached'
    if os.path.isfile(RIFE_ALT_CACHE) and os.path.getsize(RIFE_ALT_CACHE) > 1_000_000:
        try:
            shutil.copyfile(RIFE_ALT_CACHE, RIFE_CACHE)
            return RIFE_CACHE, 'cached (from test_video_vfi_rife)'
        except OSError:
            return RIFE_ALT_CACHE, 'cached'
    try:
        print('  ... downloading RIFE v4.17-lite ONNX (~10 MB, MIT) from HuggingFace')
        urllib.request.urlretrieve(RIFE_URL, RIFE_CACHE)  # nosec B310 - pinned HuggingFace id
        return RIFE_CACHE, 'downloaded'
    except Exception as e:  # any network failure means SKIP, not FAIL
        print(f'  SKIP network failure ({type(e).__name__}: {e}) - the RIFE A/B rows need '
              f'the v4.17-lite ONNX; pass --model /path/rife.onnx or re-run online')
        return None, 'offline'


def _run_benchmark(args_list, label):
    """Run the benchmark as a subprocess; exit the test loudly on failure."""
    cmd = [sys.executable, BENCHMARK] + args_list
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, cwd=REPO)
    if proc.returncode != 0:
        sys.exit(f'FAIL - benchmark {label} exited {proc.returncode}:\n'
                 f'{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}')
    return proc


def _load_rows(json_path):
    with open(json_path, encoding='utf-8') as fh:
        bench = json.load(fh)
    assert bench['mode'] == 'selftest', f"mode: {bench['mode']}"
    return bench, bench['configs']


def check_selftest_with_rife(tmp, clip, model):
    print('=== 3. benchmark --selftest --vfi_engine rife (5-row A/B) ===')
    json_path = os.path.join(tmp, 'bench_rife.json')
    proc = _run_benchmark([
        '--selftest', clip, '--max-frames',
        str(CLIP_FRAMES), '--vfi_engine', 'rife', '--vfi_model', model, '--json', json_path
    ], 'rife selftest')
    bench, rows = _load_rows(json_path)
    assert len(rows) == 5, f'expected 5 pipeline rows (a..e), got {len(rows)}: ' \
                           f'{[r["config"] for r in rows]}'
    letters = [r['config'].split(')')[0].lstrip('(') for r in rows]
    assert letters == list('abcde'), f'unexpected row order: {letters}'
    ok('five pipeline rows (a)..(e), in order - the three baseline rows are kept '
       'for the A/B against the RIFE rows')

    metric_keys = {'config', 'frames_out', 'wall_s', 'throughput_fps', 'temporal_stability', 'motion_intensity'}
    for row in rows:
        missing = metric_keys - set(row)
        assert not missing, f'row {row["config"]!r} misses metric keys {missing}'
        expected = CLIP_FRAMES if row['config'].startswith('(a)') \
            else (CLIP_FRAMES - 1) * 2 + 1
        assert row['frames_out'] == expected, \
            f"row {row['config']!r}: frames_out {row['frames_out']} != {expected}"
        assert row['wall_s'] > 0 and row['throughput_fps'] > 0, \
            f"row {row['config']!r}: wall_s/throughput_fps not positive"
    ok(f'every VFI row (b)..(e) reports frames_out == (24-1)*2+1 = '
       f'{(CLIP_FRAMES - 1) * 2 + 1}; row (a) stays at {CLIP_FRAMES}')
    assert bench['vfi_engine'] == 'rife' and bench['vfi_factor'] == 2 \
        and bench['vfi_model'] == model, \
        f"protocol not recorded: {bench.get('vfi_engine')}, {bench.get('vfi_factor')}"
    for row in rows:
        if not row['config'].startswith(('(d)', '(e)')):
            continue
        for key in ('temporal_stability', 'motion_intensity'):
            value = row[key]
            assert isinstance(value, (int, float)) and not isinstance(value, bool) \
                and math.isfinite(value), \
                f"RIFE row {row['config']!r}: {key} is not a real finite number: {value!r}"
    ok('RIFE rows (d)/(e): temporal_stability/motion_intensity are real finite numbers '
       f"(d: {rows[3]['temporal_stability']:.4f}, e: {rows[4]['temporal_stability']:.4f})")
    # honest scope made it into the JSON too
    joined = ' '.join(bench['scope_notes'])
    assert "model's own" in joined and 'NO general quality claim' in joined, \
        'the RIFE honest-scope note is missing from the JSON scope notes'
    ok('RIFE honest-scope note printed and carried into the JSON')

    print('\n--- table from the RIFE A/B run (echoed verbatim) ---')
    print(proc.stdout)
    print('--- end echo ---\n')


def check_baseline_only(tmp, clip):
    print('=== 4. baseline-only invocation (default path unchanged) ===')
    json_path = os.path.join(tmp, 'bench_baseline.json')
    _run_benchmark(['--selftest', clip, '--max-frames', str(CLIP_FRAMES), '--json', json_path], 'baseline selftest')
    bench, rows = _load_rows(json_path)
    assert len(rows) == 3, f'expected the historical 3 rows, got {len(rows)}: ' \
                           f'{[r["config"] for r in rows]}'
    letters = [r['config'].split(')')[0].lstrip('(') for r in rows]
    assert letters == list('abc'), f'unexpected row order: {letters}'
    assert bench['vfi_engine'] == 'linear-blend' and bench['vfi_factor'] == 2, \
        f"default protocol drifted: {bench.get('vfi_engine')}, {bench.get('vfi_factor')}"
    for row in rows:
        expected = CLIP_FRAMES if row['config'].startswith('(a)') \
            else (CLIP_FRAMES - 1) * 2 + 1
        assert row['frames_out'] == expected, \
            f"row {row['config']!r}: frames_out {row['frames_out']} != {expected}"
    ok('default invocation (no --vfi_engine): exactly rows (a)/(b)/(c), VFI rows still '
       f'at {(CLIP_FRAMES - 1) * 2 + 1} frames - the default path is unchanged')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--model', type=str, default=None, help='local RIFE ONNX export (skips the download)')
    args = parser.parse_args()

    model = None
    with tempfile.TemporaryDirectory() as tmp:
        check_tiny_onnx(tmp)
        clip = _write_moving_square_clip(os.path.join(tmp, 'moving_square.mp4'))
        ok(f'synthetic clip: {CLIP_FRAMES} frames, {CLIP_WIDTH}x{CLIP_HEIGHT} @ '
           f'{CLIP_FPS} fps, 16x16 square translating 3 px/frame (mp4v)')
        model, how = _acquire_model(args.model)
        if model is not None:
            print(f'  ... RIFE model: {how} ({os.path.getsize(model) / 1e6:.1f} MB)')
            check_selftest_with_rife(tmp, clip, model)
        else:
            print('  SKIP RIFE A/B rows (offline) - the baseline-only check still runs')
        check_baseline_only(tmp, clip)
    if model is None:
        print(f'\nALL VIDEO BENCHMARK VFI CHECKS PASSED '
              f'({_OK} checks; RIFE rows skipped: offline)')
    else:
        print(f'\nALL VIDEO BENCHMARK VFI CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    main()
