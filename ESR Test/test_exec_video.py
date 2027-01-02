"""
End-to-end checks for the --exec video flag (the cooperative execution
engine wired into the --video CLI path of inference_realesrgan.py).

Every check drives the REAL CLI as a subprocess against a tiny deterministic
2x ONNX model (export pattern from test_onnx_path.py) and a synthetic
24 fps 48x64 12-frame mp4v ramp clip built with cv2:

  1. Assets           - tiny 2x ONNX + the clip (48x64, 12 frames)
  2. --exec run       - --video --exec -t 32 -s 2 --fp32 -> clip_vout.mp4 with
                        12 frames at 96x128 through process_video_exec()
  3. Parity           - the SAME command without --exec (native eager path)
                        decodes pixel-identical: max abs diff == 0 on every
                        frame (the executor's per-tile parity gate keeps the
                        native output whenever an artifact path drifts)
  4. Manifest (exec)  - --exec --run_manifest -> the video record carries
                        'exec_mode': True and mode 'exec'
  5. Manifest (native)- without --exec the record has NO exec_mode key and
                        mode 'sequential' - native records are untouched by
                        the change (pre-change behavior preserved)
  6. --exec + --vfi   - the warning fires (VFI interpolation happens BEFORE
                        the exec engine and the exec path runs per-frame
                        natively) and the VFI output is still correct: 23
                        frames at 48 fps

Usage
-----
    python test_exec_video.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import json
import numpy as np
import subprocess
import tempfile
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(ROOT, 'inference_realesrgan.py')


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


def _write_ramp_clip(path, fps=24, frames=12, width=64, height=48):
    """Write an mp4v clip whose mean brightness rises monotonically."""
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    assert writer.isOpened(), f'cv2.VideoWriter could not open {path} for the synthetic clip'
    for i in range(frames):
        v = 20 + i * 15  # 20..185, strictly increasing per frame
        frame = np.full((height, width, 3), v, dtype=np.uint8)
        frame[:, :, 0] = np.clip(v + np.arange(width) - width // 2, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()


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


def _load_video_records(manifest_path):
    """Read a run manifest and return its completed video records."""
    with open(manifest_path, encoding='utf-8') as f:
        manifest = json.load(f)
    return [r for r in manifest['records'] if r.get('frames_read') is not None]


def check_assets(tmp):
    print('=== 1. Assets: tiny 2x ONNX + synthetic 24 fps 48x64 12-frame clip ===')
    onnx_path = os.path.join(tmp, 'tiny.onnx')
    _export_tiny_onnx(onnx_path)
    assert os.path.isfile(onnx_path), 'ONNX export failed'
    src = os.path.join(tmp, 'clip.mp4')
    _write_ramp_clip(src)
    n, width, height, fps, _ = _decode(src)
    assert n == 12 and (width, height) == (64, 48) and abs(fps - 24.0) < 0.1, \
        f'source clip: {n} frames {width}x{height} @ {fps:g} fps'
    print(f'  OK   assets ready: tiny.onnx + clip.mp4 ({n} frames {width}x{height} @ {fps:g} fps)')
    return onnx_path, src


def check_exec_run(tmp, onnx_path, src):
    print('=== 2. --exec run: cooperative engine (--video --exec -t 32 -s 2) ===')
    outdir = os.path.join(tmp, 'out_exec')
    out = _run_cli([
        '-i', src, '-o', outdir, '--video', '--exec', '--model_path', onnx_path, '-t', '32', '-s', '2', '--fp32',
        '--suffix', 'vout'
    ], 'exec')
    dst = os.path.join(outdir, 'clip_vout.mp4')
    assert os.path.isfile(dst), f'{dst} was not written'
    n, width, height, fps, _ = _decode(dst)
    assert n == 12, f'decoded {n} frames, expected 12'
    assert (width, height) == (128, 96), f'output size {width}x{height}, expected 128x96 (96x128)'
    assert abs(fps - 24.0) < 0.1, f'output fps {fps}, expected 24'
    assert '[exec]' in out, 'no exec-engine log line found (the engine logs "video ... [exec]:")'
    assert 'Done:' in out and 'Videos: 1 completed' in out, 'summary lines missing'
    print(f'  OK   out_exec/clip_vout.mp4: {n} frames {height}x{width} @ {fps:g} fps via '
          f'process_video_exec (CooperativeExecutor)')
    return dst


def check_parity(tmp, onnx_path, src, exec_dst):
    print('=== 3. Parity: native run (same command without --exec) max|diff| == 0 ===')
    outdir = os.path.join(tmp, 'out_native')
    _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '32', '-s', '2', '--fp32', '--suffix',
        'vout'
    ], 'native')
    native_dst = os.path.join(outdir, 'clip_vout.mp4')
    assert os.path.isfile(native_dst), f'{native_dst} was not written'
    _, _, _, _, exec_frames = _decode(exec_dst)
    n, width, height, _, native_frames = _decode(native_dst)
    assert n == 12 and (width, height) == (128, 96), f'native run: {n} frames {width}x{height}'
    diffs = [int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()) for a, b in zip(native_frames, exec_frames)]
    assert len(diffs) == 12, f'frame count mismatch between runs: {len(diffs)}'
    max_diff = max(diffs)
    assert max_diff == 0, f'exec vs native parity broken: max abs diff {max_diff}'
    print(f'  OK   exec output is pixel-identical to the native path '
          f'(max abs diff {max_diff} over {n} frames)')


def check_manifest_exec(tmp, onnx_path, src):
    print('=== 4. Manifest: --exec --run_manifest -> record has exec_mode True ===')
    outdir = os.path.join(tmp, 'out_manifest_exec')
    manifest_path = os.path.join(tmp, 'manifest_exec.json')
    _run_cli([
        '-i', src, '-o', outdir, '--video', '--exec', '--model_path', onnx_path, '-t', '32', '-s', '2', '--fp32',
        '--suffix', 'vout', '--run_manifest', manifest_path
    ], 'manifest-exec')
    records = _load_video_records(manifest_path)
    assert len(records) == 1, f'expected exactly 1 video record: {records}'
    rec = records[0]
    assert rec.get('exec_mode') is True, f'exec record lacks exec_mode: True - {rec}'
    assert rec['mode'] == 'exec', f'exec record mode {rec["mode"]!r}, expected "exec"'
    assert rec['frames_read'] == 12 and rec['frames_written'] == 12, rec
    assert rec['status'] == 'completed', rec
    print(f'  OK   exec manifest record: exec_mode True, mode {rec["mode"]!r}, '
          f'{rec["frames_written"]} frames written')


def check_manifest_native(tmp, onnx_path, src):
    print('=== 5. Manifest: no --exec -> native record has NO exec_mode key ===')
    outdir = os.path.join(tmp, 'out_manifest_native')
    manifest_path = os.path.join(tmp, 'manifest_native.json')
    _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '32', '-s', '2', '--fp32', '--suffix',
        'vout', '--run_manifest', manifest_path
    ], 'manifest-native')
    records = _load_video_records(manifest_path)
    assert len(records) == 1, f'expected exactly 1 video record: {records}'
    rec = records[0]
    assert 'exec_mode' not in rec, f'native record gained an exec_mode key: {rec}'
    assert rec['mode'] == 'sequential', f'native record mode {rec["mode"]!r}, expected "sequential"'
    assert rec['frames_read'] == 12 and rec['frames_written'] == 12, rec
    print(f'  OK   native manifest record untouched: no exec_mode key, mode '
          f'{rec["mode"]!r} (pre-change behavior preserved)')


def check_exec_vfi(tmp, onnx_path, src):
    print('=== 6. --exec + --vfi: warning fires, VFI output stays correct ===')
    outdir = os.path.join(tmp, 'out_exec_vfi')
    out = _run_cli([
        '-i', src, '-o', outdir, '--video', '--exec', '--model_path', onnx_path, '-t', '32', '-s', '2', '--fp32',
        '--suffix', 'vout', '--vfi', '2'
    ], 'exec-vfi')
    assert '--exec does not apply to --vfi runs' in out, \
        'the --exec + --vfi warning was missing (VFI happens BEFORE the exec engine)'
    dst = os.path.join(outdir, 'clip_vout.mp4')
    n, width, height, fps, _ = _decode(dst)
    assert n == 23, f'decoded {n} frames, expected (12-1)*2+1 = 23'
    assert (width, height) == (128, 96), f'output size {width}x{height}'
    assert abs(fps - 48.0) < 0.1, f'output fps {fps}, expected 48 (24 * 2)'
    print(f'  OK   warning logged; VFI stream still runs per-frame natively: '
          f'{n} frames {height}x{width} @ {fps:g} fps')


def main():
    with tempfile.TemporaryDirectory(prefix='exec_video_test_') as tmp:
        onnx_path, src = check_assets(tmp)
        exec_dst = check_exec_run(tmp, onnx_path, src)
        check_parity(tmp, onnx_path, src, exec_dst)
        check_manifest_exec(tmp, onnx_path, src)
        check_manifest_native(tmp, onnx_path, src)
        check_exec_vfi(tmp, onnx_path, src)
    print('\nALL EXEC-VIDEO CHECKS PASSED')


if __name__ == '__main__':
    main()
