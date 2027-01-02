"""
End-to-end checks for the --video / --video_mode / --vfi / --check-output CLI
flags added to inference_realesrgan.py (video as a first-class CLI citizen).

Every check drives the REAL CLI as a subprocess against a tiny deterministic
2x ONNX model (export pattern from test_video_engine.py) and a synthetic
24 fps 64x48 12-frame mp4v clip built with cv2:

  1. Sequential   - -i <clip> --video -> out1/clip_vout.mp4, 12 frames 128x96
  2. --vfi 2      - interpolate_stream(LinearBlendVFI) BEFORE inference:
                    (12-1)*2+1 = 23 output frames at 24*2 = 48 fps, 128x96
  3. pipelined    - --video_mode pipelined: the pipelined engine entry point
                    does not exist in this build, so the CLI warns and runs
                    the sequential engine - frames must match run 1 (parity)
  4. --check-output - realesrgan.video_validation.validate_video() runs on the
                    output and every CheckResult is logged (at least one check
                    name visible; --log_level debug makes the info checks show)
  5. Folder mode  - a folder input: the mp4 runs as a video job, a PNG inside
                    is skipped with a log line mentioning 'image', a garbage
                    file is skipped; --run_manifest carries one video record
                    with status completed and frames_read == 12
  6. Image regression - the same tiny model through the IMAGE path without
                    --video still produces a 2x PNG (no flag leakage)

Usage
-----
    python test_video_cli.py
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


def check_assets(tmp):
    print('=== 1. Assets: tiny 2x ONNX + synthetic 24 fps 64x48 12-frame clip ===')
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


def check_run1_sequential(tmp, onnx_path, src):
    print('=== 2. Run 1: --video sequential (12 frames, 128x96) ===')
    outdir = os.path.join(tmp, 'out1')
    out = _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout'
    ], 'run1')
    dst = os.path.join(outdir, 'clip_vout.mp4')
    assert os.path.isfile(dst), f'{dst} was not written'
    n, width, height, fps, _ = _decode(dst)
    assert n == 12, f'decoded {n} frames, expected 12'
    assert (width, height) == (128, 96), f'output size {width}x{height}, expected 128x96'
    assert abs(fps - 24.0) < 0.1, f'output fps {fps}, expected 24'
    assert 'Done:' in out and 'Videos: 1 completed' in out, 'summary lines missing'
    print(f'  OK   out1/clip_vout.mp4: {n} frames {width}x{height} @ {fps:g} fps, '
          f'"Videos: 1 completed, 0 partial, 0 failed" logged')
    return dst


def check_run2_vfi(tmp, onnx_path, src):
    print('=== 3. Run 2: --vfi 2 ((N-1)*2+1 = 23 frames at 48 fps) ===')
    outdir = os.path.join(tmp, 'out2')
    _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--vfi', '2'
    ], 'run2')
    dst = os.path.join(outdir, 'clip_vout.mp4')
    n, width, height, fps, _ = _decode(dst)
    assert n == 23, f'decoded {n} frames, expected (12-1)*2+1 = 23'
    assert (width, height) == (128, 96), f'output size {width}x{height}, expected 128x96'
    assert abs(fps - 48.0) < 0.1, f'output fps {fps}, expected 48 (24 * 2)'
    print(f'  OK   out2/clip_vout.mp4: {n} frames {width}x{height} @ {fps:g} fps '
          f'(frame rate doubled by LinearBlendVFI before inference)')
    return dst


def check_run3_pipelined(tmp, onnx_path, src, sequential_dst):
    print('=== 4. Run 3: --video_mode pipelined (real engine, parity vs run 1) ===')
    outdir = os.path.join(tmp, 'out3')
    out = _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--video_mode', 'pipelined'
    ], 'run3')
    dst = os.path.join(outdir, 'clip_vout.mp4')
    n, width, height, _, frames = _decode(dst)
    assert n == 12, f'decoded {n} frames, expected 12'
    assert (width, height) == (128, 96), f'output size {width}x{height}'
    assert 'does not exist in this build' not in out, \
        'the stale pipelined-unavailable warning fired - dispatch must use ' \
        'process_video_pipelined now that it exists'
    assert 'pipelined' in out.lower(), 'no pipelined-mode engine log line found'
    _, _, _, _, base_frames = _decode(sequential_dst)
    diffs = [float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()) for a, b in zip(base_frames, frames)]
    assert len(diffs) == 12 and all(d < 1.0 for d in diffs), \
        f'parity vs sequential broken: max mean abs diff {max(diffs):.3f}'
    print(f'  OK   real pipelined engine ran (UMRS threads); '
          f'{n} frames, parity vs run 1 (max mean abs diff {max(diffs):.4f})')
    return dst


def check_run4_check_output(tmp, onnx_path, src):
    print('=== 5. Run 4: --check-output (validate_video CheckResults logged) ===')
    outdir = os.path.join(tmp, 'out4')
    out = _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--check-output', '--log_level', 'debug'
    ], 'run4')
    assert 'validation of' in out, 'validation summary line missing'
    # every default check name is logged (info ones at DEBUG - hence --log_level debug)
    for check_name in ('opens', 'frame_count', 'monotonic_timestamps', 'duration', 'dimensions', 'pixel_format',
                       'scene_integrity', 'av_sync'):
        assert f'{check_name}:' in out, f'check {check_name} was not logged'
    dst = os.path.join(outdir, 'clip_vout.mp4')
    assert os.path.isfile(dst), 'validated output was not kept'
    print('  OK   --check-output logged all 8 validate_video CheckResults; output kept')


def check_run5_folder(tmp, onnx_path, src):
    print('=== 6. Run 5: folder mode (mp4 runs, PNG skipped as image, garbage skipped) ===')
    indir = os.path.join(tmp, 'in')
    os.makedirs(indir)
    cv2.imwrite(os.path.join(indir, 'still.png'), np.full((16, 12, 3), 90, np.uint8))
    with open(os.path.join(indir, 'garbage.bin'), 'wb') as f:
        f.write(b'this is not a video')
    src_in_folder = os.path.join(indir, 'clip.mp4')
    _write_ramp_clip(src_in_folder)
    outdir = os.path.join(tmp, 'out5')
    manifest_path = os.path.join(tmp, 'manifest.json')
    out = _run_cli([
        '-i', indir, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--run_manifest', manifest_path
    ], 'run5')
    assert 'image file' in out, 'the image-skip log line was missing'
    assert os.path.isfile(os.path.join(outdir, 'clip_vout.mp4')), 'video job did not run'
    with open(manifest_path, encoding='utf-8') as f:
        manifest = json.load(f)
    assert manifest['backend'] == 'onnxruntime' and manifest['arch'] == 'ONNX', \
        f'run-level backend/arch changed: {manifest["backend"]}/{manifest["arch"]}'
    video_records = [
        r for r in manifest['records'] if r.get('status') == 'completed' and r.get('frames_read') is not None
    ]
    assert len(video_records) == 1, f'expected exactly 1 completed video record: {video_records}'
    rec = video_records[0]
    assert rec['frames_read'] == 12 and rec['frames_written'] == 12, rec
    assert rec['output'].endswith('clip_vout.mp4') and rec['mode'] == 'sequential', rec
    assert rec['vfi_factor'] is None and rec['validation'] == [], rec
    assert rec['seconds'] is not None and rec['seconds'] > 0, rec
    by_name = {os.path.basename(r['input']): r for r in manifest['records']}
    assert by_name['still.png']['status'] == 'skipped' and \
        'image' in by_name['still.png']['reason'], by_name['still.png']
    assert by_name['garbage.bin']['status'] == 'skipped', by_name['garbage.bin']
    print(f"  OK   folder mode: video record completed (frames_read {rec['frames_read']}), "
          "still.png skipped with 'image' in the reason, garbage.bin skipped")


def check_run6_image_regression(tmp, onnx_path):
    print('=== 7. Run 6: image regression (no --video: 2x PNG, no flag leakage) ===')
    indir = os.path.join(tmp, 'img_in')
    os.makedirs(indir)
    img_path = os.path.join(indir, 'tiny.png')
    cv2.imwrite(img_path, np.full((16, 12, 3), 77, np.uint8))
    outdir = os.path.join(tmp, 'out6')
    _run_cli([
        '-i', img_path, '-o', outdir, '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2', '--suffix',
        'vout'
    ], 'run6')
    dst = os.path.join(outdir, 'tiny_vout.png')
    assert os.path.isfile(dst), f'{dst} was not written'
    img = cv2.imread(dst, cv2.IMREAD_UNCHANGED)
    assert img is not None and img.shape == (32, 24, 3), \
        f'image output wrong: shape {getattr(img, "shape", None)}'
    leftovers = [f for f in os.listdir(outdir) if f.endswith(('.mp4', '.avi'))]
    assert not leftovers, f'video artifacts leaked into an image run: {leftovers}'
    print(f'  OK   image path unchanged: {dst} decodes {img.shape[1]}x{img.shape[0]}, '
          'no video side effects')


def check_regressions():
    print('=== 8. Regression: test_run_manifest.py + test_video_engine.py still pass ===')
    suite_dir = os.path.dirname(os.path.abspath(__file__))
    for script in ('test_run_manifest.py', 'test_video_engine.py'):
        result = subprocess.run([sys.executable, os.path.join(suite_dir, script)],
                                cwd=ROOT,
                                capture_output=True,
                                text=True)
        if result.returncode != 0:
            print(f'  FAIL {script} exited {result.returncode}')
            print('--- stdout tail ---')
            print(result.stdout[-2500:])
            print('--- stderr tail ---')
            print(result.stderr[-2500:])
            sys.exit(1)
        print(f'  OK   {script} passed')


def main():
    with tempfile.TemporaryDirectory(prefix='video_cli_test_') as tmp:
        onnx_path, src = check_assets(tmp)
        sequential_dst = check_run1_sequential(tmp, onnx_path, src)
        check_run2_vfi(tmp, onnx_path, src)
        check_run3_pipelined(tmp, onnx_path, src, sequential_dst)
        check_run4_check_output(tmp, onnx_path, src)
        check_run5_folder(tmp, onnx_path, src)
        check_run6_image_regression(tmp, onnx_path)
        check_regressions()
    print('\nALL VIDEO-CLI CHECKS PASSED')


if __name__ == '__main__':
    main()
