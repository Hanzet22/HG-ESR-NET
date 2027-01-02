"""
End-to-end checks for the native video engine (realesrgan/video_engine.py).

This is the first tested slice of the ROADMAP section 15 video path: V0
media foundation (cv2 streaming decode/encode, bounded buffers, no
per-frame files) plus V1 framewise ImageSR on in-memory frames via
RealESRGANer.

  1. Tiny ONNX upsampler    - export a deterministic 2x model (nearest-2x +
                              identity conv) and wrap it in RealESRGANer
  2. Synthetic source clip  - 24 fps, 64x48, 12 frames, mp4v, monotonic
                              brightness ramp for content sanity
  3. End-to-end run         - process_video completes; frame counts, size,
                              fps and encoder match; the brightness ramp
                              survives; the outscale=None default path works
  4. Decode breadth         - an ffmpeg-generated h264 source decodes through
                              the engine (output stays mp4v: avc1 encoding
                              has no device on this box, decode is broader
                              than encode)
  5. No-codec failure       - an empty encoder chain raises a clear error
  6. Partial + failure      - a wrapper upsampler raising KeyboardInterrupt
                              / RuntimeError mid-stream exercises the
                              cleanup paths: writer closed, partial output
                              readable, status honest

Usage
-----
    python test_video_engine.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import logging
import numpy as np
import subprocess
import tempfile
import torch

FFMPEG_BIN = '/usr/bin/ffmpeg'


def _tiny_sr_torch():
    """A deterministic 2x SR model: nearest-2x then an identity conv.

    The conv is zeroed and given a unit center tap - default Conv2d init
    would rescale pixel values and muffle (or invert) the brightness ramp
    the later checks depend on.
    """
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
        # a fixed column gradient so the clip is not perfectly flat
        frame[:, :, 0] = np.clip(v + np.arange(width) - width // 2, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()


def _decode_means(path):
    """Decode a clip and return (frame_count, width, height, fps, mean list)."""
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f'{path} does not reopen in cv2.VideoCapture'
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    means = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        means.append(float(frame.mean()))
    cap.release()
    return len(means), width, height, fps, means


def check_tiny_upsampler(tmp):
    print('=== 1. Tiny ONNX upsampler + RealESRGANer ===')
    from realesrgan.utils import RealESRGANer

    onnx_path = os.path.join(tmp, 'tiny.onnx')
    _export_tiny_onnx(onnx_path)
    upsampler = RealESRGANer(scale=2, model_path=onnx_path, tile=0, pre_pad=0)
    img = np.full((48, 64, 3), 100, dtype=np.uint8)
    out, _ = upsampler.enhance(img, outscale=2)
    assert out.shape == (96, 128, 3), f'wrong shape {out.shape}'
    assert out.dtype == np.uint8, f'wrong dtype {out.dtype}'
    assert abs(float(out.mean()) - 100.0) < 2.0, \
        f'identity conv is not preserving brightness: mean {out.mean():.2f}'
    print(f'  OK   tiny model: 64x48 -> {out.shape[1]}x{out.shape[0]} at '
          f'{upsampler.scale}x via ONNXRuntime, brightness preserved ({out.mean():.1f})')
    return upsampler


def check_source_clip(tmp):
    print('=== 2. Synthetic source clip (24 fps, 64x48, 12 frames, mp4v) ===')
    src = os.path.join(tmp, 'src_ramp.mp4')
    _write_ramp_clip(src)
    n, width, height, fps, means = _decode_means(src)
    assert n == 12, f'expected 12 source frames, decoded {n}'
    assert (width, height) == (64, 48), f'source size {width}x{height}, expected 64x48'
    assert all(means[i] > means[i - 1] for i in range(1, n)), \
        f'source brightness ramp is not monotonic: {means}'
    print(f'  OK   source: {n} frames 64x48 @ {fps:g} fps, brightness ramp monotonic '
          f'({means[0]:.1f} -> {means[-1]:.1f})')
    return src


def check_end_to_end(upsampler, src, tmp):
    print('=== 3. process_video end-to-end (V1 framewise SR on in-memory frames) ===')
    from realesrgan.video_engine import process_video

    dst = os.path.join(tmp, 'out_ramp.mp4')
    result = process_video(upsampler, src, dst, outscale=2, progress_every=6)
    assert result['status'] == 'completed', f'status: {result}'
    assert result['frames_read'] == 12, f'frames_read: {result}'
    assert result['frames_written'] == 12, f'frames_written: {result}'
    assert result['encoder'] == 'mp4v', f'encoder: {result}'
    assert result['fps_in'] == result['fps_out'] == 24.0, f'fps fields: {result}'
    assert os.path.isfile(dst), 'no output file'
    print(f"  OK   result: {result['status']}, in/out {result['frames_read']}/"
          f"{result['frames_written']}, encoder {result['encoder']}, "
          f"{result['elapsed']:.2f}s wall, throughput {result['throughput_fps']:.1f} fps")

    n, width, height, fps, means = _decode_means(dst)
    assert n == 12, f'decoded {n} output frames, expected 12'
    assert (width, height) == (128, 96), f'output size {width}x{height}, expected 128x96'
    assert abs(fps - 24.0) < 0.1, f'output fps {fps}, expected 24'
    assert all(means[i] > means[i - 1] for i in range(1, n)), \
        f'brightness ramp did not survive the pipeline: {means}'
    print(f'  OK   output decodes: 12 frames 128x96 @ {fps:g} fps, ramp survived '
          f'({means[0]:.1f} -> {means[-1]:.1f})')

    # the outscale=None default path: enhance() falls back to the model scale
    dst2 = os.path.join(tmp, 'out_default_scale.mp4')
    result2 = process_video(upsampler, src, dst2)
    assert result2['status'] == 'completed' and result2['frames_written'] == 12, \
        f'default-outscale run: {result2}'
    _, width2, height2, _, _ = _decode_means(dst2)
    assert (width2, height2) == (128, 96), f'default-outscale size {width2}x{height2}'
    print(f"  OK   outscale=None default: still {width2}x{height2} (model scale used)")


def check_h264_decode(upsampler, tmp):
    print('=== 4. Decode breadth: ffmpeg-generated h264 source ===')
    from realesrgan.video_engine import process_video

    if not os.path.isfile(FFMPEG_BIN):
        print(f'  SKIP {FFMPEG_BIN} not present - h264 decode-breadth check not run')
        return
    src = os.path.join(tmp, 'h264in.mp4')
    proc = subprocess.run(
        [FFMPEG_BIN, '-f', 'lavfi', '-i', 'testsrc=duration=1:size=64x48:rate=12', '-pix_fmt', 'yuv420p', src, '-y'],
        capture_output=True,
        text=True)
    if proc.returncode != 0 or not os.path.isfile(src):
        print(f'  SKIP ffmpeg lavfi testsrc unavailable (rc={proc.returncode}) - '
              f'h264 decode-breadth check not run')
        return

    dst = os.path.join(tmp, 'h264out.mp4')
    result = process_video(upsampler, src, dst, outscale=2)
    assert result['status'] == 'completed', f'status: {result}'
    assert result['frames_read'] == 12, f'h264 frames_read: {result}'
    assert result['frames_written'] == 12, f'h264 frames_written: {result}'
    n, width, height, _, _ = _decode_means(dst)
    assert n == 12, f'h264 output decoded {n} frames, expected 12'
    assert (width, height) == (128, 96), f'h264 output size {width}x{height}'
    assert result['encoder'] == 'mp4v', f'h264 output encoder: {result}'
    print(f"  OK   h264 source decoded (12 frames in/out), re-encoded as "
          f"{result['encoder']} - decode breadth proven; avc1 encode remains untested here")


def check_no_codec(upsampler, src, tmp):
    print('=== 5. No-codec failure path ===')
    from realesrgan.video_engine import process_video

    dst = os.path.join(tmp, 'never_written.mp4')
    try:
        process_video(upsampler, src, dst, outscale=2, encoder_chain=())
    except ValueError as e:
        assert 'codec' in str(e), f'error message does not mention codec: {e}'
        print(f'  OK   empty encoder chain -> ValueError: {str(e)[:90]}...')
    else:
        sys.exit('FAIL - empty encoder_chain did not raise')


class _FailAfterUpsampler:
    """Wrapper that raises on call N - injects mid-stream failures that are
    hard to trigger with a real model."""

    def __init__(self, inner, raise_on_call, exc):
        self._inner = inner
        self._raise_on_call = raise_on_call
        self._exc = exc
        self.calls = 0

    def enhance(self, img, outscale=None):
        self.calls += 1
        if self.calls == self._raise_on_call:
            raise self._exc
        return self._inner.enhance(img, outscale=outscale)


def check_partial_and_failed(upsampler, src, tmp):
    print('=== 6. Partial (KeyboardInterrupt) and failed (RuntimeError) paths ===')
    from realesrgan.video_engine import process_video

    dst = os.path.join(tmp, 'partial.mp4')
    result = process_video(_FailAfterUpsampler(upsampler, 7, KeyboardInterrupt()), src, dst, outscale=2)
    assert result['status'] == 'partial', f'status: {result}'
    assert result['frames_read'] == 7, f'frames_read: {result}'
    assert result['frames_written'] == 6, f'frames_written: {result}'
    n, _, _, _, _ = _decode_means(dst)
    assert n == 6, f'partial file holds {n} frames, expected 6'
    print(f'  OK   KeyboardInterrupt at frame 7 -> status partial, writer closed '
          f'cleanly, {n} frames readable in the partial output')

    dst2 = os.path.join(tmp, 'failed.mp4')
    result2 = process_video(_FailAfterUpsampler(upsampler, 4, RuntimeError('boom')), src, dst2, outscale=2)
    assert result2['status'] == 'failed', f'status: {result2}'
    assert 'boom' in result2['error'], f'error not reported: {result2}'
    print(f"  OK   RuntimeError mid-stream -> status failed, error reported "
          f"({result2['error'][:40]}...)")


def main():
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')
    with tempfile.TemporaryDirectory(prefix='video_engine_test_') as tmp:
        upsampler = check_tiny_upsampler(tmp)
        src = check_source_clip(tmp)
        check_end_to_end(upsampler, src, tmp)
        check_h264_decode(upsampler, tmp)
        check_no_codec(upsampler, src, tmp)
        check_partial_and_failed(upsampler, src, tmp)
    print('\nALL VIDEO-ENGINE CHECKS PASSED')


if __name__ == '__main__':
    main()
