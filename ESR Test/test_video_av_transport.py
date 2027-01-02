"""
End-to-end checks for the PyAV transport (realesrgan/video_av_transport.py).

This is the timestamp / container-correctness slice of the ROADMAP section 15
video path: the section 15.3 requirements the cv2 baseline (video_engine)
cannot meet - per-frame PTS preservation for VFR sources, audio, rotation and
color metadata - via PyAV as an optional transport.

  1. Tiny ONNX upsampler    - export a deterministic 2x model (nearest-2x +
                              identity conv) and wrap it in RealESRGANer
  2. Source clips + probe   - ffmpeg-generated h264 clips: CFR with an audio
                              track, a genuinely VFR clip (verified
                              non-uniform before any assert), and a rotated
                              clip; probe_media inventory checked on each
  3. CFR + audio end-to-end - process_video_av completes; frame counts and
                              duration match; the audio stream is copied
                              into the output with matching duration
  4. VFR end-to-end         - vfr_preserved; the output's pts deltas are
                              re-decoded with av and are non-uniform too,
                              matching the source delta pattern
  5. Partial + interrupt    - KeyboardInterrupt at frame 7 -> status partial,
                              encoder flushed, trailer written, the partial
                              file decodes
  6. Import discipline      - the module imports with neither torch nor av
                              in sys.modules (lazy av import, no torch)
  7. Without av             - sys.modules['av'] = None -> every entry point
                              raises the clear RuntimeError naming pip

Usage
-----
    python test_video_av_transport.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import numpy as np
import subprocess
import tempfile
import torch

FFMPEG_BIN = '/usr/bin/ffmpeg'

try:
    import av  # noqa: F401
    AV_AVAILABLE = True
except ImportError:
    AV_AVAILABLE = False

MODULE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'realesrgan', 'video_av_transport.py')


def _tiny_sr_torch():
    """A deterministic 2x SR model: nearest-2x then an identity conv.

    Same reference model as test_video_engine.py - the conv is zeroed and
    given a unit center tap so pixel values pass through unchanged.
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


def _ffmpeg(args):
    """Run ffmpeg; return True on success."""
    if not os.path.isfile(FFMPEG_BIN):
        return False
    proc = subprocess.run([FFMPEG_BIN] + args, capture_output=True, text=True)
    return proc.returncode == 0


class _FailAfterUpsampler:
    """Wrapper that raises on call N - injects a mid-stream KeyboardInterrupt."""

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


def _generate_clips(tmp):
    """Build the ffmpeg source clips; returns (cfr_audio, vfr, rotated) paths."""
    cfr = os.path.join(tmp, 'cfr_audio.mp4')
    ok = _ffmpeg([
        '-f', 'lavfi', '-i', 'testsrc=duration=1:size=64x48:rate=12', '-f', 'lavfi', '-i',
        'sine=frequency=440:duration=1', '-c:v', 'libx264', '-c:a', 'aac', '-shortest', '-pix_fmt', 'yuv420p', cfr, '-y'
    ])
    assert ok, 'ffmpeg could not build the CFR h264 + audio clip'

    vfr = os.path.join(tmp, 'vfr.mp4')
    ok = _ffmpeg([
        '-f', 'lavfi', '-i', 'testsrc=duration=1:size=64x48:rate=12', '-vf', "setpts='if(lt(N,6),N,(5+(N-5)*3))/12/TB'",
        '-frames:v', '12', '-pix_fmt', 'yuv420p', vfr, '-y'
    ])
    assert ok, 'ffmpeg could not build the VFR clip'

    rotated = os.path.join(tmp, 'rotated.mp4')
    ok = _ffmpeg(['-display_rotation', '90', '-i', cfr, '-c', 'copy', rotated, '-y'])
    assert ok, 'ffmpeg could not build the rotated clip'
    return cfr, vfr, rotated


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


def check_probe(tmp):
    print('=== 2. Source clips (ffmpeg) + probe_media inventory ===')
    from realesrgan.video_av_transport import decode_frames, probe_media

    cfr, vfr, rotated = _generate_clips(tmp)

    inv = probe_media(cfr)
    assert 'mp4' in inv['format_name'], f'format_name: {inv["format_name"]}'
    assert inv['n_video_streams'] == 1 and inv['n_audio_streams'] == 1, \
        f'stream counts: {inv}'
    assert inv['duration'] is not None and abs(inv['duration'] - 1.0) < 0.1, \
        f'container duration: {inv["duration"]}'
    assert inv['start_time'] is not None, 'start_time missing'
    assert inv['bit_rate'] and inv['bit_rate'] > 0, f'bit_rate: {inv["bit_rate"]}'
    v = inv['streams'][0]
    a = inv['streams'][1]
    assert v['type'] == 'video' and v['codec'] == 'h264', f'video stream: {v}'
    assert v['pix_fmt'] == 'yuv420p', f'pix_fmt: {v["pix_fmt"]}'
    assert (v['width'], v['height']) == (64, 48), f'dims: {v["width"]}x{v["height"]}'
    assert v['fps_avg'] is not None and abs(v['fps_avg'] - 12.0) < 0.01, \
        f'fps_avg: {v["fps_avg"]}'
    assert v['frame_count_estimate'] == 12, f'frame_count_estimate: {v}'
    assert v['time_base'] and v['duration'] is not None, f'video timing: {v}'
    assert v['color'] and all(k in v['color'] for k in
                              ('primaries', 'transfer', 'matrix', 'range')), \
        f'color inventory: {v["color"]}'
    assert a['type'] == 'audio' and a['codec'] == 'aac', f'audio stream: {a}'
    assert a['sample_rate'] == 44100, f'sample_rate: {a["sample_rate"]}'
    assert a['channels'] == 1, f'channels: {a["channels"]}'
    assert a['duration'] is not None and abs(a['duration'] - 1.0) < 0.1, \
        f'audio duration: {a["duration"]}'
    print(f'  OK   CFR+audio inventory: {inv["format_name"]}, h264 yuv420p 64x48 @ '
          f'{v["fps_avg"]:g} fps ~{v["frame_count_estimate"]} frames, aac '
          f'{a["sample_rate"]}Hz {a["channels"]}ch, duration {inv["duration"]:.3f}s')

    inv2 = probe_media(vfr)
    v2 = inv2['streams'][0]
    assert v2['codec'] == 'h264' and (v2['width'], v2['height']) == (64, 48), \
        f'vfr video stream: {v2}'
    assert v2['frame_count_estimate'] == 12, f'vfr frame_count_estimate: {v2}'
    dec = decode_frames(vfr)
    for pkt in dec:
        pass  # drain: timestamps_seconds accumulates during iteration
    ts = dec.timestamps_seconds
    assert len(ts) == 12, f'vfr decode got {len(ts)} frames'
    deltas = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    distinct = sorted({round(d, 6) for d in deltas})
    assert len(distinct) >= 2, \
        f'source clip is NOT genuinely VFR - deltas {deltas} all uniform'
    assert abs(distinct[0] - 1 / 12) < 1e-4 and abs(distinct[-1] - 3 / 12) < 1e-4, \
        f'unexpected vfr delta values: {distinct}'
    dec.close()
    print(f'  OK   VFR inventory: ~{v2["frame_count_estimate"]} frames, timestamps '
          f'genuinely non-uniform: {len(distinct)} distinct deltas '
          f'({distinct[0]:.5f}s / {distinct[-1]:.5f}s)')

    inv3 = probe_media(rotated)
    v3 = inv3['streams'][0]
    assert v3['rotation'] is not None and abs(v3['rotation'] - 90.0) < 0.01, \
        f'rotation inventory: {v3["rotation"]}'
    print(f'  OK   rotated clip inventory: display rotation {v3["rotation"]:g} deg '
          f'read from frame side data')
    return cfr, vfr, rotated


def check_cfr_audio_end_to_end(upsampler, cfr, tmp):
    print('=== 3. process_video_av end-to-end, CFR h264 + audio (stream copy) ===')
    from realesrgan.video_av_transport import probe_media, process_video_av

    dst = os.path.join(tmp, 'out_cfr.mp4')
    result = process_video_av(upsampler, cfr, dst, outscale=2, progress_every=6)
    assert result['status'] == 'completed', f'status: {result}'
    assert result['frames_read'] == 12, f'frames_read: {result}'
    assert result['frames_written'] == 12, f'frames_written: {result}'
    assert result['encoder'] == 'libx264', f'encoder: {result}'
    assert abs(result['fps_in'] - 12.0) < 0.01, f'fps_in: {result}'
    assert abs(result['duration_in'] - result['duration_out']) <= 0.1 * result['duration_in'], \
        f'duration drifted: in {result["duration_in"]} out {result["duration_out"]}'
    assert result['audio_copied'] is True, f'audio not stream-copied: {result}'
    assert result['vfr_preserved'] is True, f'timestamps not preserved: {result}'
    assert os.path.isfile(dst), 'no output file'
    print(f"  OK   result: {result['status']}, in/out {result['frames_read']}/"
          f"{result['frames_written']}, duration {result['duration_in']:.3f} -> "
          f"{result['duration_out']:.3f}s, audio_copied={result['audio_copied']}, "
          f"{result['elapsed']:.2f}s wall, throughput {result['throughput_fps']:.1f} fps")

    out_inv = probe_media(dst)
    v = out_inv['streams'][0]
    a = next((s for s in out_inv['streams'] if s['type'] == 'audio'), None)
    assert v['codec'] == 'h264' and (v['width'], v['height']) == (128, 96), \
        f'output video stream: {v}'
    assert v['frame_count_estimate'] == 12, f'output frame_count_estimate: {v}'
    assert a is not None, 'output has no audio stream'
    assert a['codec'] == 'aac', f'output audio codec: {a["codec"]}'
    in_a = next(s for s in probe_media(cfr)['streams'] if s['type'] == 'audio')
    assert abs(a['duration'] - in_a['duration']) <= 0.2, \
        f'audio duration drifted: in {in_a["duration"]} out {a["duration"]}'
    # decode-back with av: frame count and geometry ground truth
    chk = av.open(dst)
    frames = list(chk.decode(chk.streams.video[0]))
    chk.close()
    assert len(frames) == 12, f'decoded {len(frames)} output frames, expected 12'
    assert (frames[0].width, frames[0].height) == (128, 96), \
        f'output dims {frames[0].width}x{frames[0].height}'
    print(f'  OK   output decodes: 12 frames 128x96 h264 + aac audio '
          f'({a["duration"]:.3f}s vs source {in_a["duration"]:.3f}s)')


def check_vfr_end_to_end(upsampler, vfr, tmp):
    print('=== 4. process_video_av end-to-end, VFR source (pts preserved) ===')
    from realesrgan.video_av_transport import process_video_av

    dst = os.path.join(tmp, 'out_vfr.mp4')
    result = process_video_av(upsampler, vfr, dst, outscale=2)
    assert result['status'] == 'completed', f'status: {result}'
    assert result['frames_read'] == result['frames_written'] == 12, f'frames: {result}'
    assert result['vfr_preserved'] is True, f'vfr_preserved False: {result}'
    assert abs(result['duration_in'] - result['duration_out']) <= 0.1 * result['duration_in'], \
        f'duration drifted: in {result["duration_in"]} out {result["duration_out"]}'
    print(f"  OK   result: {result['status']}, duration {result['duration_in']:.3f} -> "
          f"{result['duration_out']:.3f}s, vfr_preserved={result['vfr_preserved']}")

    # re-decode the output with av: the pts deltas must still be non-uniform
    # AND match the source pattern (1/12 then 3/12 steps)
    src = av.open(vfr)
    src_ts = [fr.time for fr in src.decode(src.streams.video[0])]
    src.close()
    chk = av.open(dst)
    out_ts = [fr.time for fr in chk.decode(chk.streams.video[0])]
    chk.close()
    assert len(out_ts) == 12, f'output decode got {len(out_ts)} frames'
    out_deltas = [out_ts[i + 1] - out_ts[i] for i in range(len(out_ts) - 1)]
    distinct = sorted({round(d, 6) for d in out_deltas})
    assert len(distinct) >= 2, \
        f'output collapsed to CFR - deltas {out_deltas} all uniform (mux invented timing)'
    assert abs(distinct[0] - 1 / 12) < 1e-4 and abs(distinct[-1] - 3 / 12) < 1e-4, \
        f'output delta values do not match the source pattern: {distinct}'
    for a, b in zip(out_ts, src_ts):
        assert abs(a - b) < 0.01, f'output pts {a} vs source pts {b} drifted'
    print(f'  OK   output re-decoded: deltas genuinely non-uniform '
          f'({distinct[0]:.5f}s / {distinct[-1]:.5f}s), per-frame pts within 10ms '
          f'of the source')


def check_partial(upsampler, cfr, tmp):
    print('=== 5. Partial path: KeyboardInterrupt at frame 7 ===')
    from realesrgan.video_av_transport import process_video_av

    dst = os.path.join(tmp, 'partial.mp4')
    result = process_video_av(_FailAfterUpsampler(upsampler, 7, KeyboardInterrupt()), cfr, dst, outscale=2)
    assert result['status'] == 'partial', f'status: {result}'
    assert result['frames_read'] == 7, f'frames_read: {result}'
    assert result['frames_written'] == 6, f'frames_written: {result}'
    # the trailer was written: the partial file must decode
    chk = av.open(dst)
    n = sum(1 for _ in chk.decode(chk.streams.video[0]))
    chk.close()
    assert n >= 1, f'partial file holds {n} decodable frames'
    print(f'  OK   KeyboardInterrupt at frame 7 -> status partial, encoder flushed '
          f'and trailer written, {n} frames readable in the partial output')


def check_import_discipline():
    print('=== 6. Import discipline: no torch, no av at module load ===')
    code = ('import sys, importlib.util\n'
            f'spec = importlib.util.spec_from_file_location("vat", {MODULE_PATH!r})\n'
            'm = importlib.util.module_from_spec(spec)\n'
            'spec.loader.exec_module(m)\n'
            'bad = [name for name in ("torch", "av") if name in sys.modules]\n'
            'sys.exit(0 if not bad else "loaded: " + ",".join(bad))\n')
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert proc.returncode == 0, \
        f'module load pulled in heavy deps: rc={proc.returncode} {proc.stdout}{proc.stderr}'
    print('  OK   module imports standalone without torch or av in sys.modules '
          '(lazy av import, no torch)')


def check_without_av(cfr, tmp):
    print('=== 7. Without av: clear RuntimeError from every entry point ===')
    from realesrgan.video_av_transport import decode_frames, encode_frames, probe_media, process_video_av

    saved = sys.modules.get('av')
    sys.modules['av'] = None  # `import av` now raises ImportError
    try:
        for fn, args in ((probe_media, (cfr, )), (decode_frames, (cfr, )),
                         (process_video_av, (None, cfr, os.path.join(tmp, 'never.mp4')))):
            try:
                fn(*args)
            except RuntimeError as e:
                assert 'PyAV' in str(e) and 'install' in str(e), \
                    f'error message not actionable: {e}'
            else:
                sys.exit(f'FAIL - {fn.__name__} did not raise without av')
        try:
            encode_frames(os.path.join(tmp, 'never.mp4'), iter([]))
        except RuntimeError as e:
            assert 'PyAV' in str(e) and 'install' in str(e), \
                f'error message not actionable: {e}'
        else:
            sys.exit('FAIL - encode_frames did not raise without av')
    finally:
        if saved is not None:
            sys.modules['av'] = saved
        else:
            sys.modules.pop('av', None)
    print('  OK   av blocked -> RuntimeError naming `pip install av` from probe_media, '
          'decode_frames, encode_frames, process_video_av')


def main():
    logging.basicConfig(level=logging.WARNING, format='%(name)s: %(message)s')
    with tempfile.TemporaryDirectory(prefix='video_av_transport_test_') as tmp:
        upsampler = check_tiny_upsampler(tmp)
        if AV_AVAILABLE:
            cfr, vfr, rotated = check_probe(tmp)
            check_cfr_audio_end_to_end(upsampler, cfr, tmp)
            check_vfr_end_to_end(upsampler, vfr, tmp)
            check_partial(upsampler, cfr, tmp)
        else:
            # the no-av RuntimeError path never touches the file, so a bare
            # path is enough when the transport is not installed at all
            print('  SKIP av is not installed - probe / end-to-end / partial '
                  'checks not run (install with `pip install av`)')
        check_import_discipline()
        check_without_av(cfr if AV_AVAILABLE else os.path.join(tmp, 'unused.mp4'), tmp)
    print('\nALL VIDEO-AV-TRANSPORT CHECKS PASSED')


if __name__ == '__main__':
    main()
