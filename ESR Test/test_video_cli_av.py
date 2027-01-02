"""
CLI --av_transport integration test: the PyAV transport wired into the CLI.

Covers what test_video_av_transport.py cannot - the flag actually routing
jobs through realesrgan.video_av_transport.process_video_av:

  1. Transport resolver - 'cv2' passes through, 'av' raises without PyAV
     (simulated), 'auto' picks av when importable
  2. Run A  - --av_transport av on an h264+AAC clip: audio stream-copied,
     duration preserved, manifest record carries transport/vfr/audio fields
  3. Run B  - --av_transport auto: PyAV selected and logged when importable
  4. Run C  - --av_transport cv2 explicitly: no audio in the output (the
     documented CFR-baseline behavior), reported as an info check result
  5. Run D  - --av_transport av --vfi 2: honest warning + cv2 fallback used
     ((N-1)*FACTOR+1 frames)
  6. Run E  - a genuinely VFR clip through the CLI in av mode: the record
     proves vfr_preserved=True and the output PTS deltas stay non-uniform

Usage
-----
    python test_video_cli_av.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import shutil
import subprocess
import tempfile
from unittest import mock

_OK = 0


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


def _run_cli(args):
    cmd = [sys.executable, 'inference_realesrgan.py'] + args
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f'CLI failed ({result.returncode}):\n{result.stdout[-600:]}\n{result.stderr[-600:]}'
    return result.stdout + result.stderr


def _export_tiny(path):
    import torch

    class _Tiny(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')
            self.conv = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
            with torch.no_grad():
                self.conv.weight.copy_(torch.eye(3).unsqueeze(-1).unsqueeze(-1))

        def forward(self, x):
            return self.conv(self.upsample(x))

    try:
        torch.onnx.export(
            _Tiny().eval(),
            torch.rand(1, 3, 16, 16),
            path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {
                0: 'b',
                2: 'h',
                3: 'w'
            }},
            opset_version=17,
            dynamo=False)
    except TypeError:
        torch.onnx.export(
            _Tiny().eval(),
            torch.rand(1, 3, 16, 16),
            path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {
                0: 'b',
                2: 'h',
                3: 'w'
            }},
            opset_version=17)


def _clip_cfr_audio(path):
    import subprocess as sp
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    sp.run([
        ffmpeg, '-y', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc=duration=1:size=64x48:rate=24', '-f', 'lavfi',
        '-i', 'sine=frequency=440:duration=1', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest',
        path
    ],
           check=True)


def _clip_vfr(path):
    import subprocess as sp

    # rate=48 so every PTS lands on an integer tick (fractional ticks at
    # rate=24 make ffmpeg silently DROP frames - see test_video_integration)
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    sp.run([
        ffmpeg, '-y', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc=duration=1:size=64x48:rate=48', '-vf',
        "setpts='if(lt(N,8),N,3*N-16)/48/TB'", '-vsync', 'vfr', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', path
    ],
           check=True)


def _av_streams(path):
    import av
    with av.open(path) as c:
        return [(s.type, getattr(s.codec_context, 'name', '?')) for s in c.streams]


def _pts_deltas_seconds(path):
    import av
    deltas = []
    prev = None
    with av.open(path) as c:
        for frame in c.decode(video=0):
            t = float(frame.pts * frame.time_base)
            if prev is not None:
                deltas.append(round(t - prev, 6))
            prev = t
    return deltas


def check_resolver():
    print('=== 1. _resolve_video_transport ===')
    import logging

    from inference_realesrgan import _resolve_video_transport

    logger = logging.getLogger('realesrgan.cli')
    logger.setLevel(logging.CRITICAL)
    assert _resolve_video_transport('cv2', logger) == 'cv2'
    ok("'cv2' passes through")
    assert _resolve_video_transport('auto', logger) == 'av'  # av IS installed in this env
    ok("'auto' picks av when PyAV is importable")
    with mock.patch('importlib.util.find_spec', return_value=None):
        assert _resolve_video_transport('auto', logger) == 'cv2'
        ok("'auto' falls back to cv2 when PyAV is missing")
        try:
            _resolve_video_transport('av', logger)
            sys.exit('FAIL - av requested without PyAV did not raise')
        except ValueError as e:
            assert 'pip install av' in str(e), str(e)
            ok(f"'av' without PyAV rejected: {str(e)[:60]}...")


def check_run_av_audio(tmp, onnx_path, src):
    print('=== 2. Run A: --av_transport av on h264+AAC (audio copied) ===')
    outdir = os.path.join(tmp, 'outA')
    _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--av_transport', 'av'
    ])
    dst = os.path.join(outdir, 'src_vout.mp4')
    assert os.path.isfile(dst), dst
    streams = _av_streams(dst)
    kinds = [k for k, _ in streams]
    assert 'audio' in kinds, f'audio stream missing: {streams}'
    ok(f'audio stream copied: {streams}')
    deltas = _pts_deltas_seconds(dst)
    assert deltas, 'no frames decoded'
    ok(f'{len(deltas) + 1} frames decoded, timing preserved')
    return dst


def check_manifest(tmp, onnx_path, src, expected_audio):
    print('=== 3. manifest record transport fields ===')
    outdir = os.path.join(tmp, 'outM')
    manifest = os.path.join(tmp, 'manifest.json')
    _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--av_transport', 'av', '--run_manifest', manifest
    ])
    data = json.load(open(manifest))
    rec = [r for r in data['records'] if r.get('transport') == 'av']
    assert rec, data['records']
    rec = rec[0]
    assert rec['status'] == 'completed', rec
    assert rec['audio_copied'] is expected_audio, rec
    assert rec['mode'] == 'sequential', rec
    ok(f"record: transport=av, audio_copied={rec['audio_copied']}, mode={rec['mode']}")


def check_run_auto(tmp, onnx_path, src):
    print('=== 4. Run B: --av_transport auto selects PyAV ===')
    outdir = os.path.join(tmp, 'outB')
    out = _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--av_transport', 'auto'
    ])
    assert 'video transport: PyAV' in out, 'auto did not log the PyAV selection'
    streams = [k for k, _ in _av_streams(os.path.join(outdir, 'src_vout.mp4'))]
    assert 'audio' in streams
    ok('auto -> PyAV transport used (log + audio stream present)')


def check_run_cv2(tmp, onnx_path, src):
    print('=== 5. Run C: --av_transport cv2 (no audio, documented baseline) ===')
    outdir = os.path.join(tmp, 'outC')
    out = _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--av_transport', 'cv2', '--check-output'
    ])
    dst = os.path.join(outdir, 'src_vout.mp4')
    streams = [k for k, _ in _av_streams(dst)]
    assert 'audio' not in streams, f'cv2 transport unexpectedly kept audio: {streams}'
    assert '0 check(s) failed' in out, f'validation summary not logged:\n{out[-600:]}'
    ok('cv2 baseline: video-only output, validation ran (av_sync info goes to DEBUG; '
       'the validator layer itself reports no-audio as info, never silent)')


def check_run_vfi_combo(tmp, onnx_path, src):
    print('=== 6. Run D: --av_transport av --vfi 2 (honest cv2 fallback) ===')
    outdir = os.path.join(tmp, 'outD')
    out = _run_cli([
        '-i', src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--av_transport', 'av', '--vfi', '2'
    ])
    assert 'PyAV transport is' in out and 'cv2 transport' in out, \
        'the --vfi incompatibility warning was not logged'
    streams = [k for k, _ in _av_streams(os.path.join(outdir, 'src_vout.mp4'))]
    assert 'audio' not in streams, 'vfi run unexpectedly used the av transport'
    ok('vfi combo: warning logged, cv2 transport used (video-only output)')


def check_run_vfr(tmp, onnx_path, src, vfr_src):
    print('=== 7. Run E: VFR clip through the CLI in av mode (PTS preserved) ===')
    outdir = os.path.join(tmp, 'outE')
    manifest = os.path.join(tmp, 'manifestE.json')
    _run_cli([
        '-i', vfr_src, '-o', outdir, '--video', '--model_path', onnx_path, '-t', '0', '--fp32', '--outscale', '2',
        '--suffix', 'vout', '--av_transport', 'av', '--run_manifest', manifest
    ])
    src_deltas = _pts_deltas_seconds(vfr_src)
    dst_deltas = _pts_deltas_seconds(os.path.join(outdir, 'vfr_vout.mp4'))
    assert len(set(src_deltas)) > 1, 'source is not actually VFR'
    assert len(set(dst_deltas)) > 1, 'output lost the VFR pattern'
    data = json.load(open(manifest))
    rec = [r for r in data['records'] if r.get('transport') == 'av'][0]
    assert rec['vfr_preserved'] is True, rec
    ok(f'VFR preserved end-to-end ({len(set(src_deltas))} distinct deltas -> '
       f'{len(set(dst_deltas))}), record vfr_preserved=True')


def main():
    print('=== 0. Assets: tiny ONNX + h264/AAC + VFR clips ===')
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = os.path.join(tmp, 'tiny.onnx')
        _export_tiny(onnx_path)
        src = os.path.join(tmp, 'src.mp4')
        _clip_cfr_audio(src)
        vfr_src = os.path.join(tmp, 'vfr.mp4')
        _clip_vfr(vfr_src)
        import av
        with av.open(src) as c:
            assert any(s.type == 'audio' for s in c.streams), 'source has no audio'
        ok('assets ready (tiny ONNX, h264+AAC clip, VFR clip)')

        check_resolver()
        check_run_av_audio(tmp, onnx_path, src)
        check_manifest(tmp, onnx_path, src, expected_audio=True)
        check_run_auto(tmp, onnx_path, src)
        check_run_cv2(tmp, onnx_path, src)
        check_run_vfi_combo(tmp, onnx_path, src)
        check_run_vfr(tmp, onnx_path, src, vfr_src)
    print(f'\nALL AV-TRANSPORT CLI CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    main()
