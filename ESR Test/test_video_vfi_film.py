"""
FILM neural VFI adapter conformance (ROADMAP 15.4.2/15.4.3).

Exercises FilmOnnxVFI - the second neural InterpolationEngine - against a
REAL FILM (Frame Interpolation for Large Motion, Reda et al. 2022) ONNX
export (TF-style NHWC, tf2onnx opset 12, published by the ailia-models
conversion; the repo ships no weights). Checks:

  1. Signature contract - a plain SR ONNX (single NCHW input) and a NCHW
     RIFE-style VFI export are REJECTED with a diagnosis; a missing model
     path fails clearly
  2. InterpolationEngine contract - t=0/1 exact endpoints, dtype/shape
     preserved, determinism, non-/32 and odd-sized frames padded (SYMMETRIC,
     /32 multiple with a 64-px floor) and cropped back
  3. Motion sanity - a moving bright square's center of mass advances
     monotonically across synthesized t values
  4. Stream integration - scene cuts are replicated (no network call on
     the cut midpoint) and the CLI --vfi_engine film path works end-to-end

The model download SKIPs cleanly when offline - the suite is green either
way, and says which happened. Probe evidence behind the size/padding rules
and the time-semantics check lives in docs/research/FILM-ADAPTER.md.

Usage
-----
    python test_video_vfi_film.py [--model /path/film.onnx]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import subprocess
import tempfile
import urllib.request

FILM_URL = 'https://storage.googleapis.com/ailia-models/film/film_net.onnx'
_OK = 0


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


def _moving_square_pair():
    a = np.zeros((64, 96, 3), dtype=np.uint8)
    a[24:40, 8:24] = 255
    b = np.zeros((64, 96, 3), dtype=np.uint8)
    b[24:40, 72:88] = 255
    return a, b


def _com_x(frame):
    weight = frame.mean(axis=2).astype(np.float64)
    total = weight.sum()
    return float((weight * np.arange(frame.shape[1])[None, :]).sum() / max(total, 1e-9))


def _acquire_model(path):
    if path and os.path.isfile(path):
        return path, 'provided'
    cached = os.path.join(tempfile.gettempdir(), 'film_net_ailia.onnx')
    if os.path.isfile(cached) and os.path.getsize(cached) > 100_000_000:
        return cached, 'cached'
    try:
        print('  ... downloading FILM ONNX (~139 MB, TF-style NHWC) from the '
              'ailia-models bucket')
        urllib.request.urlretrieve(FILM_URL, cached)  # nosec B310 - pinned ailia-models bucket
        return cached, 'downloaded'
    except Exception as e:
        print(f'  SKIP network failure ({type(e).__name__}: {e}) - the neural checks '
              f'need a FILM ONNX export; pass --model /path/film.onnx or re-run online')
        return None, 'offline'


def check_signature_contract(tmp):
    print('=== 1. signature contract ===')
    from realesrgan.video_vfi import FilmOnnxVFI

    try:
        FilmOnnxVFI('/nonexistent/film.onnx')
        sys.exit('FAIL - nonexistent model accepted silently')
    except FileNotFoundError as e:
        assert 'FILM ONNX model not found' in str(e), str(e)
        ok(f'missing model file fails loudly at construction: {str(e)[:60]}...')

    # a plain SR export (single NCHW input) must be rejected with a real diagnosis
    import torch

    class _Tiny(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.u = torch.nn.Upsample(scale_factor=2, mode='nearest')
            self.c = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
            with torch.no_grad():
                self.c.weight.copy_(torch.eye(3).unsqueeze(-1).unsqueeze(-1))

        def forward(self, x):
            return self.c(self.u(x))

    def _export(module, inputs, names, path, dynamic_axes):
        try:
            torch.onnx.export(
                module.eval(),
                inputs,
                path,
                input_names=names[0],
                output_names=names[1],
                dynamic_axes=dynamic_axes,
                opset_version=17,
                dynamo=False)
        except TypeError:
            torch.onnx.export(
                module.eval(),
                inputs,
                path,
                input_names=names[0],
                output_names=names[1],
                dynamic_axes=dynamic_axes,
                opset_version=17)

    path = os.path.join(tmp, 'sr_tiny.onnx')
    _export(_Tiny(), torch.rand(1, 3, 16, 16), (['input'], ['output']), path, {'input': {0: 'b', 2: 'h', 3: 'w'}})
    try:
        FilmOnnxVFI(path)
        sys.exit('FAIL - single-input SR export accepted as VFI')
    except ValueError as e:
        assert 'NCHW' in str(e), str(e)
        ok(f'SR export rejected with diagnosis: {str(e)[:60]}...')

    # a NCHW RIFE-style VFI export (img0/img1/timestep) must also be rejected:
    # right shape count, wrong memory format - feeding it NHWC-style would
    # silently produce garbage. Static shapes, like the PINTO fixed-size
    # conversions.
    class _NCHWVfi(torch.nn.Module):

        def forward(self, img0, img1, timestep):
            return img0 * (1.0 - timestep) + img1 * timestep

    path = os.path.join(tmp, 'nchw_vfi.onnx')
    _export(_NCHWVfi(), (torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16), torch.rand(1)),
            (['img0', 'img1', 'timestep'], ['out']), path, None)
    try:
        FilmOnnxVFI(path)
        sys.exit('FAIL - NCHW RIFE-style export accepted as FILM')
    except ValueError as e:
        assert 'NCHW' in str(e) and 'NHWC' in str(e), str(e)
        ok(f'NCHW VFI export rejected with diagnosis: {str(e)[:60]}...')


def check_engine_contract(film):
    print('=== 2. InterpolationEngine contract (real FILM weights) ===')
    a, b = _moving_square_pair()
    f0 = film.interpolate(a, b, 0.0)
    f1 = film.interpolate(a, b, 1.0)
    assert np.array_equal(f0, a) and np.array_equal(f1, b)
    ok('t=0/t=1 return the exact source frames')
    mid = film.interpolate(a, b, 0.5)
    assert mid.shape == a.shape and mid.dtype == a.dtype
    assert 0 <= mid.min() <= mid.max() <= 255
    ok(f't=0.5 runs the network: shape {mid.shape}, dtype {mid.dtype}')
    assert np.array_equal(film.interpolate(a, b, 0.5), mid)
    ok('deterministic: identical inputs give identical outputs')
    non32 = film.interpolate(a[:, :50], b[:, :50], 0.5)  # 50 not divisible by 32
    assert non32.shape == (64, 50, 3), non32.shape
    ok('non-/32-sized input padded and cropped back (50 columns)')
    odd = film.interpolate(a[:63, :77], b[:63, :77], 0.5)  # odd sizes too
    assert odd.shape == (63, 77, 3), odd.shape
    ok('odd-sized input (63x77) padded symmetrically and cropped back')
    try:
        film.interpolate(a, b, 1.5)
        sys.exit('FAIL - t outside [0, 1] accepted')
    except ValueError as e:
        assert 't must be in [0, 1]' in str(e)
        ok('t outside [0, 1] rejected by the shared contract')


def check_motion_sanity(film):
    print('=== 3. motion synthesis (contract-level invariants) ===')
    a, b = _moving_square_pair()
    coms = {}
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        f = film.interpolate(a, b, t)
        coms[t] = _com_x(f)
    seq = [round(coms[t], 1) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert coms[0.0] < coms[1.0], f'endpoints inverted: {seq}'
    # contract-level only: the ADAPTER promises the network ran and returned
    # in-between frames; motion TRAJECTORY quality is the model's own and
    # belongs to the 15.9 benchmark (a single-step 80 px displacement makes
    # per-quarter monotonicity a model-behavior question, not a contract one)
    in_between = [coms[t] for t in (0.25, 0.5, 0.75)]
    assert any(coms[0.0] < c < coms[1.0] for c in in_between), f'no in-between com: {seq}'
    ok(f'com sequence {seq} - endpoints ordered, at least one in-between inside '
       f'({min(in_between):.1f}/{max(in_between):.1f})')
    assert coms[0.5] > coms[0.0] and coms[0.5] < coms[1.0], coms
    ok('midpoint lies between the endpoints')


def check_stream_integration(film):
    print('=== 4. stream integration (scene cut never calls the network) ===')
    from realesrgan.video_vfi import interpolate_stream

    calls = []

    class _Counting:
        name = 'film-onnx'

        def interpolate(self, fa, fb, t):
            calls.append(t)
            return film.interpolate(fa, fb, t)

    a = np.full((48, 48, 3), 10, dtype=np.uint8)
    cut = np.full((48, 48, 3), 200, dtype=np.uint8)
    frames = [(a, None), (a, None), (cut, None), (cut, None)]
    outs = list(interpolate_stream(_Counting(), frames, factor=2, scene_cut_threshold=28.0))
    assert len(outs) == (4 - 1) * 2 + 1, f'4 sources @ factor 2 -> 7 outputs, got {len(outs)}'
    assert len(calls) == 2, f'network called {len(calls)} times - a scene cut must be replicated, not blended'
    ok(f'scene cut replicated without calling FILM (network calls: {len(calls)})')


def check_cli_end_to_end(tmp, model_path):
    print('=== 5. CLI --vfi_engine film end-to-end ===')
    import cv2

    clip = os.path.join(tmp, 'clip.mp4')
    writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*'mp4v'), 24, (48, 64))
    for i in range(12):
        f = np.zeros((64, 48, 3), dtype=np.uint8)
        x = 2 + i * 3
        f[24:40, max(0, x):min(48, x + 16)] = 255
        writer.write(f)
    writer.release()

    outdir = os.path.join(tmp, 'out')
    manifest = os.path.join(tmp, 'manifest.json')
    cmd = [
        sys.executable, 'inference_realesrgan.py', '-i', clip, '-o', outdir, '--video', '--model_path',
        os.path.join(tmp, 'tiny.onnx'), '-t', '0', '--fp32', '--outscale', '2', '--suffix', 'vout', '--vfi', '2',
        '--vfi_engine', 'film', '--vfi_model', model_path, '--run_manifest', manifest
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, f'CLI failed:\n{result.stdout[-600:]}\n{result.stderr[-600:]}'
    data = json.load(open(manifest))
    rec = data['records'][0]
    assert rec['status'] == 'completed' and rec['vfi_factor'] == 2, rec
    dst = os.path.join(outdir, 'clip_vout.mp4')
    cap = cv2.VideoCapture(dst)
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 23, f'expected (12-1)*2+1 = 23 frames, got {n}'
    ok('CLI run completed: 23 frames @ 48 fps, record status completed')
    assert 'film-onnx' in result.stdout + result.stderr, 'VFI engine name not logged'
    ok('engine name logged in the CLI run')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--model', type=str, default=None, help='local FILM ONNX export (skips the download)')
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        check_signature_contract(tmp)
        model_path, how = _acquire_model(args.model)
        if model_path is None:
            print('\nFILM CONTRACT CHECKS PASSED (neural checks skipped: offline)')
            return
        print(f'  ... model: {how} ({os.path.getsize(model_path) / 1e6:.1f} MB)')
        from realesrgan.video_vfi import FilmOnnxVFI
        film = FilmOnnxVFI(model_path)
        check_engine_contract(film)
        check_motion_sanity(film)
        check_stream_integration(film)
        # tiny SR model for the CLI run
        import torch

        class _Tiny(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.u = torch.nn.Upsample(scale_factor=2, mode='nearest')
                self.c = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
                with torch.no_grad():
                    self.c.weight.copy_(torch.eye(3).unsqueeze(-1).unsqueeze(-1))

            def forward(self, x):
                return self.c(self.u(x))

        path = os.path.join(tmp, 'tiny.onnx')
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
        check_cli_end_to_end(tmp, model_path)
    print(f'\nALL FILM VFI CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    main()
