"""
--spm / --spm-report CLI integration test (ROADMAP 3.4 precision disclosure).

Verifies the SPM precision-resolver integration in inference_realesrgan.py:

  1. --spm-report         - prints the SPM capability report (versions, devices,
                            per-format executable map, precision policy) and
                            exits, with no model flags at all
  2. --spm, ONNX + --fp32 - the run manifest gains the run-level "spm" dict:
                            requested == effective == 'fp32', accumulation
                            'fp32', fallback_reason null (an exact request is
                            honored, nothing to disclose)
  3. --spm, torch + fp16  - requested fp16 on torch-cpu resolves to effective
                            fp32 with the documented slow_conv2d_cpu fallback
                            reason, the run COMPLETES (the resolver's decision,
                            not the raw half flag, drives RealESRGANer), and
                            accumulation is fp32
  4. --spm, ONNX + fp16   - the session-dtype rule: the tiny export declares a
                            tensor(float) session input, and on the onnxruntime
                            backend resolve_precision() documents that the
                            SESSION decides (the requested flag is advisory, the
                            adapter forces half=False) - so requested 'fp16' is
                            recorded but effective is 'fp32' with the advisory
                            fallback reason, NOT the requested fp16
  5. no-flag run          - the manifest has NO "spm" key: byte-identical
                            behavior without --spm

Usage
-----
    python test_spm_cli.py
"""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch


def _tiny_sr_torch():
    """A deterministic 2x SR model: nearest-2x then identity conv."""
    return torch.nn.Sequential(torch.nn.Upsample(scale_factor=2, mode='nearest'),
                               torch.nn.Conv2d(3, 3, 3, padding=1, bias=False))


def _export_tiny_onnx(path):
    """Export the tiny reference model to ONNX with dynamic spatial dims."""
    try:
        torch.onnx.export(
            _tiny_sr_torch().eval(),
            torch.rand(1, 3, 16, 16),
            path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch', 2: 'height', 3: 'width'},
                          'output': {0: 'batch', 2: 'height', 3: 'width'}},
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
            dynamic_axes={'input': {0: 'batch', 2: 'height', 3: 'width'},
                          'output': {0: 'batch', 2: 'height', 3: 'width'}},
            opset_version=17,
        )


def _save_tiny_torch_pth(path):
    """Save a tiny torch checkpoint the universal loader auto-detects.

    RRDBNet with num_feat=4 / num_block=1 / num_grow_ch=4 keeps the standard
    ESRGAN key signature (conv_first / body.0.rdb1.* / conv_up1 / conv_last),
    so load_sr_model rebuilds it from the state_dict alone (scale 4) - the
    smallest .pth the CLI can run without --arch or a real checkpoint.
    """
    from realesrgan.archs2.rrdbnet_arch import RRDBNet

    model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=4,
                    num_block=1, num_grow_ch=4)
    torch.save(model.state_dict(), path)


def _run_cli(args):
    """Run the real CLI as a subprocess; raise with its stderr on failure."""
    root = os.path.dirname(os.path.abspath(__file__))
    result = subprocess.run(
        [sys.executable, os.path.join(root, 'inference_realesrgan.py')] + args,
        cwd=root, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f'FAIL - CLI exited {result.returncode}:\n{result.stderr[-3000:]}')
    return result


def _one_png_input(indir):
    import cv2

    os.makedirs(indir)
    rng = np.random.default_rng(0)
    cv2.imwrite(os.path.join(indir, 'in.png'),
                rng.integers(0, 256, (8, 6, 3), dtype=np.uint8))


def check_spm_report():
    print('=== 1. --spm-report prints the capability report and exits ===')
    result = _run_cli(['--spm-report'])
    out = result.stdout
    assert 'SPM capability report' in out, 'report marker missing from stdout'
    assert 'torch' in out, 'no torch line in the report'
    assert 'onnxruntime' in out, 'no onnxruntime line in the report'
    assert 'precision policy' in out and 'resolve_precision' in out, \
        'precision policy section missing from the report'
    print('  OK   --spm-report exits 0 with the report marker + torch/onnxruntime lines')


def check_spm_onnx_fp32():
    print('=== 2. --spm + tiny ONNX + --fp32: exact request, nothing to disclose ===')
    with tempfile.TemporaryDirectory() as tmp:
        indir, outdir = os.path.join(tmp, 'in'), os.path.join(tmp, 'out')
        _one_png_input(indir)
        onnx_path = os.path.join(tmp, 'tiny.onnx')
        _export_tiny_onnx(onnx_path)
        manifest_path = os.path.join(tmp, 'manifest.json')
        _run_cli(['-i', indir, '-o', outdir, '--model_path', onnx_path, '-t', '16',
                  '-s', '2', '--fp32', '--spm', '--run_manifest', manifest_path])
        with open(manifest_path, encoding='utf-8') as f:
            manifest = json.load(f)
        assert manifest['completed'] == 1 and manifest['failed'] == 0, manifest
        spm = manifest['spm']
        assert set(spm.keys()) == {'requested', 'effective', 'accumulation', 'fallback_reason'}, \
            sorted(spm.keys())
        assert spm['requested'] == 'fp32', spm['requested']
        assert spm['effective'] == 'fp32', spm['effective']
        assert spm['accumulation'] == 'fp32', spm['accumulation']
        assert spm['fallback_reason'] is None, spm['fallback_reason']
        print(f'  OK   manifest["spm"] = {json.dumps(spm)} (exact request honored)')


def check_spm_torch_fp16_cpu():
    print('=== 3. --spm + tiny torch .pth + fp16 request on CPU -> effective fp32 ===')
    import cv2

    if torch.cuda.is_available():
        print('  SKIP - CUDA is available here; the slow_conv2d_cpu fallback is the '
              'torch-cpu policy and cannot be observed on a CUDA box')
        return
    with tempfile.TemporaryDirectory() as tmp:
        indir, outdir = os.path.join(tmp, 'in'), os.path.join(tmp, 'out')
        _one_png_input(indir)
        pth_path = os.path.join(tmp, 'tiny_rrdb.pth')
        _save_tiny_torch_pth(pth_path)
        manifest_path = os.path.join(tmp, 'manifest.json')
        _run_cli(['-i', indir, '-o', outdir, '--model_path', pth_path, '-t', '16',
                  '-s', '4', '--spm', '--run_manifest', manifest_path])
        with open(manifest_path, encoding='utf-8') as f:
            manifest = json.load(f)
        spm = manifest['spm']
        assert spm['requested'] == 'fp16', spm['requested']
        assert spm['effective'] == 'fp32', spm['effective']
        assert spm['accumulation'] == 'fp32', spm['accumulation']
        assert 'slow_conv2d_cpu' in spm['fallback_reason'], spm['fallback_reason']
        print('  OK   requested fp16 -> effective fp32, fallback_reason names slow_conv2d_cpu')
        # the run COMPLETED: the resolver's decision (fp32) drove half=, so the
        # raw half=True request never reached the CPU conv kernels
        assert manifest['completed'] == 1 and manifest['failed'] == 0, manifest
        rec = manifest['records'][0]
        assert rec['status'] == 'completed' and os.path.isfile(rec['output']), rec
        out = cv2.imread(rec['output'], cv2.IMREAD_UNCHANGED)
        assert out is not None and out.shape[:2] == (8 * 4, 6 * 4), out.shape
        print(f'  OK   run completed on the fp32 path: output {out.shape[1]}x{out.shape[0]}')


def check_spm_onnx_session_rule():
    print('=== 4. --spm + ONNX + fp16 request: the session dtype decides, not the flag ===')
    # Expectation from reading resolve_precision()/  _resolve_onnxruntime() in
    # realesrgan/spm.py: on backend='onnxruntime' the session's declared input
    # dtype decides - the requested flag is recorded but NEVER applied (the
    # adapter forces half=False; docs/FAQ.md). The tiny export declares a
    # tensor(float) session input, so requested fp16 -> effective fp32 with the
    # advisory fallback reason (NOT the fp16 the flag asks for).
    with tempfile.TemporaryDirectory() as tmp:
        indir, outdir = os.path.join(tmp, 'in'), os.path.join(tmp, 'out')
        _one_png_input(indir)
        onnx_path = os.path.join(tmp, 'tiny.onnx')
        _export_tiny_onnx(onnx_path)
        manifest_path = os.path.join(tmp, 'manifest.json')
        _run_cli(['-i', indir, '-o', outdir, '--model_path', onnx_path, '-t', '16',
                  '-s', '2', '--spm', '--run_manifest', manifest_path])
        with open(manifest_path, encoding='utf-8') as f:
            manifest = json.load(f)
        spm = manifest['spm']
        assert spm['requested'] == 'fp16', spm['requested']
        assert spm['effective'] == 'fp32', spm['effective']
        assert spm['accumulation'] == 'fp32', spm['accumulation']
        assert 'advisory' in spm['fallback_reason'] and 'session' in spm['fallback_reason'], \
            spm['fallback_reason']
        print('  OK   requested fp16 -> effective fp32 (session declares float32; '
              'flag advisory on the onnxruntime backend)')


def check_no_flag_untouched():
    print('=== 5. run WITHOUT --spm: the manifest has no "spm" key ===')
    with tempfile.TemporaryDirectory() as tmp:
        indir, outdir = os.path.join(tmp, 'in'), os.path.join(tmp, 'out')
        _one_png_input(indir)
        onnx_path = os.path.join(tmp, 'tiny.onnx')
        _export_tiny_onnx(onnx_path)
        manifest_path = os.path.join(tmp, 'manifest.json')
        _run_cli(['-i', indir, '-o', outdir, '--model_path', onnx_path, '-t', '16',
                  '-s', '2', '--fp32', '--run_manifest', manifest_path])
        with open(manifest_path, encoding='utf-8') as f:
            manifest = json.load(f)
        assert 'spm' not in manifest, sorted(manifest.keys())
        assert manifest['precision'] == 'fp32', manifest['precision']
        print('  OK   no --spm -> no "spm" key in the manifest (byte-identical behavior)')


def main():
    check_spm_report()
    check_spm_onnx_fp32()
    check_spm_torch_fp16_cpu()
    check_spm_onnx_session_rule()
    check_no_flag_untouched()
    print('\nALL SPM-CLI CHECKS PASSED')


if __name__ == '__main__':
    main()
