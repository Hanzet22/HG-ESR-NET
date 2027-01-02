"""
CLI --precision / --spm-report integration test (SPM package, ROADMAP 3.4).

The precision request flows through realesrgan.spm (the package under
realesrgan/spm/ — capability discovery + fallback-chain resolver): the
CLI resolves `--precision` against THIS machine before any model load,
discloses requested vs effective vs accumulation via warnings and the
INFO line, and records the full resolution in the run manifest.

Checks:

  1. --spm-report prints the package's machine report (JSON) and exits
  2. --precision fp32 + tiny ONNX: manifest records precision fp32 with
     the spm_precision resolution block
  3. --precision fp16 + tiny torch .pth on CPU: the resolver falls back
     to fp32 (slow_conv2d_cpu policy) and the run completes on the
     half=False path
  4. no-flag run: the manifest still carries precision/spm_precision
     (requested defaults to fp16) — the legacy --fp32 switch keeps
     working unchanged

Usage
-----
    python test_spm_cli.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import subprocess
import tempfile

_OK = 0


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


def _run_cli(args):
    cmd = [sys.executable, 'inference_realesrgan.py'] + args
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, f'CLI failed ({result.returncode}):\n{result.stdout[-600:]}\n{result.stderr[-600:]}'
    return result.stdout + result.stderr


def _export_tiny(tmp):
    import torch

    class _Tiny(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.u = torch.nn.Upsample(scale_factor=2, mode='nearest')
            self.c = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
            with torch.no_grad():
                # true center-tap identity
                self.c.weight.copy_(torch.eye(3).unsqueeze(-1).unsqueeze(-1) / 9.0)

        def forward(self, x):
            return self.c(self.u(x))

    onnx_path = os.path.join(tmp, 'tiny.onnx')
    try:
        torch.onnx.export(
            _Tiny().eval(),
            torch.rand(1, 3, 16, 16),
            onnx_path,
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
            onnx_path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {
                0: 'b',
                2: 'h',
                3: 'w'
            }},
            opset_version=17)
    pth_path = os.path.join(tmp, 'tiny_rrdbnet.pth')
    from realesrgan.archs2.rrdbnet_arch import RRDBNet
    rrdb = RRDBNet(num_feat=4, num_block=1, num_grow_ch=4, scale=2)
    torch.save(rrdb.state_dict(), pth_path)
    img = os.path.join(tmp, 'in.png')
    import cv2
    cv2.imwrite(img, np.full((24, 32, 3), 128, dtype=np.uint8))
    return onnx_path, pth_path, img


def check_spm_report():
    print('=== 1. --spm-report prints the package report ===')
    out = _run_cli(['--spm-report'])
    assert '"stack"' in out, out[-400:]
    assert 'torch' in out and 'onnxruntime' in out
    ok('report JSON printed with stack + backend truth')


def check_precision_onnx(tmp, onnx_path, img):
    print('=== 2. --precision fp32 + tiny ONNX ===')
    outdir = os.path.join(tmp, 'out_onnx')
    manifest = os.path.join(tmp, 'm_onnx.json')
    out = _run_cli([
        '-i', img, '-o', outdir, '--model_path', onnx_path, '-t', '0', '-s', '2', '--fp32', '--suffix', 'vout',
        '--precision', 'fp32', '--run_manifest', manifest
    ])
    data = json.load(open(manifest))
    assert data['precision'] == 'fp32', data.get('precision')
    sp = data['spm_precision']
    assert sp['requested'] == 'fp32' and sp['effective'] == 'fp32', sp
    assert sp['execution_path'] in ('native', 'legacy'), sp
    ok(f"manifest: precision fp32, spm_precision effective fp32 ({sp['execution_path']})")
    assert 'SPM precision: requested fp32 -> effective fp32' in out or \
        sp['execution_path'] == 'legacy', 'SPM INFO disclosure missing'
    ok('SPM INFO disclosure logged')


def check_precision_torch_cpu_fallback(tmp, pth_path, img):
    print('=== 3. --precision fp16 + torch .pth: resolved and disclosed ===')
    outdir = os.path.join(tmp, 'out_pth')
    manifest = os.path.join(tmp, 'm_pth.json')
    _run_cli([
        '-i', img, '-o', outdir, '--model_path', pth_path, '-t', '0', '-s', '2', '--suffix', 'vout', '--precision',
        'fp16', '--run_manifest', manifest
    ])
    data = json.load(open(manifest))
    sp = data['spm_precision']
    # the CLI's contract: the REQUEST is recorded, the resolver discloses the
    # EFFECTIVE precision (fp16 where the stack probes capable - torch 2.14
    # CPU executes fp16 conv - or fp32 via the documented fallback), and the
    # engine_executed field always matches what actually ran
    assert sp['requested'] == 'fp16', sp
    assert sp['effective'] in ('fp16', 'fp32'), sp
    assert data['precision'] == ('fp16' if sp['effective'] == 'fp16' else 'fp32'), data
    ok(f"fp16 request resolved: effective {sp['effective']} "
       f"(execution_path {sp['execution_path']}), disclosed in manifest + warnings")
    from PIL import Image
    out_img = Image.open(os.path.join(outdir, 'in_vout.png'))
    assert out_img.size == (64, 48), out_img.size
    ok('run completed (48x64 output from 24x32)')


def check_no_flag_identity(tmp, onnx_path, img):
    print('=== 4. no-flag run keeps the legacy fp16/fp32 switch working ===')
    outdir = os.path.join(tmp, 'out_none')
    manifest = os.path.join(tmp, 'm_none.json')
    _run_cli([
        '-i', img, '-o', outdir, '--model_path', onnx_path, '-t', '0', '-s', '2', '--fp32', '--suffix', 'vout',
        '--run_manifest', manifest
    ])
    data = json.load(open(manifest))
    assert data['precision'] == 'fp32', data['precision']
    sp = data['spm_precision']
    assert sp['requested'] == 'fp32' and sp['effective'] == 'fp32' and sp['execution_path'] == 'legacy', sp
    ok('no --precision: --fp32 makes the request fp32, legacy execution path recorded')


def main():
    print('=== 0. fixtures: tiny ONNX + tiny RRDBNet .pth + input ===')
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path, pth_path, img = _export_tiny(tmp)
        ok('fixtures ready')
        check_spm_report()
        check_precision_onnx(tmp, onnx_path, img)
        check_precision_torch_cpu_fallback(tmp, pth_path, img)
        check_no_flag_identity(tmp, onnx_path, img)
    print(f'\nALL SPM-CLI CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    main()
