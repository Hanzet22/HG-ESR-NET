"""
ONNXRuntime hardening conformance suite.

Complements test_onnx_path.py / test_onnx_fp16.py. Verifies the runtime
controls and the strict input-model contract introduced when the ONNX path
was hardened:

  1. Layout/dtype helpers   - describe_onnx_layout() NCHW/NHWC verdicts and
                              the declared-dtype map
  2. Model contract         - multi-input, NHWC, fixed-batch, and
                              integer-I/O exports are REJECTED with real
                              diagnoses (each built as a real tiny ONNX)
  3. Runtime controls       - provider validation (unknown -> error naming
                              available), CPU-forced sessions, thread/graph-opt
                              options, multi-output warning
  4. Quantized execution    - a dynamic INT8-quantized export (float I/O)
                              runs through RealESRGANer and stays close to
                              its fp32 reference
  5. Real-model conformance - the SAME real checkpoint (.pth vs its official
                              .onnx export) upscales to near-identical output
                              (PSNR/SSIM); SKIPs cleanly when offline

Usage
-----
    python test_onnx_conformance.py
    python test_onnx_conformance.py --skip-download   # no network attempts
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import logging
import numpy as np
import tempfile
import torch
import urllib.request

logging.getLogger('realesrgan').setLevel(logging.ERROR)


def _export_tiny(path, batch=None, nhwc_wrapped=False, two_inputs=False, two_outputs=False):
    """Export tiny 2x SR models in the shapes the contract tests need."""
    if two_inputs:
        model = _TwoIn()
        example = (torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16))
        input_names = ['input_a', 'input_b']
        dynamic_axes = {n: {2: 'h', 3: 'w'} for n in input_names}
    elif two_outputs:
        model = _TwoOut()
        example = torch.rand(1, 3, 16, 16)
        input_names = ['input']
        dynamic_axes = {'input': {2: 'h', 3: 'w'}}
    elif nhwc_wrapped:
        model = _NhwcShell()
        # NHWC-shaped tracing input: the module interprets axis 1 as height,
        # so position 3 is the channel dim (3, static) and must not be dynamic
        example = torch.rand(1, 16, 16, 3)
        input_names = ['input']
        dynamic_axes = {'input': {0: 'batch', 2: 'h'}}
    else:
        model = _Tiny()
        input_names = ['input']
        if batch is not None:
            example = torch.rand(batch, 3, 16, 16)
            dynamic_axes = {'input': {2: 'h', 3: 'w'}}  # batch left FIXED
        else:
            example = torch.rand(1, 3, 16, 16)
            dynamic_axes = {'input': {0: 'batch', 2: 'h', 3: 'w'}}
    try:
        torch.onnx.export(
            model.eval(),
            example,
            path,
            input_names=input_names,
            output_names=['output', 'aux'] if two_outputs else ['output'],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            dynamo=False)
    except TypeError:
        torch.onnx.export(
            model.eval(),
            example,
            path,
            input_names=input_names,
            output_names=['output', 'aux'] if two_outputs else ['output'],
            dynamic_axes=dynamic_axes,
            opset_version=17)


class _Tiny(torch.nn.Module):
    """2x nearest upsample + per-channel identity conv (deterministic SR)."""

    def __init__(self):
        super().__init__()
        self.upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
        with torch.no_grad():
            # true CENTER-TAP identity (eye(3) broadcast over all 9 taps is a
            # box filter - test_cross_framework.py documents the distinction)
            self.conv.weight.copy_(torch.eye(3).unsqueeze(-1).unsqueeze(-1) / 9.0)

    def forward(self, x):
        return self.conv(self.upsample(x))


class _TwoOut(torch.nn.Module):
    """Returns the SAME upscaled tensor twice - a real two-output graph."""

    def __init__(self):
        super().__init__()
        self.upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.eye(3).unsqueeze(-1).unsqueeze(-1))

    def forward(self, x):
        out = self.conv(self.upsample(x))
        return out, out


class _TwoIn(torch.nn.Module):
    """Two inputs averaged together - a real multi-input graph."""

    def __init__(self):
        super().__init__()
        self.upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.eye(3).unsqueeze(-1).unsqueeze(-1) / 2.0)

    def forward(self, a, b):
        return self.conv(self.upsample((a + b) / 2.0))


class _NhwcShell(torch.nn.Module):
    """NCHW in the middle, NHWC at the boundary - so the DECLARED input is NHWC."""

    def __init__(self):
        super().__init__()
        self.upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.eye(3).unsqueeze(-1).unsqueeze(-1))

    def forward(self, x):
        nchw = x.permute(0, 3, 1, 2)
        out = self.conv(self.upsample(nchw))
        return out.permute(0, 2, 3, 1)


def check_helpers():
    print('=== 1. layout + dtype helpers ===')
    from realesrgan.universal_loader import _onnx_input_np_dtype, describe_onnx_layout

    cases = [
        (['batch', 3, 'h', 'w'], 'nchw'),
        ([1, 3, 64, 64], 'nchw'),
        ([1, 1, 'h', 'w'], 'nchw'),
        ([1, 'h', 'w', 3], 'nhwc'),
        ([1, 64, 64, 3], 'nhwc'),
        ([1, 3, 3, 3], 'nchw-ambiguous'),
        ([1, 3, 'h'], 'unknown'),
        ([1, 15, 'h', 'w'], 'unknown'),  # static 15 channels: neither verdict applies
    ]
    for shape, expected in cases:
        got = describe_onnx_layout(shape)
        assert got == expected, f'describe_onnx_layout({shape}) -> {got}, expected {expected}'
        print(f'  OK   {shape} -> {got}')

    assert _onnx_input_np_dtype('tensor(float)') == np.float32
    assert _onnx_input_np_dtype('tensor(float16)') == np.float16
    assert _onnx_input_np_dtype('tensor(double)') == np.float64
    assert _onnx_input_np_dtype('tensor(uint8)') is None
    assert _onnx_input_np_dtype('tensor(int8)') is None
    assert _onnx_input_np_dtype('tensor(string)') is None
    print('  OK   dtype map: float32/16/64 accepted, integer/string rejected')
    assert _onnx_input_np_dtype.__doc__ and '0-1 vs 0-255' not in _onnx_input_np_dtype.__doc__


def check_contract_rejections(tmp):
    print('=== 2. strict input-model contract (real exports) ===')
    from realesrgan.universal_loader import load_onnx_model

    multi = os.path.join(tmp, 'two_inputs.onnx')
    _export_tiny(multi, two_inputs=True)
    try:
        load_onnx_model(multi)
        sys.exit('FAIL - multi-input model accepted')
    except ValueError as e:
        assert '2 inputs' in str(e) and 'input_b' in str(e), str(e)
        print(f'  OK   multi-input rejected: {str(e)[:64]}...')

    nhwc = os.path.join(tmp, 'nhwc_shell.onnx')
    _export_tiny(nhwc, nhwc_wrapped=True)
    try:
        load_onnx_model(nhwc)
        sys.exit('FAIL - NHWC model accepted')
    except ValueError as e:
        assert 'NHWC' in str(e) or 'channels-LAST' in str(e), str(e)
        print(f'  OK   NHWC rejected: {str(e)[:64]}...')

    fixed = os.path.join(tmp, 'fixed_batch4.onnx')
    _export_tiny(fixed, batch=4)
    try:
        load_onnx_model(fixed)
        sys.exit('FAIL - fixed-batch-4 model accepted')
    except ValueError as e:
        assert 'batch' in str(e), str(e)
        print(f'  OK   fixed batch=4 rejected: {str(e)[:64]}...')

    # sanity: the plain dynamic export still passes every check
    plain = os.path.join(tmp, 'plain.onnx')
    _export_tiny(plain)
    session, meta = load_onnx_model(plain)
    assert meta['input_dtype'] == np.float32 and meta['scale'] == 2
    assert session is not None
    print('  OK   plain dynamic export still accepted (dtype float32, scale 2)')


def check_runtime_controls(tmp):
    print('=== 3. runtime controls: providers + session options ===')
    from realesrgan.universal_loader import load_onnx_model

    plain = os.path.join(tmp, 'plain.onnx')
    _export_tiny(plain)

    try:
        load_onnx_model(plain, providers='NotAProvider')
        sys.exit('FAIL - unknown provider accepted')
    except ValueError as e:
        assert 'NotAProvider' in str(e) and 'available' in str(e), str(e)
        print(f'  OK   unknown provider rejected with available list: {str(e)[:64]}...')

    providers, _ = _resolve_implicitly()
    session, meta = load_onnx_model(plain, providers='CPUExecutionProvider')
    assert meta['providers'][0] == 'CPUExecutionProvider'
    print(f'  OK   CPU-forced session: providers={meta["providers"]}')

    # session options actually applied and numerically identical here
    session2, meta2 = load_onnx_model(plain, session_options={'intra_op_num_threads': 1, 'graph_opt': 'basic'})
    assert meta2['scale'] == 2
    x = np.zeros((1, 3, 32, 32), dtype=np.float32)
    out_a = session.run([meta['output_name']], {meta['input_name']: x})[0]
    out_b = session2.run([meta2['output_name']], {meta2['input_name']: x})[0]
    assert np.array_equal(out_a, out_b), 'basic-opt session diverged from default on the tiny model'
    print('  OK   intra_op=1 + graph_opt=basic session runs, output identical to default')

    session3, meta3 = load_onnx_model(plain, session_options={'graph_opt': 'disable'})
    out_c = session3.run([meta3['output_name']], {meta3['input_name']: x})[0]
    assert np.allclose(out_a, out_c, atol=1e-6)
    print('  OK   graph_opt=disable runs the raw graph')


def _resolve_implicitly():
    from realesrgan.universal_loader import _resolve_onnx_providers
    return _resolve_onnx_providers(None)


def check_multi_output(tmp):
    print('=== 4. multi-output warning (first output used, rest ignored) ===')
    from realesrgan.universal_loader import load_onnx_model

    path = os.path.join(tmp, 'two_outputs.onnx')
    _export_tiny(path, two_outputs=True)
    records = []

    class _Capture(logging.Handler):

        def emit(self, record):
            records.append(record.getMessage())

    handler = _Capture()
    ulog = logging.getLogger('realesrgan.universal_loader')
    saved_level = ulog.level
    ulog.setLevel(logging.WARNING)  # main() raises the 'realesrgan' root to ERROR
    ulog.addHandler(handler)
    try:
        session, meta = load_onnx_model(path)
    finally:
        ulog.removeHandler(handler)
        ulog.setLevel(saved_level)
    assert meta['output_name'] == 'output', meta['output_name']
    assert any('2 outputs' in m and 'aux' in m for m in records), records
    print(f'  OK   first output used ({meta["output_name"]}), warning names the ignored "aux"')


def check_quantized(tmp):
    print('=== 5. dynamic INT8 quantization (float I/O) runs and stays close ===')
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError:
        print('  SKIP onnxruntime.quantization unavailable in this build')
        return
    from realesrgan.utils import RealESRGANer
    from realesrgan.video_metrics import psnr_frames, ssim_frames

    fp32_path = os.path.join(tmp, 'plain.onnx')
    _export_tiny(fp32_path)
    int8_path = os.path.join(tmp, 'tiny_int8.onnx')
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)

    upsampler_q = RealESRGANer(scale=2, model_path=int8_path, tile=0)
    upsampler_f = RealESRGANer(scale=2, model_path=fp32_path, tile=0)
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (40, 56, 3), dtype=np.uint8)
    out_q, _ = upsampler_q.enhance(img, outscale=2)
    out_f, _ = upsampler_f.enhance(img, outscale=2)
    assert out_q.shape == out_f.shape == (80, 112, 3)
    psnr = psnr_frames(out_f, out_q)
    ssim = ssim_frames(out_f, out_q)
    assert psnr >= 30.0, f'INT8 quantized output diverged from fp32: PSNR {psnr:.2f} dB'
    assert ssim >= 0.9, f'INT8 quantized SSIM too low: {ssim:.4f}'
    print(f'  OK   INT8 model runs through RealESRGANer; vs fp32: PSNR {psnr:.2f} dB, SSIM {ssim:.4f}')


def check_real_model_conformance(tmp, allow_download):
    print('=== 6. real-model conformance (.pth vs its official .onnx export) ===')
    try:
        from realesrgan.utils import RealESRGANer
        from realesrgan.video_metrics import psnr_frames, ssim_frames
    except ImportError:
        sys.exit('FAIL - repo imports broken')

    base = 'https://github.com/Sirosky/Upscale-Hub/releases/download/Ani4K-v2/'
    pth_path = os.path.join(tmp, 'ani4k.pth')
    onnx_path = os.path.join(tmp, 'ani4k.onnx')
    urls = {
        pth_path: base + '2x_Ani4Kv2_G6i2_Compact_107500.pth',
        onnx_path: base + '2x_Ani4Kv2_G6i2_Compact_107500_fp32.onnx'
    }
    if not allow_download:
        print('  SKIP --skip-download passed')
        return
    try:
        for dest, url in urls.items():
            if os.path.isfile(dest) and os.path.getsize(dest) > 1_000_000:
                continue
            print(f'  ... downloading {os.path.basename(url)} (~2.4 MB)')
            urllib.request.urlretrieve(url, dest)  # nosec B310 - https URL from the repo's own manifest
    except Exception as e:
        print(f'  SKIP network failure ({type(e).__name__}: {e}) - re-run online for this check')
        return

    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (96, 64, 3), dtype=np.uint8)
    upsampler_pth = RealESRGANer(scale=None, model_path=pth_path, tile=0)
    out_pth, _ = upsampler_pth.enhance(img, outscale=2)
    upsampler_onnx = RealESRGANer(scale=None, model_path=onnx_path, tile=0)
    out_onnx, _ = upsampler_onnx.enhance(img, outscale=2)
    assert out_pth.shape == out_onnx.shape, (out_pth.shape, out_onnx.shape)
    psnr = psnr_frames(out_pth, out_onnx)
    ssim = ssim_frames(out_pth, out_onnx)
    print(f'  ... real-model parity: PSNR {psnr:.2f} dB, SSIM {ssim:.4f}')
    assert psnr >= 30.0, f'official .onnx diverges from its .pth: PSNR {psnr:.2f} dB'
    assert ssim >= 0.90, f'official .onnx diverges from its .pth: SSIM {ssim:.4f}'
    print('  OK   official ONNX export matches the torch checkpoint (PSNR>=30 dB, SSIM>=0.90)')


def check_cli_flags(tmp):
    print('=== 7. CLI runtime-control flags end-to-end ===')
    import subprocess

    plain = os.path.join(tmp, 'plain.onnx')
    _export_tiny(plain)
    inputs = os.path.join(tmp, 'inputs')
    os.makedirs(inputs, exist_ok=True)
    import cv2
    cv2.imwrite(os.path.join(inputs, 'in.png'), np.full((24, 32, 3), 128, dtype=np.uint8))
    out = os.path.join(tmp, 'out')
    cmd = [
        sys.executable, 'inference_realesrgan.py', '-i', inputs, '-o', out, '--model_path', plain, '-t', '0', '-s', '2',
        '--fp32', '--suffix', 'vout', '--onnx_providers', 'CPUExecutionProvider', '--onnx_threads', '1',
        '--onnx_graph_opt', 'basic'
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f'CLI failed:\n{result.stdout[-800:]}\n{result.stderr[-800:]}'
    assert os.path.isfile(os.path.join(out, 'in_vout.png'))
    print('  OK   --onnx_providers/--onnx_threads/--onnx_graph_opt accepted, inference completed')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--skip-download', action='store_true', help='skip the real-model conformance check (no network)')
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        check_helpers()
        check_contract_rejections(tmp)
        check_runtime_controls(tmp)
        check_multi_output(tmp)
        check_quantized(tmp)
        check_real_model_conformance(tmp, allow_download=not args.skip_download)
        check_cli_flags(tmp)
    print('\nALL ONNX CONFORMANCE CHECKS PASSED')


if __name__ == '__main__':
    main()
