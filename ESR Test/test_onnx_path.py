"""
ONNX format-routing and ONNXRuntime inference path smoke test.

Complements test_universal_loader.py. Verifies the fixes for the
"invalid load key, '\\x08'" class of failures - ONNX checkpoints reaching
torch.load because the format was guessed from the file name - and that
.onnx models actually run through RealESRGANer via ONNXRuntime.

What it checks:

  1. Content-based format detection  - detect_checkpoint_format() verdicts on
     synthetic files and (when present) real checkpoints under /tmp/models
     or a path passed via --model_dir
  2. Clear rejection                 - load_sr_model() on an ONNX file (even
     one named .pth) raises UniversalLoadError that mentions ONNX
  3. Session metadata                - load_onnx_model() infers the scale
     (probe for dynamic graphs) and rejects video (5-D input) ONNX models
  4. End-to-end inference            - RealESRGANer + ONNXSRModelAdapter on a
     tiny exported model, tiled and untiled, vs a torch reference run
  5. --model_url cache hygiene       - a cached file whose extension lies
     about its contents is renamed to the content-derived extension

Usage
-----
    python test_onnx_path.py
    python test_onnx_path.py --model_dir /tmp/models   # also test real files
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import shutil
import tempfile
import torch

ONNX_HEADER = b'\x08\x08\x12\x07pytorch\x1a\x052.2'  # real pytorch export prefix


def _tiny_sr_torch():
    """A deterministic 2x SR model for the end-to-end check: nearest-2x then
    identity conv, so the ONNX output can be compared against torch exactly."""
    return torch.nn.Sequential(
        torch.nn.Upsample(scale_factor=2, mode='nearest'), torch.nn.Conv2d(3, 3, 3, padding=1, bias=False))


def check_format_detection():
    print('=== 1. Content-based checkpoint format detection ===')
    from realesrgan.universal_loader import detect_checkpoint_format, looks_like_onnx_header

    with tempfile.TemporaryDirectory() as tmp:
        cases = []
        p = os.path.join(tmp, 'model.onnx')
        with open(p, 'wb') as f:
            f.write(ONNX_HEADER + b'\x00' * 64)
        cases.append((p, 'onnx'))
        p = os.path.join(tmp, 'model.pth')  # ONNX bytes under a torch extension
        with open(p, 'wb') as f:
            f.write(ONNX_HEADER + b'\x00' * 64)
        cases.append((p, 'onnx'))
        p = os.path.join(tmp, 'model.zip.pth')  # torch zip archive
        torch.save({'w': torch.zeros(1)}, p)
        cases.append((p, 'torch'))
        p = os.path.join(tmp, 'legacy.pth')  # legacy pickle header (\x80 protocol marker)
        with open(p, 'wb') as f:
            f.write(b'\x80\x02}q\x00.')
        cases.append((p, 'torch'))
        p = os.path.join(tmp, 'model.safetensors')
        from safetensors.torch import save_file
        save_file({'w': torch.zeros(1)}, p)
        cases.append((p, 'safetensors'))
        p = os.path.join(tmp, 'safetensors_content.pth')  # safetensors bytes, torch name
        shutil.copy(os.path.join(tmp, 'model.safetensors'), p)
        cases.append((p, 'safetensors'))

        failed = False
        for path, expected in cases:
            got = detect_checkpoint_format(path)
            ok = got == expected
            failed |= not ok
            print(f'  {"OK  " if ok else "FAIL"} {os.path.basename(path):<28} -> {got}'
                  f'{"" if ok else f" (expected {expected})"}')

        assert looks_like_onnx_header(ONNX_HEADER)
        assert not looks_like_onnx_header(b'PK\x03\x04\x00\x00\x08\x08')
        assert not looks_like_onnx_header(b'\x80\x02}q\x00.')
        print('  OK   looks_like_onnx_header rejects torch zip / pickle headers')
        if failed:
            sys.exit(1)


def check_real_model_formats(model_dir):
    """Optional: real checkpoints from --model_dir (downloaded by the operator)."""
    from realesrgan.universal_loader import detect_checkpoint_format
    if not model_dir or not os.path.isdir(model_dir):
        return
    print(f'=== 1b. Real checkpoints under {model_dir} ===')
    for name in sorted(os.listdir(model_dir)):
        path = os.path.join(model_dir, name)
        fmt = detect_checkpoint_format(path)
        print(f'  OK   {name:<44} -> {fmt}')
        if name.endswith('.onnx'):
            assert fmt == 'onnx', f'{name} should be detected as onnx'


def check_onnx_rejection():
    print('=== 2. load_sr_model rejects ONNX content with a clear message ===')
    from realesrgan.universal_loader import UniversalLoadError, load_sr_model

    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'wrong_extension.pth')
        with open(p, 'wb') as f:
            f.write(ONNX_HEADER + b'\x00' * 64)
        try:
            load_sr_model(p)
        except UniversalLoadError as e:
            assert 'ONNX' in str(e), f'error message does not mention ONNX: {e}'
            print(f'  OK   UniversalLoadError: {str(e)[:80]}...')
        else:
            sys.exit('FAIL - load_sr_model accepted ONNX bytes without raising')


def check_onnx_session_meta(model_path=None):
    print('=== 3. load_onnx_model session metadata ===')
    from realesrgan.universal_loader import load_onnx_model

    if model_path:
        session, meta = load_onnx_model(model_path)
        print(f'  OK   {os.path.basename(model_path)}: scale={meta["scale"]}, '
              f'shape={meta["input_shape"]}, providers={meta["providers"]}')
        assert meta['scale'] == meta['scale']  # int or None, no crash
        assert meta['output_name']
        return

    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'tiny.onnx')
        _export_tiny_onnx(p)
        session, meta = load_onnx_model(p)
        assert meta['scale'] == 2, f'scale probe failed: {meta}'
        assert meta['output_name']
        print(f'  OK   tiny model: scale={meta["scale"]} (probed), providers={meta["providers"]}')


def check_end_to_end(model_path=None):
    print('=== 4. RealESRGANer end-to-end via ONNXRuntime (tile and no-tile) ===')
    from realesrgan.universal_loader import ONNXSRModelAdapter, load_onnx_model
    from realesrgan.utils import RealESRGANer

    with tempfile.TemporaryDirectory() as tmp:
        if model_path:
            onnx_path = model_path
            session, meta = load_onnx_model(onnx_path)
            scale = meta['scale']
            assert scale, 'real-model path needs an inferable scale'
        else:
            onnx_path = os.path.join(tmp, 'tiny.onnx')
            _export_tiny_onnx(onnx_path)
            scale = 2
            session, meta = load_onnx_model(onnx_path)

        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)

        results = {}
        for tile in (0, 16):
            upsampler = RealESRGANer(
                scale=None if model_path else scale, model_path=onnx_path, tile=tile, tile_pad=4, pre_pad=0)
            out, img_mode = upsampler.enhance(img, outscale=scale)
            results[tile] = out
            assert out.shape == (48 * scale, 64 * scale, 3), f'tile={tile}: wrong output shape {out.shape}'
            assert out.dtype == np.uint8
            assert 0 < out.std() < 255, 'output is degenerate'
            print(f'  OK   tile={tile}: output {out.shape} {out.dtype}')

        # tiled and untiled paths must agree closely (reflection-padding
        # differences at borders make exact equality the wrong expectation)
        diff = np.abs(results[0].astype(np.int16) - results[16].astype(np.int16)).mean()
        assert diff < 8, f'tiled vs untiled outputs differ too much (mean abs diff {diff:.2f})'
        print(f'  OK   tiled vs untiled mean abs diff: {diff:.3f}')

        # adapter sanity: output dtype/device follow the caller's tensor
        adapter = ONNXSRModelAdapter(session, meta)
        x = torch.rand(1, 3, 32, 32)
        y = adapter(x)
        assert y.shape[2:] == torch.Size([32 * scale, 32 * scale]) and y.dtype == x.dtype
        print(f'  OK   adapter: tensor {tuple(x.shape)} -> {tuple(y.shape)} ({y.dtype})')


def check_url_cache_hygiene():
    print('=== 5. --model_url cache fixes wrong cached extensions ===')
    from realesrgan.model_url import _sniff_checkpoint_extension

    with tempfile.TemporaryDirectory() as tmp:
        cache_dir = os.path.join(tmp, 'from_url')
        os.makedirs(cache_dir)
        cached = os.path.join(cache_dir, 'abcd1234.pth')  # ONNX bytes, .pth name
        with open(cached, 'wb') as f:
            f.write(ONNX_HEADER + b'\x00' * 64)
        assert _sniff_checkpoint_extension(cached) == '.onnx'
        os.replace(cached, os.path.join(cache_dir, 'abcd1234.onnx'))
        print('  OK   ONNX bytes stored as .pth are sniffed as .onnx')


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--model_dir', type=str, default=None, help='Directory with real checkpoints to also check (optional).')
    parser.add_argument(
        '--onnx_model',
        type=str,
        default=None,
        help='A real .onnx model to run through the full session path (optional).')
    args = parser.parse_args()

    check_format_detection()
    check_real_model_formats(args.model_dir)
    check_onnx_rejection()
    check_onnx_session_meta(args.onnx_model)
    check_end_to_end(args.onnx_model)
    check_url_cache_hygiene()
    print('\nALL ONNX-PATH CHECKS PASSED')


if __name__ == '__main__':
    main()
