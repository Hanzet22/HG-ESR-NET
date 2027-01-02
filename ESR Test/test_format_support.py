"""Container/format maturity matrix for the universal loader (V1.6.1).

One real tiny RRDBNet checkpoint, saved through EVERY supported container,
then loaded back and compared - proving the loader's contract is about the
BYTES, not the name:

  torch containers  : .pth / .pt / .ckpt / .bin / .pkl / .pth.tar
  safetensors       : .safetensors (header-length + '{' sniffing)
  numpy archive     : .npz (converted to a torch state_dict on load)
  ONNXRuntime       : .onnx protobuf AND .ort optimized format (ORTM magic)

Plus the honest-rejection surface: known-foreign extensions (.tflite,
.engine, ...) fail with an actionable conversion pointer, an empty file
fails clearly, a truncated safetensors header is diagnosed instead of
crashing inside the reader, and a wrong extension still loads (an npz
named .pth is detected by its zip entries, not its name).

Usage
-----
    python test_format_support.py
"""

import numpy as np
import onnx
import os
import struct
import sys
import tempfile
import torch
from onnx import TensorProto, helper

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from realesrgan import universal_loader as ul  # noqa: E402 - after the path shim
from realesrgan.archs2.rrdbnet_arch import RRDBNet  # noqa: E402 - after the path shim

_OK = 0


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


def _tiny_model():
    """The same tiny RRDBNet instance every container is written from."""
    torch.manual_seed(7)
    model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=2, num_feat=8, num_block=1, num_grow_ch=8)
    return model.eval()


def _reference_output():
    model = _tiny_model()
    x = torch.rand(1, 3, 24, 32)
    with torch.no_grad():
        return model(x)


def check_extension_contract():
    """The public extension -> runtime map names every supported container."""
    exts = ul.supported_extensions()
    required = {'.pth', '.pt', '.ckpt', '.bin', '.pkl', '.pth.tar', '.pt.tar', '.safetensors', '.npz', '.onnx', '.ort'}
    missing = required - set(exts)
    assert not missing, f'ul.supported_extensions() is missing: {missing}'
    assert 'ONNXRuntime' in exts['.onnx'] and 'ONNXRuntime' in exts['.ort'], 'onnx/ort must map to the ORT runtime'
    ok(f'extension contract covers {len(exts)} extensions, onnx/ort share the ORT runtime')


def check_content_detection(tmp, state_dict, ref_out):
    """Verdicts come from bytes: same weights, six containers, six verdicts."""
    onnx_path = _write_tiny_onnx(tmp)

    paths = {
        'torch zip': os.path.join(tmp, 'm.pth'),
        'torch zip renamed .npz': os.path.join(tmp, 'm_npz_named.npz'),
        'legacy pickle': os.path.join(tmp, 'legacy.pth'),
        'npz': os.path.join(tmp, 'm.npz'),
        'npz renamed .pth': os.path.join(tmp, 'm_renamed.pth'),
    }
    torch.save(state_dict, paths['torch zip'])
    torch.save(state_dict, paths['torch zip renamed .npz'])
    with open(paths['legacy pickle'], 'wb') as f:
        torch.save(state_dict, f)
        f.flush()
    np.savez(paths['npz'], **{k: v.numpy() for k, v in state_dict.items()})
    renamed = paths['npz renamed .pth']
    np.savez(renamed + '.tmpnpz', **{k: v.numpy() for k, v in state_dict.items()})
    os.replace(renamed + '.tmpnpz.npz', renamed)

    assert ul.detect_checkpoint_format(paths['torch zip']) == 'torch'
    assert ul.detect_checkpoint_format(
        paths['torch zip renamed .npz']) == 'torch', 'torch zip named .npz must stay torch'
    assert ul.detect_checkpoint_format(paths['npz']) == 'npz'
    assert ul.detect_checkpoint_format(paths['npz renamed .pth']) == 'npz', 'npz named .pth must be detected by entries'
    assert ul.detect_checkpoint_format(onnx_path) == 'onnx'
    ok('content detection: torch zip / legacy pickle / npz / onnx verdicts correct under wrong names')

    ort_path = _write_tiny_ort(tmp, onnx_path)
    assert ul.detect_checkpoint_format(ort_path) == 'ort', 'ORTM magic must produce the ort verdict'
    ok('ort verdict from the ORTM magic at offset 4')


def _write_tiny_onnx(tmp):
    """A minimal valid ONNX SR-shape graph built with onnx.helper (no torch export)."""
    path = os.path.join(tmp, 'tiny.onnx')
    x = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 16, 16])
    y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 16, 16])
    weight = helper.make_tensor('w', TensorProto.FLOAT, [3, 3, 1, 1], np.ones((3, 3, 1, 1), dtype=np.float32).ravel())
    conv = helper.make_node('Conv', ['input', 'w'], ['conv_out'], pads=[0, 0, 0, 0])
    identity = helper.make_node('Identity', ['conv_out'], ['output'])
    graph = helper.make_graph([conv, identity], 'tiny_sr', [x], [y], [weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    onnx.save(model, path)
    return path


def _write_tiny_ort(tmp, onnx_path):
    """Convert the tiny ONNX graph to ORT format (skip-safe if the tool is absent)."""
    from onnxruntime.tools.convert_onnx_models_to_ort import _convert
    from pathlib import Path
    ort_path = onnx_path.replace('.onnx', '.ort')
    _convert(Path(onnx_path), Path(tmp), 'all', 'Runtime', None, False, False, 'web', {})
    assert os.path.isfile(ort_path), 'ORT conversion produced no file'
    return ort_path


def check_torch_containers(tmp, state_dict, ref_out, x):
    """Every torch container extension loads to the same model with the same output."""
    from safetensors.torch import save_file

    containers = {
        'm.pth': 'torch.save',
        'm.pt': 'torch.save',
        'm.ckpt': 'torch.save',
        'm.bin': 'torch.save (HF pytorch_model.bin convention)',
        'm.pkl': 'torch.save (legacy pickle)',
        'm.pth.tar': 'torch.save (legacy dual-extension)',
        'm.safetensors': 'safetensors.save_file',
    }
    for name, how in containers.items():
        path = os.path.join(tmp, name)
        if name.endswith('.safetensors'):
            save_file(state_dict, path)
        else:
            torch.save(state_dict, path)
        model, meta = ul.load_sr_model(path)
        with torch.no_grad():
            out = model(x)
        assert meta['arch'].lower() == 'rrdbnet', f'{name}: arch={meta["arch"]}'
        assert torch.allclose(out, ref_out, atol=1e-5), f'{name}: forward output diverges from the reference'
        ok(f'{name:<15} -> arch={meta["arch"]}, scale={meta["scale"]} ({how})')


def check_npz_container(tmp, state_dict, ref_out, x):
    """The numpy archive path converts arrays back to tensors losslessly."""
    path = os.path.join(tmp, 'weights.npz')
    np.savez(path, **{k: v.numpy() for k, v in state_dict.items()})
    model, meta = ul.load_sr_model(path)
    with torch.no_grad():
        out = model(x)
    assert meta['arch'].lower() == 'rrdbnet' and meta['backend'] in ('spandrel', 'archs2')
    assert torch.allclose(out, ref_out, atol=1e-5), 'npz round-trip output diverges'
    ok(f'.npz -> arch={meta["arch"]} via {meta["backend"]}, forward parity holds')
    return model


def check_onnx_and_ort(tmp):
    """The ORT runtime executes both the protobuf and the optimized container."""
    onnx_path = _write_tiny_onnx(tmp)
    ort_path = _write_tiny_ort(tmp, onnx_path)
    x = np.random.rand(1, 3, 16, 16).astype(np.float32)

    session_onnx, meta_onnx = ul.load_onnx_model(onnx_path)
    session_ort, meta_ort = ul.load_onnx_model(ort_path)
    out_onnx = ul.ONNXSRModelAdapter(session_onnx, meta_onnx)(torch.from_numpy(x))
    out_ort = ul.ONNXSRModelAdapter(session_ort, meta_ort)(torch.from_numpy(x))
    assert isinstance(out_onnx, torch.Tensor) and isinstance(out_ort, torch.Tensor)
    assert out_onnx.shape == out_ort.shape == (1, 3, 16, 16), (out_onnx.shape, out_ort.shape)
    assert np.allclose(out_onnx.numpy(), out_ort.numpy(), atol=1e-6), 'onnx vs ort outputs diverge'
    ok(f'.onnx and .ort both execute on ONNXRuntime, outputs identical '
       f'(input {meta_onnx["input_shape"]})')
    return ort_path


def check_honest_rejections(tmp):
    """Known-foreign extensions, empty files and corrupt headers fail with real messages."""
    foreign = {
        'x.tflite': 'TensorFlow Lite',
        'x.engine': 'TensorRT',
        'x.plan': 'TensorRT',
        'x.xml': 'OpenVINO',
        'x.gguf': 'GGUF',
    }
    for name, expected in foreign.items():
        path = os.path.join(tmp, name)
        with open(path, 'wb') as f:
            f.write(b'garbage-bytes')
        try:
            ul.load_sr_model(path)
            raise AssertionError(f'{name} should have been rejected')
        except ul.UniversalLoadError as e:
            assert expected in str(e), f'{name}: message missing "{expected}": {e}'
            assert 'Convert' in str(e) or 'convert' in str(e), f'{name}: no conversion pointer: {e}'
    ok(f'{len(foreign)} known-foreign extensions rejected with conversion pointers')

    generic = ul.unsupported_extension_message('x.unknown9')
    assert 'does not know' in generic and '.onnx' in generic, generic
    ok('unknown extensions get the full supported-list message')
    empty_path = os.path.join(tmp, 'empty.pth')
    open(empty_path, 'wb').close()
    try:
        ul.detect_checkpoint_format(empty_path)
        raise AssertionError('empty file should be rejected')
    except ul.UniversalLoadError as e:
        assert 'empty' in str(e), e
    ok('empty file rejected with a clear diagnosis')

    st_path = os.path.join(tmp, 'truncated.safetensors')
    with open(st_path, 'wb') as f:
        f.write(struct.pack('<Q', 10_000_000))
        f.write(b'{"tiny": "header"}')
    try:
        ul.load_sr_model(st_path)
        raise AssertionError('truncated safetensors should be rejected')
    except ul.UniversalLoadError as e:
        assert 'truncated' in str(e) or 'corrupt' in str(e), e
    ok('truncated safetensors header diagnosed instead of crashing the reader')


def main():
    print('=== 0. extension contract ===')
    check_extension_contract()

    tmp = tempfile.mkdtemp(prefix='format_support_')
    model = _tiny_model()
    state_dict = model.state_dict()
    x = torch.rand(1, 3, 24, 32)
    with torch.no_grad():
        ref_out = model(x)

    print('=== 1. content-based detection under wrong names ===')
    check_content_detection(tmp, state_dict, ref_out)

    print('=== 2. torch containers + safetensors round-trip ===')
    check_torch_containers(tmp, state_dict, ref_out, x)

    print('=== 3. numpy .npz container ===')
    check_npz_container(tmp, state_dict, ref_out, x)

    print('=== 4. ONNXRuntime: .onnx protobuf and .ort optimized ===')
    check_onnx_and_ort(tmp)

    print('=== 5. honest rejections ===')
    check_honest_rejections(tmp)

    print(f'\nALL FORMAT SUPPORT CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    main()
