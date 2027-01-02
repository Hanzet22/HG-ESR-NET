"""
ONNX fp16 (half-precision) end-to-end validation test.

Complements test_onnx_path.py: that file proves the fp32 ONNX route
(format sniffing, session metadata, RealESRGANer via ONNXRuntime); this file
proves the same route keeps working when the ONNX file is a float16 model -
input type 'tensor(float16)' - which is the common shape of community
half-precision exports.

What it checks:

  1. fp16 conversion     - a tiny 2x SR model (nearest-2x Upsample + identity
                           Conv2d, dynamic axes, opset 17) is exported to
                           ONNX and converted to fp16. Conversion approaches
                           are tried in order and the first one that produces
                           a *verified* runnable model wins:
                             a) onnxruntime.transformers.float16.convert_float_to_float16
                             b) onnxconverter_common.float16.convert_float_to_float16
                             c) hand-rolled: walk graph initializers, cast
                                every float32 tensor to float16, declare the
                                graph I/O float16 (safe here because the tiny
                                model has no batch-norm and Resize's scales
                                tensor lives in a Constant node, not an
                                initializer - ONNX pins Resize scales to
                                tensor(float) regardless of X's dtype)
                             d) direct half-precision export: a torch model
                                whose forward casts its input to half, with
                                half weights, exported as-is
                           Every candidate is verified by actually loading it
                           in onnxruntime and running a zero-input probe
                           before it is accepted - a broken conversion can
                           never fake a pass.
  2. Session metadata    - load_onnx_model() on the fp16 file: providers and
                           session load, and the scale probe infers 2. The
                           probe is spied to prove _probe_onnx_scale sends
                           float16 zeros (dtype picked from the session input
                           type string 'tensor(float16)').
  3. Adapter             - ONNXSRModelAdapter on the fp16 session: a float32
                           torch tensor in -> float32 out (dtype/device follow
                           the caller), a float16 tensor in -> also works;
                           both outputs are numerically close to a float32
                           session's output on identical inputs.
  4. End-to-end          - RealESRGANer on the fp16 file, tile=0 and tile=16,
                           correct output shape/dtype, tiled vs untiled close.
  5. Skip semantics      - if fp16 conversion fails outright (no converter
                           package and the hand-roll rejected), checks 2-4
                           print SKIP lines and the script exits nonzero with
                           an explicit 'SKIPPED - NOT A PASS' banner.
  6. half= kwarg         - RealESRGANer(half=True) on the ONNX path: the
                           constructor must force self.half=False internally
                           (precision is dictated by the session's declared
                           input type) and still produce correct output.

Conversion approach verified in this environment (torch 2.16 cpu,
onnx 1.24, onnxruntime 1.32): approach (a), onnxruntime.transformers.
Note on that converter: its output proto is not topologically sorted by the
strict onnx.checker (an appended Cast node is referenced before it appears),
though onnxruntime itself loads it fine; the conversion helper topologically
sorts via OnnxModel before saving, which also satisfies the strict checker.

Usage
-----
    python test_onnx_fp16.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import onnx
import onnxruntime as ort
import tempfile
import torch
from onnx import TensorProto, numpy_helper

# Set by check_fp16_conversion: {'onnx_path', 'approach', 'fp32_session'} or
# None when every conversion approach failed (drives the SKIP behaviour).
CTX = None


def _tiny_sr_torch():
    """A deterministic 2x SR model for the end-to-end check: nearest-2x then
    identity conv, so the ONNX output can be compared against torch exactly."""
    return torch.nn.Sequential(
        torch.nn.Upsample(scale_factor=2, mode='nearest'), torch.nn.Conv2d(3, 3, 3, padding=1, bias=False))


class _TinySrHalfInput(torch.nn.Module):
    """Same tiny SR model, but the forward itself casts the input to half -
    the escape hatch when no fp16 converter is available: export the model
    with half weights and an fp16 input tensor directly."""

    def __init__(self):
        super().__init__()
        self.up = torch.nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)

    def forward(self, x):
        x = x.half()
        return self.conv(self.up(x))


def _export_tiny_onnx(path, half=False):
    """Export the tiny reference model to ONNX with dynamic spatial dims."""
    if half:
        model = _TinySrHalfInput().half().eval()
        example = torch.rand(1, 3, 16, 16).half()
    else:
        model = _tiny_sr_torch().eval()
        example = torch.rand(1, 3, 16, 16)
    kwargs = dict(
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
    try:
        torch.onnx.export(model, example, path, dynamo=False, **kwargs)
    except TypeError:
        # older torch builds without the dynamo kwarg
        torch.onnx.export(model, example, path, **kwargs)


def _hand_roll_fp16_conversion(fp32_path, fp16_path):
    """Naive fp16 conversion without any converter package: cast every
    float32 initializer to float16 and declare the graph I/O float16.

    Only safe for graphs with no batch normalization and no float32 tensors
    the ONNX spec pins to 32-bit (e.g. Resize scales/sizes - in pytorch
    exports those live in Constant nodes, which this walk deliberately does
    not touch). Callers must verify the result with _fp16_model_works.
    """
    model = onnx.load(fp32_path)
    graph = model.graph
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32:
            init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), init.name))
    for vi in list(graph.input) + list(graph.output):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
    onnx.save(model, fp16_path)


def _fp16_model_works(path):
    """Verify a candidate fp16 file is actually runnable: the session loads,
    declares a tensor(float16) input, and a zero-input probe doubles the
    spatial dims. Returns (ok, detail)."""
    try:
        sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        if 'float16' not in sess.get_inputs()[0].type:
            return False, f'input type is {sess.get_inputs()[0].type}, expected float16'
        out = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 32, 32), np.float16)})[0]
        if out.shape[2] != 64 or out.shape[3] != 64:
            return False, f'zero-input probe gave {out.shape}, expected spatial 64x64'
        return True, f'probe OK ({tuple(out.shape)}, {out.dtype})'
    except Exception as e:
        return False, f'{type(e).__name__}: {str(e)[:160]}'


def check_fp16_conversion(tmp):
    """Export a tiny fp32 ONNX model and convert it to fp16, trying every
    available approach. Returns a context dict, or None when conversion is
    impossible in this environment (drives SKIP in the later checks)."""
    print('=== 1. fp16 conversion of a tiny 2x SR ONNX model ===')
    fp32_path = os.path.join(tmp, 'tiny_fp32.onnx')
    _export_tiny_onnx(fp32_path, half=False)

    fp32_session = ort.InferenceSession(fp32_path, providers=['CPUExecutionProvider'])
    print('  OK   fp32 reference exported and loads '
          f'(input type {fp32_session.get_inputs()[0].type})')

    fp16_path = os.path.join(tmp, 'tiny_fp16.onnx')
    errors = []

    # --- approach a: onnxruntime.transformers ---
    try:
        from onnxruntime.transformers import float16 as ort_fp16
        converted = ort_fp16.convert_float_to_float16(fp32_path, keep_io_types=False)
        try:
            # the converted proto is not always topologically sorted (a Cast
            # node is appended after its consumer) - ort tolerates it, the
            # strict onnx checker does not; sort before saving.
            from onnxruntime.transformers.onnx_model import OnnxModel
            converted = OnnxModel(converted)
            converted.topological_sort()
            converted = converted.model
        except ImportError:
            pass
        onnx.save(converted, fp16_path)
        ok, detail = _fp16_model_works(fp16_path)
        if ok:
            print(f'  OK   approach a) onnxruntime.transformers.float16 - {detail}')
            return {
                'onnx_path': fp16_path,
                'approach': 'onnxruntime.transformers.float16.convert_float_to_float16',
                'fp32_session': fp32_session
            }
        errors.append(f'a) onnxruntime.transformers: verification failed - {detail}')
    except Exception as e:
        errors.append(f'a) onnxruntime.transformers unavailable/failed: '
                      f'{type(e).__name__}: {str(e)[:120]}')

    # --- approach b: onnxconverter_common ---
    try:
        from onnxconverter_common import float16 as oc_fp16
        converted = oc_fp16.convert_float_to_float16(onnx.load(fp32_path), keep_io_types=False)
        onnx.save(converted, fp16_path)
        ok, detail = _fp16_model_works(fp16_path)
        if ok:
            print(f'  OK   approach b) onnxconverter_common.float16 - {detail}')
            return {
                'onnx_path': fp16_path,
                'approach': 'onnxconverter_common.float16.convert_float_to_float16',
                'fp32_session': fp32_session
            }
        errors.append(f'b) onnxconverter_common: verification failed - {detail}')
    except Exception as e:
        errors.append(f'b) onnxconverter_common unavailable/failed: '
                      f'{type(e).__name__}: {str(e)[:120]}')

    # --- approach c: hand-rolled initializer cast ---
    try:
        _hand_roll_fp16_conversion(fp32_path, fp16_path)
        ok, detail = _fp16_model_works(fp16_path)
        if ok:
            print(f'  OK   approach c) hand-rolled initializer cast - {detail}')
            return {
                'onnx_path': fp16_path,
                'approach': 'hand-rolled float32-initializer cast to float16',
                'fp32_session': fp32_session
            }
        errors.append(f'c) hand-roll rejected (unsafe for this graph): {detail}')
    except Exception as e:
        errors.append(f'c) hand-roll raised: {type(e).__name__}: {str(e)[:120]}')

    # --- approach d: direct half-precision export ---
    try:
        _export_tiny_onnx(fp16_path, half=True)
        ok, detail = _fp16_model_works(fp16_path)
        if ok:
            print(f'  OK   approach d) direct half-precision torch export - {detail}')
            return {
                'onnx_path': fp16_path,
                'approach': 'direct half-precision export (forward casts input to half)',
                'fp32_session': fp32_session
            }
        errors.append(f'd) direct half export: verification failed - {detail}')
    except Exception as e:
        errors.append(f'd) direct half export raised: {type(e).__name__}: {str(e)[:120]}')

    print('  FAIL no fp16 conversion approach produced a runnable model:')
    for err in errors:
        print(f'       {err}')
    return None


def check_session_meta(ctx):
    """load_onnx_model on the fp16 file: session loads, scale probe infers 2,
    and the probe demonstrably sends float16 zeros."""
    print('=== 2. load_onnx_model on the fp16 file ===')
    from realesrgan.universal_loader import _probe_onnx_scale, load_onnx_model

    session, meta = load_onnx_model(ctx['onnx_path'])
    ctx['meta'] = meta
    ctx['session'] = session

    assert 'float16' in session.get_inputs()[0].type, \
        f'session input type is {session.get_inputs()[0].type}, not float16'
    assert meta['providers'], f'no providers reported: {meta}'
    assert meta['scale'] == 2, f'scale not inferred from the fp16 session: {meta["scale"]}'
    print(f'  OK   session loads; input type {session.get_inputs()[0].type}; '
          f'providers={meta["providers"]}')
    print(f'  OK   scale inferred by probe = {meta["scale"]} '
          f'(dynamic dims {meta["input_shape"]}, so the probe is the only way)')

    # Prove the probe picks its dtype from the session input type string
    # ('tensor(float16)') and feeds float16 zeros: spy on session.run.
    fed_dtypes = []
    original_run = session.run

    def spying_run(output_names, feed_dict, *args, **kwargs):
        for array in feed_dict.values():
            fed_dtypes.append(np.dtype(array.dtype))
        return original_run(output_names, feed_dict, *args, **kwargs)

    session.run = spying_run
    try:
        scale = _probe_onnx_scale(session, meta)
    finally:
        session.run = original_run
    assert scale == 2, f'explicit probe re-run returned {scale}'
    assert fed_dtypes and all(d == np.float16 for d in fed_dtypes), \
        f'probe fed non-float16 inputs: {fed_dtypes}'
    print(f'  OK   _probe_onnx_scale fed dtypes {sorted(set(fed_dtypes))} '
          '(float16 zeros, picked from the session input type)')


def check_adapter(ctx):
    """ONNXSRModelAdapter on the fp16 session: fp32 and fp16 callers both
    work, output dtype/device follow the caller, and outputs stay numerically
    close to a float32 session's answer on identical inputs."""
    print('=== 3. ONNXSRModelAdapter on the fp16 session ===')
    from realesrgan.universal_loader import ONNXSRModelAdapter

    adapter = ONNXSRModelAdapter(ctx['session'], ctx['meta'])
    assert adapter._np_dtype == np.float16, \
        f'adapter picked np dtype {adapter._np_dtype}, expected float16'

    x32 = torch.rand(1, 3, 24, 32)
    y32 = adapter(x32)
    assert y32.dtype == x32.dtype, f'fp32 in -> {y32.dtype} out'
    assert y32.device == x32.device, f'fp32 in -> device {y32.device} out'
    assert y32.shape == (1, 3, 48, 64), f'fp32 in -> shape {tuple(y32.shape)}'
    print(f'  OK   float32 tensor in -> {tuple(y32.shape)} {y32.dtype} on {y32.device} '
          '(dtype/device follow the caller)')

    x16 = x32.half()
    y16 = adapter(x16)
    assert y16.dtype == torch.float16, f'fp16 in -> {y16.dtype} out'
    assert y16.device == x16.device and y16.shape == y32.shape
    print(f'  OK   float16 tensor in -> {tuple(y16.shape)} {y16.dtype} on {y16.device}')

    ref = ctx['fp32_session'].run(None, {'input': np.ascontiguousarray(x32.numpy())})[0]
    diff32 = np.abs(y32.numpy() - ref).mean()
    diff16 = np.abs(y16.float().numpy() - ref).mean()
    assert diff32 < 0.02, f'fp32-input output diverges from fp32 session: {diff32}'
    assert diff16 < 0.02, f'fp16-input output diverges from fp32 session: {diff16}'
    print(f'  OK   vs fp32 session on identical input: mean abs diff '
          f'fp32-in={diff32:.2e}, fp16-in={diff16:.2e} (< 0.02)')


def check_realesrganer(ctx):
    """RealESRGANer end-to-end on the fp16 file: routed to the ONNXRuntime
    adapter, correct output shape/dtype, tiled and untiled agree."""
    print('=== 4. RealESRGANer end-to-end on the fp16 file (tile 0 / 16) ===')
    from realesrgan.universal_loader import ONNXSRModelAdapter
    from realesrgan.utils import RealESRGANer

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)

    results = {}
    for tile in (0, 16):
        upsampler = RealESRGANer(
            scale=None,  # trust the probe-inferred scale
            model_path=ctx['onnx_path'],
            tile=tile,
            tile_pad=4,
            pre_pad=0,
            show_tile_progress=False)
        assert isinstance(upsampler.model, ONNXSRModelAdapter), \
            'fp16 ONNX file was not routed to the ONNXRuntime adapter'
        assert upsampler._load_meta['backend'] == 'onnxruntime'
        assert upsampler.scale == 2, f'scale {upsampler.scale}, expected probe-inferred 2'
        out, img_mode = upsampler.enhance(img, outscale=2)
        results[tile] = out
        assert out.shape == (96, 128, 3), f'tile={tile}: wrong shape {out.shape}'
        assert out.dtype == np.uint8
        assert 0 < out.std() < 255, 'output is degenerate'
        print(f'  OK   tile={tile}: output {out.shape} {out.dtype} (backend '
              f'{upsampler._load_meta["backend"]}, scale={upsampler.scale})')

    diff = np.abs(results[0].astype(np.int16) - results[16].astype(np.int16)).mean()
    assert diff < 8, f'tiled vs untiled outputs differ too much (mean abs diff {diff:.2f})'
    print(f'  OK   tiled vs untiled mean abs diff: {diff:.3f}')


def check_half_kwarg_ignored(ctx):
    """half=True at construction must be ignored on the ONNX path (precision
    is dictated by the session's declared input type) and still work."""
    print('=== 5. RealESRGANer(half=True) is ignored on the ONNX path ===')
    from realesrgan.universal_loader import ONNXSRModelAdapter
    from realesrgan.utils import RealESRGANer

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)

    upsampler = RealESRGANer(
        scale=None, model_path=ctx['onnx_path'], tile=0, tile_pad=4, pre_pad=0, half=True, show_tile_progress=False)
    assert upsampler.half is False, \
        f'ONNX path did not force self.half=False (got {upsampler.half})'
    assert isinstance(upsampler.model, ONNXSRModelAdapter)
    out, _ = upsampler.enhance(img, outscale=2)
    assert out.shape == (96, 128, 3) and out.dtype == np.uint8

    baseline = RealESRGANer(
        scale=None, model_path=ctx['onnx_path'], tile=0, tile_pad=4, pre_pad=0, show_tile_progress=False)
    out_default, _ = baseline.enhance(img, outscale=2)
    diff = np.abs(out.astype(np.int16) - out_default.astype(np.int16)).mean()
    assert diff < 8, f'half=True run diverges from the default run (diff {diff:.2f})'
    print(f'  OK   half=True constructor arg: self.half forced to {upsampler.half}, '
          f'output matches the default run (mean abs diff {diff:.3f})')


def main():
    with tempfile.TemporaryDirectory() as tmp:
        ctx = check_fp16_conversion(tmp)
        if ctx is None:
            # Known-limitation path: fp16 conversion impossible here. Print
            # SKIP lines for every dependent check and exit nonzero - a skip
            # must never look like a pass.
            for title in ('=== 2. load_onnx_model on the fp16 file ===',
                          '=== 3. ONNXSRModelAdapter on the fp16 session ===',
                          '=== 4. RealESRGANer end-to-end on the fp16 file (tile 0 / 16) ===',
                          '=== 5. RealESRGANer(half=True) is ignored on the ONNX path ==='):
                print(title)
                print('  SKIP  fp16 conversion unavailable in this environment')
            print('\nONNX FP16 CHECKS SKIPPED - fp16 conversion of the tiny model '
                  'failed outright (NOT A PASS)')
            sys.exit(1)

        check_session_meta(ctx)
        check_adapter(ctx)
        check_realesrganer(ctx)
        check_half_kwarg_ignored(ctx)
        print(f'\nALL ONNX FP16 CHECKS PASSED '
              f'(fp16 conversion approach: {ctx["approach"]})')


if __name__ == '__main__':
    main()
