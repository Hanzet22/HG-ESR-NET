"""
TensorFlow backend (.h5 / SavedModel) routing and inference smoke test.

Complements test_onnx_path.py. Verifies that Keras/TF checkpoints - .h5
files and SavedModel directories - are detected structurally, rejected when
their graph cannot serve this pipeline (with a real diagnosis), and actually
run through RealESRGANer via the TFSRModelAdapter when they can.

What it checks:

  1. Structural detection       - is_tensorflow_model() verdicts on HDF5-magic
                                  files, .h5 extensions, SavedModel-shaped
                                  directories, and things that must NOT match
                                  (.pth / .onnx / random files and dirs).
                                  Needs no tensorflow at all.
  2. Save + detect real forms   - a tiny tf.keras 2x SR model saved as .h5 AND
                                  exported as a SavedModel directory, both
                                  detected (skipped without tensorflow).
  3. Strict contract            - 1-channel input, grayscale output and
                                  non-4-D graphs rejected with diagnoses
                                  (skipped without tensorflow).
  4. End-to-end inference       - RealESRGANer + TFSRModelAdapter on both
                                  saved forms: scale REQUIRED (honest error
                                  when omitted), enhance() on a 24x32 uint8
                                  image -> 48x64 uint8, values sane, and
                                  bit-identical across two runs
                                  (skipped without tensorflow).

tensorflow is an OPTIONAL dependency: without it the tf-dependent checks
print SKIP lines and the suite still passes on the strength of check 1.

Usage
-----
    python test_tf_backend.py
    python test_tf_backend.py --keep_tmp   # keep the built .h5 / SavedModel dir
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
HDF5_MAGIC = b'\x89HDF\r\n\x1a\n'


def check_detection():
    print('=== 1. is_tensorflow_model structural detection (no tensorflow needed) ===')
    from realesrgan.tf_backend import is_tensorflow_model

    with tempfile.TemporaryDirectory() as tmp:
        cases = []

        p = os.path.join(tmp, 'hdf5_content.bin')  # HDF5 bytes under a non-.h5 name
        with open(p, 'wb') as f:
            f.write(HDF5_MAGIC + b'\x00' * 64)
        cases.append((p, True, 'HDF5 magic sniffed from content'))

        p = os.path.join(tmp, 'model.h5')  # .h5 extension with garbage content
        with open(p, 'wb') as f:
            f.write(b'not hdf5 at all')
        cases.append((p, True, '.h5 extension verdict (keras delivers the load error if content lies)'))

        sm_dir = os.path.join(tmp, 'fake_savedmodel')  # SavedModel-shaped directory
        os.makedirs(sm_dir)
        with open(os.path.join(sm_dir, 'saved_model.pb'), 'wb') as f:
            f.write(b'')
        cases.append((sm_dir, True, 'directory with saved_model.pb'))

        p = os.path.join(tmp, 'model.pth')  # torch zip archive
        torch.save({'w': torch.zeros(1)}, p)
        cases.append((p, False, 'torch checkpoint'))

        p = os.path.join(tmp, 'model.onnx')  # ONNX protobuf
        with open(p, 'wb') as f:
            f.write(ONNX_HEADER + b'\x00' * 64)
        cases.append((p, False, 'ONNX protobuf'))

        p = os.path.join(tmp, 'random.dat')
        with open(p, 'wb') as f:
            f.write(b'\xde\xad\xbe\xef' * 16)
        cases.append((p, False, 'random file'))

        empty_dir = os.path.join(tmp, 'empty_dir')
        os.makedirs(empty_dir)
        cases.append((empty_dir, False, 'random directory'))

        cases.append((os.path.join(tmp, 'missing.bin'), False, 'nonexistent path'))

        failed = False
        for path, expected, why in cases:
            got = is_tensorflow_model(path)
            ok = got == expected
            failed |= not ok
            print(f'  {"OK  " if ok else "FAIL"} {os.path.basename(path):<28} -> {got}'
                  f'{"" if ok else f" (expected {expected})"}  [{why}]')
        if failed:
            sys.exit(1)


def _import_tf_or_skip():
    try:
        from realesrgan.tf_backend import _import_tensorflow
        return _import_tensorflow()
    except Exception as e:
        print(f'  SKIP  tensorflow unavailable: {type(e).__name__}: {str(e)[:100]}')
        return None


def _build_tiny_keras_sr(tf):
    """A deterministic 2x SR model: Input(16,16,3) -> UpSampling2D(nearest, 2)
    -> Conv2D(3, 3, padding='same') with an identity-ish per-channel kernel
    (only the center tap of each channel, weight 1), so the model output is
    EXACTLY the nearest-2x upscale of its input.

    The identity kernel is set via set_weights, not a Constant initializer
    config: Keras 3 cannot deserialize TF-internal initializer classes from
    legacy .h5 configs (empirically: "Could not locate class 'Constant'"),
    while weights stored in the archive load fine.
    """
    inp = tf.keras.Input(shape=(16, 16, 3), name='img')
    x = tf.keras.layers.UpSampling2D(size=2, interpolation='nearest')(inp)
    conv = tf.keras.layers.Conv2D(3, 3, padding='same', use_bias=False, name='identity_conv')
    out = conv(x)
    model = tf.keras.Model(inp, out, name='tiny_sr_2x')
    kernel = np.zeros((3, 3, 3, 3), dtype=np.float32)
    for c in range(3):
        kernel[1, 1, c, c] = 1.0
    conv.set_weights([kernel])
    return model


def _save_tiny_model(tf, tmp):
    """Save the tiny 2x SR model as .h5 AND as a SavedModel directory."""
    h5_path = os.path.join(tmp, 'tiny_sr_2x.h5')
    sm_dir = os.path.join(tmp, 'tiny_sr_2x_savedmodel')
    model = _build_tiny_keras_sr(tf)
    model.save(h5_path)
    if os.path.isdir(sm_dir):
        shutil.rmtree(sm_dir)
    model.export(sm_dir)
    return h5_path, sm_dir


def check_detect_real_forms(tf, h5_path, sm_dir):
    print('=== 2. is_tensorflow_model on the two real saved forms ===')
    from realesrgan.tf_backend import is_tensorflow_model

    assert os.path.isfile(h5_path), f'{h5_path} was not saved'
    assert os.path.isdir(sm_dir), f'{sm_dir} was not exported'
    assert 'saved_model.pb' in os.listdir(sm_dir), f'{sm_dir} is not a SavedModel dir'

    assert is_tensorflow_model(h5_path), '.h5 form not detected'
    print(f'  OK   .h5 form detected:          {os.path.basename(h5_path)}')
    assert is_tensorflow_model(sm_dir), 'SavedModel dir not detected'
    print(f'  OK   SavedModel dir detected:    {os.path.basename(sm_dir)}/')


def check_contract(tf, tmp):
    print('=== 3. strict contract: graphs that cannot serve this pipeline are rejected ===')
    from realesrgan.tf_backend import load_tf_sr_model

    def _save(name, inp_shape, layer_fn):
        path = os.path.join(tmp, name)
        inp = tf.keras.Input(shape=inp_shape)
        tf.keras.Model(inp, layer_fn(inp)).save(path)
        return path

    gray_in_path = _save('gray_in.h5', (16, 16, 1), lambda t: tf.keras.layers.Conv2D(1, 3, padding='same')(t))
    try:
        load_tf_sr_model(gray_in_path)
    except ValueError as e:
        assert 'channels' in str(e), f'diagnosis does not mention channels: {e}'
        print(f'  OK   1-channel input rejected:   {str(e)[:76]}...')
    else:
        sys.exit('FAIL - a 1-channel-input keras model was accepted without a diagnosis')

    gray_out_path = _save('gray_out.h5', (16, 16, 3), lambda t: tf.keras.layers.Conv2D(1, 3, padding='same')(t))
    try:
        load_tf_sr_model(gray_out_path)
    except ValueError as e:
        assert 'grayscale' in str(e), f'diagnosis does not mention grayscale: {e}'
        print(f'  OK   grayscale output rejected:  {str(e)[:76]}...')
    else:
        sys.exit('FAIL - a grayscale-output keras model was accepted without a diagnosis')

    rank2_path = _save('rank2.h5', (8, ), lambda t: tf.keras.layers.Dense(4)(t))
    try:
        load_tf_sr_model(rank2_path)
    except ValueError as e:
        assert 'rank' in str(e), f'diagnosis does not mention rank: {e}'
        print(f'  OK   non-4-D graph rejected:     {str(e)[:76]}...')
    else:
        sys.exit('FAIL - a rank-2 keras model was accepted without a diagnosis')


def _run_end_to_end(path, img):
    from realesrgan.utils import RealESRGANer

    # scale is REQUIRED on the TF path (never inferred) - the honest error first
    try:
        RealESRGANer(scale=None, model_path=path, tile=0, tile_pad=4, pre_pad=0)
    except ValueError as e:
        assert 'scale' in str(e), f'required-scale error does not mention scale: {e}'
        print(f'  OK   scale omitted -> error:     {str(e)[:76]}...')
    else:
        sys.exit('FAIL - RealESRGANer accepted a TF model without a scale')

    upsampler = RealESRGANer(scale=2, model_path=path, tile=0, tile_pad=4, pre_pad=0)
    out, img_mode = upsampler.enhance(img, outscale=2)
    return upsampler, out, img_mode


def check_end_to_end(tf, h5_path, sm_dir):
    print('=== 4. RealESRGANer end-to-end via TensorFlow (.h5 and SavedModel dir) ===')
    from realesrgan.utils import RealESRGANer

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    # enhance() feeds the model the BGR-ordered, /255-normalized image and
    # converts back to RGB on finalize, so with the identity-ish conv the
    # output is exactly the nearest-2x upscale of the original image
    expected = np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)

    for label, path in (('.h5', h5_path), ('SavedModel dir', sm_dir)):
        upsampler, out, img_mode = _run_end_to_end(path, img)
        assert upsampler._load_meta['backend'] == 'tensorflow', 'wrong _load_meta backend'
        assert upsampler._load_meta['arch'] == 'Keras/TF', 'wrong _load_meta arch'
        assert upsampler.half is False, 'half must be forced False on the TF path'
        assert img_mode == 'RGB', f'unexpected img_mode {img_mode}'
        assert out.shape == (48, 64, 3), f'{label}: wrong output shape {out.shape}'
        assert out.dtype == np.uint8, f'{label}: wrong output dtype {out.dtype}'
        assert 0 < out.std() < 255, f'{label}: output is degenerate'
        diff = np.abs(out.astype(np.int16) - expected.astype(np.int16))
        assert diff.max() <= 1, f'{label}: output differs from the nearest-2x reference (max {diff.max()})'
        print(f'  OK   {label:<15} output {out.shape} {out.dtype}, '
              f'mean abs diff vs nearest-2x reference: {diff.mean():.4f}')

        # determinism: a second loader instance on the same artifact must
        # produce bit-identical output
        upsampler2 = RealESRGANer(scale=2, model_path=path, tile=0, tile_pad=4, pre_pad=0)
        out2, _ = upsampler2.enhance(img, outscale=2)
        assert np.array_equal(out, out2), f'{label}: two runs differ'
        print(f'  OK   {label:<15} determinism: two runs bit-identical')


def check_adapter_surface(tf, h5_path):
    print('=== 5. TFSRModelAdapter surface (eval/to/half no-ops, torch tensor in/out) ===')
    from realesrgan.tf_backend import load_tf_sr_model

    wrapper = load_tf_sr_model(h5_path)
    assert wrapper.eval() is wrapper and wrapper.to('cpu') is wrapper and wrapper.half() is wrapper
    print('  OK   eval()/.to()/.half() return self')
    meta = wrapper.meta
    assert meta['backend'] == 'tensorflow' and meta['arch'] == 'Keras/TF'
    assert meta['scale'] is None, 'TF graphs must not pretend to infer scale'
    print(f'  OK   meta: format={meta["format"]}, input_shape={meta["input_shape"]}, '
          f'output_shape={meta["output_shape"]}, scale={meta["scale"]}')
    x = torch.rand(1, 3, 16, 16)
    y = wrapper(x)
    assert y.shape[2:] == torch.Size([32, 32]) and y.dtype == x.dtype and y.device == x.device
    print(f'  OK   adapter: tensor {tuple(x.shape)} -> {tuple(y.shape)} ({y.dtype})')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--keep_tmp', action='store_true', help='Keep the built .h5 / SavedModel artifacts (printed on exit).')
    args = parser.parse_args()

    tmp_ctx = tempfile.TemporaryDirectory(prefix='tf_backend_test_')
    tmp = tmp_ctx.__enter__()
    h5_path = sm_dir = None

    try:
        check_detection()

        tf = _import_tf_or_skip()
        if tf is None:
            print('=== 2-5. SKIP - tensorflow not installed (pip install tensorflow-cpu) ===')
            print('  SKIP  model build/save, strict contract, end-to-end, adapter surface')
        else:
            print(f'  OK   tensorflow imported: {tf.__version__} (keras {tf.keras.__version__})')
            h5_path, sm_dir = _save_tiny_model(tf, tmp)
            check_detect_real_forms(tf, h5_path, sm_dir)
            check_contract(tf, tmp)
            check_end_to_end(tf, h5_path, sm_dir)
            check_adapter_surface(tf, h5_path)
    finally:
        if args.keep_tmp and h5_path:
            kept = tempfile.mkdtemp(prefix='tf_backend_test_kept_')
            shutil.copy2(h5_path, kept)
            shutil.copytree(sm_dir, os.path.join(kept, os.path.basename(sm_dir)))
            tmp_ctx.cleanup()
            print(f'\nartifacts kept under: {kept}')
        else:
            tmp_ctx.cleanup()

    if tf is None:
        print('\nALL TF-BACKEND CHECKS PASSED (tf-dependent checks skipped - tensorflow not installed)')
    else:
        print('\nALL TF-BACKEND CHECKS PASSED')


if __name__ == '__main__':
    main()
