"""TensorFlow backend: load Keras/TF super-resolution models (.h5 / SavedModel
directories) behind the same nn.Module-like call surface the rest of this repo
uses (``model(tensor) -> tensor``), mirroring the ONNX adapter in
universal_loader.py.

TF is an OPTIONAL dependency
----------------------------
``tensorflow`` is never imported at module import time - importing
``realesrgan`` (or this module) works fine without it. RealESRGANer consults
``is_tensorflow_model()`` (pure path/structure checks, no TF import) and only
calls ``load_tf_sr_model()`` - which performs the actual lazy import - when a
TF container is actually handed to it. It is never added to core
requirements; users install it themselves with ``pip install tensorflow-cpu``
(CPU) or ``tensorflow`` (GPU).

Memory implication (read before mixing backends in one process)
---------------------------------------------------------------
TF models run through TensorFlow's own runtime: a SECOND neural runtime
in-process alongside torch, with its own allocator, thread pools and
hardware bindings. Both runtimes keep their memory pools alive for the life
of the process, so peak memory is roughly additive (importing tensorflow
alone costs several hundred MB of RSS before a single tensor is allocated).
That is the price of loading a Keras checkpoint natively instead of
re-exporting it; there is no shared-memory shortcut between the two runtimes.

Honesty note
------------
No quality claims are made or implied anywhere here: this backend runs
whatever graph the user points at, through TensorFlow, as-is. Whether the
graph is a good SR model is entirely the model author's business.

Scale
-----
The upscale factor is deliberately NOT inferred on this path. A dynamic
Keras graph declares no integer spatial dimensions at all, and a fixed graph
would yield the ratio of the author's sample spec - a property of the saved
sample shape, not a size contract the graph enforces. RealESRGANer therefore
requires an explicit ``scale=`` for TF models (it errors with guidance when
it is missing), the same way it does for ONNX graphs whose probe fails.

Why TF detection is path-based and detect_checkpoint_format is NOT extended
---------------------------------------------------------------------------
``universal_loader.detect_checkpoint_format()`` classifies file CONTENT for
the torch-side state_dict loaders ('onnx' / 'safetensors' / 'torch'); a
Keras/TF checkpoint is a different runtime entirely - and the SavedModel
format is not even a single file but a directory - so TF routing is
path/structure based (``is_tensorflow_model``) and happens BEFORE the
universal loader is consulted in RealESRGANer. Feeding .h5 bytes into
torch.load would produce exactly the unreadable "invalid load key, '\\x08'"
class of failures detect_checkpoint_format exists to prevent, which is why
the TF check is ordered ahead of the content-based classifier.
"""

import logging
import numpy as np
import os
import torch

logger = logging.getLogger('realesrgan.tf_backend')

# Every HDF5 file (the .h5 Keras format) starts with this 8-byte signature.
_HDF5_MAGIC = b'\x89HDF\r\n\x1a\n'

_TF_IMPORT_PREPARED = False


def is_tensorflow_model(path: str) -> bool:
    """True when `path` is a TensorFlow/Keras model container:

      - a directory containing saved_model.pb or keras_metadata.pb (SavedModel)
      - a file whose 8-byte header is the HDF5 magic (the .h5 Keras format),
        or whose name ends in .h5 (extension verdict - Keras itself will
        deliver the load error if the content is not actually HDF5)

    Purely path/structure based, on purpose - see the module docstring for
    why this stays out of universal_loader.detect_checkpoint_format().

    Returns False (not an error) for anything else - a nonexistent path, a
    torch .pth, an .onnx, a plain file, an unrelated directory - so
    RealESRGANer falls through to the torch-side loaders, which raise their
    own diagnoses for files they cannot load.
    """
    if os.path.isdir(path):
        return (os.path.isfile(os.path.join(path, 'saved_model.pb'))
                or os.path.isfile(os.path.join(path, 'keras_metadata.pb')))
    if not os.path.isfile(path):
        return False
    if path.lower().endswith('.h5'):
        return True
    try:
        with open(path, 'rb') as f:
            return f.read(len(_HDF5_MAGIC)) == _HDF5_MAGIC
    except OSError:
        return False


def _import_tensorflow():
    """Import and return the tensorflow module (lazily - see module docstring).

    Applies one narrowly scoped compatibility wrap first when the environment
    needs it: numpy >= 2.6 turned ``np.issubdtype`` into a C builtin, and
    TF's tf_export decorator (tensorflow/python/util/tf_export.py) attaches
    API attributes to it at import time - impossible for builtins - so
    ``import tensorflow`` dies with "'builtin_function_or_method' object has
    no attribute '_tf_api_names'". Wrapping the builtin in a pure-Python
    delegating function before the TF import restores importability with
    identical semantics; the top-level numpy attribute is restored afterwards
    (TF keeps the wrapper reference it already captured). Without the wrap,
    every fresh ``pip install tensorflow-cpu`` resolving to numpy >= 2.6
    produces an un-importable TF - observed with tensorflow-cpu 2.22.1 +
    numpy 2.6.0.
    """
    global _TF_IMPORT_PREPARED
    if _TF_IMPORT_PREPARED:
        import tensorflow as tf
        return tf

    import numpy as _np
    orig = _np.issubdtype
    wrapped = False
    if not hasattr(orig, '__code__'):

        def _issubdtype_delegate(arg1, arg2):
            return orig(arg1, arg2)

        _np.issubdtype = _issubdtype_delegate
        wrapped = True
        logger.debug('[tf_backend] wrapped builtin numpy.issubdtype for the TF import '
                     '(numpy >= 2.6 builtin vs TF tf_export decorator incompatibility)')
    try:
        import tensorflow as tf
    finally:
        if wrapped:
            _np.issubdtype = orig
    _TF_IMPORT_PREPARED = True
    return tf


def _dtype_name(dtype_spec):
    """Normalize a dtype spec to its name string.

    Keras 3 KerasTensors carry str dtypes ('float32'); TF TensorSpecs carry
    DType objects with a .name. Both end up as the same string here.
    """
    return dtype_spec if isinstance(dtype_spec, str) else dtype_spec.name


def _np_dtype_from_tf_name(name):
    """Map a TF dtype name to the numpy dtype the adapter feeds the model.

    Returns None for dtypes outside the float map - most importantly integer
    and bfloat16 I/O - so the caller can reject them with a real diagnosis
    instead of an unreadable TF error (same discipline as the ONNX path).
    """
    if name in ('float16', 'float32', 'float64'):
        return np.dtype(name)
    return None


def _shape_list(spec_shape):
    """TensorShape / keras shape tuple -> list with None for dynamic dims."""
    return [None if d is None else int(d) for d in spec_shape]


def _static(shape, i):
    """The i-th dim of `shape` when it is a static int, else None."""
    return shape[i] if len(shape) > i and isinstance(shape[i], int) else None


def _validate_sr_graph(path, input_shape, output_shape, input_dtype_name, output_dtype_name):
    """Strict-contract validation of a loaded TF graph, with real diagnoses.

    Accepted: rank-4 float in/out, 3-channel input, 3-channel output, batch 1
    or dynamic. Everything else raises ValueError with the reason and the
    remedy - the same style as load_onnx_model() in universal_loader.py.
    """
    if len(input_shape) != 4:
        raise ValueError(f'{path} has an unsupported TF model input rank {len(input_shape)} '
                         f'(shape={input_shape}); expected a 4-D image input '
                         f'[batch, height, width, channels] (the Keras/TF channels-LAST convention).')
    if len(output_shape) != 4:
        raise ValueError(f'{path} has an unsupported TF model output rank {len(output_shape)} '
                         f'(shape={output_shape}); expected a 4-D image output '
                         f'[batch, height, width, channels] - this pipeline finalizes color images.')
    batch = input_shape[0]
    if isinstance(batch, int) and batch != 1:
        raise ValueError(f'{path} fixes the batch dimension at {batch} - this pipeline runs one image per '
                         f'model call. Re-export with a dynamic batch axis (None) or batch 1.')
    channels = input_shape[3]
    if isinstance(channels, int) and channels != 3:
        gray_hint = (' (grayscale images are fine - this pipeline repeats an L image to 3 channels '
                     'before the model)' if channels == 1 else '')
        raise ValueError(f'{path} expects {channels} input channels, but this pipeline feeds 3-channel '
                         f'(RGB/BGR) images{gray_hint}. A matching 3-channel-input export is needed.')
    out_channels = output_shape[3]
    if isinstance(out_channels, int) and out_channels != 3:
        if out_channels == 1:
            raise ValueError(f'{path} produces a 1-channel (grayscale) output, but this pipeline finalizes '
                             f'3-channel color output - the color/alpha bookkeeping assumes RGB. Do the '
                             f'color -> gray conversion inside the model or re-export with a 3-channel output.')
        raise ValueError(f'{path} produces {out_channels} output channels, but this pipeline finalizes '
                         f'3-channel (RGB) color output. A matching 3-channel-output export is needed.')
    input_dtype = _np_dtype_from_tf_name(input_dtype_name)
    if input_dtype is None:
        raise ValueError(f'{path} declares input element type "{input_dtype_name}" - unsupported here. Float '
                         f'exports (float32/float16/float64) run as-is; integer-I/O quantized exports are '
                         f'rejected because the 0-1 vs 0-255 sample convention cannot be verified from the '
                         f'graph; bfloat16 I/O cannot round-trip through numpy faithfully - re-export float32.')
    if _np_dtype_from_tf_name(output_dtype_name) is None:
        raise ValueError(f'{path} declares output element type "{output_dtype_name}" - unsupported here '
                         f'(the pipeline converts the output back to numpy). Re-export with float32 output.')
    return input_dtype


def _validate_fixed_shape_run(wrapper, meta, path):
    """Probe a fixed-size-spec graph at other spatial sizes, with guidance.

    A Keras graph saved with fixed spatial dims (Input(shape=(16, 16, 3)))
    is still perfectly runnable at other sizes when its ops are shape
    agnostic (conv/upsampling stacks are). Rather than discover the
    difference mid-image through an unreadable TF op error, this probe runs
    the full adapter path on real off-spec sizes at LOAD time: any success
    proves the graph accepts arbitrary sizes; failure on every probe size
    means the graph is genuinely size-dependent and this pipeline cannot run
    it - rejected with re-export guidance (the honest "erroring with
    guidance" for fixed-spec graphs).
    """
    in_h, in_w = _static(meta['input_shape'], 1), _static(meta['input_shape'], 2)
    if in_h is None or in_w is None:
        return  # dynamic spatial dims - nothing to prove
    channels = _static(meta['input_shape'], 3)
    channels = channels if channels is not None else 3
    probe_sizes = [(in_h + 8, in_w + 8), (2 * in_h, 2 * in_w)]
    last_error = None
    for probe_h, probe_w in probe_sizes:
        try:
            wrapper(torch.zeros(1, channels, probe_h, probe_w))
        except Exception as e:  # noqa: BLE001 - any failure is evidence for the diagnosis
            last_error = e
        else:
            logger.info(f'[tf_backend] {os.path.basename(path)}: fixed input spec {in_h}x{in_w} probed '
                        f'OK at {probe_h}x{probe_w} - graph is shape-agnostic and runs at any image size.')
            return
    raise ValueError(f'{path} declares a fixed input sample size {in_h}x{in_w}, and its graph fails on every '
                     f'other size probed {probe_sizes} - the graph is size-dependent, so RealESRGANer cannot '
                     f'feed it arbitrary images or tiles. Re-export with dynamic spatial dims '
                     f'(Keras: Input(shape=(None, None, 3))). Original error: {last_error}') from last_error


class TFSRModelAdapter:
    """Adapt a TensorFlow/Keras SR model to the nn.Module call surface that
    RealESRGANer uses (``model(tensor) -> tensor``).

    RealESRGANer keeps its entire pipeline - pre-pad/mod-pad, tiling with OOM
    retry, alpha-channel handling, finalize/denormalize - and only the single
    forward call is swapped for a TF runtime call: torch NCHW float32 [0, 1]
    tensor in -> numpy NHWC -> tf tensor -> model (the direct call path, not
    model.predict's dataset machinery) -> tf NHWC out -> numpy NCHW -> torch
    tensor back in the caller's dtype/device. ``eval``/``to``/``half`` are
    no-ops returning self so the standard post-load calls work unchanged;
    TensorFlow owns device/precision selection (``half`` is a torch flag,
    RealESRGANer forces half=False on this path).

    `model` is either a tf.keras Model (.h5 path, called with
    ``training=False``) or a ConcreteFunction (the SavedModel serving_default,
    called positionally). `is_signature` selects the call form. `meta` is the
    introspection dict shared with RealESRGANer._load_meta
    (backend/arch/format/shapes/dtype/scale).
    """

    def __init__(self, model, meta, is_signature=False):
        self.model = model
        self.meta = dict(meta)
        self._is_signature = is_signature
        # Always None for TF graphs - scale is the caller's explicit
        # responsibility on this path (see the module docstring).
        self.scale = meta.get('scale')
        shape = meta.get('input_shape', [])
        self._input_channels = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else None
        self._np_dtype = meta.get('input_dtype', np.float32)
        self._tf = _import_tensorflow()  # already imported by the loader; a cached no-op here

    def eval(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def half(self):
        return self

    def _run(self, tf_tensor):
        if self._is_signature:
            out = self.model(tf_tensor)
        else:
            out = self.model(tf_tensor, training=False)
        if isinstance(out, dict):
            # Keras 3 serving signatures return {'output_0': tensor}
            out = next(iter(out.values()))
        elif isinstance(out, (list, tuple)):
            out = out[0]
        return out

    def __call__(self, img_tensor):
        tf = self._tf
        x = img_tensor.detach().cpu().numpy()
        if self._input_channels is not None and x.shape[1] != self._input_channels:
            raise ValueError(f'this Keras/TF model expects {self._input_channels} input channels, '
                             f'got {x.shape[1]} - single-image inference requires a 3-channel '
                             f'(RGB/BGR) input.')
        x = np.transpose(x, (0, 2, 3, 1))  # torch NCHW -> TF channels-last NHWC
        if x.dtype != self._np_dtype:
            x = x.astype(self._np_dtype, copy=False)
        out = self._run(tf.convert_to_tensor(np.ascontiguousarray(x)))
        out = out.numpy()
        out = np.transpose(out, (0, 3, 1, 2))  # NHWC -> NCHW
        out = torch.from_numpy(np.ascontiguousarray(out))
        return out.to(dtype=img_tensor.dtype, device=img_tensor.device)


def _finish_load(path, run_callable, is_signature, input_spec, output_spec, input_dtype_name, output_dtype_name, fmt):
    """Shared tail of both load paths: contract validation -> adapter ->
    fixed-size probe. Returns the TFSRModelAdapter."""
    input_shape = _shape_list(input_spec)
    output_shape = _shape_list(output_spec)
    input_dtype = _validate_sr_graph(path, input_shape, output_shape, input_dtype_name, output_dtype_name)
    meta = {
        'backend': 'tensorflow',
        # callers log meta['arch'] for every backend; Keras graphs carry no
        # arch signature we could trust, so the framework name it is
        'arch': 'Keras/TF',
        'format': fmt,
        'input_shape': input_shape,
        'output_shape': output_shape,
        'input_dtype': input_dtype,
        'scale': None,  # never inferred - see module docstring
    }
    wrapper = TFSRModelAdapter(run_callable, meta, is_signature=is_signature)
    _validate_fixed_shape_run(wrapper, meta, path)
    logger.info(f'[tf_backend] {path}: Keras/TF model loaded ({fmt}), '
                f'input_shape={input_shape}, output_shape={output_shape}, '
                f'input_dtype={input_dtype_name}')
    return wrapper


def _load_tf_keras_h5(tf, path):
    """Load a .h5 whole-model file via tf.keras and wrap it."""
    try:
        model = tf.keras.models.load_model(path)
    except Exception as e:
        raise ValueError(f'failed to load {path} as a Keras model (.h5): {e}') from e

    inputs = list(model.inputs)
    outputs = list(model.outputs)
    if len(inputs) != 1:
        raise ValueError(f'{path} declares {len(inputs)} inputs - this pipeline feeds a single NHWC image. '
                         f'Merge the inputs or re-export a single-input model.')
    if len(outputs) > 1:
        ignored = outputs[1:]
        logger.warning(f'[tf_backend] {path} declares {len(outputs)} outputs - using the first; '
                       f'ignored: {ignored}.')
    input_tensor, output_tensor = inputs[0], outputs[0]
    # The declared Input shape is the author's sample spec, not necessarily a
    # size contract: Keras re-checks it on every eager call, which would pin
    # shape-agnostic SR graphs to that one sample size and crash
    # RealESRGANer's padding/tiling on anything else. Clearing the pre-call
    # spec check lets such graphs run at any size; graphs whose ops genuinely
    # need the sample size fail inside TF with the real op error, which
    # _validate_fixed_shape_run turns into guidance at load time.
    if hasattr(model, 'input_spec'):
        try:
            model.input_spec = None
        except Exception:  # noqa: BLE001 - clearing the spec is best effort  # nosec B110
            pass
    return _finish_load(
        path,
        model,
        is_signature=False,
        input_spec=input_tensor.shape,
        output_spec=output_tensor.shape,
        input_dtype_name=_dtype_name(input_tensor.dtype),
        output_dtype_name=_dtype_name(output_tensor.dtype),
        fmt='h5')


def _load_tf_saved_model(tf, path):
    """Load a SavedModel directory via tf.saved_model.load and wrap it.

    (tf.keras.models.load_model() rejects SavedModel directories under
    Keras 3 - "File format not supported" - so the serving signature is the
    universal contract for this format.)
    """
    try:
        loaded = tf.saved_model.load(path)
    except Exception as e:
        raise ValueError(f'failed to load {path} as a TensorFlow SavedModel: {e}') from e

    signatures = getattr(loaded, 'signatures', None)
    if not signatures or 'serving_default' not in signatures:
        available = sorted(signatures.keys()) if signatures else []
        raise ValueError(f'{path} has no "serving_default" signature (available: {available}) - this pipeline '
                         f'runs SavedModels through their serving signature. Re-export with '
                         f'tf.keras.Model.export() (Keras 3) or save the model with its default serving '
                         f'signature, or use the .h5 form of the same model.')
    run = signatures['serving_default']

    signature_input = getattr(run, 'structured_input_signature', None)
    if signature_input is None:
        raise ValueError(f'{path} serving_default does not expose a structured input signature - this pipeline '
                         f'cannot verify it feeds a single 4-D image. Re-export via tf.keras.Model.export().')
    args, kwargs = signature_input
    specs = list(args) + list(kwargs.values())
    if len(specs) != 1:
        raise ValueError(f'{path} declares {len(specs)} signature inputs - this pipeline feeds a single NHWC '
                         f'image. Merge the inputs or re-export a single-input model.')
    input_spec = specs[0].shape
    if input_spec.rank is None:
        raise ValueError(f'{path} serving_default does not declare a static input rank - this pipeline cannot '
                         f'verify a 4-D image graph. Re-export via tf.keras.Model.export().')

    structured_outputs = getattr(run, 'structured_outputs', None)
    if isinstance(structured_outputs, dict):
        output_spec = next(iter(structured_outputs.values()))
    elif isinstance(structured_outputs, (list, tuple)):
        output_spec = structured_outputs[0]
    else:
        output_spec = structured_outputs
    if output_spec is None:
        raise ValueError(f'{path} serving_default does not expose a structured output - this pipeline cannot '
                         f'verify a 4-D image graph. Re-export via tf.keras.Model.export().')

    return _finish_load(
        path,
        run,
        is_signature=True,
        input_spec=input_spec,
        output_spec=output_spec.shape,
        input_dtype_name=_dtype_name(specs[0].dtype),
        output_dtype_name=_dtype_name(output_spec.dtype),
        fmt='savedmodel')


def load_tf_sr_model(path):
    """Load a Keras/TF super-resolution model and wrap it for RealESRGANer.

    `path` is a .h5 whole-model file (loaded via tf.keras.models.load_model)
    or a SavedModel directory (loaded via tf.saved_model.load and run through
    its serving_default signature - tf.keras.models.load_model() rejects
    SavedModel directories under Keras 3).

    Returns a TFSRModelAdapter exposing the RealESRGANer-expected surface:
    ``.eval()/.to()/.half()`` no-ops returning self, and
    ``__call__(torch_nchw_tensor) -> torch_nchw_tensor``. The adapter carries
    ``.meta`` (backend='tensorflow', arch='Keras/TF', format, input_shape,
    output_shape, input_dtype, scale=None) which RealESRGANer copies into
    ``_load_meta`` for introspection/logging.

    Strict contract (ValueError with a real diagnosis, mirroring
    load_onnx_model's style): rank-4 float in/out, 3-channel input, 3-channel
    output (grayscale output rejected - the pipeline finalizes RGB), batch 1
    or dynamic, single input. Fixed spatial dims are accepted, but a probe
    run at other sizes is required to succeed - a genuinely size-dependent
    graph is rejected at load time with re-export guidance instead of failing
    mid-image inside TF.

    Scale: never inferred (see module docstring) - RealESRGANer requires an
    explicit scale= for TF models.
    """
    tf = _import_tensorflow()
    if os.path.isdir(path):
        return _load_tf_saved_model(tf, path)
    return _load_tf_keras_h5(tf, path)
