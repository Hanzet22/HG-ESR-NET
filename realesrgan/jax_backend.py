"""JAX/Flax inference backend - run SR models defined as flax.linen Modules
behind the same adapter surface the ONNX path uses.

This is the second "different runtime" routing in RealESRGANer (after
ONNXRuntime): the model is not a torch state_dict and not an ONNX graph but a
Flax parameter tree, executed by JAX. Memory implication, stated honestly: a
process running a Flax model is a THIRD in-process runtime (torch + ORT +
now JAX) - each runtime allocates from its own pools/caches and those
allocations coexist, so peak memory is roughly the sum of the runtimes that
have actually run in that process, not the largest one.

The honest design constraint (this is NOT like ONNX or Keras): a Flax
checkpoint stores PARAMETER TREES only - no executable graph (ONNX) and no
saved architecture (.h5). A bare .msgpack/.flax file CANNOT be run without
the model's Python code. So the adapter takes the model either

  (b) as a pre-built flax.linen Module instance passed directly - the safe
      path: the code is already in the caller's process, nothing is imported
      from disk by this backend. This is the trust boundary.
  (a) as a path to a .py module defining a flax.linen Module subclass, plus
      the checkpoint - the module file is imported with importlib, which
      EXECUTES ARBITRARY PYTHON CODE from that file. Per the weights_only
      discipline this is equivalent to torch.load(..., weights_only=False)
      and must be opt-in: it happens only when the caller explicitly passes
      module_path=/class_name= to load_flax_sr_model(). The auto-routing in
      RealESRGANer's universal path NEVER imports model code from a bare
      checkpoint; a bare .flax file arriving there produces a diagnosis that
      points at the two options above instead.

Conventions, documented so nothing here is a silent surprise:

  - input: torch NCHW float32 [0, 1] (RealESRGANer's internal tensor), the
    adapter's public contract, matching ONNXSRModelAdapter
  - inside the adapter: numpy/jax NHWC float32 [0, 1] - the Flax/JAX conv
    convention (flax Conv kernels are HWIO, jax.image.resize is HWC-first)
  - output: torch NCHW, converted back to the caller's dtype/device
  - scale: NOT inferable from a parameter tree (there is no graph to probe,
    no static shape to read) - the caller must pass scale= explicitly
  - x64: jax's default (x64 disabled) is left untouched; SR pipelines work
    in float32 and enabling x64 would silently change numeric behavior
  - jit: the adapter wraps module.apply in jax.jit on first call; the first
    call compiles, and every NEW input shape (tiling produces a handful)
    triggers one recompile - standard JAX behavior, not a bug

No quality claims are made here: this is an execution backend for models
someone already trained; whether a given Flax SR model is good is between
that model and its authors.
"""

import importlib.util
import logging
import os
import sys

import numpy as np
import torch

logger = logging.getLogger('realesrgan.jax_backend')

# File extensions that (by convention) hold Flax msgpack checkpoints. msgpack
# has NO magic bytes, so these are a convention, not a guarantee - the
# non-extension path in is_flax_checkpoint() verifies content instead.
_FLAX_EXTENSIONS = ('.msgpack', '.flax')

# How much of an unknown-extension file the msgpack try-parse verifies.
_MSGPACK_PROBE_LIMIT = 1 << 20

# Files that mark a directory as a Flax checkpoint layout:
#   - 'checkpoint'                  flax.training.checkpoints.save_checkpoint
#   - 'checkpoint_<step>' files     same helper with step-prefixed saves
#   - 'params.msgpack'              the hand-rolled convention
#   - '_CHECKPOINT_METADATA'        orbax checkpointing layout
_FLAX_DIR_MARKERS = ('_CHECKPOINT_METADATA',)
_FLAX_DIR_FILENAMES = ('checkpoint', 'params.msgpack')


def _import_flax():
    """Import the optional jax/flax stack, raising a real diagnosis instead
    of a bare ImportError (mirrors the onnxruntime handling in utils.py)."""
    try:
        import flax.linen
        import flax.serialization
        import jax
    except ImportError as e:
        raise ValueError('Flax/JAX models need the flax and jax packages, which are not installed. '
                         'Install them with: pip install jax flax. '
                         f'Original import error: {e}') from e
    return flax.linen, flax.serialization, jax


def _looks_like_msgpack_dict(path):
    """Conservative content check for msgpack checkpoints without a known
    extension: the first <=1 MiB must parse COMPLETELY as msgpack and the
    top-level value must be a mapping (a parameter tree is a dict of dicts of
    arrays). Truncated large checkpoints fail the complete-parse requirement
    and are reported as unknown - deliberately conservative, because torch
    .pth bytes must never be mistaken for flax params (verified: torch zip
    archives 'PK\\x03\\x04' and legacy pickles '\\x80\\x02' both fail msgpack
    parsing immediately, with ExtraData)."""
    try:
        import msgpack
    except ImportError:
        return False  # cannot verify - do not claim
    try:
        with open(path, 'rb') as f:
            prefix = f.read(_MSGPACK_PROBE_LIMIT)
        if len(prefix) == _MSGPACK_PROBE_LIMIT:
            return False  # only verified for files that fit the prefix
        value = msgpack.unpackb(prefix, raw=False, strict_map_key=False)
    except Exception:
        return False
    return isinstance(value, dict)


def _has_flax_dir_layout(path):
    """True for a directory laid out like a Flax checkpoint (see the marker
    lists above). A bare directory of unrelated files returns False so the
    universal path keeps treating it as 'not a flax checkpoint'."""
    try:
        entries = os.listdir(path)
    except OSError:
        return False
    names = set(entries)
    if any(marker in names for marker in _FLAX_DIR_MARKERS):
        return True
    if any(name in names for name in _FLAX_DIR_FILENAMES):
        return True
    return any(name.startswith('checkpoint_') for name in entries)


def is_flax_checkpoint(path):
    """True when `path` looks like a Flax (msgpack) parameter checkpoint.

    Detection layers, in order (msgpack has no magic bytes, so unlike the
    ONNX content-sniffing in universal_loader this is extension + a
    conservative try-parse, never certainty):

      1. a directory with a Flax checkpoint layout ('checkpoint' /
         'checkpoint_<step>' / 'params.msgpack' file, or orbax's
         '_CHECKPOINT_METADATA') -> True
      2. a .msgpack / .flax file -> True by convention. A torch file
         mislabeled .flax still lands here, and fails loudly at load time
         with a msgpack diagnosis instead of torch.load's "invalid load key"
         pickle crash - the same mislabel trade-off the ONNX path solved
         with content sniffing, minus the magic bytes msgpack does not have
      3. any other extension -> True only if the file parses completely as
         msgpack to a top-level mapping (see _looks_like_msgpack_dict)
    """
    if os.path.isdir(path):
        return _has_flax_dir_layout(path)
    if not os.path.isfile(path):
        return False
    if os.path.splitext(path)[1].lower() in _FLAX_EXTENSIONS:
        return True
    return _looks_like_msgpack_dict(path)


def is_flax_backend_model(model):
    """True when `model` is something THIS backend executes: a flax.linen
    Module instance, or a FlaxSRModelAdapter built by load_flax_sr_model.

    Used by RealESRGANer to route a caller-supplied `model=` that is not a
    torch nn.Module into the JAX path BEFORE torch.load tries to read the
    params file as a pickle (which would crash with an unreadable error).
    """
    flax_linen, _, _ = _import_flax()
    if isinstance(model, FlaxSRModelAdapter):
        return True
    return isinstance(model, flax_linen.Module)


def _resolve_checkpoint_file(path):
    """Map a checkpoint path (file or flax-layout directory) to the msgpack
    file holding the parameter tree."""
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        raise ValueError(f'{path} is not a file or directory - cannot load Flax parameters from it.')
    entries = set(os.listdir(path))
    for name in ('checkpoint', 'params.msgpack'):
        if name in entries:
            return os.path.join(path, name)
    step_files = sorted(name for name in entries if name.startswith('checkpoint_'))
    if step_files:
        return os.path.join(path, step_files[-1])  # highest step = newest
    raise ValueError(f'{path} looks like a Flax checkpoint directory but contains none of '
                     f"('checkpoint', 'checkpoint_<step>', 'params.msgpack') - found: "
                     f'{sorted(entries)[:8]}. Flax checkpoints are msgpack files written by '
                     'flax.serialization.to_bytes / flax.training.checkpoints.save_checkpoint.')


def load_flax_params(path):
    """Deserialize a Flax msgpack checkpoint into a nested pytree dict.

    flax.serialization.msgpack_restore (not from_bytes) is used deliberately:
    it rebuilds the tree structure from the checkpoint itself, so no template
    params object and no init-time input shape are needed. Leaves come back
    as numpy arrays - a valid pytree for module.apply as long as the tree
    matches the module's variable structure (i.e. the checkpoint really was
    saved from the same architecture).
    """
    _, flax_serialization, _ = _import_flax()
    ckpt_file = _resolve_checkpoint_file(path)
    with open(ckpt_file, 'rb') as f:
        data = f.read()
    try:
        return flax_serialization.msgpack_restore(data)
    except Exception as e:
        raise ValueError(f'{ckpt_file} does not parse as a Flax msgpack checkpoint ({e}). '
                         'Flax checkpoints are msgpack files (flax.serialization.to_bytes); if this file '
                         'was mislabeled, check its real format - torch .pth/.ckpt checkpoints go through '
                         'the standard torch/spandrel path, ONNX files through the onnxruntime path.') from e


def _import_flax_module(module_path, class_name):
    """Option (a): import the user-supplied model-definition file and build
    the Module instance from it.

    TRUST BOUNDARY - read before using this path: exec_module below runs
    arbitrary Python code from module_path. That is equivalent to
    torch.load(..., weights_only=False) and is why this path exists only as
    an explicit opt-in (the caller names the file and the class themselves);
    nothing in the automatic RealESRGANer routing reaches this function.

    class_name must name either a flax.linen.Module subclass (instantiated
    with no constructor arguments) or a zero-argument factory function
    returning a Module instance (e.g. a get_model() helper). Modules that
    need constructor arguments cannot be loaded from a bare file path - use
    option (b) and pass the constructed instance.
    """
    flax_linen, _, _ = _import_flax()
    if not class_name:
        raise ValueError('class_name= is required when module_path= is used - the name of the '
                         'flax.linen.Module subclass (or zero-arg factory) defined in that file.')
    if not os.path.isfile(module_path):
        raise ValueError(f'module_path= {module_path} is not a file - it must be the .py file '
                         'that defines the flax.linen Module this checkpoint belongs to.')
    logger.warning('[jax_backend] importing model code from %s - this EXECUTES ARBITRARY PYTHON '
                   'CODE from that file, equivalent to torch.load(..., weights_only=False). Only do '
                   'this for model-definition files from a source you trust.', module_path)
    spec = importlib.util.spec_from_file_location(f'realesrgan_jax_backend_user_model_{id(class_name)}',
                                                  module_path)
    py_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = py_mod  # registered first: dataclasses/pickling expect it
    spec.loader.exec_module(py_mod)  # <- model code executes here (the opt-in moment)
    obj = getattr(py_mod, class_name, None)
    if obj is None:
        raise ValueError(f'{module_path} defines no attribute named {class_name!r} - pass the exact '
                         'name of the flax.linen.Module subclass (or zero-arg factory) in that file.')
    if isinstance(obj, type):
        if not issubclass(obj, flax_linen.Module):
            raise ValueError(f'{class_name!r} in {module_path} is a class but not a flax.linen.Module '
                             f'subclass (got {obj.__module__}.{obj.__qualname__}).')
        module_obj = obj()  # no-arg instantiation; constructor-arg modules use option (b)
    elif callable(obj):
        module_obj = obj()  # zero-arg factory, e.g. a get_model() helper
    else:
        raise ValueError(f'{class_name!r} in {module_path} is neither a flax.linen.Module subclass '
                         f'nor a factory function (got {type(obj).__name__}).')
    if not isinstance(module_obj, flax_linen.Module):
        raise ValueError(f'loading {class_name!r} from {module_path} produced a '
                         f'{type(module_obj).__name__}, not a flax.linen.Module instance.')
    return module_obj


def load_flax_sr_model(module=None, params_path=None, module_path=None, class_name=None):
    """Load a Flax/JAX SR model behind the RealESRGANer adapter surface.

    A Flax checkpoint stores PARAMETER TREES only - no graph, no saved
    architecture - so the executable model must come from somewhere:

      (b) module=<flax.linen.Module instance> + params_path=<checkpoint>
          The SAFE path: the module is already built in the caller's
          process; this backend imports nothing from disk. This is the
          trust boundary - if you did not write the module code yourself,
          someone you trust did, by handing you the instance.

      (a) module_path=<.py file defining the Module> + class_name=<name>
          + params_path=<checkpoint>
          The backend imports that file with importlib, which EXECUTES
          ARBITRARY PYTHON CODE from it - equivalent to
          torch.load(..., weights_only=False). This must be opt-in and it
          is: it happens only when the caller explicitly names the file.
          The real checkpoint (.msgpack/.flax/.msgpack directory) alone is
          NEVER enough to run anything.

    params_path is required in both modes - the module code alone cannot
    run without the parameter tree it was trained into.

    Returns a FlaxSRModelAdapter with the surface RealESRGANer expects
    (.eval()/.to()/.half()/__call__), plus .scale (None until the caller or
    RealESRGANer sets it - a parameter tree does not encode the upscale
    factor) and .module_source (where the executable code came from, for
    logging/introspection).
    """
    flax_linen, _, _ = _import_flax()
    if params_path is None:
        raise ValueError('params_path= is required - a Flax checkpoint stores parameter trees only; '
                         'neither the module code nor anything else can run without it.')
    if module is not None:
        if module_path is not None or class_name is not None:
            raise ValueError('pass EITHER module= (a pre-built flax.linen Module instance - the safe '
                             'path) OR module_path=/class_name= (imports model code - equivalent to '
                             'weights_only=False), not both.')
        if not isinstance(module, flax_linen.Module):
            raise ValueError(f'module= must be a flax.linen.Module instance (got '
                             f'{type(module).__name__}). For torch nn.Module models use the '
                             'standard torch/spandrel path; for ONNX graphs the onnxruntime path.')
        module_obj = module
        source = 'caller-provided flax.linen.Module instance (no model code was imported)'
    else:
        if module_path is None:
            raise ValueError('nothing to load: pass module=<flax.linen Module instance> (the safe '
                             'path) or module_path=<.py file>+class_name= (executes that file\'s '
                             'code - opt-in, equivalent to weights_only=False) plus '
                             'params_path=<flax checkpoint>.')
        module_obj = _import_flax_module(module_path, class_name)
        source = f'code imported from {module_path} by explicit request (weights_only=False equivalent)'
    params = load_flax_params(params_path)
    logger.info('[jax_backend] Flax model ready: module=%s, params=%s, source=%s',
                type(module_obj).__name__, params_path, source)
    return FlaxSRModelAdapter(module_obj, params, module_source=source)


class FlaxSRModelAdapter:
    """Adapt a flax.linen Module + parameter tree to the nn.Module call
    surface RealESRGANer uses (``model(tensor) -> tensor``).

    Same design as ONNXSRModelAdapter: RealESRGANer keeps its entire
    pipeline - pre-pad/mod-pad, tiling with OOM retry, alpha-channel
    handling, finalize/denormalize - and only the single forward call is
    swapped for ``module.apply(params, ...)``. torch NCHW float32 [0, 1] in
    is converted to the Flax/JAX NHWC float32 [0, 1] convention, and the
    output is converted back to the caller's torch dtype/device.
    ``eval``/``to``/``half`` are no-ops returning self so the standard
    post-load calls work unchanged.

    Runtime ownership (mirroring how ONNXRuntime owns providers): JAX owns
    its device (default backend = GPU/TPU when jaxlib was built for it,
    else CPU) and the model's precision is fixed by its parameter dtypes -
    ``half`` must not reinterpret them, so RealESRGANer pins self.half=False
    on this path. module.apply is wrapped in jax.jit on first call: the
    first call per input shape compiles, later same-shape calls reuse the
    compiled artifact (tiling produces a handful of shapes -> a handful of
    compiles). jax's default x64-disabled setting is left untouched.

    Memory note: this adapter keeps a THIRD runtime alive in the process
    (torch + whatever ORT session + now JAX) - see the module docstring.

    Contract validation is strict: input must be rank-4 NCHW; output must
    be rank-4 with 3 channels (NHWC inside, NCHW back) - anything else is
    rejected with a diagnosis instead of propagating a bare shape error.
    """

    def __init__(self, module, params, scale=None, module_source=None):
        self.module = module
        self.params = params
        self.scale = scale  # None until the caller passes it - NOT inferable from params
        self.module_source = module_source
        self._apply_fn = None  # jitted lazily on first call, cached per input shape

    def eval(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def half(self):
        return self

    def _get_apply_fn(self):
        import jax
        if self._apply_fn is None:
            # compiled on first call; one recompile per new input shape
            self._apply_fn = jax.jit(self.module.apply)
        return self._apply_fn

    def __call__(self, img_tensor):
        import jax.numpy as jnp
        x = img_tensor.detach().cpu().numpy()
        if x.ndim != 4:
            raise ValueError(f'this Flax model adapter expects a rank-4 torch NCHW tensor '
                             f'(1, C, H, W), got rank {x.ndim} shape {tuple(x.shape)} - '
                             'RealESRGANer feeds (1, 3, H, W); single-image inference only.')
        # torch NCHW -> numpy/jax NHWC (Flax conv convention, HWIO kernels)
        x = np.transpose(x, (0, 2, 3, 1))
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = self._get_apply_fn()(self.params, jnp.asarray(x))
        if isinstance(out, (tuple, list)):
            if len(out) != 1:
                raise ValueError(f'this Flax module returns {len(out)} outputs ({[type(o).__name__ for o in out]}) - '
                                 'the adapter contract is a single image tensor. Modules returning '
                                 '(output, aux) tuples or updated collections are not supported here.')
            out = out[0]
        out = np.asarray(out)  # sync the (possibly jitted) jax computation
        if out.ndim != 4 or out.shape[-1] != 3:
            raise ValueError(f'this Flax model returned shape {out.shape} - the adapter contract is '
                             f'a rank-4 NHWC image with 3 channels (got rank {out.ndim}, '
                             f'{out.shape[-1] if out.ndim else "?"} channels). If this model really '
                             'outputs another layout/channel count, it does not fit the '
                             'RealESRGANer RGB pipeline as-is.')
        # NHWC -> torch NCHW, back to the caller's dtype/device
        out = np.transpose(out, (0, 3, 1, 2))
        out = torch.from_numpy(np.ascontiguousarray(out))
        return out.to(dtype=img_tensor.dtype, device=img_tensor.device)
