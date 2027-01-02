"""
Universal model loader for the Real-ESRGAN compat layer.

Load order (hybrid, mirrors the --arch hybrid mode in archs2/registry.py):

    1. Read the checkpoint file (.pth / .safetensors / .onnx / .ckpt) into
       a raw state_dict, regardless of extension.
    2. Try `spandrel` first - it auto-detects architecture + hyperparameters
       for every architecture registered in its registry: 42 architectures
       with spandrel alone, 52 when the separately installed
       spandrel_extra_arches package is also installed - the universal
       loader simply uses whatever is available in the environment and
       never hard-requires it (pass ``use_extra_arches=False`` to
       guarantee those architectures never load, e.g. for commercial
       hosting)
       (ESRGAN, SPAN, OmniSR, SAFMN, HAT, DAT, SwinIR, Swin2SR, SRFormer,
       RGT, DRCT, ATD, RealCUGAN x2/x2_fast/x3/x4, PLKSR/RealPLKSR,
       RestoreFormer, RetinexFormer, SCUNet, DITN, CRAFT, MoSR, GRL, ...).
       The complete, always-current list is exposed by spandrel_arch_names()
       and printed by `python inference_realesrgan.py --list_archs`.
    3. If spandrel doesn't recognize the checkpoint (raises
       UnsupportedModelError) OR the caller passed --arch pointing at
       something only our own registry knows about, fall back to the
       hand-written archs2/ registry (RRDBNet, SRVGGCompact, RealCUGAN 2x,
       CARN, MSRN, EDSR, MDSR, SRCNN, FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN,
       DDBPN, ECBSR, SRFBN, MetaSR, RFDN, IMDN, WDSR, DRLN - kept as a safety
       net, not the primary path anymore).
    4. If neither recognizes it, raise a clear combined error.

ONNX note: spandrel and archs2/ both work on PyTorch state_dicts. .onnx
files are graph+weights, not a state_dict, so they're routed to a separate
ONNXRuntime inference wrapper instead of being shoved through the same
detector - trying to detect a PyTorch arch signature from an ONNX graph
would be unreliable and dishonest.
"""

import logging
import numpy as np
import os
import struct
import torch
import zipfile

logger = logging.getLogger('realesrgan.universal_loader')

# Module-level guard so spandrel_extra_arches.install() (which errors if
# called twice) only ever runs once per process, across every load_sr_model() call.
_EXTRA_ARCHES_INSTALLED = False


class UniversalLoadError(Exception):
    """Raised when no backend (spandrel, archs2 fallback) can load the checkpoint."""
    pass


# Machine-readable classification for models the image pipeline rejects by
# design (V1.6.5 log-driven): batch runners can auto-skip the class instead of
# counting every such run as a plain failure. 'video_stack' covers frame-
# stacked video exports (TSCUNet's 15-channel input, 5-D frame sequences).
VIDEO_STACK_MODEL = 'video_stack'


class OnnxRejectionError(ValueError):
    """A model the image pipeline cannot run, with a machine-readable classification.

    Subclasses ValueError so every existing caller that catches ValueError
    keeps working; the ``classification`` attribute lets automation (batch
    runners, the CLI's exit marker) distinguish a by-design rejection class
    such as ``video_stack`` from any other failure. ``classification`` stays
    a stable string constant - import it, never hard-code it.
    """

    def __init__(self, message, classification=None):
        super().__init__(message)
        self.classification = classification


# The explicit extension -> runtime contract of the universal loader. Detection
# itself is content-based (detect_checkpoint_format), so this map is the
# documented surface - what a user may pass, and which runtime executes it -
# not the dispatch mechanism. torch-container extensions all land in
# torch.load (zip archive or legacy pickle, either extension); .safetensors
# goes through the safetensors reader; .npz is a numpy weights archive that is
# converted to a torch state_dict on load; .onnx/.ort are graph+weights for
# ONNXRuntime and are routed to that runtime by RealESRGANer.
SUPPORTED_EXTENSIONS = {
    '.pth': 'torch (spandrel / archs2 state_dict)',
    '.pt': 'torch (spandrel / archs2 state_dict)',
    '.ckpt': 'torch (spandrel / archs2 state_dict)',
    '.bin': 'torch (HF pytorch_model.bin convention, same container)',
    '.pkl': 'torch (legacy pickle state_dict)',
    '.pth.tar': 'torch (legacy dual-extension save)',
    '.pt.tar': 'torch (legacy dual-extension save)',
    '.safetensors': 'safetensors (spandrel / archs2 state_dict)',
    '.npz': 'numpy weights archive (converted to a torch state_dict on load)',
    '.onnx': 'ONNXRuntime (graph + weights, separate runtime)',
    '.ort': 'ONNXRuntime optimized format (graph + weights, separate runtime)',
}


def supported_extensions():
    """Return the loader's extension -> runtime contract as a new dict.

    Keys are lowercase extensions (including the dot, with the legacy
    dual-extension saves as '.pth.tar'/'.pt.tar'); values name the runtime
    that actually executes the file. Detection is content-based, so a file
    with any of these extensions whose bytes belong to a different supported
    format still loads as that format.
    """
    return dict(SUPPORTED_EXTENSIONS)


# Extensions of KNOWN foreign runtimes: rejected up front with an actionable
# conversion pointer instead of a cryptic torch.load pickle error. Keras/TF
# (.h5, SavedModel dirs) and Flax (.msgpack/.flax) are NOT here - they have
# their own backends (tf_backend / jax_backend) that RealESRGANer routes to
# before ever reaching this loader.
UNRECOGNIZED_EXTENSION_HINTS = {
    '.tflite': 'TensorFlow Lite flatbuffer',
    '.engine': 'TensorRT engine (device-specific serialization)',
    '.plan': 'TensorRT engine plan (device-specific serialization)',
    '.xml': 'OpenVINO IR graph (pairs with a .bin weights file)',
    '.pdparams': 'PaddlePaddle state_dict',
    '.gguf': 'GGUF (llama.cpp-family container)',
}


def unsupported_extension_message(model_path: str) -> str:
    """Build the actionable rejection message for a known-foreign extension."""
    lower = model_path.lower()
    for ext, runtime in UNRECOGNIZED_EXTENSION_HINTS.items():
        if lower.endswith(ext):
            return (f'{model_path} is a {runtime} - this loader executes torch state_dicts '
                    f'(spandrel / archs2), safetensors, numpy .npz weight archives, and '
                    f'ONNXRuntime graphs (.onnx/.ort); Keras/TF and Flax checkpoints route '
                    f'to their own backends in RealESRGANer. Convert the model to one of '
                    f'the supported formats first - e.g. export to ONNX from its native '
                    f'framework, or re-export the state_dict as .pth - and pass the '
                    f'converted file.')
    return (f'{model_path} carries an extension this loader does not know. Supported: '
            f'{", ".join(sorted(SUPPORTED_EXTENSIONS))}.')


# ---------------------------------------------------------------------------
# Checkpoint format sniffing (content-based, not extension-based)
# ---------------------------------------------------------------------------


def looks_like_onnx_header(header: bytes) -> bool:
    """True if `header` (the first bytes of a file) looks like an ONNX protobuf.

    A serialized ONNX ModelProto always starts with field 1 (ir_version, a
    varint): tag byte 0x08 followed by a small value. The other formats this
    loader handles all start differently - torch zip archives with
    b'PK\\x03\\x04', legacy torch pickles with the \\x80 protocol marker,
    safetensors with an 8-byte header length followed by '{'. (Verified
    against real pytorch 2.x exports: the string 'ONNX' does NOT appear at a
    fixed offset, so it can't be used as a magic value.)
    """
    return len(header) >= 2 and header[0] == 0x08 and header[1] < 0x10


def detect_checkpoint_format(path: str) -> str:
    """Identify the checkpoint format from the file's magic bytes, not its name.

    Returns 'onnx', 'ort', 'safetensors', 'npz', or 'torch' (torch zip
    archives and legacy pickle checkpoints are both handled by torch.load, so
    they share one verdict).

    ORT-format models (onnxruntime's optimized format) carry the 'ORTM' magic
    at offset 4 (an int32 length prefix precedes it), a different container
    from plain ONNX protobuf, so they get their own verdict - both run on the
    ONNXRuntime path.

    Downloaded files often carry a wrong or meaningless extension (URL caches,
    Google Drive serving everything as 'download', .onnx models saved as
    .pth), so dispatching on the extension alone silently feeds ONNX bytes
    into torch.load - which crashes with an unreadable "invalid load key,
    '\\x08'" pickle error instead of a real diagnosis.

    torch zip archives and .npz weight archives BOTH start with the PK zip
    magic, so the verdict needs the zip entry names: a torch archive carries
    a 'data.pkl' entry, a numpy archive's entries all end in '.npy'.
    """
    if os.path.isdir(path):
        raise UniversalLoadError(f'{path} is a directory, not a checkpoint file.')
    if not os.path.exists(path):
        raise UniversalLoadError(f'{path} does not exist.')
    file_size = os.path.getsize(path)
    if file_size == 0:
        raise UniversalLoadError(f'{path} is empty (0 bytes) - not a loadable checkpoint.')
    with open(path, 'rb') as f:
        header = f.read(16)
    if looks_like_onnx_header(header):
        return 'onnx'
    if len(header) >= 8 and header[4:8] == b'ORTM':
        return 'ort'
    if len(header) >= 9 and header[8:9] == b'{':
        # safetensors: 8-byte little-endian header length, then a JSON '{'
        return 'safetensors'
    if header[:4] == b'PK\x03\x04':
        try:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
        except zipfile.BadZipFile:
            return 'torch'
        has_npy = any(name.endswith('.npy') for name in names)
        has_pkl = any(name.endswith('data.pkl') for name in names)
        if has_npy and not has_pkl:
            return 'npz'
    return 'torch'


def _onnx_unsupported_message(model_path: str) -> str:
    return (f'{model_path} is an ONNX/ORT-format model (detected from its bytes, not its name) - '
            f'spandrel and the archs2/ registry only load PyTorch state_dicts. RealESRGANer routes '
            f'.onnx and .ort files to an ONNXRuntime inference path automatically (requires the '
            f'onnxruntime package); alternatively use the .pth release asset of the same model, '
            f'which loads through the standard torch/spandrel pipeline.')


# Declared ONNX input element type -> numpy dtype the adapter feeds the session.
# Float64 is accepted (numerically harmless, the pipeline casts); anything outside
# this map - most importantly integer I/O exports (int8/uint8 quantized I/O) - is
# rejected up front because the 0-1 vs 0-255 sample convention cannot be verified
# from the graph alone.
_ONNX_DTYPE_MAP = {
    'tensor(float)': np.float32,
    'tensor(float16)': np.float16,
    'tensor(double)': np.float64,
}


def _onnx_input_np_dtype(type_str):
    """Map a declared ONNX input element type to the numpy dtype to feed it.

    Returns None for types outside the map (the caller rejects with a real
    diagnosis instead of letting ORT fail with a shape/dtype error).
    """
    return _ONNX_DTYPE_MAP.get(type_str)


def describe_onnx_layout(input_shape):
    """Classify a 4-D ONNX input shape as 'nchw', 'nhwc', 'nchw-ambiguous', or 'unknown'.

    Channel-count heuristics only: a static channel-sized dim at position 1
    (and not at position 3) reads NCHW; the reverse reads NHWC. Both static
    and channel-sized ('nchw-ambiguous', e.g. a 3x3 model) resolves to NCHW -
    the SR export convention - and a wrong guess fails loudly at session.run
    rather than silently.
    """
    if len(input_shape) != 4:
        return 'unknown'
    c1, c3 = input_shape[1], input_shape[3]
    _CHANNEL_SIZES = (1, 3, 4)
    c1_is_c = isinstance(c1, int) and c1 in _CHANNEL_SIZES
    c3_is_c = isinstance(c3, int) and c3 in _CHANNEL_SIZES
    if c1_is_c and not c3_is_c:
        return 'nchw'
    if c3_is_c and not c1_is_c:
        return 'nhwc'
    if c1_is_c and c3_is_c:
        return 'nchw-ambiguous'
    return 'unknown'


def _resolve_onnx_providers(providers):
    """Normalize/validate the requested execution providers against this build.

    None (default) auto-selects CUDA when available, else CPU. A string is
    split on commas; unknown names are rejected with the available list instead
    of letting ORT silently demote them at session creation. CPUExecutionProvider
    is always appended as a last-resort fallback (never removed).
    Returns (providers, available).
    """
    import onnxruntime as ort

    available = ort.get_available_providers()
    if providers is None:
        auto = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in available \
            else ['CPUExecutionProvider']
        return auto, available
    if isinstance(providers, str):
        providers = [p.strip() for p in providers.split(',') if p.strip()]
    providers = list(providers)
    if not providers:
        raise ValueError('the ONNX provider list is empty - pass at least one provider '
                         f'or leave it unset (available: {available})')
    unknown = [p for p in providers if p not in available]
    if unknown:
        raise ValueError(f'requested ONNX execution provider(s) {unknown} are not available '
                         f'in this build - available: {available}. (A listed provider can still '
                         f'fail at runtime - CUDA needs onnxruntime-gpu plus a working driver; '
                         f'watch for the CPU-fallback warning.)')
    if 'CPUExecutionProvider' not in providers:
        providers.append('CPUExecutionProvider')
    return providers, available


def _build_onnx_session_options(session_options):
    """Build an ort.SessionOptions from a plain dict (None -> ORT defaults).

    Recognized keys: intra_op_num_threads / inter_op_num_threads (ints) and
    graph_opt ('disable' | 'basic' | 'extended' | 'all'). Anything falsy keeps
    ORT's own defaults; unknown graph_opt values are rejected by name.
    """
    if not session_options:
        return None
    import onnxruntime as ort

    so = ort.SessionOptions()
    if session_options.get('intra_op_num_threads'):
        so.intra_op_num_threads = int(session_options['intra_op_num_threads'])
    if session_options.get('inter_op_num_threads'):
        so.inter_op_num_threads = int(session_options['inter_op_num_threads'])
    graph_opt = session_options.get('graph_opt')
    if graph_opt:
        levels = {
            'disable': ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            'basic': ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            'extended': ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            'all': ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        }
        if graph_opt not in levels:
            raise ValueError(f'graph_opt must be one of {sorted(levels)}, got {graph_opt!r}')
        so.graph_optimization_level = levels[graph_opt]
    return so


# ---------------------------------------------------------------------------
# Step 1: raw file -> state_dict, for every supported extension
# ---------------------------------------------------------------------------


def _read_checkpoint(model_path: str, device='cpu'):
    """Read a .pth/.ckpt/.pt/.bin/.pkl/.safetensors/.npz file into a raw state_dict
    (dict[str, Tensor]). Does NOT normalize wrapping (params_ema/params/etc) -
    callers normalize via BaseSRArch.strip_prefix() or let spandrel handle its
    own unwrapping.

    Dispatches on the file's actual bytes (detect_checkpoint_format), not the
    extension: downloaded checkpoints frequently carry a wrong extension, and
    feeding ONNX bytes to torch.load crashes with an unreadable pickle error
    instead of an actionable message.
    """
    fmt = detect_checkpoint_format(model_path)

    if fmt in ('onnx', 'ort'):
        raise UniversalLoadError(_onnx_unsupported_message(model_path))

    if fmt == 'safetensors':
        from safetensors.torch import load_file
        with open(model_path, 'rb') as f:
            header_len = struct.unpack('<Q', f.read(8))[0]
        if header_len < 1 or 8 + header_len > os.path.getsize(model_path):
            raise UniversalLoadError(f'{model_path} has a corrupt safetensors header: the header length '
                                     f'({header_len} bytes) does not fit inside the {os.path.getsize(model_path)} '
                                     f'byte file - the download is truncated or the file is not safetensors.')
        return load_file(model_path, device=device)

    if fmt == 'npz':
        # numpy weights archive -> torch state_dict. Host arrays arrive as
        # float32/float64/int64 just like a saved state_dict; non-array
        # payloads (pickled objects inside the npz) are skipped rather than
        # silently converted - a weights archive has no business carrying them.
        with np.load(model_path) as data:
            state_dict = {key: torch.from_numpy(value) for key, value in data.items() if isinstance(value, np.ndarray)}
        if not state_dict:
            raise UniversalLoadError(f'{model_path} is a valid .npz archive but contains no numpy weight '
                                     f'arrays - nothing to load as a state_dict.')
        return state_dict

    # torch zip archive or legacy pickle checkpoint, regardless of extension.
    # weights_only=True where possible: community checkpoints are
    # frequently untrusted pickle files, and full unpickling can execute
    # arbitrary code. Fall back to weights_only=False only if that fails
    # (some older checkpoints pickle non-tensor metadata alongside
    # weights), and warn loudly when doing so.
    try:
        return torch.load(model_path, map_location=device, weights_only=True)
    except Exception as e:
        logger.warning(f'[universal_loader] weights_only=True load failed for {model_path} '
                       f'({e}); retrying with weights_only=False. Only do this for '
                       f'checkpoints from a source you trust - full unpickling can '
                       f'execute arbitrary code.')
        return torch.load(model_path, map_location=device, weights_only=False)  # nosec B614 - legacy ckpt fallback


def _ensure_spandrel_extras(enabled=None):
    """Register spandrel_extra_arches exactly once per process, when present.

    Universal-loader semantics: the loader uses whatever the environment
    provides. The package is never a dependency (see requirements.txt), but
    when the user installs it its architectures join the registry
    automatically - no flag needed. ``enabled`` controls it explicitly:

    - ``None`` (default): auto-detect. Install if the package is importable;
      log a one-time info line when it is not.
    - ``False``: never activate, even if the package is installed - a
      guarantee for commercial hosting that the non-commercial / restrictively
      licensed architectures cannot load this run.
    - ``True``: same as auto, but a missing package logs a warning (someone
      explicitly asked for those architectures).

    Calling ``spandrel_extra_arches.install()`` twice raises, so the guard is
    a module global instead of relying on import machinery alone. Once
    installed it stays installed for the process lifetime - architectures
    cannot be unregistered afterwards, which is why ``False`` must be passed
    from the very first load of the run.
    """
    global _EXTRA_ARCHES_INSTALLED
    if _EXTRA_ARCHES_INSTALLED or enabled is False:
        return
    try:
        import spandrel_extra_arches

        spandrel_extra_arches.install()
        _EXTRA_ARCHES_INSTALLED = True
        logger.info('[universal_loader] spandrel_extra_arches detected and registered - '
                    'restrictive/non-commercial-licensed architectures now available '
                    '(pass use_extra_arches=False / --no_extra_arches to exclude them).')
    except ImportError:
        _EXTRA_ARCHES_INSTALLED = True
        if enabled is True:
            logger.warning('[universal_loader] use_extra_arches requested but spandrel_extra_arches '
                           'is not installed - those architectures stay unavailable. '
                           'pip install spandrel_extra_arches to enable them (review their '
                           'licenses in ATTRIBUTIONS.md first).')
        else:
            logger.debug('[universal_loader] spandrel_extra_arches not installed - '
                         'running on the spandrel main registry only.')
    except Exception as e:
        # A BROKEN extras install must degrade to the main registry, never
        # poison every load: the import itself can fail at module level in a
        # way that is not ImportError (e.g. an arch file hitting a torch API
        # removed in a newer torch), and before this guard that failure
        # aborted the whole spandrel branch and fell through to archs2/, where
        # main-registry models then failed to load at all. Recorded, not
        # swallowed: the reason lands in the log, extras stay unavailable for
        # the process, and the main registry keeps working.
        _EXTRA_ARCHES_INSTALLED = True
        logger.warning(f'[universal_loader] spandrel_extra_arches is installed but broken '
                       f'({type(e).__name__}: {e}) - it stays unavailable this run and the '
                       f'spandrel main registry is used instead. Reinstall or upgrade the '
                       f'package (review their licenses in ATTRIBUTIONS.md first).')


def spandrel_arch_names(use_extra_arches=None):
    """Return the sorted names of every architecture registered with spandrel.

    This is the primary loading backend's full support list - everything here
    is auto-detected and loaded from a raw state_dict without any manual arch
    code. The result includes the non-commercial / restrictively-licensed
    architectures when the separately installed spandrel_extra_arches package
    is present (pass ``use_extra_arches=False`` to exclude them; see README
    licensing notes before using those beyond personal or non-commercial
    projects).

    Returns
    -------
    list[str]
        Sorted architecture names (e.g. ``['ATD', 'DAT', 'ESRGAN', ...]``).
        Empty list if spandrel is not installed.
    """
    try:
        from spandrel import MAIN_REGISTRY
    except ImportError:
        return []

    _ensure_spandrel_extras(use_extra_arches)
    return sorted(support.architecture.name for support in MAIN_REGISTRY)


# ---------------------------------------------------------------------------
# Step 2/3: hybrid load - spandrel primary, archs2/ fallback
# ---------------------------------------------------------------------------


def load_sr_model(model_path: str, arch_hint: str = None, device='cpu', use_extra_arches=None, **archs2_overrides):
    """Load any supported PyTorch super-resolution checkpoint.

    Parameters
    ----------
    model_path : str
        Path to a torch-container checkpoint (.pth / .ckpt / .pt / .bin /
        .pkl / .pth.tar / .pt.tar), a .safetensors file, or a .npz numpy
        weights archive - all content-sniffed, so a wrong extension is
        tolerated. .onnx/.ort files are rejected here with a pointer to the
        ONNXRuntime path; known-foreign extensions (.h5, .tflite, .engine,
        ...) are rejected with a conversion pointer.
    arch_hint : str or None
        Optional manual architecture name.
        - If it matches a spandrel-known arch id, currently unused for
          forcing spandrel (spandrel's own detection is already
          near-exhaustive and doesn't expose a "force this arch" hook in
          its public API) - spandrel is always tried first regardless.
        - If spandrel fails to recognize the file, arch_hint is passed to
          the archs2/ fallback registry's hybrid loader (see
          ArchRegistry.load in archs2/registry.py).
    device : str
        Device to map tensors to on load ('cpu', 'cuda', 'cuda:0', ...).
    use_extra_arches : bool or None
        Control the separately installed spandrel_extra_arches registry
        (non-commercial / restrictively licensed architectures). ``None``
        (default) uses it automatically when it is installed - the universal
        loader picks up whatever the environment provides; ``False``
        guarantees those architectures never load (commercial hosting);
        ``True`` additionally warns when the package is missing. See the
        licensing notes in ATTRIBUTIONS.md.
    archs2_overrides :
        Extra kwargs forwarded to the archs2/ fallback's build() if that
        path is taken (e.g. num_block=23 to override a mis-detected count).

    Returns
    -------
    (model: nn.Module, meta: dict)
        meta always contains: {'backend': 'spandrel' | 'archs2', 'arch': str,
        'scale': int | None, 'confidence': float}
        scale is None for archs2-loaded models where the arch class doesn't
        expose it directly on the descriptor (caller should read model.scale
        if needed, RRDBNet/SRVGGCompact both set self.upscale or self.scale).
    """
    # ONNX files are graph+weights for a different runtime, not a state_dict -
    # reject them here with an actionable message rather than letting spandrel
    # fail on them with a cryptic pickle error first.
    if detect_checkpoint_format(model_path) in ('onnx', 'ort'):
        raise UniversalLoadError(_onnx_unsupported_message(model_path))

    lower_path = model_path.lower()
    if not lower_path.endswith(('.pth.tar', '.pt.tar')):
        final_ext = os.path.splitext(model_path)[1].lower()
        if final_ext in UNRECOGNIZED_EXTENSION_HINTS:
            raise UniversalLoadError(unsupported_extension_message(model_path))

    # --- Try spandrel first ---
    try:
        from spandrel import ImageModelDescriptor, ModelLoader

        _ensure_spandrel_extras(use_extra_arches)

        descriptor = ModelLoader(device=device).load_from_file(model_path)
        if not isinstance(descriptor, ImageModelDescriptor):
            raise UniversalLoadError(f'{model_path} loaded via spandrel but is not an image-to-image '
                                     f'model (got {type(descriptor).__name__}) - not usable for '
                                     f'upscaling in this pipeline.')
        model = descriptor.model
        meta = {
            'backend':
            'spandrel',
            'arch':
            descriptor.architecture.name if hasattr(descriptor.architecture, 'name') else str(descriptor.architecture),
            'scale':
            getattr(descriptor, 'scale', None),
            'confidence':
            1.0,  # spandrel's detection is exact-match based, not scored
        }
        logger.info(f'[universal_loader] Loaded via spandrel: arch={meta["arch"]}, scale={meta["scale"]}')
        return model, meta

    except ImportError:
        logger.warning('[universal_loader] spandrel is not installed - falling back to the '
                       'built-in archs2/ registry only (RRDBNet, SRVGGCompact, RealCUGAN, CARN, MSRN, EDSR, MDSR, '
                       'SRCNN, FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN, DDBPN, ECBSR, SRFBN, MetaSR, RFDN, IMDN, WDSR, '
                       'DRLN). '
                       'pip install spandrel to unlock its full architecture registry '
                       '(see spandrel_arch_names() for the exact list).')
    except Exception as e:
        # covers spandrel.UnsupportedModelError and any other load-time failure
        logger.info(f'[universal_loader] spandrel could not load {model_path} ({e}); trying archs2/ fallback.')

    # --- Fallback: archs2/ hand-written registry ---
    # ensure fallback archs are registered (import triggers their
    # ARCH2_REGISTRY.register(...) calls at module load time)
    from .archs2 import carn_arch  # noqa: F401
    from .archs2 import ddbpn_arch  # noqa: F401
    from .archs2 import drln_arch  # noqa: F401
    from .archs2 import drrn_arch  # noqa: F401
    from .archs2 import ecbsr_arch  # noqa: F401
    from .archs2 import edsr_arch  # noqa: F401
    from .archs2 import espcn_arch  # noqa: F401
    from .archs2 import fsrcnn_arch  # noqa: F401
    from .archs2 import imdn_arch  # noqa: F401
    from .archs2 import lapsrn_arch  # noqa: F401
    from .archs2 import mdsr_arch  # noqa: F401
    from .archs2 import metasr_arch  # noqa: F401
    from .archs2 import msrn_arch  # noqa: F401
    from .archs2 import rdn_arch  # noqa: F401
    from .archs2 import realcugan_arch  # noqa: F401
    from .archs2 import rfdn_arch  # noqa: F401
    from .archs2 import rrdbnet_arch  # noqa: F401
    from .archs2 import srcnn_arch  # noqa: F401
    from .archs2 import srfbn_arch  # noqa: F401
    from .archs2 import srvgg_arch  # noqa: F401
    from .archs2 import vdsr_arch  # noqa: F401
    from .archs2 import wdsr_arch  # noqa: F401
    from .archs2.registry import ARCH2_REGISTRY, AmbiguousArchError, UnknownArchError

    state_dict = _read_checkpoint(model_path, device=device)
    try:
        model, arch_name, confidence = ARCH2_REGISTRY.load(state_dict, arch_hint=arch_hint, **archs2_overrides)
    except (AmbiguousArchError, UnknownArchError) as e:
        raise UniversalLoadError(f'Could not load {model_path}: neither spandrel nor the archs2/ '
                                 f'fallback recognized this checkpoint. archs2/ error: {e}') from e

    model.to(device)
    meta = {
        'backend': 'archs2',
        'arch': arch_name,
        'scale': getattr(model, 'scale', None) or getattr(model, 'upscale', None),
        'confidence': confidence
    }
    if meta['scale'] is None:
        probed = _probe_torch_scale(model)
        if probed is not None:
            meta['scale'] = probed
            logger.info(f'[universal_loader] archs2 scale inferred by eager probe: {probed} '
                        f'(arch {arch_name} does not expose a scale attribute)')
    logger.info(f'[universal_loader] Loaded via archs2/ fallback: arch={arch_name} (confidence={confidence:.2f})')
    return model, meta


# ---------------------------------------------------------------------------
# ONNX path - separate, honest about being a different runtime
# ---------------------------------------------------------------------------


def load_onnx_model(model_path: str, providers=None, session_options=None, provider_options=None):
    """Load a .onnx super-resolution model as an ONNXRuntime InferenceSession.

    Returns (session, meta). This is NOT a torch.nn.Module - RealESRGANer
    wraps the session in ONNXSRModelAdapter so the rest of the pipeline
    (tiling, padding, alpha handling) runs unchanged, while the underlying
    difference (no autograd, no .to(device), numpy in/out) stays explicit.

    meta contains: backend, arch, input_name, output_name, input_shape (rank
    and dimensions), input_dtype (the numpy dtype the session must be fed),
    providers (the ACTUAL providers ORT gave the session - a requested CUDA
    provider can be silently demoted), and 'scale' - inferred statically when
    the graph exposes integer input/output sizes, otherwise by running a small
    probe through the session (needed because most exports use fully dynamic
    dimensions). 'scale' is None when the probe fails; callers should then
    require an explicit scale.

    Parameters
    ----------
    providers : None | str | list[str]
        Execution providers (comma string or list). None auto-selects CUDA
        when available, else CPU; unknown names are REJECTED with the
        available list (ORT would otherwise silently demote them);
        CPUExecutionProvider is always appended as a last-resort fallback.
    session_options : dict | None
        {'intra_op_num_threads': int, 'inter_op_num_threads': int,
         'graph_opt': 'disable'|'basic'|'extended'|'all'} - anything falsy
        keeps ORT's own defaults.
    provider_options : list[dict] | None
        Forwarded to ORT (e.g. [{'device_id': 0}] for a specific CUDA device).

    Raises ValueError with an actionable message for ONNX models this image
    pipeline genuinely cannot run - frame-stacked video models (5-D input,
    or a 4-D input with a multiple-of-3 channel count above 3, e.g. TSCUNet's
    15-channel = 5-frame input), channels-LAST (NHWC) exports, fixed batch
    sizes other than 1, multi-input models, integer/quantized I/O exports,
    and unknown requested providers.
    """
    import onnxruntime as ort

    providers, _available = _resolve_onnx_providers(providers)
    so = _build_onnx_session_options(session_options)

    session = ort.InferenceSession(model_path, providers=providers, provider_options=provider_options, sess_options=so)
    session_inputs = session.get_inputs()
    input_meta = session_inputs[0]
    input_shape = list(input_meta.shape)
    rank = len(input_shape)

    if len(session_inputs) > 1:
        extra = [i.name for i in session_inputs[1:]]
        raise ValueError(f'{model_path} declares {len(session_inputs)} inputs (beyond the first: {extra}) - '
                         f'this pipeline feeds a single NCHW image tensor. Merge the inputs or re-export '
                         f'a single-input model.')
    if rank == 5:
        channels = input_shape[1]
        frames = None
        if isinstance(channels, int) and channels % 3 == 0:
            frames = channels // 3
        hint = f' (channels={channels}, i.e. {frames} stacked frames x RGB)' \
            if frames else f' (channels={channels})'
        raise OnnxRejectionError(
            f'{model_path} is a video ONNX model: its input is a 5-D frame sequence{hint}, '
            f'not a single image. This image pipeline cannot run it as-is - use the model\'s '
            f'dedicated video tool (e.g. Kim2091\'s SCUNet for TSCUNet/SCUNet-video releases), '
            f'a video backend, or a single-frame (4-D input) export of the same model.',
            classification=VIDEO_STACK_MODEL)
    if rank != 4:
        raise ValueError(f'{model_path} has an unsupported ONNX input rank {rank} '
                         f'(shape={input_shape}); expected a 4-D image input [batch, channels, height, width].')

    layout = describe_onnx_layout(input_shape)
    if layout == 'nhwc':
        raise ValueError(f'{model_path} declares a channels-LAST (NHWC) input {input_shape} - this pipeline '
                         f'feeds NCHW. Re-export with NCHW axes (pytorch exports are NCHW by default) or '
                         f'wrap the model with input/output transposes before running it here.')
    batch = input_shape[0]
    if isinstance(batch, int) and batch != 1:
        raise ValueError(f'{model_path} fixes the batch dimension at {batch} - this pipeline runs one image '
                         f'per session.run(). Re-export with a dynamic batch axis (symbolic dim) or batch 1.')

    # 4-D but non-image channel counts: frame-stacked video models ship as
    # [batch, 5*3, H, W] (e.g. TSCUNet's 15-channel input), and grayscale or
    # other channel layouts would fail later with an unreadable ORT error
    # - reject them here where the diagnosis is still possible.
    channels = input_shape[1]
    if isinstance(channels, int) and channels != 3:
        if channels % 3 == 0 and channels > 3:
            frames = channels // 3
            raise OnnxRejectionError(
                f'{model_path} is a frame-stacked video ONNX model: its input expects {channels} '
                f'channels ({frames} stacked frames x RGB), not a single 3-channel image. This '
                f'image pipeline cannot run it as-is - use the model\'s dedicated video tool '
                f'(e.g. Kim2091\'s SCUNet for TSCUNet/SCUNet-video releases), a video backend, or '
                f'a single-frame (3-channel) export of the same model.',
                classification=VIDEO_STACK_MODEL)
        raise ValueError(f'{model_path} expects {channels} input channels, but this pipeline feeds 3-channel '
                         f'(RGB/BGR) images. A matching single-image export is needed.')

    input_dtype = _onnx_input_np_dtype(input_meta.type)
    if input_dtype is None:
        raise ValueError(f'{model_path} declares input element type "{input_meta.type}" - unsupported here. '
                         f'Float exports (float32/float16/float64) run as-is; integer-I/O quantized exports '
                         f'(int8/uint8 input) are rejected because the 0-1 vs 0-255 sample convention cannot '
                         f'be verified from the graph - use a quantized model whose I/O stays float '
                         f'(QDQ/dynamic-quantization exports do).')
    if np.dtype(input_dtype).itemsize == 8 and input_dtype != np.float64:
        # defensive - the map currently holds no 8-byte integer types
        raise ValueError(f'{model_path} declares input dtype {input_dtype} - unsupported.')

    session_outputs = session.get_outputs()
    if len(session_outputs) > 1:
        ignored = [o.name for o in session_outputs[1:]]
        logger.warning(f'[universal_loader] {model_path} declares {len(session_outputs)} outputs - '
                       f'using the first ({session_outputs[0].name}); ignored: {ignored}.')
    output_name = session_outputs[0].name
    meta = {
        'backend': 'onnxruntime',
        # callers log meta['arch'] for every backend; ONNX has no arch detector,
        # so the runtime itself is the identifying name here
        'arch': 'ONNX',
        'input_name': input_meta.name,
        'output_name': output_name,
        'input_shape': input_shape,
        'input_dtype': input_dtype,
        'providers': session.get_providers(),
        'scale': None,
    }

    # Infer the upscale factor. Static integer dims first (cheap), then a
    # probe run for fully dynamic graphs - most pytorch exports declare
    # every spatial dimension dynamic, so the probe is the common case.
    in_h, in_w = input_shape[2], input_shape[3]
    out_h, out_w = (None, None)
    try:
        output_shape = list(session_outputs[0].shape)
        if len(output_shape) == 4:
            out_h, out_w = output_shape[2], output_shape[3]
    except Exception:  # best-effort metadata read - absence just leaves scale to the probe  # nosec B110
        pass
    if all(isinstance(d, int) for d in (in_h, in_w, out_h, out_w)) and in_h and in_w:
        if out_h % in_h == 0 and out_w % in_w == 0 and out_h // in_h == out_w // in_w:
            meta['scale'] = out_h // in_h
    if meta['scale'] is None:
        meta['scale'] = _probe_onnx_scale(session, meta)
    return session, meta

    if rank == 5:
        channels = input_shape[1]
        frames = None
        if isinstance(channels, int) and channels % 3 == 0:
            frames = channels // 3
        hint = f' (channels={channels}, i.e. {frames} stacked frames x RGB)' \
            if frames else f' (channels={channels})'
        raise OnnxRejectionError(
            f'{model_path} is a video ONNX model: its input is a 5-D frame sequence{hint}, '
            f'not a single image. This image pipeline cannot run it as-is - use the model\'s '
            f'dedicated video tool (e.g. Kim2091\'s SCUNet for TSCUNet/SCUNet-video releases), '
            f'a video backend, or a single-frame (4-D input) export of the same model.',
            classification=VIDEO_STACK_MODEL)
    if rank != 4:
        raise ValueError(f'{model_path} has an unsupported ONNX input rank {rank} '
                         f'(shape={input_shape}); expected a 4-D image input [batch, channels, height, width].')

    # 4-D but non-image channel counts: frame-stacked video models ship as
    # [batch, 5*3, H, W] (e.g. TSCUNet's 15-channel input), and grayscale or
    # other channel layouts would fail later with an unreadable ORT error
    # - reject them here where the diagnosis is still possible.
    channels = input_shape[1]
    if isinstance(channels, int) and channels != 3:
        if channels % 3 == 0 and channels > 3:
            frames = channels // 3
            raise OnnxRejectionError(
                f'{model_path} is a frame-stacked video ONNX model: its input expects {channels} '
                f'channels ({frames} stacked frames x RGB), not a single 3-channel image. This '
                f'image pipeline cannot run it as-is - use the model\'s dedicated video tool '
                f'(e.g. Kim2091\'s SCUNet for TSCUNet/SCUNet-video releases), a video backend, or '
                f'a single-frame (3-channel) export of the same model.',
                classification=VIDEO_STACK_MODEL)
        raise ValueError(f'{model_path} expects {channels} input channels, but this pipeline feeds 3-channel '
                         f'(RGB/BGR) images. A matching single-image export is needed.')

    output_name = session.get_outputs()[0].name
    meta = {
        'backend': 'onnxruntime',
        # callers log meta['arch'] for every backend; ONNX has no arch detector,
        # so the runtime itself is the identifying name here
        'arch': 'ONNX',
        'input_name': input_meta.name,
        'output_name': output_name,
        'input_shape': input_shape,
        'providers': session.get_providers(),
        'scale': None,
    }

    # Infer the upscale factor. Static integer dims first (cheap), then a
    # probe run for fully dynamic graphs - most pytorch exports declare
    # every spatial dimension dynamic, so the probe is the common case.
    in_h, in_w = input_shape[2], input_shape[3]
    out_h, out_w = (None, None)
    try:
        output_shape = list(session.get_outputs()[0].shape)
        if len(output_shape) == 4:
            out_h, out_w = output_shape[2], output_shape[3]
    except Exception:  # best-effort metadata read - absence just leaves scale to the probe  # nosec B110
        pass
    if all(isinstance(d, int) for d in (in_h, in_w, out_h, out_w)) and in_h and in_w:
        if out_h % in_h == 0 and out_w % in_w == 0 and out_h // in_h == out_w // in_w:
            meta['scale'] = out_h // in_h
    if meta['scale'] is None:
        meta['scale'] = _probe_onnx_scale(session, meta)
    return session, meta


def _probe_torch_scale(model):
    """Determine a torch model's upscale factor by running a tiny zero input.

    Best-effort fallback for archs2/ modules that build their upsampler
    correctly but never store a scale attribute (V1.6.4 log-driven fix: the
    official edsr_baseline_x4 release loaded fine but reported scale None,
    so a perfectly runnable run crashed with 'Could not infer scale'). A
    3x64x64 zero tensor goes in, the integer spatial ratio comes out. Any
    failure - grayscale input, unusual forward signature, non-integer or
    implausible ratio - returns None and the caller keeps requiring an
    explicit scale; nothing is ever guessed.
    """
    import torch

    try:
        was_training = model.training
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 64, 64))
        if was_training:
            model.train()
        out_h, out_w = int(out.shape[-2]), int(out.shape[-1])
        if out_h <= 0 or out_w <= 0 or out_h % 64 or out_w % 64:
            return None
        scale = out_h // 64
        if scale != out_w // 64 or not 1 <= scale <= 16:
            return None
        return scale
    except Exception:  # best-effort metadata probe - failure leaves scale None  # nosec B110
        return None


_ONNX_PROBE_SIZES = (64, 128, 256)


def _probe_onnx_scale(session, meta):
    """Determine an ONNX model's upscale factor by running tiny zero inputs.

    Only used when the graph's dimensions are dynamic. Returns None when
    every probe size fails (some fixed-size models accept only specific
    input shapes) - callers then require an explicit scale from the user.
    """
    probe_logger = logging.getLogger('realesrgan.universal_loader')
    channels = meta['input_shape'][1]
    if not isinstance(channels, int):
        channels = 3
    dtype = meta.get('input_dtype')
    if dtype is None:
        dtype = np.float16 if 'float16' in session.get_inputs()[0].type else np.float32
    for size in _ONNX_PROBE_SIZES:
        try:
            x = np.zeros((1, channels, size, size), dtype=dtype)
            out = session.run([meta['output_name']], {meta['input_name']: x})[0]
        except Exception:  # probe sizes that the model rejects are skipped, not fatal  # nosec B112
            continue
        if out.ndim == 4 and out.shape[2] % size == 0 and out.shape[2] // size == out.shape[3] // size:
            scale = out.shape[2] // size
            probe_logger.info(f'[universal_loader] ONNX scale inferred by probe: {scale} '
                              f'(probe {size}x{size} -> {out.shape[2]}x{out.shape[3]})')
            return scale
    probe_logger.warning(f'[universal_loader] could not infer the ONNX upscale factor by probing '
                         f'sizes {_ONNX_PROBE_SIZES} - callers must provide an explicit scale.')
    return None


class ONNXSRModelAdapter:
    """Adapt an ONXRuntime InferenceSession to the nn.Module call surface that
    RealESRGANer uses (``model(tensor) -> tensor``).

    RealESRGANer keeps its entire pipeline - pre-pad/mod-pad, tiling with OOM
    retry, alpha-channel handling, finalize/denormalize - and only the single
    forward call is swapped for ``session.run(...)``: torch tensor in is
    converted to the session's declared input dtype, and the numpy output is
    converted back to the caller's torch dtype/device. ``eval``/``to``/
    ``half`` are no-ops returning self so the standard post-load calls
    (``model.eval()``, ``model.to(device)``) work unchanged; ONNXRuntime owns
    device selection through its providers and the input dtype is dictated by
    the session, not by ``half``.
    """

    def __init__(self, session, meta):
        self.session = session
        self.scale = meta.get('scale')
        self._input_name = meta['input_name']
        self._output_name = meta['output_name']
        declared = meta.get('input_dtype')
        self._np_dtype = declared if declared is not None \
            else (np.float16 if 'float16' in session.get_inputs()[0].type else np.float32)
        # Static channel count, when the graph declares one - used to fail
        # fast with a real diagnosis instead of an unreadable ORT shape error.
        channels = meta['input_shape'][1] if len(meta.get('input_shape', [])) == 4 else None
        self._input_channels = channels if isinstance(channels, int) else None

    def eval(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def half(self):
        return self

    def __call__(self, img_tensor):
        x = img_tensor.detach().cpu().numpy()
        if self._input_channels is not None and x.shape[1] != self._input_channels:
            expected = self._input_channels
            video_hint = ''
            if expected % 3 == 0 and expected > 3:
                video_hint = f' ({expected // 3} stacked frames x RGB - a frame-stacked video model)'
            raise ValueError(f'this ONNX model expects {expected} input channels{video_hint}, '
                             f'got {x.shape[1]} - single-image inference is not possible.')
        if x.dtype != self._np_dtype:
            x = x.astype(self._np_dtype, copy=False)
        (out, ) = self.session.run([self._output_name], {self._input_name: np.ascontiguousarray(x)})
        out = torch.from_numpy(np.ascontiguousarray(out))
        return out.to(dtype=img_tensor.dtype, device=img_tensor.device)
