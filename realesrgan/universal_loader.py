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
       DDBPN, ECBSR, SRFBN, MetaSR, RFDN, IMDN, WDSR, DRLN, LIIF, LTE, BSRN,
       MWCNN, RLFN, TTSR, SRFlow, ClassSR, USRNet, SRNO, FBCNN, PromptIR, AirNet, ZSSR, ISTA-Net, DFCAN, waifu2x, DPIR, LatticeNet, MambaIR, MambaIRv2, VQFR v1/v2, SOUP-GAN - kept as a;
       plus the model-free Anime4K and FSR 1
       safety net, not the primary path anymore; LIIF/LTE/SRNO add
       arbitrary-scale (continuous magnification) inference, TTSR adds
       reference-based texture transformer inference, SRFlow adds stochastic
       normalizing-flow sampling with mean/std uncertainty maps
       (NON-COMMERCIAL), ClassSR adds per-tile class routing across three
       RCAN widths (NON-COMMERCIAL), USRNet adds non-blind deep-unfolding
       inference (kernel + noise aware) and FBCNN adds blind JPEG artifact
       removal with a predicted quality factor, PromptIR all-in-one prompt
       restoration (NON-COMMERCIAL), AirNet all-in-one degradation-guided
       restoration (NON-COMMERCIAL), ZSSR zero-shot deep-internal-learning SR
       (per-image training, NON-COMMERCIAL), ISTA-Net deep unfolding for CS
       reconstruction (NON-COMMERCIAL), DFCAN microscopy SR (MIT), the waifu2x
       anime family upconv_7 / vgg_7 / upcunet / cunet (MIT, the author's own
       nunif PyTorch port), DPIR plug-and-play denoiser-prior SISR (MIT, the
       HQS loop around the DRUNet denoiser), MambaIRv2 attentive state-space
       restoration (Apache-2.0, the CVPR 2025 successor of MambaIR), VQFR v1+v2
       VQ-dictionary blind face restoration (Apache-2.0), SOUP-GAN 2.5D
       MRI/CT slice-refinement GAN (BSD-3-Clause, official TF SavedModels
       converted via scripts/convert_soupgan_tf.py), the model-free Anime4K
       realtime anime CNN x2 family (MIT, weights parsed from the official
       GLSL shaders, variant=s/m embedded; L/VL/UL via
       scripts/convert_anime4k_glsl.py) and the model-free AMD FSR 1
       (EASU + RCAS, MIT) real-time game-upscaling algorithm - the two
       model-free entries with no weights at all, selected explicitly via
       --arch fsr1 / --arch anime4k.
    4. If neither recognizes it, raise a clear combined error.

ONNX note: spandrel and archs2/ both work on PyTorch state_dicts. .onnx
files are graph+weights, not a state_dict, so they're routed to a separate
ONNXRuntime inference wrapper instead of being shoved through the same
detector - trying to detect a PyTorch arch signature from an ONNX graph
would be unreliable and dishonest.
"""

import logging
import os
import torch

# Module-level guard so spandrel_extra_arches.install() (which errors if
# called twice) only ever runs once per process, across every load_sr_model() call.
_EXTRA_ARCHES_INSTALLED = False

logger = logging.getLogger('realesrgan.universal_loader')


class UniversalLoadError(Exception):
    """Raised when no backend (spandrel, archs2 fallback) can load the checkpoint."""
    pass


# ---------------------------------------------------------------------------
# Step 1: raw file -> state_dict, for every supported extension
# ---------------------------------------------------------------------------


def _read_checkpoint(model_path: str, device='cpu'):
    """Read a .pth/.ckpt/.pt/.safetensors file into a raw state_dict (dict[str, Tensor]).
    Does NOT normalize wrapping (params_ema/params/etc) - callers normalize
    via BaseSRArch.strip_prefix() or let spandrel handle its own unwrapping.
    """
    ext = os.path.splitext(model_path)[1].lower()

    if ext == '.safetensors':
        from safetensors.torch import load_file
        return load_file(model_path, device=device)

    if ext in ('.pth', '.ckpt', '.pt'):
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

    raise UniversalLoadError(f'Unsupported checkpoint extension "{ext}" for state_dict loading. '
                             f'Supported: .pth, .ckpt, .pt, .safetensors. Use load_onnx_model() '
                             f'for .onnx files instead.')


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
        Path to a .pth / .ckpt / .pt / .safetensors file.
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
                       'DRLN, LIIF, LTE, BSRN, MWCNN, RLFN, TTSR, SRFlow, ClassSR, USRNet, SRNO, FBCNN, PromptIR, AirNet, ZSSR, ISTANet, DFCAN, waifu2x (upconv_7/vgg_7/upcunet/cunet), FSR1, DPIR, LatticeNet, MambaIR, MambaIRv2, VQFR v1/v2, SOUP-GAN, Anime4K). '
                       'pip install spandrel to unlock its full architecture registry '
                       '(see spandrel_arch_names() for the exact list).')
    except Exception as e:
        # covers spandrel.UnsupportedModelError and any other load-time failure
        logger.info(f'[universal_loader] spandrel could not load {model_path} ({e}); trying archs2/ fallback.')

    # --- Fallback: archs2/ hand-written registry ---
    # ensure fallback archs are registered (import triggers their
    # ARCH2_REGISTRY.register(...) calls at module load time)
    from .archs2 import airnet_arch  # noqa: F401
    from .archs2 import anime4k_arch  # noqa: F401
    from .archs2 import carn_arch  # noqa: F401
    from .archs2 import classsr_arch  # noqa: F401
    from .archs2 import ddbpn_arch  # noqa: F401
    from .archs2 import dpir_arch  # noqa: F401
    from .archs2 import dfcan_arch  # noqa: F401
    from .archs2 import drln_arch  # noqa: F401
    from .archs2 import drrn_arch  # noqa: F401
    from .archs2 import ecbsr_arch  # noqa: F401
    from .archs2 import edsr_arch  # noqa: F401
    from .archs2 import espcn_arch  # noqa: F401
    from .archs2 import fbcnn_arch  # noqa: F401
    from .archs2 import fsr1_arch  # noqa: F401
    from .archs2 import fsrcnn_arch  # noqa: F401
    from .archs2 import imdn_arch  # noqa: F401
    from .archs2 import latticenet_arch  # noqa: F401
    from .archs2 import istanet_arch  # noqa: F401
    from .archs2 import lapsrn_arch  # noqa: F401
    from .archs2 import liif_arch  # noqa: F401
    from .archs2 import lte_arch  # noqa: F401
    from .archs2 import bsrn_arch  # noqa: F401
    from .archs2 import mambair_arch  # noqa: F401
    from .archs2 import mambairv2_arch  # noqa: F401
    from .archs2 import metasr_arch  # noqa: F401
    from .archs2 import msrn_arch  # noqa: F401
    from .archs2 import mwcnn_arch  # noqa: F401
    from .archs2 import promptir_arch  # noqa: F401
    from .archs2 import rdn_arch  # noqa: F401
    from .archs2 import realcugan_arch  # noqa: F401
    from .archs2 import rlfn_arch  # noqa: F401
    from .archs2 import rfdn_arch  # noqa: F401
    from .archs2 import rrdbnet_arch  # noqa: F401
    from .archs2 import srcnn_arch  # noqa: F401
    from .archs2 import srflow_arch  # noqa: F401
    from .archs2 import srfbn_arch  # noqa: F401
    from .archs2 import srno_arch  # noqa: F401
    from .archs2 import srvgg_arch  # noqa: F401
    from .archs2 import ttsr_arch  # noqa: F401
    from .archs2 import soupgan_arch  # noqa: F401
    from .archs2 import usrnet_arch  # noqa: F401
    from .archs2 import vdsr_arch  # noqa: F401
    from .archs2 import vqfr_arch  # noqa: F401
    from .archs2 import waifu2x_arch  # noqa: F401
    from .archs2 import wdsr_arch  # noqa: F401
    from .archs2 import zssr_arch  # noqa: F401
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
    logger.info(f'[universal_loader] Loaded via archs2/ fallback: arch={arch_name} (confidence={confidence:.2f})')
    return model, meta


# ---------------------------------------------------------------------------
# ONNX path - separate, honest about being a different runtime
# ---------------------------------------------------------------------------


def load_onnx_model(model_path: str, providers=None):
    """Load a .onnx super-resolution model as an ONNXRuntime InferenceSession.

    Returns (session, meta). This is NOT a torch.nn.Module - the caller
    (inference_realesrgan.py) needs a separate code path for ONNX inference
    (session.run(...) instead of model(tensor)), since mixing this behind
    the same call signature as load_sr_model() would hide a real
    behavioral difference (no autograd, no .to(device), numpy in/out).
    """
    import onnxruntime as ort

    if providers is None:
        available = ort.get_available_providers()
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in available \
            else ['CPUExecutionProvider']

    session = ort.InferenceSession(model_path, providers=providers)
    input_meta = session.get_inputs()[0]
    meta = {
        'backend': 'onnxruntime',
        'input_name': input_meta.name,
        'input_shape': input_meta.shape,
        'providers': session.get_providers(),
    }
    return session, meta
