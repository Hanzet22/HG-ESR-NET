"""Supporting Precision Mechanism (SPM) - first tested slice.

Capability discovery and precision resolution for the runtimes THIS repository
can actually drive today (ROADMAP 3.1 Hardware Capability Discovery, 3.2
Precision and Format Registry, 3.4 Precision Resolver), under ROADMAP 10's
evidence discipline: a format named in the roadmap that has no execution path
here is registered-but-not-executable and must never be reported as supported.

What this module is:

  - DTYPE_REGISTRY: the five format labels the runtime can touch today, each
    with the metadata the roadmap demands (torch dtype name, ONNX element
    type, numpy dtype, category) plus a notes field citing WHERE the runtime
    touches it (realesrgan/utils.py, realesrgan/universal_loader.py, and the
    test files that prove each path).
  - EXOTIC_ROADMAP_FORMATS: the ROADMAP 4 formats deliberately excluded from
    the registry. Every name here is registered-but-not-executable: it appears
    in ROADMAP 4's coverage families, but no code path in this repository can
    execute it today, and this module makes no support claim for any of them
    (ROADMAP 10: "Roadmap announcements and vendor claims must remain labeled
    as such until independently demonstrated").
  - discover_capabilities(): what THIS process can actually do - versions,
    devices, providers, and a per-format executable map computed from live
    probes, never from hardcoded version guesses (bf16 support, CPU fp16 conv,
    and CUDA availability are all probed in-process).
  - resolve_precision(): the precision policy as code. It returns a
    PrecisionDecision - the decision object IS the disclosure; the resolver
    never silently changes precision (ROADMAP 3.4: requested, effective, and
    accumulation precision stay distinguishable; ROADMAP 11.5 "Transparent
    precision").
  - capability_report(): the human-readable report the notebook / CLI print.

Import-light by design (matching realesrgan/telemetry.py): no backend is
imported at module import time - torch / onnxruntime / jax are imported
lazily inside the functions that need them, so tooling can import this module
in an ONNX-only or torch-only environment and still get honest answers about
what is missing. Consequence: DTYPE_REGISTRY stores the torch dtype NAME
('float16'), not the torch.dtype object; torch_dtype_for(label) resolves it.

Honest exclusions (ROADMAP 10):

  - Every name in EXOTIC_ROADMAP_FORMATS is registered-but-not-executable.
    Naming them is roadmap bookkeeping so the roadmap's scope is visible next
    to the runtime's real reach - it is NOT a claim of support, emulation, or
    planned priority.
  - fp64 is deliberately absent from DTYPE_REGISTRY as well: the ONNX loader
    accepts tensor(double) session I/O as a passthrough
    (realesrgan/universal_loader.py _ONNX_DTYPE_MAP), but no double-precision
    execution path is validated here, so the resolver refuses to name one
    rather than silently relabeling a double graph as fp32.
  - Accumulation precision in PrecisionDecision comes from upstream-documented
    backend semantics (cuDNN/cuBLAS fp16/bf16 tensor-core accumulation, ONNX
    QOperator int32 accumulation), never from measurements made in this repo.
    Entries set to None mean "not introspectable here" - do not assume.

Policy table encoded in resolve_precision() (each rule cites the repo
evidence it encodes):

  requested='fp16', backend='torch-cpu'    -> effective='fp32'. torch CPU conv
      kernels do not implement fp16 ("slow_conv2d_cpu not implemented for
      'Half'"); docs/FAQ.md documents the --fp32 requirement as the repo's
      existing real behavior. The resolver discloses fp32 as the only
      precision a successful torch-cpu run actually executes, instead of
      reporting a decision that would crash at inference.
  requested='fp16', backend='torch-cuda'   -> effective='fp16' when
      torch.cuda.is_available() (the RealESRGANer(half=True) .half() path,
      realesrgan/utils.py); when CUDA is unavailable the runtime silently
      selects CPU (RealESRGANer.__init__), so the torch-cpu rule applies and
      the decision records that.
  requested='fp32'                         -> effective='fp32' exactly, on
      every torch backend (also when the device falls back to CPU - the
      precision itself is honored; the device change is disclosed in notes).
  requested='bf16', backend='torch-cuda'   -> effective='bf16' when
      torch.cuda.is_bf16_supported() (probed live, not hardcoded), else fp32
      fallback with the reason recorded.
  requested='bf16', backend='torch-cpu'    -> effective='fp32': no bf16
      execution path is validated in this repo. A probe may pass on recent
      torch builds; a probe is not a validated path (ROADMAP 10).
  backend='onnxruntime' (any request)      -> effective follows the SESSION's
      declared input dtype - the adapter's existing rule (realesrgan/utils.py
      forces half=False on the ONNX path; docs/FAQ.md: "the fp16 toggle does
      not apply to ONNX models - the input dtype follows what the session
      declares"). session_input_dtype is therefore REQUIRED on this backend.
  unknown requested / backend / model_dtype -> ValueError listing the valid
      values.
"""

import platform
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# Deliberately NO backend imports here (torch / onnxruntime / jax / cv2) -
# see the module docstring's import-light note.

VALID_PRECISION_REQUESTS = ('fp32', 'fp16', 'bf16')
VALID_BACKENDS = ('torch-cpu', 'torch-cuda', 'onnxruntime')
VALID_MODEL_DTYPES = ('float32', 'float16', 'bf16', 'float64')

# ---------------------------------------------------------------------------
# Precision and Format Registry (ROADMAP 3.2)
# ---------------------------------------------------------------------------
#
# The labels the RUNTIME can actually touch today. Each entry's notes field
# cites the evidence: where in the repo the format is exercised and which test
# proves it. torch_dtype is the torch dtype NAME (resolved by
# torch_dtype_for()); None means no torch path exists for this format.

DTYPE_REGISTRY = {
    'fp32': {
        'label': 'fp32',
        'torch_dtype': 'float32',
        'onnx_type': 'tensor(float)',
        'numpy_dtype': np.float32,
        'category': 'float',
        'notes': 'the pipeline\'s working dtype: pre_process() casts the input .float() '
                 '(realesrgan/utils.py) and every successful torch run executes it; the ONNX '
                 'adapter feeds tensor(float) sessions as-is (universal_loader._ONNX_DTYPE_MAP)',
    },
    'fp16': {
        'label': 'fp16',
        'torch_dtype': 'float16',
        'onnx_type': 'tensor(float16)',
        'numpy_dtype': np.float16,
        'category': 'float',
        'notes': 'torch path: RealESRGANer(half=True) calls .half() on model and input '
                 '(realesrgan/utils.py __init__/pre_process). CPU torch fp16 is NOT a validated '
                 'path - docs/FAQ.md documents "slow_conv2d_cpu not implemented for \'Half\'" and '
                 'the --fp32 requirement; resolve_precision routes torch-cpu fp16 requests to '
                 'fp32. ONNX path: see fp16-onnx-io.',
    },
    'bf16': {
        'label': 'bf16',
        'torch_dtype': 'bfloat16',
        'onnx_type': None,
        'numpy_dtype': None,
        'category': 'float',
        'notes': 'numpy has no bfloat16 dtype (hence numpy_dtype None). ONNX does define '
                 'tensor(bfloat16), but the repo\'s adapter accepts only tensor(float) / '
                 'tensor(float16) / tensor(double) (_ONNX_DTYPE_MAP), so the ONNX path cannot '
                 'touch bf16 today. No bf16 execution path is validated in this repo; '
                 'discover_capabilities() probes torch support live and records it, which is a '
                 'capability check - not a validated path (ROADMAP 10).',
    },
    'int8-quantized-onnx': {
        'label': 'int8-quantized-onnx',
        'torch_dtype': None,
        'onnx_type': 'tensor(int8)',
        'numpy_dtype': np.int8,
        'category': 'int',
        'notes': 'int8 arithmetic INSIDE an ONNX graph (QOperator/QDQ quantized exports): proven '
                 'runnable end-to-end by test_onnx_conformance.py with FLOAT session I/O. Exports '
                 'declaring integer session I/O are rejected up front (universal_loader) because '
                 'the 0-1 vs 0-255 sample convention cannot be verified from the graph alone. '
                 'torch_dtype None: no torch quantized execution path exists in this repo.',
    },
    'fp16-onnx-io': {
        'label': 'fp16-onnx-io',
        'torch_dtype': None,
        'onnx_type': 'tensor(float16)',
        'numpy_dtype': np.float16,
        'category': 'float',
        'notes': 'a DISTINCT execution path from the fp16 label, kept separate so the precision '
                 'decision\'s owner stays visible: ONNXRuntime owns precision - the session\'s '
                 'declared tensor(float16) input decides what is fed (universal_loader, '
                 'test_onnx_fp16.py), RealESRGANer forces half=False on this path '
                 '(realesrgan/utils.py _init_onnx_model), and the --fp32 / half flag is advisory. '
                 'torch_dtype None: torch does not run this path.',
    },
}

# ROADMAP 4 formats deliberately EXCLUDED from DTYPE_REGISTRY: registered-but-
# not-executable. This constant exists so the roadmap's scope stays visible
# next to the runtime's real reach; listing a name here is bookkeeping, not a
# claim of support, emulation, or planned priority (ROADMAP 10). Registry
# labels and this tuple must stay disjoint - the tests enforce it.
EXOTIC_ROADMAP_FORMATS = (
    'FP128', 'TF32',
    'FP8-E4M3', 'FP8-E5M2', 'FP6-E3M2', 'FP6-E2M3',
    'FP4-E2M1', 'FP3', 'FP2',
    'E8M0', 'UE8M0',
    'MXFP8', 'MXFP6', 'MXFP4', 'MXINT8', 'NVFP4',
    'INT2', 'INT3', 'INT4', 'INT5', 'INT6', 'INT7',
    'NF4',
    'POSIT', 'TAKUM', 'DLFLOAT', 'FLEXPOINT', 'BLOCK-FLOATING-POINT',
    'GGUF-K-QUANTS',
)


def torch_dtype_for(label):
    """Resolve a registry label to the real torch.dtype object.

    Imports torch lazily (see the module docstring). Returns None for labels
    with no torch path (int8-quantized-onnx, fp16-onnx-io). Raises ValueError
    for unknown labels.
    """
    entry = DTYPE_REGISTRY.get(label)
    if entry is None:
        raise ValueError(f'unknown registry label {label!r}; valid labels: '
                         f'{", ".join(DTYPE_REGISTRY)}')
    if entry['torch_dtype'] is None:
        return None
    import torch
    return getattr(torch, entry['torch_dtype'])


# ---------------------------------------------------------------------------
# Lazy imports and live probes (ROADMAP 3.1: distinguish advertised capability
# from the capability the installed software stack actually exposes)
# ---------------------------------------------------------------------------

def _import_torch():
    try:
        import torch
        return torch
    except Exception:
        return None


def _import_onnxruntime():
    try:
        import onnxruntime
        return onnxruntime
    except Exception:
        return None


def _probe_cpu_bf16(torch):
    """Probe whether torch can construct bf16 tensors and matmul them on CPU.

    A live probe, not a version guess: torch gained CPU bf16 coverage
    incrementally across releases, so the honest answer is "try it and see".
    The result is a capability check - NOT a validated execution path.
    """
    try:
        a = torch.eye(4, dtype=torch.bfloat16)
        ok = bool((a @ a).dtype == torch.bfloat16)
        return {'ok': ok, 'detail': 'bf16 construct + matmul on CPU succeeded'}
    except Exception as e:
        return {'ok': False, 'detail': f'{type(e).__name__}: {str(e)[:120]}'}


def _probe_cpu_fp16_conv(torch):
    """Probe whether torch's CPU conv2d accepts float16 on this build.

    The slow_conv2d_cpu limitation (docs/FAQ.md) is torch-version-dependent:
    on some builds the conv raises, on others it succeeds. Recording the live
    truth keeps the constraint line evidence-backed instead of doc-cited.
    """
    try:
        torch.nn.functional.conv2d(
            torch.zeros(1, 1, 4, 4, dtype=torch.float16),
            torch.zeros(1, 1, 3, 3, dtype=torch.float16))
        return {'ok': True, 'detail': 'float16 conv2d on CPU succeeded on this torch build'}
    except Exception as e:
        return {'ok': False, 'detail': f'{type(e).__name__}: {str(e)[:160]}'}


def _torch_cuda_bf16_supported(torch):
    """bool(torch.cuda.is_bf16_supported()), never raising.

    On CPU-only builds the call returns False (verified) on some torch
    versions and raises on others; both must read as "not confirmed" so the
    resolver falls back instead of claiming.
    """
    try:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Hardware Capability Discovery (ROADMAP 3.1)
# ---------------------------------------------------------------------------

def discover_capabilities():
    """Report what THIS process can actually execute, computed live.

    Everything here is probed in-process at call time: versions come from the
    installed packages, CUDA truth from torch.cuda.is_available(), bf16 and
    CPU-fp16 support from tiny live probes. Nothing is hardcoded and nothing
    is claimed about hardware or backends that are not importable right now.

    Returns:
        dict with python, numpy, torch (dict or None), onnxruntime (dict or
        None), jax (version str or None), cv2 (version str or None),
        registry (label -> {label, executable, backends, reason}),
        constraints (list[str]), excluded_formats (tuple).
    """
    caps = {
        'python': platform.python_version(),
        'numpy': np.__version__,
        'torch': None,
        'onnxruntime': None,
        'jax': None,
        'cv2': None,
        'registry': {},
        'constraints': [],
        'excluded_formats': tuple(EXOTIC_ROADMAP_FORMATS),
    }
    constraints = caps['constraints']

    # --- torch ---
    torch = _import_torch()
    if torch is None:
        constraints.append('torch is not importable in this process - the torch execution '
                           'paths are unavailable and no torch capability is claimed')
    else:
        cuda_available = bool(torch.cuda.is_available())
        device_names = []
        if cuda_available:
            try:
                device_names = [torch.cuda.get_device_name(i)
                                for i in range(torch.cuda.device_count())]
            except Exception as e:
                constraints.append(f'torch reports CUDA available but device enumeration failed '
                                   f'({type(e).__name__}: {str(e)[:120]}) - device names not claimed')
        caps['torch'] = {
            'version': torch.__version__,
            'cuda_available': cuda_available,
            'cuda_device_names': device_names,
            'cuda_bf16_supported': _torch_cuda_bf16_supported(torch),
            'cpu_bf16_probe': _probe_cpu_bf16(torch),
            'cpu_fp16_conv_probe': _probe_cpu_fp16_conv(torch),
        }

    # --- onnxruntime ---
    ort = _import_onnxruntime()
    if ort is None:
        constraints.append('onnxruntime is not importable in this process - every ONNX '
                           'registry label is registered-but-not-executable here')
    else:
        caps['onnxruntime'] = {
            'version': ort.__version__,
            'providers': list(ort.get_available_providers()),
        }

    # --- jax ---
    try:
        import jax
        caps['jax'] = jax.__version__
        constraints.append('jax neural inference: realesrgan/jax_backend.py loads Flax '
                           'checkpoints behind the adapter surface (module code is the trust '
                           'boundary); jax_math.py remains the numpy/cv2-backed validation-grade '
                           'numeric library (ROADMAP 8.1 implementation status)')
    except Exception:
        caps['jax'] = None
        constraints.append('jax is not importable in this process - no jax version is claimed')

    # --- cv2 ---
    try:
        import cv2
        caps['cv2'] = cv2.__version__
    except Exception:
        constraints.append('cv2 is not importable in this process - image I/O and the '
                           'cv2-backed jax_math operators are unavailable')

    torch_ok = caps['torch'] is not None
    cuda_ok = torch_ok and caps['torch']['cuda_available']
    ort_ok = caps['onnxruntime'] is not None
    fp16_cpu_probe = caps['torch']['cpu_fp16_conv_probe'] if torch_ok \
        else {'ok': False, 'detail': 'torch not importable'}
    bf16_cpu_probe = caps['torch']['cpu_bf16_probe'] if torch_ok \
        else {'ok': False, 'detail': 'torch not importable'}
    cuda_bf16 = caps['torch']['cuda_bf16_supported'] if torch_ok else False

    # --- registry executable map (computed from the probes above) ---
    # Per the runtime's real paths, "float16-capable" means torch-cuda or
    # onnxruntime: torch-cpu fp16 is the slow_conv2d_cpu situation the FAQ
    # documents, and the resolver routes torch-cpu fp16 requests to fp32.
    # The live conv probe's outcome is still recorded so the constraint line
    # stays evidence-backed on torch builds where the conv does succeed.
    caps['registry'] = {
        'fp32': {
            'label': 'fp32',
            'executable': torch_ok or ort_ok,
            'backends': {'torch-cpu': torch_ok, 'torch-cuda': cuda_ok, 'onnxruntime': ort_ok},
            'reason': (None if (torch_ok or ort_ok)
                       else 'neither torch nor onnxruntime is importable in this process'),
        },
        'fp16': {
            'label': 'fp16',
            'executable': cuda_ok or ort_ok,
            'backends': {'torch-cpu': False, 'torch-cuda': cuda_ok, 'onnxruntime': ort_ok},
            'reason': f'torch-cpu is deliberately False: docs/FAQ.md documents slow_conv2d_cpu '
                      f'for CPU fp16 and no CPU fp16 path is validated in this repo (live conv '
                      f'probe on this build: {fp16_cpu_probe["detail"]}); a float16-capable path '
                      f'means torch-cuda or onnxruntime',
        },
        'bf16': {
            'label': 'bf16',
            'executable': bool(bf16_cpu_probe['ok']) or (cuda_ok and cuda_bf16),
            'backends': {'torch-cpu': bool(bf16_cpu_probe['ok']),
                         'torch-cuda': cuda_ok and cuda_bf16,
                         'onnxruntime': False},
            'reason': f'probed, never assumed: CPU bf16 construct+matmul '
                      f'{"succeeded" if bf16_cpu_probe["ok"] else "failed"} '
                      f'({bf16_cpu_probe["detail"]}); CUDA bf16 supported: {cuda_bf16}; '
                      f'onnxruntime cannot touch bf16 (the adapter\'s dtype map accepts only '
                      f'float/float16/double). No validated bf16 SR execution path exists in '
                      f'this repo (ROADMAP 10).',
        },
        'int8-quantized-onnx': {
            'label': 'int8-quantized-onnx',
            'executable': ort_ok,
            'backends': {'onnxruntime': ort_ok},
            'reason': 'int8 weights inside a float-I/O graph (QOperator/QDQ), proven runnable '
                      'by test_onnx_conformance.py; integer-I/O exports are rejected up front '
                      '(universal_loader)' + ('' if ort_ok else ' - onnxruntime missing here'),
        },
        'fp16-onnx-io': {
            'label': 'fp16-onnx-io',
            'executable': ort_ok,
            'backends': {'onnxruntime': ort_ok},
            'reason': 'requires an ONNX session whose declared input is tensor(float16) '
                      '(test_onnx_fp16.py); the requested precision flag is advisory on this '
                      'path - the session decides' + ('' if ort_ok else ' - onnxruntime missing here'),
        },
    }

    # --- constraints (always assembled from the computed values above) ---
    if torch_ok:
        constraints.append('CPU fp16 via torch may fall back or error on some ops - the repo '
                           f'already documents slow_conv2d_cpu (docs/FAQ.md); live fp16 conv2d '
                           f'probe on this process: {fp16_cpu_probe["detail"]}. '
                           'resolve_precision() routes torch-cpu fp16 requests to fp32 regardless '
                           'of the probe, because no CPU fp16 path is validated in this repo.')
    if ort_ok:
        constraints.append('the ONNX adapter feeds the dtype the session declares '
                           '(tensor(float)/tensor(float16)/tensor(double)); integer-I/O quantized '
                           'exports are rejected up front (realesrgan/universal_loader.py) - the '
                           'precision flag is advisory on the ONNX path')
    if torch_ok:
        constraints.append('bf16 has no validated super-resolution execution path in this repo; '
                           'the recorded probe result is a capability check, not a validated '
                           'path (ROADMAP 10)')
    constraints.append('accumulation precision in PrecisionDecision comes from '
                       'upstream-documented backend semantics, not from measurements in this '
                       'repo; entries set to None mean not introspectable here - do not assume')
    constraints.append(f'{len(EXOTIC_ROADMAP_FORMATS)} roadmap formats are '
                       'registered-but-not-executable here (EXOTIC_ROADMAP_FORMATS); naming them '
                       'is bookkeeping, not support (ROADMAP 10)')

    return caps


# ---------------------------------------------------------------------------
# Precision Resolver (ROADMAP 3.4)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PrecisionDecision:
    """The disclosure object itself: never silently change precision.

    ROADMAP 3.4: "Keep requested precision, effective precision, and
    accumulation precision distinguishable" and "Explain why a requested mode
    is unavailable or why a fallback was selected". This object is that
    explanation, in code:

      requested       the precision the caller asked for (always as given).
      effective       the precision that will actually execute: a registry
                      label ('fp32' / 'fp16' / 'bf16').
      accumulation    the precision products are accumulated in, when the
                      backend documents it ('fp32' for torch tensor-core
                      fp16/bf16 storage, 'int32' for ONNX int8 QOperator
                      arithmetic), or None when it is not introspectable here -
                      None means "do not assume", never "fp32 by default".
      fallback_reason None when the requested precision is honored exactly;
                      otherwise the specific, evidence-citing reason the
                      request could not be honored.
      notes           additional disclosures (device fallbacks, checkpoint
                      storage dtype consequences, who owns the decision).
    """

    requested: str
    effective: str
    accumulation: Optional[str]
    fallback_reason: Optional[str]
    notes: Tuple[str, ...] = ()


def _onnx_session_label(session_input_dtype):
    """Map a declared ONNX session input type to a registry precision label.

    Accepts the ONNX element-type strings the loader actually reports
    ('tensor(float)', 'tensor(float16)'), plain names ('float', 'float32',
    'float16'), and numpy dtypes (np.float32, np.float16). tensor(double) is
    deliberately REFUSED: the loader accepts it as a passthrough
    (_ONNX_DTYPE_MAP), but no double-precision execution label is registered,
    and resolve_precision will not silently relabel a double graph as fp32.
    """
    if isinstance(session_input_dtype, str):
        key = str(session_input_dtype).strip().lower()
    else:
        # numpy dtypes, numpy scalar types (np.float16), and np.dtype
        # instances all normalize through np.dtype(); anything numpy itself
        # rejects is refused here with the accepted-values list
        try:
            key = np.dtype(session_input_dtype).name  # 'float32' / 'float16'
        except TypeError as e:
            raise ValueError(f'unsupported session_input_dtype {session_input_dtype!r}; the '
                             f'adapter feeds tensor(float)/tensor(float16) sessions. Accepted: '
                             f'"tensor(float)", "tensor(float16)", "float", "float32", '
                             f'"float16", or the numpy float32/float16 dtypes') from e
    if key in ('tensor(double)', 'double', 'float64'):
        raise ValueError('tensor(double) session I/O is accepted by the loader as a passthrough, '
                         'but no double-precision execution label is registered (ROADMAP 10) - '
                         'refusing to silently relabel a double graph as fp32')
    mapping = {
        'tensor(float)': 'fp32',
        'tensor(float16)': 'fp16',
        'float': 'fp32',
        'float32': 'fp32',
        'float16': 'fp16',
    }
    if key not in mapping:
        raise ValueError(f'unsupported session_input_dtype {session_input_dtype!r}; the adapter '
                         f'feeds tensor(float)/tensor(float16) sessions. Accepted: '
                         f'{sorted(set(mapping))}, or the numpy float32/float16 dtypes')
    return mapping[key]


def _note_model_dtype(model_dtype, notes):
    """Disclose what the checkpoint's storage dtype means for the decision."""
    if model_dtype == 'float32':
        return  # the common case; nothing beyond the ordinary to disclose
    if model_dtype == 'float16':
        notes.append('model_dtype=float16: the checkpoint stores fp16 weights; any non-fp16 '
                     'effective precision upcasts them at load, and no precision beyond the fp16 '
                     'storage is recovered')
    elif model_dtype == 'bf16':
        notes.append('model_dtype=bf16: the checkpoint stores bf16 weights; the effective '
                     'precision upcasts/casts at load - the storage precision bounds what is '
                     'recoverable')
    elif model_dtype == 'float64':
        notes.append('model_dtype=float64: double-weight checkpoints parse, but the loader only '
                     'accepts tensor(double) as session I/O passthrough and no fp64 execution '
                     'path is claimed in this repo')


def resolve_precision(requested, backend, model_dtype='float32', session_input_dtype=None):
    """Resolve a precision request into a disclosed PrecisionDecision.

    The decision object IS the disclosure: this function never silently
    changes precision. A caller that ignores decision.effective and runs the
    requested precision anyway is doing so against a recorded, citable
    decision - the fallback is on the record either way (ROADMAP 3.4, 16.4:
    "Never silently lower precision").

    Args:
        requested (str): 'fp32', 'fp16', or 'bf16' (the precision selection
            the repo exposes: the --fp32 flag / half= kwarg). Anything else is
            a ValueError - int8-quantized-onnx and fp16-onnx-io are registry
            labels, not requests.
        backend (str): 'torch-cpu', 'torch-cuda', or 'onnxruntime'.
        model_dtype (str): the checkpoint's storage dtype ('float32' default;
            'float16', 'bf16', 'float64' recorded in the decision's notes -
            storage bounds what is recoverable, it does not change the policy).
        session_input_dtype: REQUIRED for backend='onnxruntime' - the ONNX
            session's declared input type (e.g. 'tensor(float16)' from
            session.get_inputs()[0].type, or 'float32', or the numpy dtype).
            The requested flag does not decide precision on this backend; the
            session does (the adapter's existing rule). Deliberately refused
            when omitted, so an unknown effective precision can never be
            guessed into a decision.

    Returns:
        PrecisionDecision.

    Raises:
        ValueError: unknown requested/backend/model_dtype, missing or
            unsupported session_input_dtype on the onnxruntime backend.
    """
    if requested not in VALID_PRECISION_REQUESTS:
        raise ValueError(f'unknown requested precision {requested!r}. Valid values: '
                         f'{", ".join(VALID_PRECISION_REQUESTS)}. (int8-quantized-onnx and '
                         'fp16-onnx-io are DTYPE_REGISTRY execution labels, not precision '
                         'requests.)')
    if backend not in VALID_BACKENDS:
        raise ValueError(f'unknown backend {backend!r}. Valid values: {", ".join(VALID_BACKENDS)}.')
    if model_dtype not in VALID_MODEL_DTYPES:
        raise ValueError(f'unknown model_dtype {model_dtype!r}. Valid values: '
                         f'{", ".join(VALID_MODEL_DTYPES)}.')

    notes = []
    _note_model_dtype(model_dtype, notes)

    if backend == 'onnxruntime':
        return _resolve_onnxruntime(requested, session_input_dtype, model_dtype, notes)

    torch = _import_torch()
    cuda_available = torch is not None and bool(torch.cuda.is_available())
    if backend == 'torch-cuda' and not cuda_available:
        notes.append('torch.cuda.is_available() is False - RealESRGANer.__init__ silently selects '
                     'CPU in this case (realesrgan/utils.py), so the CPU policy below is what '
                     'would actually execute')

    if backend == 'torch-cuda' and cuda_available and requested == 'fp16':
        notes.append('RealESRGANer(half=True) calls .half() on model and input '
                     '(realesrgan/utils.py) - the CUDA path is the only torch path where fp16 is '
                     'the repo\'s real behavior')
        notes.append('accumulation fp32 is the upstream cuDNN/cuBLAS tensor-core convention for '
                     'fp16 storage - documented upstream, not measured in this repo (ROADMAP 10)')
        return PrecisionDecision(requested=requested, effective='fp16', accumulation='fp32',
                                 fallback_reason=None, notes=tuple(notes))

    if backend == 'torch-cuda' and cuda_available and requested == 'bf16':
        if _torch_cuda_bf16_supported(torch):
            notes.append('torch.cuda.is_bf16_supported() probed live; accumulation fp32 per the '
                         'upstream tensor-core convention (not measured here)')
            return PrecisionDecision(requested=requested, effective='bf16', accumulation='fp32',
                                     fallback_reason=None, notes=tuple(notes))
        return PrecisionDecision(requested=requested, effective='fp32', accumulation='fp32',
                                 fallback_reason='requested bf16 on torch-cuda: bf16 CUDA support '
                                                 'not confirmed (torch.cuda.is_bf16_supported() '
                                                 'returned False or was unavailable) - falling '
                                                 'back to fp32 rather than claiming',
                                 notes=tuple(notes))

    # Everything from here runs (or would run) on torch CPU: the fp16/bf16
    # requests are exactly the slow_conv2d_cpu situation the FAQ documents.
    # A torch-cuda request that lands here means CUDA was unavailable - the
    # reason leads with that fact, because it is the first link in the causal
    # chain (no CUDA -> silent CPU selection -> CPU fp16/fp32 rule).
    cuda_prefix = ('requested on torch-cuda but CUDA is not available in this process - the '
                   'runtime silently selects CPU (realesrgan/utils.py RealESRGANer.__init__), so '
                   'the CPU rule applies; ') if backend == 'torch-cuda' and not cuda_available else ''
    if requested == 'fp16':
        notes.append('the resolver declines to report a CPU fp16 execution: docs/FAQ.md '
                     'documents "slow_conv2d_cpu not implemented for \'Half\'" and the repo\'s '
                     'own answer is the --fp32 flag')
        return PrecisionDecision(requested=requested, effective='fp32', accumulation='fp32',
                                 fallback_reason=f'{cuda_prefix}requested fp16 on {backend}: torch '
                                                 f'CPU conv kernels do not implement fp16 '
                                                 f'("slow_conv2d_cpu not implemented for '
                                                 f'\'Half\'"; docs/FAQ.md) and no CPU fp16 path '
                                                 f'is validated in this repo; fp32 is the '
                                                 f'precision every successful CPU run actually '
                                                 f'executes',
                                 notes=tuple(notes))

    if requested == 'bf16':
        notes.append('a CPU bf16 op probe may pass on recent torch builds, but a probe is not a '
                     'validated execution path (ROADMAP 10)')
        return PrecisionDecision(requested=requested, effective='fp32', accumulation='fp32',
                                 fallback_reason=f'{cuda_prefix}requested bf16 on {backend}: no '
                                                 f'bf16 execution path is validated in this repo '
                                                 f'(fp16 CPU support is already absent per '
                                                 f'slow_conv2d_cpu, and bf16 CPU kernel coverage '
                                                 f'is narrower still); falling back to fp32 '
                                                 f'rather than claiming an unvalidated path',
                                 notes=tuple(notes))

    # requested == 'fp32' on the torch backends: honored exactly, including
    # when the device falls back to CPU - the precision is unaffected and the
    # device change is disclosed in notes, not as a precision fallback.
    if backend == 'torch-cuda' and not cuda_available:
        notes.append('fp32 requested: precision honored exactly despite the device fallback '
                     '(fp32 runs on both devices)')
    return PrecisionDecision(requested=requested, effective='fp32', accumulation='fp32',
                             fallback_reason=None, notes=tuple(notes))


def _resolve_onnxruntime(requested, session_input_dtype, model_dtype, notes):
    """The onnxruntime policy: the session's declared dtype decides.

    This is the adapter's existing rule, unchanged: ONNXRuntime owns provider,
    device, and input-dtype selection (realesrgan/utils.py _init_onnx_model
    forces half=False; universal_loader feeds the declared dtype and rejects
    integer-I/O exports). The requested flag is recorded but never applied -
    and refusing to guess when the session dtype is unknown is the honest
    alternative to applying it.
    """
    if session_input_dtype is None:
        raise ValueError('the onnxruntime backend does not take its precision from the requested '
                         'flag - precision is dictated by the session\'s declared input type '
                         '(realesrgan/utils.py forces half=False on the ONNX path; docs/FAQ.md: '
                         '"the fp16 toggle does not apply to ONNX models"). Pass '
                         'session_input_dtype= the declared session input type, e.g. '
                         '"tensor(float)", "tensor(float16)", "float32", "float16", or the numpy '
                         'dtype')
    label = _onnx_session_label(session_input_dtype)
    notes.append(f'session declares {session_input_dtype!r} input -> effective {label}; the '
                 f'requested {requested!r} is recorded but NOT applied (the adapter\'s existing '
                 f'rule - ONNXRuntime owns the precision decision)')

    exact = requested == label
    fallback_reason = None
    if not exact:
        if label == 'fp32':
            fallback_reason = (f'requested {requested} but the session declares a float32 input - '
                               f'on the onnxruntime backend the flag is advisory (the adapter '
                               f'forces half=False; docs/FAQ.md); the graph executes in its '
                               f'declared precision')
        else:  # label == 'fp16': an fp16 ONNX export
            fallback_reason = (f'requested {requested} but the session declares a float16 input - '
                               f'this is an fp16 ONNX export; feeding upcast input would not '
                               f'restore fp32 graph weights, so the graph executes fp16')

    if label == 'fp32':
        accumulation = 'fp32'
        notes.append('float32 session arithmetic accumulates in fp32 (upstream kernel semantics)')
    else:
        accumulation = None
        notes.append('ONNXRuntime does not expose the graph\'s internal accumulation type through '
                     'the session metadata here - accumulation is not introspectable, do not '
                     'assume (ROADMAP 10)')

    return PrecisionDecision(requested=requested, effective=label, accumulation=accumulation,
                             fallback_reason=fallback_reason, notes=tuple(notes))


# ---------------------------------------------------------------------------
# Human-readable report (for the notebook / CLI)
# ---------------------------------------------------------------------------

def capability_report():
    """Build the multi-line capability report the notebook / CLI print.

    Reads discover_capabilities() and formats it: backend versions first, the
    per-format executable map, the encoded precision policy, the constraint
    list, and the excluded-format summary. Every line is derived from the
    computed capabilities - nothing is asserted that discovery did not probe.
    """
    caps = discover_capabilities()
    lines = []
    lines.append('=== SPM capability report (ROADMAP 3.1 / 3.2 / 3.4; evidence discipline per 10) ===')
    cv2_part = f'cv2 {caps["cv2"]}' if caps['cv2'] else 'cv2 NOT importable'
    lines.append(f'python {caps["python"]} | numpy {caps["numpy"]} | {cv2_part}')
    if caps['torch']:
        t = caps['torch']
        names = ', '.join(t['cuda_device_names']) if t['cuda_device_names'] else 'none'
        lines.append(f'torch {t["version"]} | cuda available: {t["cuda_available"]} | devices: '
                     f'{names} | cuda bf16: {t["cuda_bf16_supported"]}')
    else:
        lines.append('torch NOT importable in this process')
    if caps['onnxruntime']:
        o = caps['onnxruntime']
        lines.append(f'onnxruntime {o["version"]} | providers: {o["providers"]}')
    else:
        lines.append('onnxruntime NOT importable in this process')
    lines.append(f'jax: {caps["jax"] if caps["jax"] else "not importable"}')

    lines.append('')
    lines.append(f'registry ({len(DTYPE_REGISTRY)} runtime labels) - executable on this process:')
    for label, entry in caps['registry'].items():
        backends = ', '.join(f'{b}={"YES" if ok else "no"}'
                             for b, ok in entry['backends'].items())
        lines.append(f'  {label:<20} executable={entry["executable"]} | {backends}')

    lines.append('')
    lines.append('precision policy (resolve_precision; requested / effective / accumulation '
                 'stay distinct):')
    lines.append('  fp16 + torch-cpu      -> effective fp32 (slow_conv2d_cpu; docs/FAQ.md)')
    lines.append('  fp16 + torch-cuda     -> effective fp16 when CUDA is available (the .half() path)')
    lines.append('  fp32 (any torch)      -> effective fp32 exactly, even across a device fallback')
    lines.append('  bf16 + torch-cuda     -> bf16 when is_bf16_supported() (probed live), else fp32')
    lines.append('  bf16 + torch-cpu      -> fp32 (no validated bf16 path in this repo)')
    lines.append('  any + onnxruntime     -> the session\'s declared input dtype decides '
                 '(session_input_dtype is required; the flag is advisory)')

    lines.append('')
    lines.append('constraints:')
    for c in caps['constraints']:
        lines.append(f'  - {c}')

    lines.append('')
    lines.append(f'excluded as registered-but-not-executable (no claims, ROADMAP 10): '
                 f'{len(caps["excluded_formats"])} roadmap formats, e.g. '
                 f'{", ".join(caps["excluded_formats"][:8])} ...')
    return '\n'.join(lines)
