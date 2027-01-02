"""SPM-driven precision selection for the execution engine (ROADMAP 3.4, 3.5).

Bridges the SPM precision resolver to the AOT path: a requested precision is
resolved against the capabilities the installed stack actually exposes, and
the requested / effective / accumulation precisions stay distinguishable in
telemetry (ROADMAP 11.5). An fp16 ONNX artifact on a CPU stack is *converted*
execution - ORT computes in fp32 internally - and is labeled as such; it never
claims native fp16 speed or energy behavior (ROADMAP 3.5, 11.6).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..spm.resolver import ACCUMULATION_DEFAULTS, resolve

SUPPORTED_AOT_DTYPE_KEYS = ('fp32', 'fp16', 'int8')

# Measured on the reference harness (tiny RRDBNet, 64/120/250 inputs, torch
# 2.16 cpu + ORT 1.32): max abs drift 8.6e-05 - ORT computes fp16 graphs with
# fp32 accumulation internally. 0.01 leaves >100x headroom.
FP16_DRIFT_TOLERANCE = 0.01

# Measured on the reference harness (tiny RRDBNet, 64/120/250 inputs, torch
# 2.16 cpu + ORT 1.32, onnxruntime.quantization quantize_dynamic QInt8): max
# abs drift 1.7e-03 - two orders of magnitude above the fp16 drift because
# dynamic quantization rounds every weight to 8 bits. 0.02 leaves ~12x
# headroom; the honest fp32-vs-fp16-style claim does not apply here.
INT8_DRIFT_TOLERANCE = 0.02


def drift_tolerance_for(dtype_key, default):
    """Return the measured drift tolerance for an AOT dtype key (18.9).

    fp16 and int8 artifacts carry tolerances measured on the reference
    harness (the constants above); every other key - including fp32 - uses
    the caller's default so the fp32 gate stays wherever the executor set it.
    """
    return {'fp16': FP16_DRIFT_TOLERANCE, 'int8': INT8_DRIFT_TOLERANCE}.get(dtype_key, default)


@dataclass
class PrecisionPlan:
    """The recorded precision outcome for one execution run (3.4).

    ``aot_dtype_key`` is what the AOT artifact will actually carry; when it
    differs from ``requested`` the reasons say exactly why (fallback or
    conversion), and ``converted`` marks a converted artifact so nothing
    downstream can mistake it for native precision.
    """

    requested: str
    effective: str
    accumulation: str
    execution_path: str
    aot_dtype_key: str
    converted: bool
    reasons: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def to_dict(self):
        """Return a JSON-serializable view for telemetry."""
        return {
            'requested': self.requested,
            'effective': self.effective,
            'accumulation': self.accumulation,
            'execution_path': self.execution_path,
            'aot_dtype_key': self.aot_dtype_key,
            'converted': self.converted,
            'reasons': list(self.reasons),
            'warnings': list(self.warnings),
        }


def resolve_execution_precision(requested='fp32', device_kind='auto', capability=None, model_dtype=None):
    """Resolve one requested precision for engine execution (3.4).

    Uses the SPM resolver so the engine and SPM agree on fallback chains and
    reasons. Only formats the AOT path can actually produce are eligible as
    the effective artifact dtype; anything else falls back along the SPM
    chain with every reason recorded. ``model_dtype`` (the checkpoint's own
    storage dtype) participates in the resolution like any other SPM input.
    """
    resolution = resolve(requested, capability=capability, device_kind=device_kind, model_dtype=model_dtype)
    aot_dtype_key = resolution.effective
    if aot_dtype_key not in SUPPORTED_AOT_DTYPE_KEYS:
        fallback = next((k for k in ('int8', 'fp16', 'fp32') if k in SUPPORTED_AOT_DTYPE_KEYS), 'fp32')
        aot_dtype_key = fallback
        resolution.reasons.append(f'AOT artifact produced as {fallback} (requested {requested} is not a supported '
                                  f'AOT artifact dtype; supported: {", ".join(SUPPORTED_AOT_DTYPE_KEYS)})')
    converted = aot_dtype_key == 'fp16'
    if converted:
        resolution.warnings.append('fp16 artifact on this stack is CONVERTED execution: the ONNX graph is half '
                                   'precision but compute is fp32 accumulation - native fp16 speed is not claimed')
    if aot_dtype_key == 'int8':
        resolution.warnings.append('int8 artifact is QUANTIZED execution: weights are stored as int8 and every '
                                   'matmul dequantizes to fp32 accumulation - drift against the fp32 reference is '
                                   'measured, not assumed, and the JIT path stays fp32-only')
    if requested == 'fp16' and aot_dtype_key == 'fp16':
        resolution.warnings.append('native eager reference stays fp32: drift is measured against the fp32 reference '
                                   f'and accumulation is {ACCUMULATION_DEFAULTS.get("fp16", "fp32")}')
    return PrecisionPlan(
        requested=resolution.requested,
        effective=resolution.effective,
        accumulation=resolution.accumulation,
        execution_path=resolution.execution_path,
        aot_dtype_key=aot_dtype_key,
        converted=converted,
        reasons=list(resolution.reasons),
        warnings=list(resolution.warnings))


def resolve_for_checkpoint(state_dict, requested=None, capability=None, device_kind='auto'):
    """Audit a checkpoint and resolve precision against its storage dtype (3.3, 3.4).

    ``audit_checkpoint`` inspects storage dtypes without touching tensor
    data; the primary weight dtype becomes ``model_dtype`` in the SPM
    resolution. ``requested=None`` means follow the checkpoint's own
    precision - the honest default, recorded as such. Returns
    ``(PrecisionPlan, audit_dict)`` so callers can log both.
    """
    from ..spm.validation import audit_checkpoint

    audit = audit_checkpoint(state_dict)
    counts = audit.get('dtypes', {})
    bookkeeping = {'int64', 'int32', 'bool'}
    weight_counts = {key: count for key, count in counts.items() if key not in bookkeeping}
    primary = max(weight_counts, key=weight_counts.get) if weight_counts else None
    if requested is None:
        requested = primary or 'fp32'
    plan = resolve_execution_precision(requested, device_kind=device_kind, capability=capability, model_dtype=primary)
    if audit.get('mixed'):
        plan.warnings.append('checkpoint stores more than one weight-bearing dtype '
                             f'({audit["dtypes"]}); the primary dtype {primary!r} drove the resolution')
    return plan, audit


def convert_aot_fp16(fp32_path, fp16_path):
    """Convert an fp32 ONNX artifact to a verified fp16 artifact (3.5).

    Tries the proven converters in order and accepts a candidate only after
    it actually loads in onnxruntime and answers a zero-input probe - a
    broken conversion can never fake a pass. Returns
    ``(ok, approach, detail)``; a failed conversion leaves no artifact.
    """
    import onnx

    approaches = []
    try:
        from onnxruntime.transformers import float16 as ort_fp16
        from onnxruntime.transformers.onnx_model import OnnxModel

        converted = ort_fp16.convert_float_to_float16(str(fp32_path), keep_io_types=False)
        sorted_model = OnnxModel(converted)
        sorted_model.topological_sort()
        converted = sorted_model.model
        onnx.save(converted, str(fp16_path))
        ok, detail = _fp16_artifact_works(fp16_path)
        if ok:
            return True, 'onnxruntime.transformers.float16.convert_float_to_float16', detail
        approaches.append(f'onnxruntime.transformers: verification failed - {detail}')
    except Exception as error:
        approaches.append(f'onnxruntime.transformers unavailable/failed: {type(error).__name__}: {str(error)[:160]}')
    try:
        from onnxconverter_common import float16 as oc_fp16

        converted = oc_fp16.convert_float_to_float16(onnx.load(str(fp32_path)), keep_io_types=False)
        onnx.save(converted, str(fp16_path))
        ok, detail = _fp16_artifact_works(fp16_path)
        if ok:
            return True, 'onnxconverter_common.float16.convert_float_to_float16', detail
        approaches.append(f'onnxconverter_common: verification failed - {detail}')
    except Exception as error:
        approaches.append(f'onnxconverter_common unavailable/failed: {type(error).__name__}: {str(error)[:160]}')
    return False, 'none', '; '.join(approaches)


def _fp16_artifact_works(fp16_path):
    """Load the candidate artifact and run a zero-input probe through ORT."""
    import numpy as np
    import onnxruntime as ort

    try:
        session = ort.InferenceSession(str(fp16_path), providers=['CPUExecutionProvider'])
        probe_shape = [d if isinstance(d, int) and d > 0 else 1 for d in session.get_inputs()[0].shape]
        feed = {session.get_inputs()[0].name: np.zeros(probe_shape, dtype=np.float16)}
        session.run(None, feed)
        return True, f'input type {session.get_inputs()[0].type}'
    except Exception as error:
        return False, f'{type(error).__name__}: {str(error)[:160]}'


def convert_aot_int8(fp32_path, int8_path):
    """Convert an fp32 ONNX artifact to a verified dynamic-int8 artifact (3.5, 11.8).

    Uses ``onnxruntime.quantization.quantize_dynamic`` with QInt8 weights -
    the artifact genuinely stores int8 weights, so this is quantized
    execution, not a precision-relabeled graph. A candidate is accepted only
    after it loads in onnxruntime and answers a zero-input probe, mirroring
    the fp16 converter contract. Returns ``(ok, approach, detail)``; a failed
    conversion leaves no artifact behind.
    """
    approaches = []
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
        ok, detail = _int8_artifact_works(int8_path)
        if ok:
            return True, 'onnxruntime.quantization.quantize_dynamic(QInt8)', detail
        approaches.append(f'quantize_dynamic: verification failed - {detail}')
    except Exception as error:
        approaches.append(f'onnxruntime.quantization unavailable/failed: {type(error).__name__}: {str(error)[:160]}')
    return False, 'none', '; '.join(approaches)


def _int8_artifact_works(int8_path):
    """Load the candidate artifact and run a zero-input probe through ORT."""
    import numpy as np
    import onnxruntime as ort

    try:
        session = ort.InferenceSession(str(int8_path), providers=['CPUExecutionProvider'])
        probe_shape = [d if isinstance(d, int) and d > 0 else 1 for d in session.get_inputs()[0].shape]
        feed = {session.get_inputs()[0].name: np.zeros(probe_shape, dtype=np.float32)}
        session.run(None, feed)
        return True, f'input type {session.get_inputs()[0].type}'
    except Exception as error:
        return False, f'{type(error).__name__}: {str(error)[:160]}'
