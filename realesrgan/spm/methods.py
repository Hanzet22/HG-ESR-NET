"""SPM quantization method catalog (ROADMAP 5).

ROADMAP 5 separates the *representation* (the formats of ROADMAP 4, in
:mod:`realesrgan.spm.formats`) from the *method* used to produce or execute
it. This catalog records the methods themselves with their targets,
granularities, and honest requirements: which need calibration data, which
need training, and what runtime overhead they carry.

The catalog describes and recommends; it never quantizes (ROADMAP 11.8).
Producing a quantized checkpoint is an offline, explicitly-invoked operation
with its own validation - never a silent side effect of loading.
"""
from __future__ import annotations

from dataclasses import dataclass

FAMILIES = ('ptq', 'qat', 'weight-only', 'outlier-aware', 'low-bit-finetune', 'rounding', 'scaling')
GRANULARITIES = ('per-tensor', 'per-channel', 'per-token', 'per-group', 'per-block', None)
TARGETS = ('weights', 'activations', 'accumulators', 'gradients', 'kv_cache', 'optimizer_states')


@dataclass(frozen=True)
class QuantMethod:
    """Metadata for one quantization/numerical-processing method."""

    key: str
    name: str
    family: str
    targets: tuple[str, ...]
    granularity: str | None
    calibration_required: bool
    training_required: bool
    runtime_overhead: str
    description: str

    def validate(self) -> list[str]:
        """Return a list of internal inconsistencies (empty when coherent)."""
        problems = []
        if self.family not in FAMILIES:
            problems.append(f'{self.key}: unknown family {self.family}')
        if not self.targets:
            problems.append(f'{self.key}: method must target at least one tensor class')
        for target in self.targets:
            if target not in TARGETS:
                problems.append(f'{self.key}: unknown target {target}')
        if self.granularity not in GRANULARITIES:
            problems.append(f'{self.key}: unknown granularity {self.granularity}')
        if self.runtime_overhead not in ('none', 'low', 'medium', 'high'):
            problems.append(f'{self.key}: runtime_overhead must be none|low|medium|high')
        if self.family == 'qat' and not self.training_required:
            problems.append(f'{self.key}: QAT-family methods require training')
        return problems


CATALOG: dict[str, QuantMethod] = {
    'ptq_static':
    QuantMethod(
        key='ptq_static',
        name='Post-training quantization (static calibration)',
        family='ptq',
        targets=('weights', 'activations'),
        granularity='per-tensor',
        calibration_required=True,
        training_required=False,
        runtime_overhead='low',
        description='Calibrates activation ranges on a sample batch offline, then fixes the '
        'quantization parameters; the deployed graph runs fully quantized.'),
    'ptq_dynamic':
    QuantMethod(
        key='ptq_dynamic',
        name='Post-training quantization (dynamic)',
        family='ptq',
        targets=('weights', 'activations'),
        granularity='per-token',
        calibration_required=False,
        training_required=False,
        runtime_overhead='medium',
        description='Weights quantized offline; activation scales computed at runtime per '
        'tensor/token. No calibration data needed but slower than static.'),
    'weight_only':
    QuantMethod(
        key='weight_only',
        name='Weight-only quantization',
        family='weight-only',
        targets=('weights', ),
        granularity='per-channel',
        calibration_required=False,
        training_required=False,
        runtime_overhead='low',
        description='Quantizes storage of weights only; activations stay float and are '
        'dequantized on the fly during the matmul. The usual SR deployment shape.'),
    'activation_only':
    QuantMethod(
        key='activation_only',
        name='Activation-only quantization',
        family='ptq',
        targets=('activations', ),
        granularity='per-tensor',
        calibration_required=True,
        training_required=False,
        runtime_overhead='low',
        description='Weights stay high precision; only the moving tensors are quantized to '
        'save bandwidth between operators.'),
    'weight_activation':
    QuantMethod(
        key='weight_activation',
        name='Weight-and-activation quantization',
        family='ptq',
        targets=('weights', 'activations'),
        granularity='per-channel',
        calibration_required=True,
        training_required=False,
        runtime_overhead='medium',
        description='Both matmul operands quantized, enabling integer tensor-core paths; '
        'needs careful range handling to avoid drift on SR outputs.'),
    'qat_ste':
    QuantMethod(
        key='qat_ste',
        name='Quantization-aware training (straight-through estimator)',
        family='qat',
        targets=('weights', 'activations', 'gradients'),
        granularity='per-channel',
        calibration_required=False,
        training_required=True,
        runtime_overhead='none',
        description='Simulates quantization during training with a straight-through gradient '
        'estimator so the weights adapt to their quantized execution shape.'),
    'fake_quant':
    QuantMethod(
        key='fake_quant',
        name='Fake quantization',
        family='qat',
        targets=('weights', 'activations'),
        granularity='per-tensor',
        calibration_required=False,
        training_required=True,
        runtime_overhead='medium',
        description='Quantize-dequantize round trip in float during training or export '
        'validation; the honest way to preview quantization error before committing.'),
    'llm_int8':
    QuantMethod(
        key='llm_int8',
        name='LLM.int8() mixed decomposition',
        family='outlier-aware',
        targets=('weights', 'activations'),
        granularity='per-channel',
        calibration_required=False,
        training_required=False,
        runtime_overhead='medium',
        description='Keeps the few outlier feature dimensions in high precision and quantizes '
        'the rest to int8; a decomposition, not a uniform dtype change.'),
    'smoothquant':
    QuantMethod(
        key='smoothquant',
        name='SmoothQuant',
        family='outlier-aware',
        targets=('weights', 'activations'),
        granularity='per-token',
        calibration_required=True,
        training_required=False,
        runtime_overhead='low',
        description='Migrates activation outliers into the weights with a per-channel scale '
        'before quantization, equalizing both operands\' dynamic ranges.'),
    'gptq':
    QuantMethod(
        key='gptq',
        name='GPTQ layer-wise Hessian quantization',
        family='weight-only',
        targets=('weights', ),
        granularity='per-group',
        calibration_required=True,
        training_required=False,
        runtime_overhead='none',
        description='Minimizes layer output error against a calibration set while quantizing '
        'columns sequentially with error compensation.'),
    'awq':
    QuantMethod(
        key='awq',
        name='AWQ activation-aware weight quantization',
        family='weight-only',
        targets=('weights', ),
        granularity='per-group',
        calibration_required=True,
        training_required=False,
        runtime_overhead='low',
        description='Protects the small fraction of salient weight channels identified from '
        'activation statistics with per-channel scaling before quantization.'),
    'spqr':
    QuantMethod(
        key='spqr',
        name='SpQR sparse-quantized representation',
        family='outlier-aware',
        targets=('weights', ),
        granularity='per-group',
        calibration_required=True,
        training_required=False,
        runtime_overhead='low',
        description='Isolates high-sensitivity weights into a small sparse high-precision '
        'companion and 3-4 bit quantizes the remainder.'),
    'hadamard_rotation':
    QuantMethod(
        key='hadamard_rotation',
        name='Hadamard incoherence processing',
        family='outlier-aware',
        targets=('weights', 'activations'),
        granularity='per-tensor',
        calibration_required=False,
        training_required=False,
        runtime_overhead='medium',
        description='Applies a Hadamard rotation to spread outliers evenly across channels so '
        'coarser formats (including fp8/fp4) stay within range; a transform, '
        'recorded in the model metadata, never a dtype relabel.'),
    'nf4_qlora':
    QuantMethod(
        key='nf4_qlora',
        name='NF4 / QLoRA low-bit fine-tuning',
        family='low-bit-finetune',
        targets=('weights', 'optimizer_states'),
        granularity='per-block',
        calibration_required=False,
        training_required=True,
        runtime_overhead='medium',
        description='Stores frozen base weights in NF4 (double quantized, block-scaled) and '
        'trains small adapters in bf16; the codebook family format from ROADMAP 4.4.'),
    'stochastic_rounding':
    QuantMethod(
        key='stochastic_rounding',
        name='Stochastic rounding',
        family='rounding',
        targets=('weights', 'accumulators', 'gradients'),
        granularity=None,
        calibration_required=False,
        training_required=False,
        runtime_overhead='low',
        description='Rounds to the nearest representable value with probability proportional '
        'to distance, keeping long-run expectations unbiased in low precision.'),
    'delayed_scaling':
    QuantMethod(
        key='delayed_scaling',
        name='Delayed (amax-history) scaling',
        family='scaling',
        targets=('activations', ),
        granularity='per-tensor',
        calibration_required=False,
        training_required=False,
        runtime_overhead='low',
        description='Chooses current scales from a history of observed amax values instead of '
        'a calibration pass; the standard recipe for transformer training loops.'),
}


def get_method(key: str) -> QuantMethod:
    """Return the QuantMethod for a registered method key."""
    try:
        return CATALOG[key]
    except KeyError:
        raise KeyError(f'unknown SPM quantization method "{key}"; registered methods: '
                       f'{", ".join(sorted(CATALOG))}') from None


def list_methods() -> list[str]:
    """Return all registered method keys, sorted."""
    return sorted(CATALOG)


def catalog_problems() -> dict[str, list[str]]:
    """Return every catalog entry whose metadata is internally inconsistent."""
    return {key: problems for key, method in CATALOG.items() if (problems := method.validate())}


def recommend_methods(audit: dict, resolution) -> list[dict]:
    """Recommend inference-time methods for one audited checkpoint and resolution.

    Honest by construction (ROADMAP 11.8): only training-free, inference-time
    methods are recommended, every entry says *why*, and a lossy-quantization
    verdict from :mod:`realesrgan.spm.validation` surfaces the offline methods
    that could produce such a model properly instead of pretending the loader
    can quantize on the fly.
    """
    from .validation import dominant_storage_dtype
    recommendations: list[dict] = []
    storage = dominant_storage_dtype(audit)
    if resolution.execution_path == 'unavailable':
        return [{
            'key':
            'none',
            'why':
            'no execution path exists on this stack; method advice '
            'is deferred until a runtime is available'
        }]
    if resolution.effective == 'fp32':
        recommendations.append({
            'key':
            'weight_only',
            'why':
            'the run stays fp32; weight-only '
            'int8 storage would cut memory with no calibration pass'
        })
    if storage in ('int8', 'mxint8', 'int16'):
        recommendations.append({
            'key':
            'ptq_dynamic',
            'why':
            f'the checkpoint already stores '
            f'{storage} weights; dynamic activation scaling avoids needing '
            'calibration data at load time'
        })
        recommendations.append({
            'key':
            'llm_int8',
            'why':
            'int8 storage benefits from the '
            'outlier decomposition if accuracy drift is observed'
        })
    if storage in ('int4', 'uint4', 'int3', 'int2', 'nf4'):
        recommendations.append({
            'key':
            'gptq',
            'why':
            f'{storage} storage is error-sensitive; '
            'GPTQ-style error compensation is how such checkpoints are '
            'produced honestly'
        })
        recommendations.append({
            'key':
            'awq',
            'why':
            'activation-aware salient-channel '
            'protection matters more the fewer bits the storage uses'
        })
    if resolution.effective in ('fp8e4m3', 'fp8e5m2', 'mxfp8', 'mxfp6', 'mxfp4', 'nvfp4'):
        recommendations.append({
            'key':
            'hadamard_rotation',
            'why':
            f'{resolution.effective} has '
            'a narrow range; the Hadamard transform spreads outliers before '
            'the format is applied'
        })
        recommendations.append({
            'key':
            'delayed_scaling',
            'why':
            'amax-history scaling keeps '
            'the block scales honest as activation distributions shift'
        })
    if resolution.accumulation != resolution.effective and resolution.effective in ('fp16', 'bf16'):
        recommendations.append({
            'key':
            'stochastic_rounding',
            'why':
            'rounding accumulations '
            f'from {resolution.accumulation} down to {resolution.effective} '
            'biases long runs; stochastic rounding keeps them unbiased'
        })
    if not recommendations:
        recommendations.append({
            'key':
            'none',
            'why':
            'no training-free method applies to this '
            'storage/resolution pair; nothing to recommend honestly'
        })
    return recommendations
