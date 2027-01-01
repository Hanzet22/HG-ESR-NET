"""SPM efficiency technique catalog (ROADMAP 6).

Methods that affect memory, compute, communication, or model size without
introducing a new dtype. Like every SPM registry, this module decides and
records - it never executes: a technique listed here is a roadmap target
with honest applicability metadata, not a claim that HG-ESR-NET implements
or validates it.

Fields:

- ``training_required``: whether the technique needs a training or
  calibration pass on data. Such techniques are never inference-ready on a
  loaded model, regardless of description.
- ``sr_relevance``: ``direct`` (applies to SR inference or SR model
  compression today), ``indirect`` (applies to adjacent workloads such as
  LLM serving or training, transferable in principle), ``catalog_only``
  (recorded for survey completeness; HG-ESR-NET models do not have the
  structure the technique assumes).

This module is import-light: no torch, onnxruntime, or jax dependency.
"""
from __future__ import annotations

from dataclasses import dataclass

CATEGORIES = ('sparsity', 'pruning', 'distillation', 'moe', 'memory')

RELEVANCE_LEVELS = ('direct', 'indirect', 'catalog_only')


@dataclass(frozen=True)
class Technique:
    """Metadata for one efficiency technique known to SPM."""

    key: str
    name: str
    section: str
    category: str
    training_required: bool
    sr_relevance: str
    description: str = ''
    notes: str = ''

    @property
    def inference_ready(self) -> bool:
        """Whether the technique can act on a loaded model at inference time."""
        return not self.training_required

    def validate(self) -> list[str]:
        """Return a list of internal inconsistencies (empty when coherent)."""
        problems = []
        if not self.section.startswith('6.'):
            problems.append(f'{self.key}: section must start with 6.')
        if self.category not in CATEGORIES:
            problems.append(f'{self.key}: unknown category {self.category}')
        if self.sr_relevance not in RELEVANCE_LEVELS:
            problems.append(f'{self.key}: unknown sr_relevance {self.sr_relevance}')
        if not self.name or not self.description:
            problems.append(f'{self.key}: name and description are required')
        if self.category == 'moe' and self.sr_relevance != 'catalog_only':
            problems.append(f'{self.key}: MoE entries are catalog-only for dense SR models')
        return problems


def _tech(**kwargs) -> Technique:
    """Build a Technique from keyword arguments."""
    return Technique(**kwargs)


CATALOG: dict[str, Technique] = {
    'unstructured_sparsity':
    _tech(
        key='unstructured_sparsity',
        name='Unstructured sparsity',
        section='6.1',
        category='sparsity',
        training_required=False,
        sr_relevance='direct',
        description='Zeroing arbitrary weight positions; accuracy-friendly at moderate '
        'sparsity, but dense hardware executes the zeros unless the runtime consumes '
        'index metadata.',
        notes='Theoretical operation reduction versus measured speedup must be recorded '
        'separately; they are not the same number.'),
    'structured_sparsity':
    _tech(
        key='structured_sparsity',
        name='Structured sparsity',
        section='6.1',
        category='sparsity',
        training_required=False,
        sr_relevance='direct',
        description='Sparsity at whole-channel or whole-filter granularity so the '
        'remaining computation is dense and every accelerator benefits.'),
    'twofour_sparsity':
    _tech(
        key='twofour_sparsity',
        name='2:4 hardware-supported sparsity',
        section='6.1',
        category='sparsity',
        training_required=False,
        sr_relevance='direct',
        description='Two of every four weights zeroed in a fixed pattern that NVIDIA '
        'Tensor Cores skip in hardware.',
        notes='50% element sparsity typically yields roughly 1.5x measured speedup, not '
        '2x; the pattern also constrains accuracy recovery.'),
    'sparse_metadata_overhead':
    _tech(
        key='sparse_metadata_overhead',
        name='Sparse metadata and indexing overhead',
        section='6.1',
        category='sparsity',
        training_required=False,
        sr_relevance='direct',
        description='Bitmasks and index structures (CSR/CSC-style) cost storage and '
        'bandwidth; on the small, wide kernels typical of SR convolutions the metadata '
        'can erase the entire saving.',
        notes='Recorded as a first-class caveat: a sparsity claim without its index '
        'overhead is not a speedup claim.'),
    'magnitude_pruning':
    _tech(
        key='magnitude_pruning',
        name='Magnitude pruning',
        section='6.2',
        category='pruning',
        training_required=False,
        sr_relevance='direct',
        description='Remove the smallest-magnitude weights by threshold; one-shot and '
        'training-free, baseline criterion for every later pruning scheme.'),
    'structured_channel_pruning':
    _tech(
        key='structured_channel_pruning',
        name='Channel/block pruning',
        section='6.2',
        category='pruning',
        training_required=False,
        sr_relevance='direct',
        description='Remove channels, blocks, heads, or layers outright so the pruned '
        'network is a smaller dense network with real memory and latency wins.'),
    'deep_compression':
    _tech(
        key='deep_compression',
        name='Deep Compression',
        section='6.2',
        category='pruning',
        training_required=False,
        sr_relevance='indirect',
        description='Prune, quantize, and Huffman-code in one pipeline (Han et al.); '
        'demonstrated on CNNs, the compression stack predates SR-specific tooling.',
        notes='Storage-oriented; compressed weights are decompressed before compute.'),
    'sparsegpt':
    _tech(
        key='sparsegpt',
        name='SparseGPT-style second-order pruning',
        section='6.2',
        category='pruning',
        training_required=False,
        sr_relevance='indirect',
        description='One-shot pruning that solves a layer-wise reconstruction problem '
        'using second-order (Hessian) information; 50-60% sparsity without retraining.',
        notes='Developed for transformer LLMs; SR attention blocks are the transferable '
        'target, not convolutions.'),
    'wanda':
    _tech(
        key='wanda',
        name='Wanda activation-aware pruning',
        section='6.2',
        category='pruning',
        training_required=False,
        sr_relevance='indirect',
        description='Prune by the product of weight magnitude and input activation norm; '
        'training-free, no Hessian, no reconstruction pass.'),
    'dense_reconstruction':
    _tech(
        key='dense_reconstruction',
        name='Dense reconstruction / fine-tuning after pruning',
        section='6.2',
        category='pruning',
        training_required=True,
        sr_relevance='direct',
        description='Recover accuracy after aggressive pruning by reconstructing or '
        'fine-tuning the remaining weights on data.'),
    'soft_target_distillation':
    _tech(
        key='soft_target_distillation',
        name='Teacher/student soft-target distillation',
        section='6.3',
        category='distillation',
        training_required=True,
        sr_relevance='direct',
        description='Train a compact student against a high-capacity teacher outputs '
        '(soft targets) rather than ground truth alone; a standard way to shrink SR '
        'models while keeping quality.'),
    'sr_student_distillation':
    _tech(
        key='sr_student_distillation',
        name='Compact task-specific SR students',
        section='6.3',
        category='distillation',
        training_required=True,
        sr_relevance='direct',
        description='Distill a heavyweight SR teacher into a small student specialized '
        'for one degradation family or scale factor; deployment-facing compression.'),
    'post_compression_distillation':
    _tech(
        key='post_compression_distillation',
        name='Distillation after pruning/quantization',
        section='6.3',
        category='distillation',
        training_required=True,
        sr_relevance='direct',
        description='Use the uncompressed teacher to recover quality lost to pruning or '
        'quantization; composes with the §5 method catalog and §6.2 pruning entries.'),
    'moe_structure':
    _tech(
        key='moe_structure',
        name='Mixture-of-experts structure',
        section='6.4',
        category='moe',
        training_required=True,
        sr_relevance='catalog_only',
        description='Conditional computation where a router activates a subset of expert '
        'subnetworks per token; active parameters are far below total parameters.',
        notes='HG-ESR-NET models are dense; recorded for survey completeness of the '
        'processing-scope roadmap.'),
    'moe_precision_policy':
    _tech(
        key='moe_precision_policy',
        name='MoE precision placement',
        section='6.4',
        category='moe',
        training_required=False,
        sr_relevance='catalog_only',
        description='Expert weight precision, routing precision, shared experts, and '
        'sensitive attention paths require separate precision decisions; the routing '
        'path is usually kept at higher precision than expert weights.'),
    'moe_placement':
    _tech(
        key='moe_placement',
        name='MoE placement, communication, and memory',
        section='6.4',
        category='moe',
        training_required=False,
        sr_relevance='catalog_only',
        description='Expert placement across devices and the all-to-all communication it '
        'induces dominate MoE serving cost; a systems problem more than a dtype one.'),
    'kv_cache_precision':
    _tech(
        key='kv_cache_precision',
        name='KV-cache precision and long-context memory',
        section='6.5',
        category='memory',
        training_required=False,
        sr_relevance='indirect',
        description='KV-cache dtype and paging decide long-context memory behavior; '
        'recorded because SPM precision policy may be asked about cache dtypes when '
        'SR models run inside LLM pipelines.'),
    'flash_attention_style':
    _tech(
        key='flash_attention_style',
        name='FlashAttention-style memory-aware attention',
        section='6.5',
        category='memory',
        training_required=False,
        sr_relevance='direct',
        description='IO-aware tiling of attention that keeps activations in on-chip '
        'memory and never materializes the full attention matrix; directly relevant to '
        'attention-based SR backbones (SwinIR-class, DAT-class).'),
    'optimizer_state_compression':
    _tech(
        key='optimizer_state_compression',
        name='Optimizer-state quantization, paging, and sharding',
        section='6.5',
        category='memory',
        training_required=True,
        sr_relevance='indirect',
        description='8-bit optimizer states, CPU offload/paging, and parameter sharding '
        'cut training memory; relevant to HG-ESR-NET training extras, not inference.'),
    'gradient_compression':
    _tech(
        key='gradient_compression',
        name='Gradient and collective-communication compression',
        section='6.5',
        category='memory',
        training_required=True,
        sr_relevance='indirect',
        description='Compress gradients or collectives in distributed training; '
        'training-infrastructure technique recorded for completeness.'),
    'bandwidth_aware_loading':
    _tech(
        key='bandwidth_aware_loading',
        name='Weight loading and memory-bandwidth-aware execution',
        section='6.5',
        category='memory',
        training_required=False,
        sr_relevance='direct',
        description='Host/device transfer strategy, pinned-memory staging, and executing '
        'in a bandwidth-friendly order; SR inference at 4x/8x is frequently '
        'memory-bound, so movement discipline can matter as much as dtype.'),
}


def get_technique(key: str) -> Technique:
    """Return the Technique for a registered technique key."""
    try:
        return CATALOG[key]
    except KeyError:
        raise KeyError(f'unknown SPM efficiency technique "{key}"; registered techniques: '
                       f'{", ".join(sorted(CATALOG))}') from None


def list_techniques() -> list[str]:
    """Return all registered technique keys, sorted."""
    return sorted(CATALOG)


def catalog_problems() -> dict[str, list[str]]:
    """Return every catalog entry whose metadata is internally inconsistent."""
    return {key: problems for key, tech in CATALOG.items() if (problems := tech.validate())}


def inference_ready_keys() -> list[str]:
    """Return techniques that can act on a loaded model without training."""
    return sorted(key for key, tech in CATALOG.items() if tech.inference_ready)


def direct_relevance_keys() -> list[str]:
    """Return techniques with direct SR inference/compression relevance."""
    return sorted(key for key, tech in CATALOG.items() if tech.sr_relevance == 'direct')
