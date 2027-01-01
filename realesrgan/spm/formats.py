"""SPM precision and format registry (ROADMAP 3.2).

Every entry records exact encoding metadata instead of relying on a short
dtype label: bit layout, exponent bias, mantissa width, signedness,
finite/extended-domain behavior, scale representation, and block packing.
Vendor dialects keep their own identity: MXFP4 and NVFP4 share the FP4
element encoding but differ in block size and scale representation, so the
registry never treats them as interchangeable (ROADMAP 4.3).

This module is import-light: it has no dependency on torch, onnxruntime, or
jax, so the registry can be consulted anywhere, including inside Workers or
tooling that never loads the inference stack.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FormatSpec:
    """Metadata for one numerical format known to SPM."""

    key: str
    family: str
    bits: int
    signed: bool = True
    exponent_bits: int | None = None
    mantissa_bits: int | None = None
    exponent_bias: int | None = None
    finite_only: bool = False
    scale_format: str | None = None
    block_size: int | None = None
    fraction_bits: int | None = None
    torch_dtype: str | None = None
    standard: str | None = None
    dialect_of: str | None = None
    description: str = ''

    @property
    def is_block_scaled(self) -> bool:
        """Whether element values share a block-level scale factor."""
        return self.block_size is not None

    @property
    def is_float_like(self) -> bool:
        """Whether the format stores signed exponent/mantissa floats."""
        return self.family in ('float', 'minifloat')

    def validate(self) -> list[str]:
        """Return a list of internal inconsistencies (empty when coherent)."""
        problems = []
        if self.bits <= 0:
            problems.append(f'{self.key}: bits must be positive')
        if self.is_float_like:
            if self.exponent_bits is None or self.mantissa_bits is None:
                problems.append(f'{self.key}: float-like formats need exponent and mantissa widths')
            else:
                if self.exponent_bits + self.mantissa_bits + (1 if self.signed else 0) != self.bits:
                    problems.append(f'{self.key}: exponent + mantissa + sign bits must equal bits')
                if self.exponent_bias is None:
                    problems.append(f'{self.key}: float-like formats need an exponent bias')
        elif self.family in ('int', 'uint') and (self.exponent_bits is not None or self.mantissa_bits is not None):
            problems.append(f'{self.key}: integer formats must not carry exponent/mantissa widths')
        if self.is_block_scaled and self.scale_format is None:
            problems.append(f'{self.key}: block-scaled formats need a scale format')
        if self.family == 'shared_exponent' and self.scale_format is None:
            problems.append(f'{self.key}: shared-exponent formats need a scale format')
        if self.family == 'fixed' and self.fraction_bits is not None and self.fraction_bits >= self.bits:
            problems.append(f'{self.key}: fraction bits must be smaller than the total width')
        if self.dialect_of is not None and self.dialect_of not in REGISTRY:
            problems.append(f'{self.key}: dialect_of points outside the registry')
        return problems


def _spec(**kwargs) -> FormatSpec:
    """Build a FormatSpec from keyword arguments."""
    return FormatSpec(**kwargs)


REGISTRY: dict[str, FormatSpec] = {
    'fp128':
    _spec(
        key='fp128',
        family='float',
        bits=128,
        exponent_bits=15,
        mantissa_bits=112,
        exponent_bias=16383,
        torch_dtype=None,
        standard='IEEE 754',
        description='Binary128; no mainstream accelerator executes it natively.'),
    'fp64':
    _spec(
        key='fp64',
        family='float',
        bits=64,
        exponent_bits=11,
        mantissa_bits=52,
        exponent_bias=1023,
        torch_dtype='torch.float64',
        standard='IEEE 754',
        description='Binary64; CPU-native, GPU-memory-heavy, rarely useful for SR inference.'),
    'fp32':
    _spec(
        key='fp32',
        family='float',
        bits=32,
        exponent_bits=8,
        mantissa_bits=23,
        exponent_bias=127,
        torch_dtype='torch.float32',
        standard='IEEE 754',
        description='Binary32; the reference precision for HG-ESR-NET inference.'),
    'tf32':
    _spec(
        key='tf32',
        family='float',
        bits=19,
        exponent_bits=8,
        mantissa_bits=10,
        exponent_bias=127,
        torch_dtype=None,
        standard='NVIDIA TF32',
        description='NVIDIA Tensor Core mode: 19-bit encoding (fp32 range, truncated '
        'mantissa) carried inside a 32-bit container; not a standalone dtype.'),
    'bf16':
    _spec(
        key='bf16',
        family='float',
        bits=16,
        exponent_bits=8,
        mantissa_bits=7,
        exponent_bias=127,
        torch_dtype='torch.bfloat16',
        standard='Google bfloat16',
        description='fp32 range with fp16-class mantissa; the usual fp8 fallback target.'),
    'fp16':
    _spec(
        key='fp16',
        family='float',
        bits=16,
        exponent_bits=5,
        mantissa_bits=10,
        exponent_bias=15,
        torch_dtype='torch.float16',
        standard='IEEE 754 binary16',
        description='Binary16; narrow range makes it lossy for some SR workloads.'),
    'fp8e4m3':
    _spec(
        key='fp8e4m3',
        family='minifloat',
        bits=8,
        exponent_bits=4,
        mantissa_bits=3,
        exponent_bias=7,
        finite_only=True,
        torch_dtype='torch.float8_e4m3fn',
        standard='OCP OFP8',
        description='OCP E4M3: finite-only (no inf), single NaN encoding.'),
    'fp8e5m2':
    _spec(
        key='fp8e5m2',
        family='minifloat',
        bits=8,
        exponent_bits=5,
        mantissa_bits=2,
        exponent_bias=15,
        torch_dtype='torch.float8_e5m2',
        standard='OCP OFP8',
        description='OCP E5M2: keeps inf/NaN, wider range, coarser mantissa.'),
    'fp8e4m3fnuz':
    _spec(
        key='fp8e4m3fnuz',
        family='minifloat',
        bits=8,
        exponent_bits=4,
        mantissa_bits=3,
        exponent_bias=8,
        finite_only=True,
        torch_dtype='torch.float8_e4m3fnuz',
        standard='AMD/Graphcore FNUZ dialect',
        dialect_of='fp8e4m3',
        description='FNUZ variant: bias 8, unsigned zero; NOT value-compatible with OCP E4M3.'),
    'fp8e5m2fnuz':
    _spec(
        key='fp8e5m2fnuz',
        family='minifloat',
        bits=8,
        exponent_bits=5,
        mantissa_bits=2,
        exponent_bias=16,
        torch_dtype='torch.float8_e5m2fnuz',
        standard='AMD/Graphcore FNUZ dialect',
        dialect_of='fp8e5m2',
        description='FNUZ variant: bias 16, unsigned zero; NOT value-compatible with OCP E5M2.'),
    'fp6e3m2':
    _spec(
        key='fp6e3m2',
        family='minifloat',
        bits=6,
        exponent_bits=3,
        mantissa_bits=2,
        exponent_bias=3,
        finite_only=True,
        torch_dtype=None,
        standard='OCP MX',
        description='OCP MX E3M2 sub-byte format; packed, never a standalone tensor dtype.'),
    'fp6e2m3':
    _spec(
        key='fp6e2m3',
        family='minifloat',
        bits=6,
        exponent_bits=2,
        mantissa_bits=3,
        exponent_bias=1,
        finite_only=True,
        torch_dtype=None,
        standard='OCP MX',
        description='OCP MX E2M3 sub-byte format; packed, never a standalone tensor dtype.'),
    'fp4e2m1':
    _spec(
        key='fp4e2m1',
        family='minifloat',
        bits=4,
        exponent_bits=2,
        mantissa_bits=1,
        exponent_bias=1,
        finite_only=True,
        torch_dtype=None,
        standard='OCP MX element type',
        description='FP4 element encoding shared by MXFP4 and NVFP4; identity comes from '
        'the surrounding block format.'),
    'fp3e1m1':
    _spec(
        key='fp3e1m1',
        family='minifloat',
        bits=3,
        exponent_bits=1,
        mantissa_bits=1,
        exponent_bias=1,
        finite_only=True,
        torch_dtype=None,
        standard='research',
        description='Experimental 3-bit minifloat; documented for completeness only.'),
    'mxfp8':
    _spec(
        key='mxfp8',
        family='minifloat',
        bits=8,
        exponent_bits=4,
        mantissa_bits=3,
        exponent_bias=7,
        finite_only=True,
        scale_format='e8m0',
        block_size=32,
        torch_dtype=None,
        standard='OCP MX',
        description='OCP MXFP8: E4M3 elements with E8M0 block scales every 32 elements.'),
    'mxfp6':
    _spec(
        key='mxfp6',
        family='minifloat',
        bits=6,
        exponent_bits=3,
        mantissa_bits=2,
        exponent_bias=3,
        finite_only=True,
        scale_format='e8m0',
        block_size=32,
        torch_dtype=None,
        standard='OCP MX',
        description='OCP MXFP6: E3M2 and E2M3 element layouts share one block format with '
        'E8M0 scales every 32 elements; the element encoding alone is not the format.'),
    'mxfp4':
    _spec(
        key='mxfp4',
        family='minifloat',
        bits=4,
        exponent_bits=2,
        mantissa_bits=1,
        exponent_bias=1,
        finite_only=True,
        scale_format='e8m0',
        block_size=32,
        torch_dtype=None,
        standard='OCP MX',
        description='OCP MXFP4: E2M1 elements, block size 32, E8M0 power-of-two scales.'),
    'nvfp4':
    _spec(
        key='nvfp4',
        family='minifloat',
        bits=4,
        exponent_bits=2,
        mantissa_bits=1,
        exponent_bias=1,
        finite_only=True,
        scale_format='fp8e4m3',
        block_size=16,
        torch_dtype=None,
        standard='NVIDIA NVFP4',
        dialect_of='mxfp4',
        description='NVIDIA NVFP4: E2M1 elements, block size 16, FP8 (E4M3) scales plus a '
        'per-tensor scale. Shares the FP4 element encoding with MXFP4 but is a '
        'different format (ROADMAP 4.3).'),
    'e8m0':
    _spec(
        key='e8m0',
        family='uint',
        bits=8,
        signed=False,
        torch_dtype=None,
        standard='OCP MX',
        description='UE8M0: unsigned power-of-two exponent-only scale used by OCP MX blocks.'),
    'int64':
    _spec(
        key='int64',
        family='int',
        bits=64,
        torch_dtype='torch.int64',
        description='int64; indices and bookkeeping, never SR weights.'),
    'int32':
    _spec(
        key='int32',
        family='int',
        bits=32,
        torch_dtype='torch.int32',
        description='int32; the default accumulation format for integer work.'),
    'int16':
    _spec(
        key='int16',
        family='int',
        bits=16,
        torch_dtype='torch.int16',
        description='int16; mid-range integer storage; supported as a torch dtype but rare in SR.'),
    'int8':
    _spec(
        key='int8',
        family='int',
        bits=8,
        torch_dtype='torch.int8',
        description='int8; the classic quantized inference format.'),
    'mxint8':
    _spec(
        key='mxint8',
        family='int',
        bits=8,
        scale_format='e8m0',
        block_size=32,
        torch_dtype=None,
        standard='OCP MX',
        description='OCP MXINT8: int8 elements with E8M0 power-of-two block scales every 32 elements.'),
    'int7':
    _spec(
        key='int7',
        family='int',
        bits=7,
        torch_dtype=None,
        description='int7; packed sub-byte integer storage; vendor-specific packing.'),
    'int6':
    _spec(
        key='int6',
        family='int',
        bits=6,
        torch_dtype=None,
        description='int6; packed sub-byte integer storage; vendor-specific packing.'),
    'int5':
    _spec(
        key='int5',
        family='int',
        bits=5,
        torch_dtype=None,
        description='int5; packed sub-byte integer storage; vendor-specific packing.'),
    'uint8':
    _spec(
        key='uint8',
        family='uint',
        bits=8,
        signed=False,
        torch_dtype='torch.uint8',
        description='uint8; activation/weight storage and image buffers.'),
    'int4':
    _spec(
        key='int4',
        family='int',
        bits=4,
        torch_dtype=None,
        description='int4; storage formats are vendor-specific and typically group-scaled, '
        'so no single torch dtype exists.'),
    'uint4':
    _spec(
        key='uint4',
        family='uint',
        bits=4,
        signed=False,
        torch_dtype=None,
        description='uint4; vendor-specific packed storage.'),
    'int2':
    _spec(key='int2', family='int', bits=2, torch_dtype=None, description='int2; ternary-adjacent research storage.'),
    'int3':
    _spec(key='int3', family='int', bits=3, torch_dtype=None, description='int3; packed sub-byte integer storage.'),
    'nf4':
    _spec(
        key='nf4',
        family='codebook',
        bits=4,
        torch_dtype=None,
        standard='bitsandbytes QLoRA',
        description='4-bit NormalFloat: 16 quantile-matched codebook levels of a normal '
        'distribution; weight-only, dequantized to a float dtype before compute.'),
    'dlfloat':
    _spec(
        key='dlfloat',
        family='minifloat',
        bits=16,
        exponent_bits=6,
        mantissa_bits=9,
        exponent_bias=32,
        torch_dtype=None,
        standard='IBM DLFloat (ARITH 2019)',
        description='IBM 16-bit DL format: 1 sign, 6 exponent, 9 fraction bits; no '
        'subnormals, unsigned zero, single merged inf/NaN at the last code. Secondary '
        'tabulations report the bias as 31 or 32; the registry records 32 and leaves '
        'final bias confirmation to the implementation.'),
    'posit16':
    _spec(
        key='posit16',
        family='tapered',
        bits=16,
        torch_dtype=None,
        standard='posit standard draft (ES=2)',
        description='Posit<16,2>: regime-based tapered precision with exactness '
        'concentrated near 1, paired with a 32-bit quire accumulator. Successor to the '
        'unum type-III proposal; no native SR backend exists.'),
    'posit32':
    _spec(
        key='posit32',
        family='tapered',
        bits=32,
        torch_dtype=None,
        standard='posit standard draft (ES=2)',
        description='Posit<32,2>: wider tapered precision with a 64-bit quire; exponent '
        'and mantissa widths vary per value, so no fixed split is recorded.'),
    'takum16':
    _spec(
        key='takum16',
        family='tapered',
        bits=16,
        torch_dtype=None,
        standard='takum (CoNGA 2024)',
        description='Takum-16: logarithmic tapered-precision format with a bounded '
        'exponent encoding that keeps precision further from unity than posit; a linear '
        '(floating-point) variant exists. Bounded taper simplifies hardware codecs.'),
    'bfp16':
    _spec(
        key='bfp16',
        family='shared_exponent',
        bits=16,
        scale_format='e8m0_shared',
        torch_dtype=None,
        description='Block floating point in its common 16-bit footprint: ~7-bit '
        'mantissa elements sharing an 8-bit exponent per block; block size and scale '
        'placement are implementation-defined. Ancestor of the MX block formats; '
        'unrelated to bfloat16 despite the name.'),
    'flexpoint':
    _spec(
        key='flexpoint',
        family='shared_exponent',
        bits=16,
        scale_format='fp16_per_tensor',
        torch_dtype=None,
        standard='Nervana/Intel Flexpoint',
        description='Per-tensor shared fp16 exponent over fixed-width integer '
        'mantissas; a training-time format where tensors, not scalars, carry the scale.'),
    'q78':
    _spec(
        key='q78',
        family='fixed',
        bits=16,
        fraction_bits=8,
        torch_dtype=None,
        description='Q7.8 signed fixed point: 1 sign + 7 integer + 8 fraction bits; '
        'classic DSP/audio scaling.'),
    'q1516':
    _spec(
        key='q1516',
        family='fixed',
        bits=32,
        fraction_bits=16,
        torch_dtype=None,
        description='Q15.16 signed fixed point: 1 sign + 15 integer + 16 fraction bits.'),
    'q3132':
    _spec(
        key='q3132',
        family='fixed',
        bits=64,
        fraction_bits=32,
        torch_dtype=None,
        description='Q31.32 signed fixed point: 1 sign + 31 integer + 32 fraction bits.'),
    'dynfxp':
    _spec(
        key='dynfxp',
        family='fixed',
        bits=8,
        torch_dtype=None,
        description='Dynamic fixed point: per-layer (or per-tensor) fractional lengths '
        'over int8/int16 elements, chosen from the observed dynamic range; the fraction '
        'width is side metadata, not a format constant.'),
    'uint3':
    _spec(
        key='uint3',
        family='uint',
        bits=3,
        signed=False,
        torch_dtype=None,
        description='uint3; packed unsigned sub-byte storage; vendor-specific packing.'),
    'pq':
    _spec(
        key='pq',
        family='codebook',
        bits=8,
        torch_dtype=None,
        description='Product quantization: a vector is split into m subvectors, each '
        'coded by an 8-bit index into its own k-means codebook; effective bits per '
        'scalar = 8*m/d, not a fixed dtype.'),
    'aq':
    _spec(
        key='aq',
        family='codebook',
        bits=8,
        torch_dtype=None,
        description='Additive quantization: a vector is approximated by the sum of one '
        'codeword from each of m codebooks, loosening the sub-space independence PQ '
        'imposes.'),
    'aqlm':
    _spec(
        key='aqlm',
        family='codebook',
        bits=2,
        torch_dtype=None,
        description='AQLM: additive quantization with learned codebooks and group-wise '
        '16-bit indices; typically 2-3.5 effective bits per weight, tuned with a small '
        'calibration/fine-tuning budget.'),
    'quip':
    _spec(
        key='quip',
        family='codebook',
        bits=2,
        torch_dtype=None,
        description='QuIP: 2-bit weight quantization using LDPC-based incoherence '
        'processing so weights become codeword-like before quantization.'),
    'quips':
    _spec(
        key='quips',
        family='codebook',
        bits=2,
        torch_dtype=None,
        dialect_of='quip',
        description='QuIP#: replaces LDPC incoherence with random Hadamard rotations '
        'and E8-lattice codebooks plus low-rank fine-tuning; still 2-bit class.'),
    'qtip':
    _spec(
        key='qtip',
        family='codebook',
        bits=2,
        torch_dtype=None,
        description='QTIP: trellis-coded quantization (low-complexity LTCQ) over '
        'incoherence-processed weights; ~2-4 effective bits per weight.'),
    'vptq':
    _spec(
        key='vptq',
        family='codebook',
        bits=2,
        torch_dtype=None,
        description='VPTQ: vector post-training quantization with learned per-layer '
        'codebooks and residual codebooks; typical 1.5-2.2 bits per weight.'),
    'gguf_q8_0':
    _spec(
        key='gguf_q8_0',
        family='int',
        bits=8,
        scale_format='fp16_per_block',
        block_size=32,
        torch_dtype=None,
        standard='GGUF',
        description='GGUF Q8_0: 8-bit elements with one fp16 scale per 32-element block '
        '(34 bytes per block, ~8.5 bits per weight).'),
    'gguf_q4k':
    _spec(
        key='gguf_q4k',
        family='int',
        bits=4,
        scale_format='gguf_k_subblock',
        block_size=256,
        torch_dtype=None,
        standard='GGUF K-quants',
        description='GGUF Q4_K: 256-element superblock of 8 sub-blocks (32 each) with '
        'per-sub-block fp16 scale and min plus 6-bit quantized scale adjustments; 144 '
        'bytes per block, ~4.5 bits per weight. _S/_M/_L variants mix block types.'),
    'gguf_q5k':
    _spec(
        key='gguf_q5k',
        family='int',
        bits=5,
        scale_format='gguf_k_subblock',
        block_size=256,
        torch_dtype=None,
        standard='GGUF K-quants',
        description='GGUF Q5_K: the Q4_K block structure with 5-bit elements plus a '
        '32-bit high-bit mask; 176 bytes per block, ~5.5 bits per weight.'),
    'gguf_q6k':
    _spec(
        key='gguf_q6k',
        family='int',
        bits=6,
        scale_format='int8_per_subblock',
        block_size=256,
        torch_dtype=None,
        standard='GGUF K-quants',
        description='GGUF Q6_K: 256-element block of 16 sub-blocks (16 each), 6-bit '
        'elements, 8-bit scales and 2-bit super-scales; 210 bytes per block, ~6.6 bits '
        'per weight.'),
}


def get_format(key: str) -> FormatSpec:
    """Return the FormatSpec for a registered format key."""
    try:
        return REGISTRY[key]
    except KeyError:
        raise KeyError(f'unknown SPM format "{key}"; registered formats: {", ".join(sorted(REGISTRY))}') from None


def list_formats() -> list[str]:
    """Return all registered format keys, sorted."""
    return sorted(REGISTRY)


def registry_problems() -> dict[str, list[str]]:
    """Return every registry entry whose metadata is internally inconsistent."""
    return {key: problems for key, spec in REGISTRY.items() if (problems := spec.validate())}
