"""Tests for the SPM format registry (ROADMAP 3.2, 4.3)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from realesrgan.spm.formats import REGISTRY, FormatSpec, get_format, list_formats, registry_problems


def test_registry_metadata_is_coherent():
    """Every entry must survive its own internal consistency check."""
    assert registry_problems() == {}, registry_problems()


def test_registry_keys_are_sorted_unique_strings():
    """Keys are unique by construction of the dict and listable."""
    keys = list_formats()
    assert len(keys) == len(set(keys))
    assert 'fp32' in keys and 'nvfp4' in keys


def test_float_bit_layout_sums():
    """Exponent + mantissa + sign must account for every stored bit."""
    for key in ('fp32', 'fp16', 'bf16', 'fp8e4m3', 'fp8e5m2', 'fp4e2m1'):
        spec = get_format(key)
        assert spec.exponent_bits + spec.mantissa_bits + (1 if spec.signed else 0) == spec.bits


def test_mxfp4_and_nvfp4_are_distinct_formats():
    """Same FP4 element encoding, different block size and scale: never interchangeable."""
    mxfp4 = get_format('mxfp4')
    nvfp4 = get_format('nvfp4')
    assert mxfp4.bits == nvfp4.bits == 4
    assert mxfp4.block_size != nvfp4.block_size
    assert mxfp4.scale_format != nvfp4.scale_format
    assert mxfp4.torch_dtype is None and nvfp4.torch_dtype is None


def test_fp8_fnuz_dialects_keep_their_own_identity():
    """FNUZ variants point at their OCP counterparts but carry different bias."""
    e4m3 = get_format('fp8e4m3')
    e4m3fnuz = get_format('fp8e4m3fnuz')
    assert e4m3fnuz.dialect_of == 'fp8e4m3'
    assert e4m3.exponent_bias != e4m3fnuz.exponent_bias
    assert e4m3.finite_only is True
    assert get_format('fp8e5m2').finite_only is False


def test_block_scaled_entries_require_scale_format():
    """A block-scaled entry without a scale format would be incoherent."""
    broken = FormatSpec(
        key='bad',
        family='minifloat',
        bits=4,
        exponent_bits=2,
        mantissa_bits=1,
        exponent_bias=1,
        finite_only=True,
        block_size=32)
    assert any('scale format' in problem for problem in broken.validate())


def test_unknown_format_raises_keyerror_with_guidance():
    """A typo must fail loudly and list what does exist."""
    with pytest.raises(KeyError, match='unknown SPM format'):
        get_format('fp23')


def test_format_spec_rejects_float_without_bias():
    """validate() catches float-like specs missing an exponent bias."""
    broken = FormatSpec(key='bad', family='float', bits=16, exponent_bits=5, mantissa_bits=10)
    assert any('exponent bias' in problem for problem in broken.validate())


def test_mxfp6_keeps_dual_layout_metadata():
    """MXFP6 records one block format whose element layouts E3M2/E2M3 share scales."""
    spec = get_format('mxfp6')
    assert spec.block_size == 32 and spec.scale_format == 'e8m0'
    assert spec.exponent_bits == 3 and spec.mantissa_bits == 2
    assert spec.validate() == []
    assert spec.bits == get_format('fp6e3m2').bits + 0


def test_mxint8_is_block_scaled_integer():
    """MXINT8 is integer, not minifloat, and requires E8M0 scales per 32 elements."""
    spec = get_format('mxint8')
    assert spec.family == 'int' and spec.is_block_scaled
    assert spec.scale_format == 'e8m0' and spec.block_size == 32
    assert spec.torch_dtype is None
    assert spec.validate() == []


def test_nf4_opens_the_codebook_family():
    """NF4 is the first codebook entry: quantile levels, weight-only, no torch dtype."""
    spec = get_format('nf4')
    assert spec.family == 'codebook' and spec.bits == 4
    assert spec.torch_dtype is None and not spec.is_float_like
    assert spec.validate() == []
    codebook_keys = [k for k in REGISTRY if get_format(k).family == 'codebook']
    assert len(codebook_keys) == 8
    assert set(codebook_keys) == {'nf4', 'pq', 'aq', 'aqlm', 'quip', 'quips', 'qtip', 'vptq'}


def test_roadmap_4_registry_is_complete():
    """Every explicitly listed ROADMAP 4 format family is represented."""
    assert len(REGISTRY) == 55
    for key in ('dlfloat', 'posit16', 'posit32', 'takum16', 'bfp16', 'flexpoint'):
        assert key in REGISTRY, f'ROADMAP 4.1 missing {key}'
    for key in ('q78', 'q1516', 'q3132', 'dynfxp', 'uint3'):
        assert key in REGISTRY, f'ROADMAP 4.2 missing {key}'
    for key in ('mxfp8', 'mxfp6', 'mxfp4', 'mxint8', 'nvfp4'):
        assert key in REGISTRY, f'ROADMAP 4.3 missing {key}'
    for key in ('pq', 'aq', 'aqlm', 'quip', 'quips', 'qtip', 'vptq', 'gguf_q4k', 'gguf_q5k', 'gguf_q6k', 'gguf_q8_0'):
        assert key in REGISTRY, f'ROADMAP 4.4 missing {key}'


def test_dlfloat_records_exact_layout_and_open_question():
    """DLFloat is 1S/6E/9M with no subnormals; the 31/32 bias discrepancy stays visible."""
    spec = get_format('dlfloat')
    assert (spec.bits, spec.exponent_bits, spec.mantissa_bits) == (16, 6, 9)
    assert spec.exponent_bias == 32
    assert 'no subnormals' in spec.description
    assert '31 or 32' in spec.description
    assert spec.validate() == []


def test_fixed_point_records_fraction_bits():
    """Q formats carry their fraction width; dynamic fixed point keeps it as side metadata."""
    assert get_format('q78').fraction_bits == 8
    assert get_format('q1516').fraction_bits == 16
    assert get_format('q3132').fraction_bits == 32
    dyn = get_format('dynfxp')
    assert dyn.fraction_bits is None
    assert 'side metadata' in dyn.description
    for key in ('q78', 'q1516', 'q3132'):
        spec = get_format(key)
        assert spec.family == 'fixed' and spec.exponent_bits is None
        assert spec.validate() == []


def test_shared_exponent_formats_require_scale_metadata():
    """BFP16 and Flexpoint carry shared scales; the validator rejects one without them."""
    for key in ('bfp16', 'flexpoint'):
        spec = get_format(key)
        assert spec.family == 'shared_exponent' and spec.scale_format
        assert spec.torch_dtype is None
        assert spec.validate() == []
    broken = FormatSpec(key='bad_bfp', family='shared_exponent', bits=16)
    assert any('shared-exponent' in problem for problem in broken.validate())


def test_gguf_k_quants_carry_block_metadata():
    """GGUF entries record block structure and scale placement, not just a bit label."""
    q4k = get_format('gguf_q4k')
    assert q4k.block_size == 256 and q4k.scale_format == 'gguf_k_subblock'
    assert q4k.bits == 4 and '4.5 bits per weight' in q4k.description
    assert get_format('gguf_q5k').block_size == 256
    assert get_format('gguf_q6k').bits == 6
    q8 = get_format('gguf_q8_0')
    assert q8.block_size == 32 and q8.is_block_scaled
    for key in ('gguf_q4k', 'gguf_q5k', 'gguf_q6k', 'gguf_q8_0'):
        assert get_format(key).validate() == []
    assert get_format('quips').dialect_of == 'quip'
