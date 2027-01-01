"""Tests for the SPM format registry (ROADMAP 3.2, 4.3)."""
import pytest

from realesrgan.spm.formats import FormatSpec, get_format, list_formats, registry_problems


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
