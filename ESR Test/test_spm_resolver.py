"""Tests for the SPM precision resolver (ROADMAP 3.4, 3.5)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from realesrgan.spm.capability import discover
from realesrgan.spm.formats import REGISTRY, get_format
from realesrgan.spm.resolver import ACCUMULATION_DEFAULTS, FALLBACK_CHAINS, resolve


def _fake_torch_cpu_fp32_only():
    """A torch stand-in whose CPU only exposes fp32 (plus bookkeeping dtypes)."""

    class _T:
        __version__ = '9.9.9-fake'

        float64 = 'float64'
        float32 = 'float32'
        bfloat16 = 'bfloat16'
        float16 = 'float16'
        int8 = 'int8'
        uint8 = 'uint8'
        int64 = 'int64'

        class version:
            cuda = None
            hip = None

        @staticmethod
        def zeros(*args, **kwargs):
            if kwargs.get('dtype') in ('float32', 'int8', 'uint8', 'int64'):
                return object()
            raise RuntimeError('unsupported dtype on this fake cpu')

        class backends:

            class mps:

                @staticmethod
                def is_available():
                    return False

        class cuda:

            @staticmethod
            def is_available():
                return False

    return _T()


@pytest.fixture()
def cpu_fp32_capability():
    """Capability snapshot from the fp32-only fake torch."""
    return discover(torch_module=_fake_torch_cpu_fp32_only())


def test_unknown_format_raises_value_error_with_registry_hint():
    """The resolver must reject typos with the list of valid formats."""
    with pytest.raises(ValueError, match='nope-format'):
        resolve('nope-format', discover(torch_module=None))


def test_unknown_device_kind_raises_value_error():
    """Asking for a device that was never discovered fails loudly."""
    capability = discover(torch_module=None)
    with pytest.raises(ValueError, match='no tpu device was discovered'):
        resolve('fp32', capability, device_kind='tpu')


def test_fp32_on_cpu_is_native(cpu_fp32_capability):
    """The reference path: fp32 requested, fp32 native, fp32 accumulation."""
    result = resolve('fp32', cpu_fp32_capability, device_kind='cpu')
    assert result.requested == result.effective == 'fp32'
    assert result.execution_path == 'native'
    assert result.accumulation == 'fp32'
    assert result.warnings == []


def test_bf16_request_falls_back_when_cpu_lacks_it(cpu_fp32_capability):
    """bf16 with no bf16 support walks the chain to fp32 and says why."""
    result = resolve('bf16', cpu_fp32_capability, device_kind='cpu')
    assert result.effective == 'fp32'
    assert result.execution_path == 'fallback'
    assert any('bf16' in reason and 'fp32' in reason for reason in result.reasons)
    assert result.accumulation == 'fp32'


def test_nvfp4_is_never_native(cpu_fp32_capability):
    """Block-scaled formats without a torch dtype resolve through conversion only."""
    result = resolve('nvfp4', cpu_fp32_capability, device_kind='cpu')
    assert result.effective != 'nvfp4'
    assert result.execution_path == 'conversion'
    assert any('no standalone torch dtype' in reason for reason in result.reasons)


def test_tf32_off_cuda_falls_back_to_fp32(cpu_fp32_capability):
    """tf32 simply does not exist outside cuda; the resolver says so."""
    result = resolve('tf32', cpu_fp32_capability, device_kind='cpu')
    assert result.effective == 'fp32'
    assert any('Tensor Core' in reason for reason in result.reasons)


def test_no_torch_means_unavailable_not_fake_native():
    """Without torch the resolver refuses to pretend the request was applied."""
    result = resolve('fp16', discover(torch_module=False), device_kind='cpu')
    assert result.execution_path == 'unavailable'
    assert any('NOT applied' in warning for warning in result.warnings)


def test_model_dtype_mismatch_is_recorded_as_warning(cpu_fp32_capability):
    """Checkpoint dtype vs effective precision must be surfaced, never silent."""
    result = resolve('fp32', cpu_fp32_capability, device_kind='cpu', model_dtype='fp16')
    assert any('fp16' in warning and 'converted at load' in warning for warning in result.warnings)


def test_every_registry_key_has_a_fallback_path():
    """No executable format may dead-end: every non-terminal key has a chain."""
    terminal = {'fp32', 'fp64', 'int32', 'int64', 'e8m0'}
    for key in REGISTRY:
        chain = FALLBACK_CHAINS.get(key, ())
        if key in terminal:
            continue
        assert chain, f'{key} has no fallback chain'
        for candidate in chain:
            assert candidate in REGISTRY, f'{key} chain points at unregistered {candidate}'
            assert candidate != key, f'{key} chain references itself'


def test_accumulation_defaults_exist_for_low_precision():
    """Low precision compute must always name its accumulation format."""
    assert ACCUMULATION_DEFAULTS['fp16'] == 'fp32'
    assert ACCUMULATION_DEFAULTS['bf16'] == 'fp32'
    assert ACCUMULATION_DEFAULTS['int8'] == 'int32'
    assert get_format('fp16').is_float_like is True


def test_resolution_to_dict_round_trips(cpu_fp32_capability):
    """to_dict() must stay JSON-serializable for reports and manifests."""
    import json
    result = resolve('fp32', cpu_fp32_capability, device_kind='cpu')
    payload = json.dumps(result.to_dict())
    assert 'native' in payload and '"effective": "fp32"' in payload


def test_int16_falls_back_when_the_stack_lacks_it(cpu_fp32_capability):
    """The fp32-only fake exposes no int16, so the chain walks to int8 with a reason."""
    result = resolve('int16', cpu_fp32_capability, device_kind='cpu')
    assert result.effective == 'int8'
    assert result.execution_path == 'fallback'
    assert result.accumulation == 'int32'
    assert any('int16' in reason and 'int8' in reason for reason in result.reasons)


def test_nf4_is_always_conversion_never_native(cpu_fp32_capability):
    """Codebook formats have no torch dtype, so they resolve through conversion only."""
    result = resolve('nf4', cpu_fp32_capability, device_kind='cpu')
    assert result.effective != 'nf4'
    assert result.execution_path == 'conversion'
    assert result.accumulation == 'fp32'
    assert any('no standalone torch dtype' in reason for reason in result.reasons)


def test_sub_byte_integer_formats_share_the_int8_bridge():
    """int7/int6/int5/int3 all fall back through int8 before floating point."""
    for key in ('int7', 'int6', 'int5', 'int3'):
        chain = FALLBACK_CHAINS[key]
        assert chain[0] == 'int8', f'{key} must bridge through int8 first'
        assert ACCUMULATION_DEFAULTS[key] == 'int32'
