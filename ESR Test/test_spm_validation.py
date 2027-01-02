"""Tests for SPM checkpoint audit and conversion validation (ROADMAP 3.3, 3.6)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from test_spm_resolver import _fake_torch_cpu_fp32_only
from types import SimpleNamespace

from realesrgan.spm.capability import discover
from realesrgan.spm.resolver import resolve
from realesrgan.spm.validation import audit_and_validate, audit_checkpoint, dominant_storage_dtype, validate_conversion


@pytest.fixture()
def cpu_fp32_capability():
    """Capability snapshot from the fp32-only fake torch (see test_spm_resolver)."""
    return discover(torch_module=_fake_torch_cpu_fp32_only())


def _t(label):
    """A tensor stand-in: only its dtype label matters to the audit."""
    return SimpleNamespace(dtype=label)


def _fp32_state_dict():
    """A classic fp32 SR checkpoint with bookkeeping tensors."""
    return {
        'conv_first.weight': _t('torch.float32'),
        'body.1.rdb1.conv1.weight': _t('torch.float32'),
        'conv_last.weight': _t('torch.float32'),
        'conv_last.bias': _t('torch.float32'),
    }


def test_audit_reports_counts_and_bookkeeping():
    """fp32 weights with int64 num_batches_tracked audit cleanly as non-mixed."""
    state = _fp32_state_dict()
    state['body.0.bn.num_batches_tracked'] = _t('torch.int64')
    audit = audit_checkpoint(state)
    assert audit['dtypes'] == {'fp32': 4, 'int64': 1}
    assert audit['mixed'] is False
    assert audit['unknown_dtypes'] == {}


def test_audit_flags_mixed_precision_storage():
    """An fp16/fp32 mixed checkpoint is mixed, with a note naming both dtypes."""
    state = _fp32_state_dict()
    state['conv_first.weight'] = _t('torch.float16')
    audit = audit_checkpoint(state)
    assert audit['mixed'] is True
    assert audit['dtypes']['fp16'] == 1 and audit['dtypes']['fp32'] == 3
    assert any('fp16' in note and 'fp32' in note for note in audit['notes'])


def test_audit_records_unknown_dtypes_without_crashing():
    """Encodings outside the registry are counted and named, never dropped."""
    state = {'quant.weight': _t('torch.custom_packed_qformat')}
    audit = audit_checkpoint(state)
    assert audit['dtypes'] == {}
    assert audit['unknown_dtypes'] == {'torch.custom_packed_qformat': 1}
    assert any('outside the SPM registry' in note for note in audit['notes'])


def test_dominant_storage_ignores_bookkeeping():
    """Bookkeeping tensors must not win the dominant-dtype vote."""
    state = _fp32_state_dict()
    state['bn.running_mean'] = _t('torch.int64')
    audit = audit_checkpoint(state)
    assert dominant_storage_dtype(audit) == 'fp32'


def test_same_dtype_verdict_is_ok(cpu_fp32_capability):
    """Requesting fp32 against an fp32 checkpoint needs no conversion."""
    result = audit_and_validate(_fp32_state_dict(), cpu_fp32_capability, 'fp32', 'cpu')
    assert result['conversion']['verdict'] == 'ok'
    assert any('no conversion at load' in f for f in result['conversion']['findings'])


def test_fp32_checkpoint_with_int8_request_is_lossy(cpu_fp32_capability):
    """Quantizing fp32 weights at load is flagged lossy with a calibration warning."""
    resolution = resolve('int8', cpu_fp32_capability, device_kind='cpu')
    conversion = validate_conversion(audit_checkpoint(_fp32_state_dict()), resolution)
    assert conversion['verdict'] == 'lossy_quantization'
    assert any('calibration' in warning for warning in conversion['warnings'])


def test_int8_checkpoint_with_fp32_request_needs_dequantization(cpu_fp32_capability):
    """Integer weights under a float request mean dequantization at load."""
    state = {'quant.weight': _t('torch.int8'), 'quant.scale': _t('torch.float32')}
    state['quant.weight'] = _t('torch.int8')
    state['quant.weight2'] = _t('torch.int8')
    state['quant.weight3'] = _t('torch.int8')
    resolution = resolve('fp32', cpu_fp32_capability, device_kind='cpu')
    conversion = validate_conversion(audit_checkpoint(state), resolution)
    assert conversion['verdict'] == 'conversion_required'
    assert any('dequantizes' in f for f in conversion['findings'])


def test_no_torch_audit_stays_informational():
    """Without torch, findings are emitted but marked informational only."""
    from realesrgan.spm.validation import TORCH_DTYPE_TO_KEY
    assert TORCH_DTYPE_TO_KEY['torch.float16'] == 'fp16'
    resolution = resolve('fp16', discover(torch_module=False), device_kind='cpu')
    conversion = validate_conversion(audit_checkpoint(_fp32_state_dict()), resolution)
    assert any('informational only' in warning for warning in conversion['warnings'])


def test_fp16_storage_with_fallback_effective_is_recorded(cpu_fp32_capability):
    """fp16 storage under an fp16 request that fell back to fp32 is a recorded conversion."""
    state = {name: _t('torch.float16') for name in ('a.weight', 'b.weight')}
    resolution = resolve('fp16', cpu_fp32_capability, device_kind='cpu')
    assert resolution.effective == 'fp32'
    conversion = validate_conversion(audit_checkpoint(state), resolution)
    assert conversion['verdict'] == 'conversion_required'
    assert any('fp16' in f and 'fp32' in f for f in conversion['findings'])
