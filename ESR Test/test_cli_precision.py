"""Tests for the SPM-resolved --precision CLI wiring (ROADMAP 3.4, 3.7, 11.8)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from test_spm_capability import _fake_torch
from test_spm_resolver import _fake_torch_cpu_fp32_only

from inference_realesrgan import resolve_precision
from realesrgan.spm.capability import discover


def test_no_request_keeps_legacy_fp16_default():
    """Without --precision the legacy default (fp16 half) is preserved exactly."""
    info = resolve_precision(None, False)
    assert info['engine_executed'] == 'fp16' and info['half'] is True and info['spm'] is None


def test_fp32_flag_keeps_legacy_behavior():
    """--fp32 alone still yields the fp32 engine path."""
    info = resolve_precision(None, True)
    assert info['engine_executed'] == 'fp32' and info['half'] is False and info['spm'] is None


def test_explicit_fp32_on_fake_cpu_records_spm():
    """An explicit fp32 request resolves natively and records the SPM dict."""
    info = resolve_precision('fp32', False, capability=discover(torch_module=_fake_torch_cpu_fp32_only()))
    assert info['engine_executed'] == 'fp32' and info['half'] is False
    assert info['spm']['effective'] == 'fp32' and info['spm']['execution_path'] == 'native'


def test_fp16_request_falls_back_on_fp32_only_cpu():
    """fp16 on an fp32-only CPU stack falls back; engine executes fp32 honestly."""
    info = resolve_precision('fp16', False, capability=discover(torch_module=_fake_torch_cpu_fp32_only()))
    assert info['spm']['effective'] == 'fp32'
    assert info['spm']['execution_path'] == 'fallback'
    assert info['engine_executed'] == 'fp32' and info['half'] is False


def test_nvfp4_request_executes_fp32_through_conversion():
    """nvfp4 resolves through conversion; the engine executes fp32 with reasons kept."""
    info = resolve_precision('nvfp4', False, capability=discover(torch_module=_fake_torch_cpu_fp32_only()))
    assert info['spm']['execution_path'] == 'conversion'
    assert info['engine_executed'] == 'fp32'
    assert any('no standalone torch dtype' in w for w in info['spm']['reasons'] + info['warnings'])


def test_bf16_native_request_warns_about_adapter_limit():
    """A natively-supported bf16 still executes fp32 because the adapter is fp16/fp32 only."""
    capability = discover(torch_module=_fake_torch(dtypes_ok=('float32', 'bfloat16')))
    info = resolve_precision('bf16', False, capability=capability)
    assert info['spm']['effective'] == 'bf16'
    assert info['engine_executed'] == 'fp32' and info['half'] is False
    assert any('fp16/fp32 only' in warning for warning in info['warnings'])


def test_unknown_precision_raises_value_error():
    """Typo precision keys fail loudly with the registry hint, never silently."""
    with pytest.raises(ValueError, match='nope-format'):
        resolve_precision('nope-format', False, capability=discover(torch_module=_fake_torch_cpu_fp32_only()))


def test_missing_spm_package_falls_back_to_legacy_switch(monkeypatch):
    """If the SPM package is somehow unavailable, the legacy switch rules with a warning."""
    monkeypatch.setitem(sys.modules, 'realesrgan.spm.resolver', None)
    info = resolve_precision('bf16', False)
    assert info['engine_executed'] == 'fp16' and info['half'] is True
    assert any('unavailable' in warning for warning in info['warnings'])


def test_no_torch_request_is_honest_not_fake_native():
    """Without torch the resolution is unavailable and the engine falls back safely to fp32."""
    info = resolve_precision('fp16', False, capability=discover(torch_module=False))
    assert info['spm']['execution_path'] == 'unavailable'
    assert any('NOT applied' in warning for warning in info['warnings'])
    assert info['engine_executed'] == 'fp32'
