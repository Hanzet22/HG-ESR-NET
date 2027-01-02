"""Tests for the SPM quantization method catalog (ROADMAP 5)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from test_spm_resolver import _fake_torch_cpu_fp32_only
from types import SimpleNamespace

from realesrgan.spm.capability import discover
from realesrgan.spm.methods import CATALOG, QuantMethod, catalog_problems, get_method, list_methods, recommend_methods
from realesrgan.spm.resolver import resolve
from realesrgan.spm.validation import audit_checkpoint


def _t(label):
    """A tensor stand-in: only its dtype label matters to the audit."""
    return SimpleNamespace(dtype=label)


def test_catalog_is_coherent():
    """Every method entry passes its own validation."""
    assert catalog_problems() == {}


def test_catalog_keys_are_unique_and_sorted():
    """list_methods() returns every key exactly once, sorted."""
    keys = list_methods()
    assert keys == sorted(set(keys)) and len(keys) == len(CATALOG) == 16


def test_roadmap_5_flagships_are_present():
    """The explicitly named ROADMAP 5 methods all exist with honest requirements."""
    for key in ('ptq_static', 'qat_ste', 'llm_int8', 'smoothquant', 'gptq', 'awq', 'spqr', 'nf4_qlora'):
        method = get_method(key)
        assert method.key == key
    assert get_method('qat_ste').training_required is True
    assert get_method('gptq').calibration_required is True
    assert get_method('nf4_qlora').granularity == 'per-block'


def test_unknown_method_raises_keyerror_with_guidance():
    """A typo fails loudly and lists what does exist."""
    with pytest.raises(KeyError, match='unknown SPM quantization method'):
        get_method('quantize_really_hard')


def test_method_validation_catches_bad_metadata():
    """validate() flags unknown families, empty targets, and lazy QAT entries."""
    broken = QuantMethod(
        key='x',
        name='X',
        family='magic',
        targets=(),
        granularity='per-eon',
        calibration_required=False,
        training_required=False,
        runtime_overhead='none',
        description='broken on purpose')
    problems = broken.validate()
    assert any('family' in p for p in problems)
    assert any('target' in p for p in problems)
    assert any('granularity' in p for p in problems)
    lazy_qat = QuantMethod(
        key='y',
        name='Y',
        family='qat',
        targets=('weights', ),
        granularity=None,
        calibration_required=False,
        training_required=False,
        runtime_overhead='none',
        description='qat that pretends to be free')
    assert any('training' in p for p in lazy_qat.validate())


def test_fp32_checkpoint_gets_weight_only_suggestion():
    """fp32 storage under an fp32 run suggests weight-only as the memory lever."""
    capability = discover(torch_module=_fake_torch_cpu_fp32_only())
    audit = audit_checkpoint({'w': _t('torch.float32')})
    resolution = resolve('fp32', capability, device_kind='cpu')
    keys = [entry['key'] for entry in recommend_methods(audit, resolution)]
    assert 'weight_only' in keys and 'ptq_dynamic' not in keys


def test_int8_checkpoint_gets_dynamic_and_decomposition():
    """int8 storage suggests dynamic scaling plus the outlier decomposition."""
    capability = discover(torch_module=_fake_torch_cpu_fp32_only())
    audit = audit_checkpoint({'w': _t('torch.int8')})
    resolution = resolve('fp32', capability, device_kind='cpu')
    keys = [entry['key'] for entry in recommend_methods(audit, resolution)]
    assert 'ptq_dynamic' in keys and 'llm_int8' in keys


def test_no_torch_defers_advice():
    """Without a runtime, method advice is deferred, never faked."""
    audit = audit_checkpoint({'w': _t('torch.float32')})
    resolution = resolve('fp16', discover(torch_module=False), device_kind='cpu')
    recommendations = recommend_methods(audit, resolution)
    assert recommendations[0]['key'] == 'none'
    assert 'deferred' in recommendations[0]['why']


def test_every_recommendation_is_training_free():
    """Inference-time recommendations never include training-required methods."""
    capability = discover(torch_module=_fake_torch_cpu_fp32_only())
    for audit in ({'w': _t('torch.float32')}, {'w': _t('torch.int8')}, {'w': _t('torch.int4')}):
        for requested in ('fp32', 'fp16', 'nvfp4'):
            try:
                resolution = resolve(requested, capability, device_kind='cpu')
            except ValueError:
                continue
            for entry in recommend_methods(audit, resolution):
                if entry['key'] == 'none':
                    continue
                assert get_method(entry['key']).training_required is False, entry
                assert 'why' in entry and entry['why']
