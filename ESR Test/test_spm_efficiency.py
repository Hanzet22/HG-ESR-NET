"""Tests for the SPM efficiency technique catalog (ROADMAP 6)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from realesrgan.spm.efficiency import (CATALOG, Technique, catalog_problems, direct_relevance_keys, get_technique,
                                       inference_ready_keys, list_techniques)


def test_catalog_is_coherent():
    """Every efficiency entry passes its own validation."""
    assert catalog_problems() == {}, catalog_problems()


def test_all_five_roadmap_6_sections_represented():
    """6.1 through 6.5 are each represented and the catalog holds 21 techniques."""
    assert len(CATALOG) == 21
    sections = sorted(tech.section for tech in CATALOG.values())
    assert sections == [
        '6.1', '6.1', '6.1', '6.1', '6.2', '6.2', '6.2', '6.2', '6.2', '6.2', '6.3', '6.3', '6.3', '6.4', '6.4', '6.4',
        '6.5', '6.5', '6.5', '6.5', '6.5'
    ]
    for key in ('unstructured_sparsity', 'twofour_sparsity', 'magnitude_pruning', 'wanda', 'deep_compression',
                'sparsegpt', 'soft_target_distillation', 'moe_structure', 'kv_cache_precision', 'flash_attention_style',
                'bandwidth_aware_loading'):
        assert key in CATALOG, f'ROADMAP 6 missing {key}'


def test_moe_entries_are_catalog_only_for_dense_sr():
    """MoE techniques never claim direct SR relevance; the validator enforces it."""
    for key, tech in CATALOG.items():
        if tech.category == 'moe':
            assert tech.sr_relevance == 'catalog_only'
    broken = Technique(
        key='bad_moe', name='bad', section='6.4', category='moe', training_required=False, sr_relevance='direct')
    assert any('catalog-only' in problem for problem in broken.validate())


def test_training_required_never_inference_ready():
    """Techniques needing training are excluded from the inference-ready set."""
    for key, tech in CATALOG.items():
        assert tech.inference_ready == (not tech.training_required)
        if tech.training_required:
            assert key not in inference_ready_keys()
    ready = inference_ready_keys()
    assert 'magnitude_pruning' in ready
    assert 'soft_target_distillation' not in ready
    assert 'wanda' in ready


def test_sparsity_records_overhead_honesty():
    """Sparsity entries separate theoretical reduction from measured speedup."""
    twofour = get_technique('twofour_sparsity')
    assert '1.5x' in twofour.notes and '2x' in twofour.notes
    meta = get_technique('sparse_metadata_overhead')
    assert 'erase' in meta.description or 'metadata' in meta.description
    unstructured = get_technique('unstructured_sparsity')
    assert 'not the same number' in unstructured.notes


def test_unknown_technique_raises_keyerror_with_guidance():
    """A misspelled technique key fails with the registered key list."""
    with pytest.raises(KeyError) as excinfo:
        get_technique('nope')
    assert 'sparsegpt' in str(excinfo.value)
    assert list_techniques() == sorted(CATALOG)


def test_direct_relevance_subset():
    """Direct-relevance techniques are a strict subset of the catalog."""
    direct = direct_relevance_keys()
    assert set(direct) <= set(CATALOG)
    assert 'flash_attention_style' in direct
    assert 'moe_structure' not in direct
    assert 'gradient_compression' not in direct
