"""Tests for the SPM hardware paradigm registry (ROADMAP 7)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from realesrgan.spm.hardware import CATALOG, Paradigm, backend_honesty, get_paradigm, paradigm_problems


def test_registry_is_coherent():
    """Every paradigm entry passes its own validation."""
    assert paradigm_problems() == {}


def test_all_eight_roadmap_7_paradigms_present():
    """7.1 through 7.8 are each represented exactly once."""
    assert len(CATALOG) == 9
    sections = sorted(p.section for p in CATALOG.values())
    assert sections == ['7.1', '7.1', '7.2', '7.3', '7.4', '7.5', '7.6', '7.7', '7.8']
    assert {get_paradigm(key).section for key in ('gpu_matrix', 'tpu_dataflow')} == {'7.1'}
    assert get_paradigm('photonic').section == '7.7'
    assert get_paradigm('emerging_numbers').section == '7.8'


def test_backend_honesty_matches_statuses():
    """Only GPU matrix execution is an available backend; the rest say partial or none."""
    honesty = backend_honesty()
    assert honesty['available'] == ['gpu_matrix']
    assert set(honesty['partial']) == {'dsp_edge', 'tpu_dataflow'}
    assert set(honesty['none']) == {'analog_imc', 'emerging_numbers', 'fpga', 'neuromorphic', 'photonic', 'sram_cim'}


def test_research_paradigms_never_claim_backends():
    """The honesty rule is enforced by validate(), not just by convention."""
    broken = Paradigm(
        key='x',
        name='X',
        section='7.4',
        maturity='research',
        backend_status='available',
        examples=('something', ),
        precision_notes='n',
        description='dishonest entry')
    assert any('not a backend claim' in problem for problem in broken.validate())
    for key in CATALOG:
        paradigm = get_paradigm(key)
        if paradigm.maturity == 'research':
            assert paradigm.backend_status == 'none'


def test_unknown_paradigm_raises_keyerror_with_guidance():
    """A typo fails loudly and lists what does exist."""
    with pytest.raises(KeyError, match='unknown SPM hardware paradigm'):
        get_paradigm('quantum_photonic_hybrid')


def test_analog_imc_records_effective_precision_caveats():
    """Analog entries must name ADC/DAC and variation, per ROADMAP 7.4."""
    notes = get_paradigm('analog_imc').precision_notes
    assert 'ADC' in notes and 'drift' in notes


def test_validation_catches_bad_metadata():
    """validate() flags unknown maturity/status and sections outside ROADMAP 7."""
    broken = Paradigm(
        key='x',
        name='X',
        section='15.4',
        maturity='quantum',
        backend_status='maybe',
        examples=(),
        precision_notes='n',
        description='broken on purpose')
    problems = broken.validate()
    assert any('maturity' in p for p in problems)
    assert any('backend_status' in p for p in problems)
    assert any('section' in p for p in problems)
    assert any('example' in p for p in problems)
