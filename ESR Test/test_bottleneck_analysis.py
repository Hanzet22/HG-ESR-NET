"""Acceptance gates for docs/BOTTLENECK-ANALYSIS.md (ROADMAP 18, V1.4.0)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pathlib
import pytest
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC = ROOT / 'docs' / 'BOTTLENECK-ANALYSIS.md'


@pytest.fixture(scope='module')
def text():
    assert DOC.is_file(), 'docs/BOTTLENECK-ANALYSIS.md must exist'
    return DOC.read_text()


def test_all_sections_present(text):
    for heading in [
            '## 1. Methodology', '## 2. Where the time goes', '## 3. Three execution paths measured',
            '## 4. Shape dynamism', '## 5. Parallelism', '## 6. Granularity', '## 7. Bottleneck-to-design mapping',
            '## 8. V1.4.x increment plan'
    ]:
        assert heading in text, f'missing section heading: {heading}'


def test_three_measured_paths_recorded(text):
    assert 'torch.conv2d' in text and '83%' in text
    assert '26.677' in text and '0.546' in text and '1.11x' in text
    assert '0.420' in text and '1.44x' in text


def test_dynamic_shape_failure_documented(text):
    assert '148' in text and '138' in text and 'INVALID_ARGUMENT' in text


def test_honesty_no_unmeasured_claims(text):
    assert 'no speedup is claimed' in text.lower()
    assert '18.10' in text and '18.12' in text


def test_design_mapping_covers_all_bottlenecks(text):
    for marker in ['B1', 'B2', 'B3', 'B4', 'B5', 'B6']:
        assert re.search(rf'\|\s*{marker}\s*\|', text), f'{marker} missing from mapping table'


def test_phase_plan_matches_roadmap_gates(text):
    for phase in ['Phase 1', 'Phase 2', 'Phase 3', 'Phase 4', 'Phase 5']:
        assert phase in text, f'phase {phase} missing from increment plan'
    assert 'V1.4.1' in text and 'V1.4.5' in text
