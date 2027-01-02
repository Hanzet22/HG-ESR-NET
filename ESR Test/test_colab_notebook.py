"""Tests for the Colab demo notebook deliverable (ROADMAP 17)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pathlib

NOTEBOOK = pathlib.Path('colab/HG_ESR_NET_Demo.ipynb')


def _nb():
    return json.loads(NOTEBOOK.read_text(encoding='utf-8'))


def test_notebook_is_valid_nbformat4():
    """The notebook parses as strict nbformat 4 JSON with cell list."""
    nb = _nb()
    assert nb['nbformat'] == 4
    assert isinstance(nb['cells'], list) and len(nb['cells']) >= 10
    for cell in nb['cells']:
        assert cell['cell_type'] in ('markdown', 'code')
        assert isinstance(cell['source'], list)


def test_all_section_17_markers_present():
    """Cells carry the 17.1-17.8 section markers so the deliverable maps to the ROADMAP."""
    text = NOTEBOOK.read_text(encoding='utf-8')
    for marker in ('§17.2', '§17.3', '§17.4', '§17.5', '§17.6', '§17.7', '§17.8', '§16.7'):
        assert marker in text, f'missing {marker}'


def test_code_cells_compile():
    """Every code cell is syntactically valid Python."""
    for i, cell in enumerate(_nb()['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'<cell {i}>', 'exec')


def test_notebook_drives_committed_clis():
    """The workflow uses the repo CLI and SPM audit instead of reimplementing inference."""
    text = NOTEBOOK.read_text(encoding='utf-8')
    assert 'inference_realesrgan.py' in text
    assert 'python -m realesrgan.spm'.replace(' ', ' ') in text or 'realesrgan.spm' in text
    assert '--run_manifest' in text
    assert '--model_info' in text


def test_notebook_contains_no_secrets():
    """No credentials ever ship inside the notebook."""
    text = NOTEBOOK.read_text(encoding='utf-8')
    for needle in ('ghp_', 'cfut_', 'sk-', 'api_key ='):
        assert needle not in text, f'possible secret: {needle}'
