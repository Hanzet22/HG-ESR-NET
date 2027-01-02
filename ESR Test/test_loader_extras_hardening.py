"""Tests for the spandrel_extra_arches hardening in the universal loader (V1.5.9).

``_ensure_spandrel_extras`` previously caught only ``ImportError``: an extras
package that fails at import time in any other way (for example an arch file
calling a torch API removed in a newer torch) aborted the whole spandrel
branch, fell through to the archs2/ fallback, and left even MAIN-REGISTRY
models unloadable. The contract pinned here: a broken optional dependency
degrades to the spandrel main registry with the reason logged - never poisons
every load, never silently pretends the extras are available.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import builtins
import logging
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.universal_loader import load_sr_model

_REAL_IMPORT = builtins.__import__


def _tiny_rrdbnet_checkpoint(tmp_path):
    """A real (small) RRDBNet checkpoint - spandrel's main registry knows this arch."""
    model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=16, num_block=1, num_grow_ch=32)
    ckpt = tmp_path / 'tiny-rrdb.pth'
    torch.save(model.state_dict(), ckpt)
    return str(ckpt)


def _reset_extras_guard():
    import realesrgan.universal_loader as loader

    loader._EXTRA_ARCHES_INSTALLED = False


def test_broken_extras_degrade_to_main_registry(tmp_path, caplog, monkeypatch):
    """An extras import failing with a non-ImportError keeps the loader working."""

    def broken_import(name, *args, **kwargs):
        if name == 'spandrel_extra_arches':
            raise AttributeError("module 'torch.jit' has no attribute 'script'")
        return _REAL_IMPORT(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', broken_import)
    _reset_extras_guard()
    ckpt = _tiny_rrdbnet_checkpoint(tmp_path)
    with caplog.at_level(logging.WARNING, logger='realesrgan.universal_loader'):
        _, meta = load_sr_model(ckpt)
    assert meta['backend'] == 'spandrel'
    assert any('spandrel_extra_arches is installed but broken' in r.message for r in caplog.records)


def test_broken_extras_reason_is_recorded_not_swallowed(tmp_path, caplog, monkeypatch):
    """The logged reason names the original error type, so diagnosis stays possible."""

    def broken_import(name, *args, **kwargs):
        if name == 'spandrel_extra_arches':
            raise RuntimeError('boom at module import')
        return _REAL_IMPORT(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', broken_import)
    _reset_extras_guard()
    ckpt = _tiny_rrdbnet_checkpoint(tmp_path)
    with caplog.at_level(logging.WARNING, logger='realesrgan.universal_loader'):
        _, meta = load_sr_model(ckpt)
    assert meta['backend'] == 'spandrel'
    assert any('RuntimeError' in r.message and 'boom at module import' in r.message for r in caplog.records)


def test_healthy_extras_still_register(tmp_path, caplog):
    """Without breakage the extras register normally and the main registry loads."""
    _reset_extras_guard()
    ckpt = _tiny_rrdbnet_checkpoint(tmp_path)
    with caplog.at_level(logging.INFO, logger='realesrgan.universal_loader'):
        _, meta = load_sr_model(ckpt)
    assert meta['backend'] == 'spandrel'
    assert meta['arch'] == 'ESRGAN'
