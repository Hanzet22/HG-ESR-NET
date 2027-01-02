"""Tests for the tile_process wiring of the cooperative engine (V1.5.9, Gap S1).

The real ``RealESRGANer.tile_process`` pipeline keeps its own padding, OOM
retry, and canvas semantics; the ``cooperative=True`` opt-in routes only the
per-tile model call through ``CooperativeExecutor.execute_tile`` (mixed
JIT/AOT with sampled parity and classified fallbacks). These tests pin the
contract: opt-in only (default stays eager), fp32-only torch checkpoints,
parity verified per tile, telemetry never hidden, and eager fallback on an
engine error instead of a lost tile.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch
import torch.nn as nn

from realesrgan.exec.api import ArtifactRegistry, CooperativeExecutor
from realesrgan.utils import RealESRGANer


class TinyUp(nn.Module):
    """Minimal 2x conv upsampler - small enough for fast deterministic tests."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.expand = nn.Conv2d(3, 3 * 2 * 2, 3, padding=1)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        return self.pixel_shuffle(self.expand(x))


def _tiny_checkpoint(tmpdir):
    path = os.path.join(str(tmpdir), 'tiny.pth')
    torch.save(TinyUp().state_dict(), path)
    return path


def _tiny_image(seed=0, height=100, width=120):
    rng = np.random.RandomState(seed)
    return (rng.rand(height, width, 3) * 255).astype(np.uint8)


def _make_restorer(model_path, tmpdir, **kwargs):
    defaults = dict(
        scale=2, model_path=model_path, model=TinyUp(), tile=48, tile_pad=4, pre_pad=0, show_tile_progress=False)
    defaults.update(kwargs)
    return RealESRGANer(**defaults)


def test_execute_tile_runs_aot_with_verified_parity(tmp_path):
    """execute_tile dispatches one crop through AOT with per-tile parity telemetry."""
    cache = str(tmp_path / 'cache')
    model = TinyUp()
    executor = CooperativeExecutor(
        model, ArtifactRegistry(cache_dir=cache), cache, graph_id='test', tile=32, parity=True, parity_sample=1)
    crop = torch.rand(1, 3, 32, 32)
    output, telemetry = executor.execute_tile(crop)
    assert output.shape == (1, 3, 64, 64)
    assert telemetry['tile_path'] == 'aot'
    assert telemetry['parity_verified_tiles'] == 1
    assert telemetry['drift_max'] < 0.01
    assert telemetry['error_kinds'] == []


def test_execute_tile_joins_warm_jit_for_matching_shape(tmp_path):
    """Once the async JIT warm-up is set, a matching-shape tile runs the JIT path."""
    cache = str(tmp_path / 'cache')
    model = TinyUp()
    executor = CooperativeExecutor(
        model,
        ArtifactRegistry(cache_dir=cache),
        cache,
        graph_id='test',
        tile=32,
        parity=True,
        parity_sample=1,
        mixed_jit=True)
    crop = torch.rand(1, 3, 32, 32)
    executor.execute_tile(crop)
    assert executor._jit_context is not None
    assert executor._jit_context['event'].wait(timeout=120.0)
    output, telemetry = executor.execute_tile(crop)
    assert telemetry['tile_path'] == 'jit'
    assert torch.allclose(output, model(crop), atol=0.01)


def test_execute_tile_falls_back_to_eager_without_session(tmp_path):
    """With mixed dispatch disabled and no AOT session the tile still completes eagerly."""
    cache = str(tmp_path / 'cache')
    model = TinyUp()
    executor = CooperativeExecutor(
        model, ArtifactRegistry(cache_dir=cache), cache, graph_id='test', tile=32, mixed_jit=False)
    executor._ensure_aot_session = lambda *a, **k: None  # noqa: E731 - force the no-session branch
    crop = torch.rand(1, 3, 32, 32)
    output, telemetry = executor.execute_tile(crop)
    assert output.shape == (1, 3, 64, 64)
    assert telemetry['tile_path'] == 'eager'
    assert telemetry['eager_tiles'] == 1


def test_cooperative_enhance_matches_eager(tmp_path):
    """cooperative=True output matches the eager pipeline within the drift tolerance."""
    ckpt = _tiny_checkpoint(tmp_path)
    img = _tiny_image()
    eager = _make_restorer(ckpt, tmp_path)
    out_eager, _ = eager.enhance(img, outscale=2)
    coop = _make_restorer(ckpt, tmp_path, cooperative=True)
    out_coop, _ = coop.enhance(img, outscale=2)
    assert out_eager.shape == out_coop.shape
    drift = np.abs(out_eager.astype(np.float64) - out_coop.astype(np.float64)).max()
    assert drift <= 1.0
    telemetry = coop.cooperative_telemetry
    assert telemetry is not None
    assert telemetry['jit_tiles'] + telemetry['aot_tiles'] + telemetry['eager_tiles'] > 0
    assert telemetry['jit_tiles'] + telemetry['aot_tiles'] + telemetry['eager_tiles'] == \
        len(telemetry['tile_paths'])
    assert telemetry['drift_max'] < 0.01
    assert coop.cooperative_telemetry['error_kinds'] == []


def test_default_stays_eager(tmp_path):
    """Without the opt-in nothing changes: no executor, no telemetry, eager canvas."""
    ckpt = _tiny_checkpoint(tmp_path)
    restorer = _make_restorer(ckpt, tmp_path)
    out, _ = restorer.enhance(_tiny_image(), outscale=2)
    assert out.shape[0] == 200 and out.shape[1] == 240
    assert restorer.cooperative is False
    assert restorer.cooperative_telemetry is None
    assert restorer._cooperative_executor is None


def test_cooperative_rejects_half_precision(tmp_path):
    """cooperative=True with half=True is refused up front, never mislabelled."""
    ckpt = _tiny_checkpoint(tmp_path)
    with pytest.raises(ValueError, match='fp32'):
        _make_restorer(ckpt, tmp_path, cooperative=True, half=True)


def test_cooperative_rejects_onnx_checkpoint(tmp_path):
    """A .onnx model already runs on ONNXRuntime; the torch JIT/AOT engine does not apply."""
    from realesrgan.exec.api import export_dynamic_onnx

    onnx_path = os.path.join(str(tmp_path), 'tiny.onnx')
    export_dynamic_onnx(TinyUp(), torch.rand(1, 3, 16, 16), onnx_path)
    assert os.path.isfile(onnx_path)
    with pytest.raises(ValueError, match='onnx'):
        RealESRGANer(
            scale=2,
            model_path=onnx_path,
            model=None,
            tile=32,
            tile_pad=4,
            pre_pad=0,
            show_tile_progress=False,
            cooperative=True)


def test_engine_error_falls_back_to_eager_tile(tmp_path):
    """An exception escaping the engine contract is recorded and answered with eager."""
    ckpt = _tiny_checkpoint(tmp_path)
    coop = _make_restorer(ckpt, tmp_path, cooperative=True)
    executor = coop._ensure_cooperative_executor()
    coop.cooperative_telemetry = {
        'tile_paths': [],
        'jit_tiles': 0,
        'aot_tiles': 0,
        'eager_tiles': 0,
        'drift_max': 0.0,
        'parity_verified_tiles': 0,
        'parity_skipped_tiles': 0,
        'error_kinds': [],
        'decisions': 0,
        'tile_latencies': []
    }

    def boom(*args, **kwargs):
        raise RuntimeError('engine exploded')

    executor.execute_tile = boom
    tile = torch.rand(1, 3, 56, 56)
    output = coop._cooperative_forward(tile)
    assert output.shape == (1, 3, 112, 112)
    telemetry = coop.cooperative_telemetry
    assert telemetry['eager_tiles'] == 1
    assert any('engine exploded' in kind for kind in telemetry['error_kinds'])


def test_close_joins_warm_thread_and_is_idempotent(tmp_path):
    """close() bounded-joins a still-running JIT warm-up - without it, a compile
    thread alive at interpreter finalization segfaults the process (measured
    exit 139 on the real 23-block generator, exit 0 with the join)."""
    import threading
    import time as _time

    cache = str(tmp_path / 'cache')
    model = TinyUp()
    executor = CooperativeExecutor(
        model, ArtifactRegistry(cache_dir=cache), cache, graph_id='test', tile=32, mixed_jit=False)
    slow = threading.Thread(target=_time.sleep, args=(0.2, ), daemon=True)
    slow.start()
    executor._jit_warm_thread = slow
    started = _time.perf_counter()
    executor.close()
    assert _time.perf_counter() - started >= 0.2
    assert executor._jit_warm_thread is None
    executor.close()
    executor.close()


def test_cooperative_executor_close_hook_registered_once(tmp_path):
    """The wiring registers the atexit close hook when the executor is built."""
    import atexit

    ckpt = _tiny_checkpoint(tmp_path)
    coop = _make_restorer(ckpt, tmp_path, cooperative=True)
    before = atexit._ncallbacks() if hasattr(atexit, '_ncallbacks') else None
    coop._ensure_cooperative_executor()
    assert coop._cooperative_executor is not None
    after = atexit._ncallbacks() if hasattr(atexit, '_ncallbacks') else None
    assert before is None or after == before + 1
    coop._ensure_cooperative_executor()
    after2 = atexit._ncallbacks() if hasattr(atexit, '_ncallbacks') else None
    assert after2 == after


def test_sampled_parity_skips_verification(tmp_path):
    """parity_sample=4 verifies every 4th tile only; skipped tiles stay counted."""
    cache = str(tmp_path / 'cache')
    model = TinyUp()
    executor = CooperativeExecutor(
        model,
        ArtifactRegistry(cache_dir=cache),
        cache,
        graph_id='test',
        tile=32,
        parity=True,
        parity_sample=4,
        mixed_jit=False)
    outputs = [executor.execute_tile(torch.rand(1, 3, 32, 32), tile_index=i)[1] for i in range(8)]
    verified = sum(t['parity_verified_tiles'] for t in outputs)
    skipped = sum(t['parity_skipped_tiles'] for t in outputs)
    assert verified == 2
    assert skipped == 6
