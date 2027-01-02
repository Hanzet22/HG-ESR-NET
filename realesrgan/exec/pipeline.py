"""One-call entry into the cooperative execution engine (V1.5.8).

This is the supported seam between the 18.x engine and callers that do not
want to assemble registry/executor/precision themselves. It is deliberately
NOT wired into ``realesrgan.utils.RealESRGANer.tile_process`` yet: the real
pipeline owns padding, OOM retry, and canvas semantics that need their own
measured integration (recorded in docs/BOTTLENECK-ANALYSIS.md section 11).
SPM honesty carries over unchanged: precision follows the checkpoint's own
storage dtypes via the SPM audit by default, parity is verified per tile by
default, and the telemetry returned reports everything that happened.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_CACHE_DIR = str(Path.home() / '.cache' / 'hg-esr-net' / 'exec')


def default_cache_dir():
    """The artifact cache location: ``HG_EXEC_CACHE`` or the user cache."""
    return os.environ.get('HG_EXEC_CACHE') or DEFAULT_CACHE_DIR


def run_cooperative(model,
                    image,
                    cache_dir=None,
                    registry=None,
                    tile=128,
                    max_workers=2,
                    parity=True,
                    parity_sample=1,
                    tile_policy='fixed',
                    bounded_memory=False,
                    precision_request='auto',
                    mixed_jit=True,
                    prewarm_jit=False,
                    intra_op_threads=None,
                    drift_tolerance=None,
                    orchestrator=None):
    """Run one image through the cooperative JIT/AOT engine and return ``(output, telemetry)``.

    Assembles the sensible defaults so a caller needs one call: an
    ``ArtifactRegistry`` over ``HG_EXEC_CACHE`` (or ``~/.cache/hg-esr-net/
    exec``) with stat-validated integrity, a ``CooperativeExecutor`` with the
    event-driven coordinator, and SPM checkpoint-driven precision when
    ``precision_request='auto'`` (the default follows the checkpoint's own
    storage dtypes). Parity verifies every tile by default
    (``parity_sample=1``); the tile policy defaults to ``fixed`` so an
    explicit tile is never silently replaced. Everything the run decided is
    in the returned telemetry, never hidden.
    """
    from .artifacts import ArtifactRegistry
    from .coordinator import CooperativeExecutor
    from .onnx_path import DEFAULT_DRIFT_TOLERANCE

    if image.dim() == 3:
        image = image.unsqueeze(0)
    cache_dir = cache_dir or default_cache_dir()
    registry = registry or ArtifactRegistry(cache_dir=cache_dir)
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir,
        graph_id=f'pipeline-{model.__class__.__name__}',
        arch_name=model.__class__.__name__,
        tile=tile,
        max_workers=max_workers,
        parity=parity,
        parity_sample=max(1, int(parity_sample)),
        tile_policy=tile_policy,
        bounded_memory=bounded_memory,
        precision_request=precision_request,
        mixed_jit=mixed_jit,
        prewarm_jit=prewarm_jit,
        intra_op_threads=intra_op_threads,
        drift_tolerance=DEFAULT_DRIFT_TOLERANCE if drift_tolerance is None else drift_tolerance,
        orchestrator=orchestrator)
    return executor.run(image)
