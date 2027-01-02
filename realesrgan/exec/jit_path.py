"""JIT execution path: torch.compile warm-up with registry bookkeeping (18.5).

Honesty contract for this module:
- torch.compile specializes static shapes (measured finding B3), so the key
  records ``shape_mode='static'`` and every new tile shape forces a fresh
  compile - the measured cold-start cost (~26.7s vs 0.44s for AOT export) is
  documented here and reported in telemetry, never hidden.
- torch.compile has no reusable binary artifact, so the registry record is
  ``artifact_kind='metadata'``: the full compatibility key still applies
  (graph, arch, weights hash, compiler + version, dtype, shape mode, device),
  but there is no file to hash and no integrity check to run.
- Per the bottleneck analysis (section 18.5 async preparation), JIT warm-up
  is designed to run in a background thread so it overlaps AOT tile
  execution instead of blocking the first pixel.
"""
from __future__ import annotations

import threading
import time
import torch

from .artifacts import ArtifactKey, ArtifactRecord
from .contracts import ExecutionDecision, ExecutionErrorKind, ExecutionPath

JIT_COMPILER_NAME = 'torch.compile'


def _make_key(model, graph_id, arch_name, compiler_version, dtype_key, device_class, shape_signature):
    """Build the full compatibility key for one JIT-compiled region (18.8).

    ``shape_signature`` is mandatory here: torch.compile with dynamic=False
    specializes the exact input shape (B3), so two different tile shapes are
    two different compiled artifacts and must never share a registry key.
    """
    from .onnx_path import weights_hash
    return ArtifactKey(
        graph_id=graph_id,
        arch_name=arch_name,
        weights_hash=weights_hash(model),
        compiler=JIT_COMPILER_NAME,
        compiler_version=compiler_version,
        dtype_key=dtype_key,
        shape_mode='static',
        device_class=device_class,
        shape_signature=shape_signature,
    )


def prepare_jit_region(model,
                       example_input,
                       graph_id,
                       arch_name,
                       registry,
                       dtype_key='fp32',
                       device_class='cpu',
                       compiler_version=None):
    """Compile a region with torch.compile and register a metadata record.

    Returns ``(compiled_model, record, decision, compile_seconds)``. On a
    warm registry hit the inductor cache makes the recompile cheap and the
    decision reason says so; on a cold miss the reason reports the measured
    B3 cold-start cost. A failed warm forward is a classified
    COMPILATION_FAILURE: the caller receives a fallback decision and a
    ``None`` compiled model - never a silently degraded callable.
    """
    if compiler_version is None:
        compiler_version = torch.__version__
    shape_signature = 'x'.join(str(dim) for dim in tuple(example_input.shape))
    key = _make_key(model, graph_id, arch_name, compiler_version, dtype_key, device_class, shape_signature)
    warm = registry.lookup(key) is not None
    started = time.perf_counter()
    decision = None
    record = None
    compiled = None
    try:
        compiled = torch.compile(model, dynamic=False)
        with torch.no_grad():
            compiled(example_input)
    except Exception as error:
        reason = (f'{ExecutionErrorKind.COMPILATION_FAILURE.value}: '
                  f'torch.compile warm forward failed: {error}')
        decision = ExecutionDecision(
            region_id=graph_id,
            path=ExecutionPath.FALLBACK,
            reason=reason,
        )
        return None, None, decision, time.perf_counter() - started
    compile_seconds = time.perf_counter() - started
    if warm:
        reason = ('warm metadata hit: full compatibility key matched, '
                  'inductor cache reused, recompile cheap (B3 avoided)')
    else:
        reason = (f'cold JIT compile: static-shape specialization (B3), '
                  f'measured cost class ~26.7s vs ~0.44s AOT export, '
                  f'took {compile_seconds:.2f}s')
    decision = ExecutionDecision(region_id=graph_id, path=ExecutionPath.JIT, reason=reason)
    record = ArtifactRecord(
        key=key,
        artifact_path='',
        integrity_hash='',
        artifact_kind='metadata',
    )
    problems = registry.register(record)
    if problems:
        record = None
    return compiled, record, decision, compile_seconds


def warm_jit_async(model,
                   example_input,
                   telemetry,
                   graph_id,
                   arch_name,
                   registry,
                   dtype_key='fp32',
                   device_class='cpu',
                   compiler_version=None,
                   ready_event=None,
                   holder=None):
    """Kick JIT warm-up in a background thread (18.5 async artifact preparation).

    Fills ``telemetry['jit_warmup']`` with ``started_at``, ``finished_at``,
    ``decision``, ``compile_seconds``, and the compiled callable itself so
    the CooperativeExecutor can prove overlap instead of claiming it. When
    ``ready_event`` is given it is set exactly once when warm-up finishes
    (success or failure), and ``holder`` receives ``model``/``shape`` before
    the event so waiters observe a consistent snapshot. Returns the thread;
    the caller keeps running AOT tiles while this compiles.
    """

    def _warm():
        telemetry.setdefault('jit_warmup', {})
        slot = telemetry['jit_warmup']
        slot['started_at'] = time.perf_counter()
        try:
            compiled, record, decision, seconds = prepare_jit_region(
                model,
                example_input,
                graph_id,
                arch_name,
                registry,
                dtype_key=dtype_key,
                device_class=device_class,
                compiler_version=compiler_version,
            )
            slot['decision'] = decision
            slot['record_registered'] = record is not None
            slot['compile_seconds'] = seconds
            slot['compiled'] = compiled
            if holder is not None and compiled is not None:
                holder['model'] = compiled
                holder['shape'] = tuple(example_input.shape)
        except Exception as error:
            slot['decision'] = ExecutionDecision(
                region_id=graph_id,
                path=ExecutionPath.FALLBACK,
                reason=(f'{ExecutionErrorKind.COMPILATION_FAILURE.value}: '
                        f'async JIT warm-up raised: {error}'),
            )
            slot['record_registered'] = False
        slot['finished_at'] = time.perf_counter()
        if ready_event is not None:
            ready_event.set()

    thread = threading.Thread(target=_warm, name='hg-jit-warmup', daemon=True)
    thread.start()
    return thread
