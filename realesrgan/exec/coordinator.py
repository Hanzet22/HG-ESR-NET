"""Cooperative execution coordinator: Rust core bridge + tile parallelism (18.4, 18.7).

Honesty contract for this module:
- The Rust crate (``rust/coordinator``) is a coordination prototype (dependency
  DAG, bounded queue with backpressure, budget admission, cancellation). It
  never touches tensor data; telemetry always reports which backend actually
  scheduled the run (``rust-prototype`` or ``python-fallback``) - no silent
  substitution between coordinators.
- When the shared library is absent (fresh clone, CI runner), the bridge
  reports unavailable and the pure-Python scheduler with the identical
  protocol takes over; tests skip Rust-specific cases instead of failing.
- Cooperative means measurable overlap: AOT tiles execute on a bounded worker
  pool while torch.compile JIT warm-up runs in a background thread, and the
  telemetry proves the intervals intersect rather than asserting it.
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
import torch
from collections import OrderedDict
from pathlib import Path
from queue import Full, Queue

from .contracts import ExecutionDecision, ExecutionErrorKind, ExecutionPath
from .devices import DeviceOrchestrator
from .jit_path import prepare_jit_region, warm_jit_async
from .onnx_path import DEFAULT_DRIFT_TOLERANCE, execute_aot_region, max_abs_drift, prepare_aot_region
from .policy import PressureMonitor, RuntimeState, resolve_tile_size
from .regions import REGION_MODES, partition_regions, region_summary
from .telemetry_core import build_telemetry_core

COORDINATOR_LIB_ENV = 'HG_COORDINATOR_LIB'
DEFAULT_COORDINATOR_LIB = (
    Path(__file__).resolve().parents[2] / 'rust' / 'coordinator' / 'target' / 'release' / 'libhg_coordinator.so')

SUBMIT_OK = 0
SUBMIT_QUEUE_FULL = 1
SUBMIT_OVER_BUDGET = 2
SUBMIT_UNKNOWN = 3


class CoordStats(ctypes.Structure):
    """Mirror of the Rust ``HgCoordStats`` snapshot struct (V1.6.7).

    Field order IS the ABI - it must match ``rust/coordinator/src/lib.rs``
    exactly (eight c_ulonglong counters, fixed layout).
    """
    _fields_ = [
        ('tasks_added', ctypes.c_ulonglong),
        ('tasks_submitted', ctypes.c_ulonglong),
        ('tasks_dispatched', ctypes.c_ulonglong),
        ('tasks_completed', ctypes.c_ulonglong),
        ('tasks_cancelled', ctypes.c_ulonglong),
        ('queue_full_rejections', ctypes.c_ulonglong),
        ('budget_rejections', ctypes.c_ulonglong),
        ('committed_bytes_peak', ctypes.c_ulonglong),
    ]


class RustBridge:
    """ctypes bridge to the Rust coordinator's coarse-grained C ABI (18.7)."""

    def __init__(self, queue_capacity, budget_bytes, lib_path=None):
        path = Path(lib_path or os.environ.get(COORDINATOR_LIB_ENV) or DEFAULT_COORDINATOR_LIB)
        self.backend = 'rust-prototype'
        self._lib = None
        self._handle = None
        if not path.is_file():
            return
        try:
            lib = ctypes.CDLL(str(path))
            lib.hg_coord_new.argtypes = [ctypes.c_size_t, ctypes.c_ulonglong]
            lib.hg_coord_new.restype = ctypes.c_void_p
            lib.hg_coord_add_task.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_size_t, ctypes.c_ulonglong
            ]
            lib.hg_coord_add_task.restype = ctypes.c_ulonglong
            lib.hg_coord_submit.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong]
            lib.hg_coord_submit.restype = ctypes.c_int
            lib.hg_coord_dispatch.argtypes = [ctypes.c_void_p]
            lib.hg_coord_dispatch.restype = ctypes.c_ulonglong
            lib.hg_coord_complete.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong]
            lib.hg_coord_complete.restype = ctypes.c_int
            lib.hg_coord_wait_completed.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulonglong]
            lib.hg_coord_wait_completed.restype = ctypes.c_size_t
            lib.hg_coord_cancel_all.argtypes = [ctypes.c_void_p]
            lib.hg_coord_cancel_all.restype = ctypes.c_size_t
            lib.hg_coord_free.argtypes = [ctypes.c_void_p]
            lib.hg_coord_free.restype = None
        except OSError:
            return
        self._lib = lib
        self._handle = lib.hg_coord_new(queue_capacity, budget_bytes)
        # V1.5.7 boundary extensions are additive: an older shared library
        # keeps working through the recorded fallbacks, never a silent
        # substitution of semantics.
        self._wait_dispatch = getattr(lib, 'hg_coord_wait_dispatch', None)
        if self._wait_dispatch is not None:
            self._wait_dispatch.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong]
            self._wait_dispatch.restype = ctypes.c_ulonglong
        self._set_feed_done = getattr(lib, 'hg_coord_set_feed_done', None)
        if self._set_feed_done is not None:
            self._set_feed_done.argtypes = [ctypes.c_void_p]
            self._set_feed_done.restype = None
        self._add_task_with_buffer = getattr(lib, 'hg_coord_add_task_with_buffer', None)
        if self._add_task_with_buffer is not None:
            self._add_task_with_buffer.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_size_t, ctypes.c_ulonglong, ctypes.c_ulonglong
            ]
            self._add_task_with_buffer.restype = ctypes.c_ulonglong
        self._committed_bytes_fn = getattr(lib, 'hg_coord_committed_bytes', None)
        if self._committed_bytes_fn is not None:
            self._committed_bytes_fn.argtypes = [ctypes.c_void_p]
            self._committed_bytes_fn.restype = ctypes.c_ulonglong
        self.supports_buffers = self._add_task_with_buffer is not None

    @property
    def available(self):
        """True when the shared library loaded and the handle is live."""
        return self._lib is not None and self._handle is not None

    def add_task(self, region_id, deps, cost_bytes):
        """Register a task and its dependencies; returns the assigned id."""
        deps_array = (ctypes.c_ulonglong * len(deps))(*deps)
        return self._lib.hg_coord_add_task(self._handle, region_id.encode('utf-8'), deps_array, len(deps), cost_bytes)

    def add_task_with_buffer(self, region_id, deps, tensor):
        """Register a task costed at the tensor's real byte size (V1.5.7).

        Zero-copy contract: only the data pointer value and the byte length
        cross the boundary for budget accounting - the Rust core never
        dereferences, reads, or writes the buffer.
        """
        deps_array = (ctypes.c_ulonglong * len(deps))(*deps)
        return self._add_task_with_buffer(self._handle, region_id.encode('utf-8'), deps_array, len(deps),
                                          tensor.data_ptr(),
                                          tensor.numel() * tensor.element_size())

    def wait_dispatch(self, timeout_seconds):
        """Event-driven blocking dispatch at the boundary (V1.5.7).

        Blocks inside the Rust core on its condition until a ready task, the
        feed-done flag, or the timeout; an older library without the symbol
        falls back to the poll-style dispatch.
        """
        if self._wait_dispatch is None:
            return self.dispatch()
        task_id = self._wait_dispatch(self._handle, max(0, int(timeout_seconds * 1000)))
        return None if task_id == 0 else task_id

    def set_feed_done(self):
        """Tell the core the producer side is done (wakes blocked waiters)."""
        if self._set_feed_done is not None:
            self._set_feed_done(self._handle)

    def committed_bytes(self):
        """Live committed budget bytes, for observability and tests."""
        if self._committed_bytes_fn is None:
            return None
        return self._committed_bytes_fn(self._handle)

    def submit(self, task_id):
        """Submit for scheduling: returns the C ABI status code."""
        return self._lib.hg_coord_submit(self._handle, task_id)

    def dispatch(self):
        """Take the next ready task, or None when nothing is dispatchable."""
        task_id = self._lib.hg_coord_dispatch(self._handle)
        return None if task_id == 0 else task_id

    def complete(self, task_id):
        """Mark a running task completed and release its budget cost."""
        return self._lib.hg_coord_complete(self._handle, task_id) == SUBMIT_OK

    def wait_completed(self, expected, timeout_seconds):
        """Block until ``expected`` completions or the timeout elapses."""
        return self._lib.hg_coord_wait_completed(self._handle, expected, int(timeout_seconds * 1000))

    def cancel_all(self):
        """Cancel all blocked/queued tasks and release their costs."""
        return self._lib.hg_coord_cancel_all(self._handle)

    def free(self):
        """Release the Rust coordinator handle exactly once."""
        if self._lib is not None and self._handle is not None:
            self._lib.hg_coord_free(self._handle)
            self._handle = None

    def run_stats(self):
        """Aggregated run counters from the Rust core (V1.6.7), or None.

        None means the shared library is absent or predates the V1.6.7
        ``hg_coord_stats`` symbol - the additive-boundary pattern from
        V1.5.7: an older library keeps working, the missing capability is
        reported, never silently substituted.
        """
        if self._lib is None or not hasattr(self._lib, 'hg_coord_stats'):
            return None
        self._lib.hg_coord_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(CoordStats)]
        self._lib.hg_coord_stats.restype = ctypes.c_int
        stats = CoordStats()
        code = self._lib.hg_coord_stats(ctypes.c_void_p(self._handle), ctypes.byref(stats))
        if code != 0:
            return None
        return {
            'tasks_added': stats.tasks_added,
            'tasks_submitted': stats.tasks_submitted,
            'tasks_dispatched': stats.tasks_dispatched,
            'tasks_completed': stats.tasks_completed,
            'tasks_cancelled': stats.tasks_cancelled,
            'queue_full_rejections': stats.queue_full_rejections,
            'budget_rejections': stats.budget_rejections,
            'committed_bytes_peak': stats.committed_bytes_peak,
        }


class PythonTaskQueue:
    """Pure-Python coordinator fallback with the identical task protocol.

    Used when the Rust shared library is unavailable. Same semantics: bounded
    queue with explicit backpressure, dependency-ready dispatch, budget
    admission, completion events, cancellation.
    """

    def __init__(self, queue_capacity, budget_bytes):
        self.backend = 'python-fallback'
        self._capacity = max(1, queue_capacity)
        self._budget_bytes = budget_bytes
        self._committed = 0
        self._tasks = {}
        self._queue = Queue(maxsize=self._capacity)
        self._completed = []
        self._cancelled = set()
        self._lock = threading.Lock()
        self._signal = threading.Condition(self._lock)
        self._feed_done = False
        self.supports_buffers = True

    @property
    def available(self):
        """The fallback is always available."""
        return True

    def add_task(self, region_id, deps, cost_bytes):
        """Register a task and its dependencies; returns the assigned id."""
        with self._lock:
            task_id = max(self._tasks, default=0) + 1
            self._tasks[task_id] = {'region_id': region_id, 'deps': list(deps), 'cost_bytes': cost_bytes}
            return task_id

    def add_task_with_buffer(self, region_id, deps, tensor):
        """Register a task costed at the tensor's real byte size (V1.5.7).

        Same zero-copy contract as the Rust boundary: the tensor itself is
        never stored or copied here - only its measured byte size is used
        for budget admission.
        """
        return self.add_task(region_id, deps, tensor.numel() * tensor.element_size())

    def submit(self, task_id):
        """Admission control then bounded enqueue; returns a status code."""
        with self._signal:
            task = self._tasks.get(task_id)
            if task is None or task_id in self._cancelled:
                return SUBMIT_UNKNOWN
            if self._committed + task['cost_bytes'] > self._budget_bytes:
                return SUBMIT_OVER_BUDGET
            try:
                self._queue.put_nowait(task_id)
            except Full:
                return SUBMIT_QUEUE_FULL
            self._committed += task['cost_bytes']
            self._signal.notify_all()
            return SUBMIT_OK

    def _take_ready_locked(self):
        """Remove the first dependency-ready queued task (caller holds the lock).

        A task completed while still queued is dropped, never re-dispatched -
        the identical staleness guard the Rust core enforces.
        """
        for _ in range(self._queue.qsize()):
            task_id = self._queue.get_nowait()
            task = self._tasks[task_id]
            if task_id in self._completed:
                continue
            if all(dep in self._completed for dep in task['deps']):
                return task_id
            self._queue.put_nowait(task_id)
        return None

    def dispatch(self):
        """Take the next queued task whose dependencies are all completed."""
        with self._lock:
            return self._take_ready_locked()

    def wait_dispatch(self, timeout_seconds):
        """Event-driven blocking dispatch on the fallback's condition (V1.5.7).

        Wakes on every submit/complete notification, when the feed-done flag
        is set with an empty ready queue, or at the timeout - the identical
        semantics to the Rust core's ``wait_dispatch``.
        """
        deadline = time.monotonic() + timeout_seconds
        with self._signal:
            while True:
                task_id = self._take_ready_locked()
                if task_id is not None:
                    return task_id
                if self._feed_done:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._signal.wait(remaining)

    def set_feed_done(self):
        """Mark the producer side done and wake blocked waiters."""
        with self._signal:
            self._feed_done = True
            self._signal.notify_all()

    def committed_bytes(self):
        """Live committed budget bytes, for observability and tests."""
        with self._lock:
            return self._committed

    def complete(self, task_id):
        """Record a completion, release its cost, and wake waiters."""
        with self._signal:
            if task_id not in self._tasks:
                return False
            self._completed.append(task_id)
            self._committed = max(0, self._committed - self._tasks[task_id]['cost_bytes'])
            self._signal.notify_all()
            return True

    def wait_completed(self, expected, timeout_seconds):
        """Block until ``expected`` completions or the timeout elapses."""
        deadline = time.monotonic() + timeout_seconds
        with self._signal:
            while len(self._completed) < expected:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._signal.wait(remaining)
            return len(self._completed)

    def cancel_all(self):
        """Cancel all not-yet-completed tasks and release their costs."""
        with self._lock:
            count = 0
            for task_id, task in self._tasks.items():
                if task_id not in self._completed and task_id not in self._cancelled:
                    self._cancelled.add(task_id)
                    count += 1
            while not self._queue.empty():
                self._queue.get_nowait()
            running = [
                task_id for task_id in self._tasks if task_id in self._cancelled and task_id not in self._completed
            ]
            self._committed = sum(self._tasks[task_id]['cost_bytes'] for task_id in running)
            return count

    def free(self):
        """No resource to release in the pure-Python fallback."""


def build_coordinator(queue_capacity, budget_bytes, lib_path=None):
    """Return a RustBridge when the shared library loads, else the fallback.

    The chosen backend is visible on ``coordinator.backend`` so telemetry can
    report it - this function never silently pretends one is the other.
    """
    bridge = RustBridge(queue_capacity, budget_bytes, lib_path=lib_path)
    if bridge.available:
        return bridge
    return PythonTaskQueue(queue_capacity, budget_bytes)


def _tile_bounds(size, tile):
    """Exact non-overlapping tile bounds covering ``size`` (edge tiles allowed)."""
    return list(range(0, size, tile))


class CooperativeExecutor:
    """Runs one inference through mixed JIT/AOT regions on a bounded pool (18.4, 18.5).

    Phase 5 cooperative graph execution at tile granularity: tiles are
    independent work units (18.4.2) dispatched through the coordinator to a
    bounded pool; the torch.compile JIT path participates in the same
    inference alongside the AOT path. A tile is dispatched to JIT only when
    the warm-up finished AND the tile's exact shape matches the compiled
    artifact's shape signature (static specialization, B3 - a mismatched
    shape would trigger a silent recompile, so it goes to AOT instead, and
    the reason is recorded). Parity is checked per tile against the native
    eager path on the identical crop regardless of path; any drift or backend
    failure is classified and the tile falls back with explicit evidence in
    telemetry - never swallowed, never silently substituted.
    """

    def __init__(self,
                 model,
                 registry,
                 cache_dir,
                 graph_id='image',
                 arch_name=None,
                 tile=128,
                 max_workers=2,
                 parity=True,
                 drift_tolerance=DEFAULT_DRIFT_TOLERANCE,
                 intra_op_threads=None,
                 mixed_jit=True,
                 prewarm_jit=False,
                 bounded_memory=False,
                 policy=None,
                 monitor=None,
                 orchestrator=None,
                 precision_request=None,
                 max_jit_shapes=4,
                 prewarm_shapes=None,
                 parity_sample=1,
                 tile_policy='fixed',
                 aot_shape_mode='dynamic',
                 region_mode='tile'):
        self.model = model
        self.registry = registry
        self.cache_dir = cache_dir
        self.graph_id = graph_id
        self.arch_name = arch_name or model.__class__.__name__
        self.tile = tile
        self.tile_policy = tile_policy
        self.max_workers = max(1, max_workers)
        self.parity = parity
        self.drift_tolerance = drift_tolerance
        self.intra_op_threads = intra_op_threads
        self.mixed_jit = mixed_jit
        self.prewarm_jit = prewarm_jit
        self.bounded_memory = bounded_memory
        self.policy = policy
        self.monitor = monitor or PressureMonitor()
        self.orchestrator = orchestrator or DeviceOrchestrator(requested=['cpu'])
        self.precision_request = precision_request
        if aot_shape_mode not in ('dynamic', 'auto'):
            raise ValueError(f'aot_shape_mode must be dynamic or auto, got {aot_shape_mode!r}')
        self.aot_shape_mode = aot_shape_mode
        if region_mode not in REGION_MODES:
            raise ValueError(f'region_mode must be one of {REGION_MODES}, got {region_mode!r}')
        self.region_mode = region_mode
        self.max_jit_shapes = max(1, int(max_jit_shapes))
        self.prewarm_shapes = list(prewarm_shapes) if prewarm_shapes else []
        self.parity_sample = max(1, int(parity_sample))
        self._aot_session = None
        self._aot_key = None
        self._jit_models = OrderedDict()
        self._jit_context = None
        self._jit_warm_thread = None

    def _jit_cache_put(self, shape_signature, compiled, telemetry):
        """Insert into the in-process JIT cache with LRU eviction (V1.5.2).

        The cache is bounded by ``max_jit_shapes`` so long sessions cannot
        grow without limit; the evicted shape signature is recorded in
        telemetry, never silently dropped.
        """
        if shape_signature in self._jit_models:
            self._jit_models.move_to_end(shape_signature)
            self._jit_models[shape_signature] = compiled
            return
        if len(self._jit_models) >= self.max_jit_shapes:
            evicted, _ = self._jit_models.popitem(last=False)
            telemetry.setdefault('jit_cache_evictions', []).append({
                'evicted_shape':
                list(evicted),
                'reason':
                f'jit cache at bound max_jit_shapes={self.max_jit_shapes}; '
                'least-recently-used signature evicted',
            })
        self._jit_models[shape_signature] = compiled

    def _prewarm_extra_shapes(self, telemetry, dtype_key, device_class):
        """Compile the caller-requested extra shape signatures synchronously (V1.5.2).

        Each entry is an example tensor; compiled signatures join the same
        bounded LRU cache so mixed dispatch stays deterministic when tiles
        have more than one shape (edge tiles included).
        """
        for index, example in enumerate(self.prewarm_shapes):
            shape_signature = tuple(example.shape)
            if shape_signature in self._jit_models:
                continue
            compiled, _, decision, _ = prepare_jit_region(
                self.model,
                example,
                self.graph_id,
                self.arch_name,
                self.registry,
                dtype_key=dtype_key,
                device_class=device_class)
            telemetry['decisions'].append(decision)
            if compiled is not None:
                self._jit_cache_put(shape_signature, compiled, telemetry)

    def _crops(self, tensor, tile=None):
        """Yield ``(top, left, crop)`` for every exact tile of the image.

        ``tile`` defaults to the executor's fixed tile; the auto policy (B8)
        passes its resolved tile so one run's crops always come from one
        recorded decision.
        """
        tile = self.tile if tile is None else tile
        _, _, height, width = tensor.shape
        for top in _tile_bounds(height, tile):
            for left in _tile_bounds(width, tile):
                yield top, left, tensor[..., top:top + tile, left:left + tile]

    def _eager(self, crop):
        """Native eager reference output for one crop."""
        with torch.no_grad():
            return self.model(crop)

    def _run_device_tile(self, assignment, crop, tile_index=0):
        """Execute one tile on an assigned accelerator with device-neutral handoff (Phase 9).

        The crop is moved to the assigned torch device, executed, and the
        output moved back to CPU. Any device-side failure is classified as
        BACKEND_FAILURE and the tile falls back to CPU eager - recorded, never
        hidden. Sampled parity (V1.5.8, Phase 9 gate): every
        ``parity_sample``-th device tile is verified against the CPU eager
        shadow forward and its cross-device drift recorded - the same gate
        the AOT and JIT paths follow, so a multi-device run proves parity
        against single-device execution instead of asserting it.
        """
        started = time.perf_counter()
        verify = self.parity and tile_index % self.parity_sample == 0
        native = self._eager(crop) if verify else None
        try:
            device = torch.device(assignment.device)
            moved = crop.to(device)
            with torch.no_grad():
                output = self.model(moved)
            output = output.cpu()
            drift = None
            if native is not None:
                drift = max_abs_drift(native, output)
                if drift > self.drift_tolerance:
                    return native, ExecutionErrorKind.ARTIFACT_MISMATCH, drift, time.perf_counter(
                    ) - started, ExecutionDecision(
                        region_id=f'{self.graph_id}:tile-{assignment.tile_index}',
                        path=ExecutionPath.FALLBACK,
                        reason=(f'{assignment.reason}; cross-device drift {drift:.3e} exceeds tolerance '
                                f'{self.drift_tolerance:.3e}, native output kept'))
            return output, None, drift, time.perf_counter() - started, ExecutionDecision(
                region_id=f'{self.graph_id}:tile-{assignment.tile_index}',
                path=ExecutionPath.NATIVE,
                reason=f'{assignment.reason}; device execution on {assignment.device}')
        except Exception as error:
            with torch.no_grad():
                output = native if native is not None else self.model(crop)
            return output, ExecutionErrorKind.BACKEND_FAILURE, None, time.perf_counter() - started, ExecutionDecision(
                region_id=f'{self.graph_id}:tile-{assignment.tile_index}',
                path=ExecutionPath.FALLBACK,
                reason=f'{assignment.reason}; device execution failed ({error}), CPU eager fallback')

    def _run_tile(self, session, crop, tile_index=0, dtype_key='fp32'):
        """Execute one tile through AOT with classified fallback and sampled parity (V1.5.4).

        Parity verification is sampled: every ``parity_sample``-th tile gets
        the native shadow forward and the drift gate, the rest trust the same
        artifact behind the same full compatibility key. The default sample
        of 1 verifies every tile (the pre-V1.5.4 behavior); verified and
        skipped counts land in telemetry either way, never silently.
        """
        started = time.perf_counter()
        verify = self.parity and session is not None and tile_index % self.parity_sample == 0
        native = self._eager(crop) if verify or session is None else None
        error_kind = None
        drift = None
        output = native
        if session is not None:
            output, error_kind, drift = execute_aot_region(
                session, crop, native_output=native, drift_tolerance=self._drift_tolerance(dtype_key))
            if error_kind is not None:
                output = native if native is not None else self._eager(crop)
        return output, error_kind, drift, time.perf_counter() - started

    def _drift_tolerance(self, dtype_key):
        """Measured per-dtype drift tolerance for the AOT drift gate (18.9).

        fp16 and int8 artifacts carry tolerances measured on the reference
        harness (``precision.py``); every other key - including fp32 - uses
        the executor's configured ``drift_tolerance``.
        """
        from .precision import drift_tolerance_for

        return drift_tolerance_for(dtype_key, self.drift_tolerance)

    def _run_jit_tile(self, jit_model, crop, tile_index=0):
        """Execute one tile through the compiled JIT region with sampled parity (18.5).

        Returns ``(output, error_kind, drift, latency, decision)``. The JIT
        artifact is keyed to one exact shape; the caller must not call this
        with a mismatched shape (that would trigger a silent recompile, B3).
        Parity verification follows ``parity_sample`` exactly like the AOT
        path; a drift beyond tolerance is ARTIFACT_MISMATCH and a raised
        exception is COMPILATION_FAILURE - both fall back to the native
        output with the decision recorded as explicit fallback evidence.
        """
        started = time.perf_counter()
        verify = self.parity and tile_index % self.parity_sample == 0
        native = self._eager(crop) if verify else None
        error_kind = None
        drift = None
        output = native
        try:
            with torch.no_grad():
                output = jit_model(crop)
            if verify:
                drift = max_abs_drift(native, output)
                if drift > self.drift_tolerance:
                    error_kind = ExecutionErrorKind.ARTIFACT_MISMATCH
                    output = native
        except Exception as error:
            error_kind = ExecutionErrorKind.COMPILATION_FAILURE
            output = native if native is not None else self._eager(crop)
            decision = ExecutionDecision(
                region_id=self.graph_id,
                path=ExecutionPath.FALLBACK,
                reason=f'{error_kind.value}: JIT tile raised: {error}')
            return output, error_kind, drift, time.perf_counter() - started, decision
        if error_kind is not None:
            decision = ExecutionDecision(
                region_id=self.graph_id,
                path=ExecutionPath.FALLBACK,
                reason=(f'{error_kind.value}: JIT tile drift {drift:.6f} exceeds '
                        f'tolerance {self.drift_tolerance}, fell back to native'))
        else:
            decision = ExecutionDecision(
                region_id=self.graph_id,
                path=ExecutionPath.JIT,
                reason='jit artifact ready and shape signature matched')
        return output, error_kind, drift, time.perf_counter() - started, decision

    def run(self, tensor, dtype_key=None, device_class='cpu'):
        """Execute the whole image cooperatively; returns ``(output, telemetry)``.

        The output is stitched from per-tile results; each tile runs on the
        JIT path (when the artifact is ready and its shape signature matches),
        the AOT path, or the native eager path after a classified fallback.
        Telemetry reports the coordinator backend, every execution decision,
        the per-tile path, per-tile latencies, the observed max concurrency,
        error kinds, maximum drift, and whether the JIT warm-up provably
        overlapped the AOT tile execution.
        """
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        run_tile = self.tile
        tile_policy_decision = None
        if self.tile_policy == 'auto':
            resolved, reason = resolve_tile_size(
                self.tile,
                policy='auto',
                bounded_memory=self.bounded_memory,
                backpressure_ratio=self.monitor.backpressure_ratio,
                recent_error_kinds=self.monitor.recent_error_kinds,
                eligible_devices=len(self.orchestrator.eligible))
            run_tile = resolved
            tile_policy_decision = {
                'policy': 'auto',
                'requested_tile': int(self.tile),
                'resolved_tile': int(run_tile),
                'eligible_devices': len(self.orchestrator.eligible),
                'reason': reason,
            }
        crops = list(self._crops(tensor, run_tile))
        precision_plan = None
        if dtype_key is None:
            dtype_key = 'fp32'
            if self.precision_request == 'auto':
                from .precision import resolve_for_checkpoint

                precision_plan, checkpoint_audit = resolve_for_checkpoint(
                    self.model.state_dict(), capability=None, device_kind=device_class)
                telemetry_checkpoint = {
                    'checkpoint_dtypes': checkpoint_audit.get('dtypes'),
                    'checkpoint_mixed': checkpoint_audit.get('mixed', False)
                }
            elif self.precision_request is not None:
                from .precision import resolve_execution_precision

                precision_plan = resolve_execution_precision(self.precision_request, device_kind=device_class)
            if precision_plan is not None:
                dtype_key = precision_plan.aot_dtype_key
        self.orchestrator.reset()
        device_plan = [self.orchestrator.assign(index) for index in range(len(crops))]
        if self.policy is not None:
            state = RuntimeState(
                shape_signature=f'{tensor.shape[-2]}x{tensor.shape[-1]}',
                aot_warm=self._aot_session is not None,
                jit_warm=bool(self._jit_models),
                backpressure_ratio=self.monitor.backpressure_ratio,
                recent_error_kinds=self.monitor.recent_error_kinds)
            policy_decision = self.policy.decide(state)
            if policy_decision.path == ExecutionPath.NATIVE:
                probe = self._eager(crops[0][2])
                scale = max(1, probe.shape[-1] // max(1, crops[0][2].shape[-1]))
                stitch = torch.zeros((1, probe.shape[1], tensor.shape[-2] * scale, tensor.shape[-1] * scale),
                                     dtype=probe.dtype)
                output, fallback_telemetry = self._run_native_fallback(tensor, crops, stitch, policy_decision)
                if tile_policy_decision is not None:
                    fallback_telemetry['tile_policy'] = tile_policy_decision
                return output, fallback_telemetry
        probe = self._eager(crops[0][2])
        scale = max(1, probe.shape[-1] // max(1, crops[0][2].shape[-1]))
        stitch = torch.zeros((1, probe.shape[1], tensor.shape[-2] * scale, tensor.shape[-1] * scale), dtype=probe.dtype)
        if self.bounded_memory:
            inflight_bound = self.max_workers + 2
            max_tile_cost = max(c.numel() * c.element_size() + 1 for _, _, c in crops)
            coordinator = build_coordinator(queue_capacity=inflight_bound, budget_bytes=max_tile_cost * inflight_bound)
        else:
            total_cost = sum(c.numel() * c.element_size() for _, _, c in crops) + 1
            coordinator = build_coordinator(queue_capacity=max(len(crops), 1), budget_bytes=total_cost * 2)
        try:
            output, telemetry = self._run_with_coordinator(coordinator, tensor, crops, stitch, dtype_key, device_class,
                                                           device_plan)
        finally:
            coordinator.free()
        telemetry.update(self.orchestrator.telemetry())
        if tile_policy_decision is not None:
            telemetry['tile_policy'] = tile_policy_decision
        if precision_plan is not None:
            plan_dict = precision_plan.to_dict()
            if self.precision_request == 'auto':
                plan_dict.update(telemetry_checkpoint)
            telemetry['precision'] = plan_dict
        if self.policy is not None:
            self.monitor.observe(telemetry)
        return output, telemetry

    def _run_native_fallback(self, tensor, crops, stitch, policy_decision):
        """Safe fallback: every tile on the native eager path, decision recorded (18.7)."""
        started = time.perf_counter()
        telemetry = {
            'coordinator_backend': 'none-native-fallback',
            'decisions': [policy_decision],
            'tile_latencies': [],
            'max_concurrent': 1,
            'error_kinds': [],
            'drift_max': 0.0,
            'tiles_completed': 0,
            'jit_overlap': False,
            'jit_ready_during_run': False,
            'tile_paths': [],
            'jit_tiles': 0,
            'aot_tiles': 0,
            'mixed_path_used': False,
            'bounded_memory': self.bounded_memory,
            'inflight_peak': 0,
            'backpressure_hits': 0,
            'policy_fallback': True,
        }
        for top, left, crop in crops:
            tile_started = time.perf_counter()
            output = self._eager(crop)
            if output.dim() == 3:
                output = output.unsqueeze(0)
            tile_scale = max(1, output.shape[-1] // max(1, crop.shape[-1]))
            out_height = min(output.shape[-2], stitch.shape[-2] - top * tile_scale)
            out_width = min(output.shape[-1], stitch.shape[-1] - left * tile_scale)
            stitch[..., top * tile_scale:top * tile_scale + out_height,
                   left * tile_scale:left * tile_scale + out_width] = (
                       output[..., :out_height, :out_width])
            telemetry['tile_latencies'].append(time.perf_counter() - tile_started)
            telemetry['tiles_completed'] += 1
            telemetry['tile_paths'].append('eager')
        telemetry['wall_seconds'] = time.perf_counter() - started
        return stitch, telemetry

    def _prepare_jit_context(self, first_crop, telemetry, dtype_key, device_class):
        """Make the JIT artifact available for mixed dispatch (18.5).

        Prewarm compiles synchronously before any tile runs; otherwise the
        warm-up runs in a background thread and its ready event gates JIT
        dispatch mid-run. Returns ``(jit_context, warm_thread)`` where the
        context holds the compiled callable and its exact shape signature.
        """
        jit_context = {'model': None, 'shape': None, 'event': threading.Event()}
        shape_signature = tuple(first_crop.shape)
        if shape_signature in self._jit_models:
            jit_context['model'] = self._jit_models[shape_signature]
            jit_context['shape'] = shape_signature
            jit_context['event'].set()
            telemetry['decisions'].append(
                ExecutionDecision(
                    region_id=self.graph_id,
                    path=ExecutionPath.JIT,
                    reason=f'jit: in-process compiled model reused for shape signature {shape_signature}'))
            return jit_context, None
        if self.prewarm_jit:
            compiled, _, decision, _ = prepare_jit_region(
                self.model,
                first_crop,
                self.graph_id,
                self.arch_name,
                self.registry,
                dtype_key=dtype_key,
                device_class=device_class)
            telemetry['decisions'].append(decision)
            if compiled is not None:
                jit_context['model'] = compiled
                jit_context['shape'] = tuple(first_crop.shape)
                self._jit_cache_put(shape_signature, compiled, telemetry)
            jit_context['event'].set()
            self._prewarm_extra_shapes(telemetry, dtype_key, device_class)
            return jit_context, None
        warm_thread = warm_jit_async(
            self.model,
            first_crop,
            telemetry,
            self.graph_id,
            self.arch_name,
            self.registry,
            dtype_key=dtype_key,
            device_class=device_class,
            ready_event=jit_context['event'],
            holder=jit_context)
        return jit_context, warm_thread

    def _ensure_aot_session(self, crop, dtype_key, device_class, telemetry, shape_signature=''):
        """Return a warm AOT session for ``crop``, preparing it once (V1.5.9).

        Shared by ``run`` (whole-image) and ``execute_tile`` (single-tile,
        RealESRGANer wiring): a warm in-process session is reused while its
        registry record stays valid; otherwise the region is exported and
        registered once. Any preparation failure is classified
        BACKEND_FAILURE and returns ``None`` with the decision recorded -
        never raised past the caller, never silently substituted.
        """
        if self._aot_session is not None and self._aot_key is not None:
            # Signature-aware reuse (V1.6.5): a static-shape session is only
            # valid for its pinned signature - reusing it for another shape
            # would trip the invocation-time shape constraint and silently
            # push every tile to eager.
            if (self._aot_key.shape_signature == shape_signature and self.registry.lookup(self._aot_key) is not None):
                telemetry['decisions'].append(
                    ExecutionDecision(
                        region_id=self.graph_id,
                        path=ExecutionPath.AOT,
                        reason='warm in-process session reused, registry record still valid'))
                return self._aot_session
            self._aot_session = None
            self._aot_key = None
        try:
            session, record, decision = prepare_aot_region(
                self.model,
                crop,
                self.graph_id,
                self.arch_name,
                self.registry,
                self.cache_dir,
                dtype_key=dtype_key,
                device_class=device_class,
                intra_op_threads=self.intra_op_threads,
                shape_signature=shape_signature)
            telemetry['decisions'].append(decision)
            if record is not None:
                self._aot_session = session
                self._aot_key = record.key
            return session
        except Exception as error:
            telemetry['decisions'].append(
                ExecutionDecision(
                    region_id=self.graph_id,
                    path=ExecutionPath.FALLBACK,
                    reason=f'{ExecutionErrorKind.BACKEND_FAILURE.value}: AOT preparation raised: {error}'))
            return None

    def _jit_for_shape(self, crop, dtype_key, device_class, telemetry):
        """Return a compiled JIT model for ``crop``'s exact shape, or None (V1.5.9).

        Single-tile entry point for the mixed JIT dispatch (18.5): on the
        first call the compile warm-up starts asynchronously (B3 - never on
        the caller's critical path) while the tile itself runs AOT or eager;
        once the warm-up event is set, only an EXACT shape-signature match
        returns the compiled model - a mismatched shape would trigger a
        silent recompile, so it goes to AOT instead and the reason is
        recorded. fp32-only by the validated JIT contract.
        """
        if not self.mixed_jit or dtype_key != 'fp32':
            return None
        shape_key = tuple(crop.shape)
        if shape_key in self._jit_models:
            return self._jit_models[shape_key]
        if self._jit_context is None:
            self._jit_context = {'model': None, 'shape': None, 'event': threading.Event()}
            self._jit_warm_thread = warm_jit_async(
                self.model,
                crop,
                telemetry,
                self.graph_id,
                self.arch_name,
                self.registry,
                dtype_key=dtype_key,
                device_class=device_class,
                ready_event=self._jit_context['event'],
                holder=self._jit_context)
            return None
        if not self._jit_context['event'].is_set():
            return None
        if self._jit_warm_thread is not None and not self._jit_warm_thread.is_alive():
            # The warm thread finished: harvest the compiled model into the
            # bounded LRU. The compile record may live in this tile's
            # telemetry or only in the context holder (the thread fills both;
            # a tile that never saw the warm-up start has neither), so take
            # whichever exists - a cache entry of None would poison lookups.
            self._jit_warm_thread.join(timeout=0.0)
            compiled = (telemetry.get('jit_warmup') or {}).get('compiled') or \
                self._jit_context.get('model')
            self._jit_warm_thread = None
            if compiled is not None:
                self._jit_cache_put(shape_key, compiled, telemetry)
        if shape_key == self._jit_context.get('shape') and self._jit_context.get('model') is not None:
            return self._jit_context['model']
        return self._jit_models.get(shape_key)

    def execute_tile(self, crop, dtype_key='fp32', device_class='cpu', tile_index=0):
        """Execute ONE already-cropped tile through the mixed engine (V1.5.9, Gap S1).

        This is the single-tile seam the real ``RealESRGANer.tile_process``
        pipeline wires into: the pipeline keeps its own padding, OOM retry,
        and canvas semantics and hands each padded crop here. The tile runs
        on the JIT path when the compiled artifact is warm and its exact
        shape signature matches, else the AOT path (prepared lazily once),
        else the native eager path - every fallback classified and recorded,
        sampled parity exactly as in ``run`` (``parity_sample``). Returns
        ``(output, tile_telemetry)`` where the telemetry reports the tile
        path, latency, drift, and the decisions taken - never hidden.
        """
        if crop.dim() == 3:
            crop = crop.unsqueeze(0)
        tile_telemetry = {
            'decisions': [],
            'tile_paths': [],
            'error_kinds': [],
            'drift_max': 0.0,
            'parity_verified_tiles': 0,
            'parity_skipped_tiles': 0,
            'jit_tiles': 0,
            'aot_tiles': 0,
            'eager_tiles': 0,
        }
        started = time.perf_counter()
        shape_signature = 'x'.join(map(str, crop.shape)) if self.aot_shape_mode == 'auto' else ''
        tile_telemetry['aot_shape_mode'] = 'static' if shape_signature else 'dynamic'
        session = self._ensure_aot_session(crop, dtype_key, device_class, tile_telemetry, shape_signature)
        jit_model = self._jit_for_shape(crop, dtype_key, device_class, tile_telemetry)
        if jit_model is not None:
            output, error_kind, drift, latency, decision = self._run_jit_tile(jit_model, crop, tile_index)
            tile_telemetry['decisions'].append(decision)
            path = 'jit' if error_kind is None else 'eager'
            if path == 'jit':
                tile_telemetry['jit_tiles'] += 1
        elif session is not None:
            output, error_kind, drift, latency = self._run_tile(session, crop, tile_index, dtype_key=dtype_key)
            path = 'aot' if error_kind is None else 'eager'
            if path == 'aot':
                tile_telemetry['aot_tiles'] += 1
        else:
            output = self._eager(crop)
            error_kind = None
            drift = None
            latency = time.perf_counter() - started
            path = 'eager'
            tile_telemetry['eager_tiles'] += 1
        tile_telemetry['tile_paths'].append(path)
        tile_telemetry['tile_latency'] = latency
        tile_telemetry['tile_path'] = path
        if drift is not None:
            tile_telemetry['drift_max'] = drift
            tile_telemetry['parity_verified_tiles'] += 1
        elif self.parity:
            tile_telemetry['parity_skipped_tiles'] += 1
        if error_kind is not None:
            tile_telemetry['error_kinds'].append(error_kind.value)
        return output, tile_telemetry

    def close(self, jit_wait_timeout=120.0):
        """Join the async JIT warm-up before interpreter teardown (V1.5.9).

        A warm-up thread that is still inside a torch.compile compile when
        the interpreter finalizes segfaults the process (measured on the
        real 23-block generator: exit 139 with the thread alive, exit 0 with
        it joined) - daemon threads cannot be killed, so the only safe
        shutdown is a bounded join. Idempotent and a no-op when the warm-up
        already finished; callers that never call this still work, they just
        risk the teardown race.
        """
        thread = self._jit_warm_thread
        if thread is not None:
            if thread.is_alive():
                thread.join(timeout=max(0.0, jit_wait_timeout))
            self._jit_warm_thread = None

    def _run_shape_signature(self, crops):
        """Return one static shape signature for the whole run, or '' (18.5).

        With ``aot_shape_mode='auto'`` a run whose crops are provably uniform
        (one distinct tile shape) exports a static-shape AOT artifact pinned
        to that shape; mixed tile shapes (edge tiles) keep the dynamic
        artifact - a static session cannot execute shapes it was not built
        for, and a silent mismatch is exactly what the contract forbids.
        With the default ``aot_shape_mode='dynamic'`` this always returns ''
        so behavior is unchanged.
        """
        if self.aot_shape_mode != 'auto' or not crops:
            return ''
        shapes = {tuple(crop.shape) for _, _, crop in crops}
        if len(shapes) != 1:
            return ''
        return 'x'.join(map(str, crops[0][2].shape))

    def _resolve_region_path(self, tile_regions, region_state, region_lock, tile_index, crop, session, jit_context,
                             telemetry):
        """One path decision per region, resolved at its first tile (V1.6.6).

        Returns the region's pinned path ('jit' | 'aot' | 'eager'), or None
        when this tile belongs to no region (region_mode='tile' - the
        per-tile dispatch keeps the exact pre-V1.6.6 behavior). JIT is
        pinned only when a compiled artifact for the region's exact shape
        signature is ALREADY warm - a pinned region never triggers a mid-run
        compile; without a warm artifact the region takes the AOT session,
        and with no session at all the native path. A region that fell back
        stays pinned to eager with the fallback evidence recorded once.
        """
        region = tile_regions.get(tile_index)
        if region is None:
            return None
        region_id = region['region_id']
        with region_lock:
            state = region_state[region_id]
            if state['fallback']:
                return 'eager'
            if state['path'] is None:
                shape_key = tuple(crop.shape)
                jit_ready = (jit_context['event'].is_set() and jit_context.get('shape') == shape_key
                             and jit_context.get('model') is not None) or shape_key in self._jit_models
                if jit_ready:
                    state['path'] = 'jit'
                    path_enum = ExecutionPath.JIT
                    reason = f'region pinned jit: artifact warm for shape signature {state["shape_signature"]}'
                elif session is not None:
                    state['path'] = 'aot'
                    path_enum = ExecutionPath.AOT
                    reason = (f'region pinned aot: no warm jit artifact for shape signature '
                              f'{state["shape_signature"]}')
                else:
                    state['path'] = 'eager'
                    path_enum = ExecutionPath.NATIVE
                    reason = 'region pinned native: no compiled artifact available'
                telemetry['decisions'].append(
                    ExecutionDecision(region_id=f'{self.graph_id}.region-{region_id}', path=path_enum, reason=reason))
            return state['path']

    def _record_region_result(self, tile_regions, region_state, region_lock, telemetry, tile_index, tile_path,
                              error_kind, drift, latency):
        """Fold one tile's result into its region's metrics (V1.6.6).

        Per-region latency accumulates across the region's tiles, drift_max
        tracks the worst verified parity drift, and the first classified
        failure of a pinned jit/aot path flips the whole region to the
        native eager path with one explicit FALLBACK decision - per-region
        fallback evidence, not a silent per-tile substitution.
        """
        region = tile_regions.get(tile_index)
        if region is None:
            return
        region_id = region['region_id']
        with region_lock:
            state = region_state[region_id]
            if drift is not None:
                state['drift_max'] = max(state['drift_max'], drift)
            state['latency'] += latency
            if error_kind is not None:
                state['error_kinds'].append(error_kind.value)
                if state['path'] in ('jit', 'aot') and not state['fallback']:
                    state['fallback'] = True
                    telemetry['decisions'].append(
                        ExecutionDecision(
                            region_id=f'{self.graph_id}.region-{region_id}',
                            path=ExecutionPath.FALLBACK,
                            reason=(f'region fallback: pinned path {state["path"]} failed with '
                                    f'{error_kind.value}; the region routes to native eager')))

    def _run_with_coordinator(self, coordinator, tensor, crops, stitch, dtype_key, device_class, device_plan=None):
        telemetry = {
            'coordinator_backend': coordinator.backend,
            'decisions': [],
            'tile_latencies': [],
            'max_concurrent': 0,
            'error_kinds': [],
            'drift_max': 0.0,
            'tiles_completed': 0,
            'jit_overlap': False,
            'jit_ready_during_run': False,
            'parity_sample': self.parity_sample,
            'parity_verified_tiles': 0,
            'parity_skipped_tiles': 0,
        }
        run_started = time.perf_counter()
        telemetry_core = build_telemetry_core()
        telemetry['telemetry_core'] = telemetry_core.backend
        first_crop = crops[0][2]
        shape_signature = self._run_shape_signature(crops)
        session = self._ensure_aot_session(first_crop, dtype_key, device_class, telemetry, shape_signature)
        telemetry['tile_paths'] = []
        telemetry['jit_tiles'] = 0
        telemetry['aot_tiles'] = 0
        telemetry['aot_dtype_key'] = dtype_key
        telemetry['aot_shape_mode'] = 'static' if shape_signature else 'dynamic'
        if self.mixed_jit and dtype_key != 'fp32':
            telemetry['jit_skipped_reason'] = (
                f'JIT dispatch is fp32-only: torch.compile has no validated {dtype_key} path; '
                'every tile runs AOT with the requested artifact precision')
        if self.mixed_jit and dtype_key == 'fp32':
            jit_context, warm_thread = self._prepare_jit_context(first_crop, telemetry, dtype_key, device_class)
        else:
            jit_context = {'model': None, 'shape': None, 'event': threading.Event()}
            warm_thread = None
        # V1.6.6 region partitioning: one path decision per region instead of
        # one per tile. 'tile' (default) leaves tile_regions empty - the
        # per-tile dispatch below keeps the exact pre-V1.6.6 behavior.
        tile_regions = {}
        region_state = {}
        region_lock = threading.Lock()
        if self.region_mode == 'shape':
            for region in partition_regions(crops, self.region_mode):
                region_state[region['region_id']] = {
                    'path': None,
                    'fallback': False,
                    'error_kinds': [],
                    'drift_max': 0.0,
                    'latency': 0.0,
                    'shape_signature': region['shape_signature'],
                    'tile_count': region['tile_count'],
                }
                for region_tile_index in region['tile_indices']:
                    tile_regions[region_tile_index] = region
        task_ids = []
        state = {
            'concurrent': 0,
            'inflight': 0,
            'inflight_peak': 0,
            'backpressure_hits': 0,
            'all_submitted': False,
            'lock': threading.Lock()
        }
        telemetry['inflight_peak'] = 0
        telemetry['bounded_memory'] = self.bounded_memory
        telemetry['backpressure_hits'] = 0
        telemetry['event_driven_dispatch'] = True
        telemetry['dispatch_waits'] = 0
        buffer_costed = getattr(coordinator, 'supports_buffers', False)
        telemetry['buffer_registered_tasks'] = 0
        # Event-driven dispatch (V1.5.5, finding B10): workers and the feed
        # wait on one condition instead of polling with sleeps. The feed
        # notifies after each successful submit and on drain; completing
        # workers notify after releasing queue budget so the backpressure
        # path wakes without a poll loop. Every wait stays bounded so a lost
        # wakeup can only cost a re-check, never a hang.
        wake = threading.Condition(state['lock'])

        def _worker():
            while True:
                task_id = coordinator.dispatch()
                if task_id is None:
                    with wake:
                        drained = state['all_submitted'] and state['inflight'] == 0
                        if drained:
                            return
                        telemetry['dispatch_waits'] += 1
                    # Event-driven boundary wait (V1.5.7): the coordinator
                    # itself blocks until submit/complete/feed-done instead
                    # of the caller polling; the bounded timeout only guards
                    # a lost wakeup, never a hang.
                    task_id = coordinator.wait_dispatch(0.05)
                    if task_id is None:
                        continue
                with state['lock']:
                    state['concurrent'] += 1
                    telemetry['max_concurrent'] = max(telemetry['max_concurrent'], state['concurrent'])
                tile_started = time.perf_counter()
                tile_index = -1
                recorded = False
                try:
                    match = next(item for item in task_ids if item[0] == task_id)
                    _, tile_index, top, left, crop = match
                    assignment = device_plan[tile_index] if device_plan is not None else None
                    jit_model = None
                    if assignment is not None and assignment.device == 'cpu' and jit_context['event'].is_set():
                        shape_key = tuple(crop.shape)
                        if shape_key == jit_context['shape'] and jit_context['model'] is not None:
                            jit_model = jit_context['model']
                        elif shape_key in self._jit_models:
                            jit_model = self._jit_models[shape_key]
                    region_pinned = self._resolve_region_path(tile_regions, region_state, region_lock, tile_index, crop,
                                                              session, jit_context, telemetry)
                    if assignment is not None and assignment.device != 'cpu':
                        output, error_kind, drift, latency, tile_decision = self._run_device_tile(
                            assignment, crop, tile_index)
                        tile_path = 'device' if error_kind is None else 'eager'
                    elif region_pinned == 'eager':
                        output, error_kind, drift, latency = self._run_tile(None, crop, tile_index, dtype_key=dtype_key)
                        tile_decision = None
                        tile_path = 'eager'
                    elif jit_model is not None and region_pinned in (None, 'jit'):
                        output, error_kind, drift, latency, tile_decision = self._run_jit_tile(
                            jit_model, crop, tile_index)
                        tile_path = 'jit' if error_kind is None else 'eager'
                    else:
                        output, error_kind, drift, latency = self._run_tile(
                            session, crop, tile_index, dtype_key=dtype_key)
                        tile_decision = None
                        tile_path = 'aot' if session is not None else 'eager'
                    with state['lock']:
                        telemetry['tile_latencies'].append(latency)
                        telemetry['tiles_completed'] += 1
                        telemetry['tile_paths'].append(tile_path)
                        if tile_path == 'jit':
                            telemetry['jit_tiles'] += 1
                        elif tile_path == 'aot':
                            telemetry['aot_tiles'] += 1
                        if drift is not None:
                            telemetry['parity_verified_tiles'] += 1
                        elif self.parity:
                            telemetry['parity_skipped_tiles'] += 1
                        if tile_decision is not None:
                            telemetry['decisions'].append(tile_decision)
                        if drift is not None:
                            telemetry['drift_max'] = max(telemetry['drift_max'], drift)
                        if error_kind is not None:
                            telemetry['error_kinds'].append(error_kind.value)
                    recorded = True
                    telemetry_core.record_tile(tile_path, None if error_kind is None else error_kind.value, drift)
                    self._record_region_result(tile_regions, region_state, region_lock, telemetry, tile_index,
                                               tile_path, error_kind, drift, latency)
                    if output.dim() == 3:
                        output = output.unsqueeze(0)
                    tile_scale = max(1, output.shape[-1] // max(1, crop.shape[-1]))
                    out_height = min(output.shape[-2], stitch.shape[-2] - top * tile_scale)
                    out_width = min(output.shape[-1], stitch.shape[-1] - left * tile_scale)
                    stitch[..., top * tile_scale:top * tile_scale + out_height,
                           left * tile_scale:left * tile_scale + out_width] = (
                               output[..., :out_height, :out_width])
                except Exception as error:
                    # Worker containment (V1.6.2): any exception that escapes
                    # the classified handlers (native shadow forwards, stitch
                    # writes, task-id lookups) used to kill the thread and
                    # leave tiles unexecuted with a silent zero canvas -
                    # measured 0/4 tiles completed with no error recorded.
                    # The failure is classified BACKEND_FAILURE, the tile is
                    # reported as zero-filled (the canvas default), and the
                    # worker stays alive for the remaining tiles - never
                    # swallowed, never silently substituted.
                    with state['lock']:
                        telemetry['error_kinds'].append(ExecutionErrorKind.BACKEND_FAILURE.value)
                        telemetry['decisions'].append(
                            ExecutionDecision(
                                region_id=f'{self.graph_id}:tile-{tile_index}',
                                path=ExecutionPath.FALLBACK,
                                reason=(f'{ExecutionErrorKind.BACKEND_FAILURE.value}: tile worker raised '
                                        f'{type(error).__name__}: {error}; tile region left zero-filled '
                                        '(canvas default), run continues')))
                        if not recorded:
                            telemetry['tile_latencies'].append(time.perf_counter() - tile_started)
                            telemetry['tiles_completed'] += 1
                            telemetry['tile_paths'].append('zero-filled')
                            telemetry_core.record_tile('zero-filled', ExecutionErrorKind.BACKEND_FAILURE.value, None)
                            if self.parity:
                                telemetry['parity_skipped_tiles'] += 1
                finally:
                    coordinator.complete(task_id)
                    with wake:
                        state['concurrent'] -= 1
                        state['inflight'] -= 1
                        wake.notify_all()

        def _feed():
            """Submit tiles lazily so the bounded queue enforces backpressure (18.4.2)."""
            try:
                for index, (top, left, crop) in enumerate(crops):
                    try:
                        if buffer_costed:
                            # Zero-copy contract (V1.5.7): the tile's real byte size
                            # becomes the budget cost and only the data pointer value
                            # crosses the boundary - never the bytes themselves.
                            task_id = coordinator.add_task_with_buffer(f'tile-{index}-y{top}-x{left}', [], crop)
                        else:
                            task_id = coordinator.add_task(f'tile-{index}-y{top}-x{left}', [],
                                                           crop.numel() * crop.element_size() + 1)
                    except Exception as error:
                        # Feed containment (V1.6.2): a coordinator that refuses
                        # task registration must cost exactly that one tile,
                        # not the whole run - the tile is reported zero-filled
                        # and the feed moves on to the next registration.
                        with state['lock']:
                            telemetry['error_kinds'].append(ExecutionErrorKind.BACKEND_FAILURE.value)
                            telemetry['decisions'].append(
                                ExecutionDecision(
                                    region_id=f'{self.graph_id}:tile-{index}',
                                    path=ExecutionPath.FALLBACK,
                                    reason=(f'{ExecutionErrorKind.BACKEND_FAILURE.value}: coordinator refused '
                                            f'task registration ({error}); tile region left zero-filled '
                                            '(canvas default), run continues')))
                            telemetry['tile_latencies'].append(0.0)
                            telemetry['tiles_completed'] += 1
                            telemetry['tile_paths'].append('zero-filled')
                        continue
                    with wake:
                        task_ids.append((task_id, index, top, left, crop))
                        if buffer_costed:
                            telemetry['buffer_registered_tasks'] += 1
                        # In-flight is counted from task creation, not from the
                        # successful submit: a worker can dispatch and complete
                        # the task inside the submit-retry window, and counting
                        # afterwards would leave a phantom in-flight task that
                        # blocks the drained check forever.
                        state['inflight'] += 1
                        state['inflight_peak'] = max(state['inflight_peak'], state['inflight'])
                    while coordinator.submit(task_id) != SUBMIT_OK:
                        with state['lock']:
                            state['backpressure_hits'] += 1
                        with wake:
                            wake.wait(timeout=0.005)
                    with wake:
                        wake.notify_all()
            finally:
                # The drain condition must be set no matter how the feed loop
                # ends: workers wait on it, so an abandoned feed would hang
                # every join below (V1.6.2 containment).
                if buffer_costed:
                    coordinator.set_feed_done()
                with wake:
                    state['all_submitted'] = True
                    wake.notify_all()

        workers = [
            threading.Thread(target=_worker, name=f'hg-tile-{index}', daemon=True)
            for index in range(min(self.max_workers, max(len(crops), 1)))
        ]
        for worker in workers:
            worker.start()
        _feed()
        for worker in workers:
            worker.join()
        telemetry['inflight_peak'] = state['inflight_peak']
        telemetry['backpressure_hits'] = state['backpressure_hits']
        if warm_thread is not None:
            warm_thread.join(timeout=120.0)
            compiled = telemetry.get('jit_warmup', {}).get('compiled')
            if compiled is not None:
                self._jit_cache_put(tuple(crops[0][2].shape), compiled, telemetry)
        run_finished = time.perf_counter()
        slot = telemetry.get('jit_warmup', {})
        warm_started = slot.get('started_at')
        warm_finished = slot.get('finished_at')
        if warm_started is not None and warm_finished is not None:
            telemetry['jit_overlap'] = (warm_started <= run_finished and warm_finished >= run_started)
            telemetry['jit_ready_during_run'] = warm_finished <= run_finished
        telemetry['mixed_path_used'] = telemetry['jit_tiles'] > 0 and telemetry['aot_tiles'] > 0
        telemetry['region_mode'] = self.region_mode
        if self.region_mode == 'shape':
            telemetry['regions'] = region_summary(region_state)
            telemetry['mixed_region_used'] = (len({entry['effective_path'] for entry in telemetry['regions']}) > 1)
            for entry in telemetry['regions']:
                telemetry_core.record_region(entry['effective_path'])
        else:
            telemetry['regions'] = []
            telemetry['mixed_region_used'] = False
        telemetry['core_stats'] = telemetry_core.snapshot()
        telemetry_core.close()
        telemetry['wall_seconds'] = run_finished - run_started
        return stitch, telemetry
