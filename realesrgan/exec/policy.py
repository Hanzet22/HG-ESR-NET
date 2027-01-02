"""Adaptive runtime execution policy (ROADMAP 18.7, Phase 7 real-time adaptation).

The policy is a deterministic, reproducible function of observable runtime
state - shape, artifact cache warmth, resource pressure, and recent error
kinds - so every decision can be replayed and audited (18.11 gate 7:
"reproducible policy decisions"). It only DECIDES; it never executes and
never touches tensors (SPM honesty: decide/validate, never execute). Safe
fallback under changing workloads is explicit: when pressure or recent
failures cross a recorded threshold the policy downgrades to the native
eager path and the reason is recorded, never swallowed.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .contracts import ExecutionDecision, ExecutionPath

DEFAULT_PRESSURE_LIMIT = 0.5
DEFAULT_ERROR_LIMIT = 2
OBSERVATION_WINDOW = 8
TILE_LADDER = (256, 128, 64)
AUTO_TILE_DEFAULT = 128


@dataclass
class RuntimeState:
    """The observable state one policy decision is made from (18.7)."""

    shape_signature: str
    aot_warm: bool
    jit_warm: bool
    backpressure_ratio: float
    recent_error_kinds: list = field(default_factory=list)
    device_class: str = 'cpu'


def resolve_tile_size(requested,
                      policy='fixed',
                      bounded_memory=False,
                      backpressure_ratio=0.0,
                      recent_error_kinds=None,
                      eligible_devices=1):
    """Resolve the run's tile size from the recorded policy (B8, V1.5.6/V1.5.8).

    Finding B8 measured that tile size is a model- and workload-dependent
    time/memory tradeoff a runtime policy should own: the reference RRDBNet
    workload peaks at tile 128, the TSCUNet matrix trades 15-20% warm time
    at tile 256 against ~0.5GB more RSS. The rule is a deterministic
    function of observable state only:

    1. ``fixed`` (default) - the requested tile is honored untouched; an
       explicit caller tile is never silently replaced.
    2. ``auto`` with OOM or errors at the limit in the window - floor to the
       smallest rung (64): smallest peak memory, safest under pressure.
    3. ``auto`` bounded memory - tile 128, the B8 measured optimum of the
       reference workload under bounded memory.
    4. ``auto`` with backpressure above the limit - step up to 256: fewer,
       larger tiles cut per-tile dispatch overhead when the queue thrashes.
    5. ``auto`` with more than one eligible device - tile 256: separate
       device memories favor fewer, larger tiles and per-tile device handoff
       is amortized (V1.5.8; the rule is recorded, its benefit is pending
       real-accelerator measurement per docs/QUALIFICATION.md).
    6. ``auto`` otherwise - tile 128, the B8 reference optimum.

    Returns ``(tile, reason)``; the caller records both in telemetry.
    """
    requested = int(requested)
    if policy != 'auto':
        return requested, f'fixed: requested tile {requested} honored (policy=fixed)'
    errors = list(recent_error_kinds or [])
    if 'oom' in errors:
        return TILE_LADDER[-1], (f'auto: OOM observed in the recent window - tile floored to '
                                 f'{TILE_LADDER[-1]} for the smallest peak memory (B8)')
    if len(errors) >= DEFAULT_ERROR_LIMIT:
        return TILE_LADDER[-1], (f'auto: {len(errors)} recent classified errors reached the limit '
                                 f'{DEFAULT_ERROR_LIMIT} - tile floored to {TILE_LADDER[-1]} (B8)')
    if bounded_memory:
        return AUTO_TILE_DEFAULT, (f'auto: bounded memory - tile {AUTO_TILE_DEFAULT}, '
                                   'the B8 measured optimum under bounded memory')
    if int(eligible_devices) > 1:
        return TILE_LADDER[0], (
            f'auto: {int(eligible_devices)} eligible devices - tile {TILE_LADDER[0]} amortizes '
            'per-tile device handoff across separate device memories (pending hardware measurement)')
    if backpressure_ratio > DEFAULT_PRESSURE_LIMIT:
        return TILE_LADDER[0], (f'auto: backpressure {backpressure_ratio:.3f} exceeds {DEFAULT_PRESSURE_LIMIT:.3f} - '
                                f'tile {TILE_LADDER[0]} cuts per-tile dispatch overhead (B8)')
    return AUTO_TILE_DEFAULT, f'auto: no pressure signals - tile {AUTO_TILE_DEFAULT} (B8 reference optimum)'


class PressureMonitor:
    """Tracks resource pressure and failures across cooperative runs (18.7).

    Kept deliberately small and deterministic: pressure is the observed
    backpressure ratio (admission rejections per submitted tile) and the
    count of recent classified error kinds within the observation window.
    """

    def __init__(self, window=OBSERVATION_WINDOW):
        self.window = window
        self._backpressure_ratios = deque(maxlen=window)
        self._error_batches = deque(maxlen=window)

    def observe(self, telemetry):
        """Fold one cooperative run's telemetry into the pressure state."""
        tiles = max(1, telemetry.get('tiles_completed', 1))
        self.observe_state(telemetry.get('backpressure_hits', 0) / tiles, telemetry.get('error_kinds', []))

    def observe_state(self, backpressure_ratio, error_kinds):
        """Direct observation for callers without full telemetry."""
        self._backpressure_ratios.append(backpressure_ratio)
        self._error_batches.append(list(error_kinds))

    @property
    def backpressure_ratio(self):
        """Mean backpressure ratio over the observation window (0.0 when empty)."""
        if not self._backpressure_ratios:
            return 0.0
        return sum(self._backpressure_ratios) / len(self._backpressure_ratios)

    @property
    def recent_error_kinds(self):
        """Classified error kinds observed in the window, oldest first.

        The window slides per observation, so old failures decay as clean
        runs come in - pressure reflects the recent past, not all history.
        """
        kinds = []
        for batch in self._error_batches:
            kinds.extend(batch)
        return kinds


class AdaptiveExecutionPolicy:
    """Chooses the execution path from runtime state; deterministic (18.7).

    Rule order is fixed and each rule's reason is recorded verbatim in the
    returned decision, so the same state always yields the same decision:

    1. OOM in the recent window -> native eager (safe fallback).
    2. Mean backpressure ratio above the limit -> native eager (the queue is
       thrashing; per-tile dispatch costs more than it saves).
    3. Classified errors at or above the error limit -> native eager.
    4. Warm AOT artifact -> AOT (measured fastest warm path, finding B2).
    5. Warm JIT artifact and no warm AOT -> JIT.
    6. Otherwise (both cold) -> AOT: cold export (~0.44s measured) is far
       cheaper than cold JIT compile (B3), and dynamic axes accept any shape
       (B4).
    """

    def __init__(self, pressure_limit=DEFAULT_PRESSURE_LIMIT, error_limit=DEFAULT_ERROR_LIMIT):
        self.pressure_limit = pressure_limit
        self.error_limit = error_limit

    def decide(self, state):
        """Return the recorded execution decision for one runtime state."""
        if 'oom' in state.recent_error_kinds:
            return ExecutionDecision(
                region_id=f'policy:{state.shape_signature}',
                path=ExecutionPath.NATIVE,
                reason='native fallback: OOM observed in the recent window, running eager for safety')
        if state.backpressure_ratio > self.pressure_limit:
            return ExecutionDecision(
                region_id=f'policy:{state.shape_signature}',
                path=ExecutionPath.NATIVE,
                reason=(f'native fallback: mean backpressure {state.backpressure_ratio:.3f} '
                        f'exceeds limit {self.pressure_limit:.3f}, queue is thrashing'))
        if len(state.recent_error_kinds) >= self.error_limit:
            return ExecutionDecision(
                region_id=f'policy:{state.shape_signature}',
                path=ExecutionPath.NATIVE,
                reason=(f'native fallback: {len(state.recent_error_kinds)} recent classified '
                        f'errors reached the limit {self.error_limit}'))
        if state.aot_warm:
            return ExecutionDecision(
                region_id=f'policy:{state.shape_signature}',
                path=ExecutionPath.AOT,
                reason='aot: warm artifact hit - measured fastest warm path (B2)')
        if state.jit_warm:
            return ExecutionDecision(
                region_id=f'policy:{state.shape_signature}',
                path=ExecutionPath.JIT,
                reason='jit: warm JIT artifact available and no warm AOT artifact')
        return ExecutionDecision(
            region_id=f'policy:{state.shape_signature}',
            path=ExecutionPath.AOT,
            reason=('aot: both paths cold - AOT export (~0.44s) is far cheaper than '
                    'cold JIT compile (B3) and dynamic axes accept any shape (B4)'))
