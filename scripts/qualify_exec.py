"""Production qualification harness for the execution engine (ROADMAP 18.11 Phase 8).

Runs the Phase 8 qualification matrix on the current machine and reports a
machine-readable PASS/FAIL verdict per probe:

1. environment matrix - python/torch/ORT versions, providers, CPU/threads,
   coordinator backend availability.
2. quality parity - native-vs-AOT drift and mixed-path (JIT+AOT) drift against
   the recorded tolerance.
3. memory limits - bounded-memory streaming stays under the worker+queue bound
   while completing every tile.
4. failure recovery - tampered artifact is quarantined and the cold re-export
   recovers; policy pressure downgrades to the native fallback with recorded
   telemetry.
5. cold/warm timings - measured, never claimed as speedups.
6. policy determinism - the same RuntimeState always yields the same decision.

Exit code is non-zero when any probe FAILs. No quality/speed claims are made
here - only measurements against this machine's environment.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import platform
import statistics
import sys
import tempfile
import time
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.contracts import ExecutionPath
from realesrgan.exec.coordinator import CooperativeExecutor, build_coordinator
from realesrgan.exec.jit_path import prepare_jit_region
from realesrgan.exec.onnx_path import DEFAULT_DRIFT_TOLERANCE, max_abs_drift, prepare_aot_region
from realesrgan.exec.policy import AdaptiveExecutionPolicy, PressureMonitor, RuntimeState


def _median_wall(fn, repeats):
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        timings.append(time.perf_counter() - started)
    return statistics.median(timings)


def _probe_environment():
    try:
        import onnxruntime as ort
        ort_info = {
            'version': ort.__version__,
            'providers': list(ort.get_available_providers()),
        }
    except Exception as exc:
        ort_info = {'error': repr(exc)}
    coordinator = build_coordinator(queue_capacity=4, budget_bytes=1 << 30)
    backend = 'rust' if coordinator.available else 'python'
    if hasattr(coordinator, 'free'):
        coordinator.free()
    return {
        'probe': 'environment',
        'verdict': 'PASS',
        'python': platform.python_version(),
        'platform': platform.platform(),
        'torch': torch.__version__,
        'onnxruntime': ort_info,
        'cpu_count': torch.get_num_threads(),
        'drift_tolerance': DEFAULT_DRIFT_TOLERANCE,
        'coordinator_backend': backend,
    }


def _probe_parity_aot(model, registry, cache_dir, example):
    native = model(example).detach()
    session, record, decision = prepare_aot_region(model, example, 'qual', 'rrdbnet', registry, cache_dir)
    from realesrgan.exec.onnx_path import invoke
    aot_out = invoke(session, example)
    drift = max_abs_drift(native.numpy(), aot_out.numpy())
    ok = drift <= DEFAULT_DRIFT_TOLERANCE and decision.path == ExecutionPath.AOT
    return {
        'probe': 'parity_native_vs_aot',
        'verdict': 'PASS' if ok else 'FAIL',
        'drift': drift,
        'tolerance': DEFAULT_DRIFT_TOLERANCE,
        'reason': decision.reason,
    }


def _probe_parity_mixed(model, registry, cache_dir, image):
    native = model(image).detach()
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=cache_dir,
        graph_id='qual-mixed',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=True,
        prewarm_jit=True)
    out, telemetry = executor.run(image)
    drift = max_abs_drift(native.numpy(), out.numpy())
    paths = telemetry.get('tile_paths', [])
    ok = (
        drift <= DEFAULT_DRIFT_TOLERANCE and telemetry.get('mixed_path_used') is True
        and telemetry.get('jit_tiles', 0) > 0 and telemetry.get('aot_tiles', 0) > 0
        and not telemetry.get('error_kinds'))
    return {
        'probe': 'parity_mixed_path',
        'verdict': 'PASS' if ok else 'FAIL',
        'drift': drift,
        'tolerance': DEFAULT_DRIFT_TOLERANCE,
        'jit_tiles': telemetry.get('jit_tiles'),
        'aot_tiles': telemetry.get('aot_tiles'),
        'error_kinds': telemetry.get('error_kinds'),
        'tile_paths': paths,
    }


def _probe_bounded_memory(model, registry, cache_dir, image):
    max_workers = 2
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=cache_dir,
        graph_id='qual-bounded',
        arch_name='rrdbnet',
        tile=100,
        max_workers=max_workers,
        mixed_jit=False,
        bounded_memory=True)
    out, telemetry = executor.run(image)
    bound = max_workers + (max_workers + 2)
    inflight = telemetry.get('inflight_peak', 0)
    completed = telemetry.get('tiles_completed', 0)
    expected_tiles = sum(1 for _ in executor._crops(image))
    ok = (out.shape[0] == 1 and inflight <= bound and completed == expected_tiles and not telemetry.get('error_kinds'))
    return {
        'probe': 'bounded_memory_limits',
        'verdict': 'PASS' if ok else 'FAIL',
        'inflight_peak': inflight,
        'bound_workers_plus_queue_capacity': bound,
        'tiles_completed': completed,
        'expected_tiles': expected_tiles,
        'backpressure_hits': telemetry.get('backpressure_hits'),
    }


def _probe_failure_recovery(model, tmp_root, example):
    registry = ArtifactRegistry(cache_dir=tmp_root / 'tamper')
    _, record, _ = prepare_aot_region(model, example, 'qual-tamper', 'rrdbnet', registry, tmp_root / 'tamper')
    with open(record.artifact_path, 'ab') as handle:
        handle.write(b'tampered')
    quarantined = registry.lookup(record.key) is None
    stored = registry._records[record.key]
    tamper_ok = quarantined and stored.status == 'quarantined'
    fresh_registry = ArtifactRegistry(cache_dir=tmp_root / 'tamper')
    session, _, decision = prepare_aot_region(model, example, 'qual-tamper', 'rrdbnet', fresh_registry,
                                              tmp_root / 'tamper')
    recovery_ok = session is not None and 'cold' in decision.reason
    monitor = PressureMonitor()
    monitor.observe_state(0.9, [])
    policy = AdaptiveExecutionPolicy()
    executor = CooperativeExecutor(
        model,
        registry,
        cache_dir=tmp_root / 'tamper',
        graph_id='qual-fallback',
        arch_name='rrdbnet',
        tile=100,
        max_workers=2,
        mixed_jit=False,
        policy=policy,
        monitor=monitor)
    native = model(example).detach()
    out, telemetry = executor.run(example)
    fallback_ok = (
        telemetry.get('policy_fallback') is True
        and max_abs_drift(native.numpy(), out.numpy()) <= DEFAULT_DRIFT_TOLERANCE)
    ok = tamper_ok and recovery_ok and fallback_ok
    return {
        'probe': 'failure_recovery',
        'verdict': 'PASS' if ok else 'FAIL',
        'tamper_quarantined': tamper_ok,
        'cold_reexport_recovered': recovery_ok,
        'policy_native_fallback_parity': fallback_ok,
        'policy_fallback_reason': telemetry.get('decisions', [None])[0].reason if telemetry.get('decisions') else None,
    }


def _probe_policy_determinism():
    policy = AdaptiveExecutionPolicy()
    state = RuntimeState(
        shape_signature='(1, 3, 100, 100)',
        aot_warm=True,
        jit_warm=False,
        backpressure_ratio=0.0,
        recent_error_kinds=[],
        device_class='cpu')
    first = policy.decide(state)
    second = policy.decide(state)
    ok = first.path == second.path and first.reason == second.reason
    return {
        'probe': 'policy_determinism',
        'verdict': 'PASS' if ok else 'FAIL',
        'path': str(first.path),
        'reason': first.reason,
    }


def _probe_cold_warm(model, registry, cache_dir, image, repeats):
    timings = {}

    def _native():
        with torch.no_grad():
            model(image)

    timings['native'] = {
        'cold_seconds': None,
        'warm_median_seconds': round(_median_wall(_native, repeats), 4),
    }

    def _aot_fresh():
        fresh_dir = pathlib.Path(tempfile.mkdtemp())
        fresh_registry = ArtifactRegistry(cache_dir=fresh_dir)
        prepare_aot_region(model, image, 'qual-timing', 'rrdbnet', fresh_registry, fresh_dir)

    cold = time.perf_counter()
    _aot_fresh()
    aot_cold = time.perf_counter() - cold
    session, _, _ = prepare_aot_region(model, image, 'qual-timing', 'rrdbnet', registry, cache_dir)
    from realesrgan.exec.onnx_path import invoke

    def _aot_warm():
        invoke(session, image)

    timings['aot'] = {
        'cold_seconds': round(aot_cold, 4),
        'warm_median_seconds': round(_median_wall(_aot_warm, repeats), 4),
    }

    def _jit_fresh():
        fresh_dir = pathlib.Path(tempfile.mkdtemp())
        prepare_jit_region(model, image, 'qual-timing', 'rrdbnet', ArtifactRegistry(cache_dir=fresh_dir))

    cold = time.perf_counter()
    _jit_fresh()
    jit_cold = time.perf_counter() - cold
    compiled, _, _, _ = prepare_jit_region(model, image, 'qual-timing', 'rrdbnet', registry)

    def _jit_warm():
        with torch.no_grad():
            compiled(image)

    timings['jit'] = {
        'cold_seconds': round(jit_cold, 4),
        'warm_median_seconds': round(_median_wall(_jit_warm, repeats), 4),
    }
    return {
        'probe': 'cold_warm_timings',
        'verdict': 'MEASURED',
        'note': 'timings only - interpret against this machine, no speedup claimed',
        'input_size': list(image.shape),
        'timings': timings,
    }


def main():
    parser = argparse.ArgumentParser(description='HG-ESR-NET execution-engine qualification (Phase 8)')
    parser.add_argument('--size', type=int, default=250)
    parser.add_argument('--tile', type=int, default=100)
    parser.add_argument('--num-feat', type=int, default=16)
    parser.add_argument('--num-block', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--json-out', type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(0)
    tmp_root = pathlib.Path(tempfile.mkdtemp())
    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=args.num_feat, num_block=args.num_block, num_grow_ch=args.num_feat,
        scale=4).eval()
    registry = ArtifactRegistry(cache_dir=tmp_root / 'cache')
    example = torch.rand(1, 3, 64, 64)
    image = torch.rand(1, 3, args.size, args.size)

    probes = [_probe_environment()]
    probes.append(_probe_parity_aot(model, registry, tmp_root / 'cache', example))
    probes.append(_probe_parity_mixed(model, registry, tmp_root / 'cache', image))
    probes.append(_probe_bounded_memory(model, registry, tmp_root / 'cache', image))
    probes.append(_probe_failure_recovery(model, tmp_root, example))
    probes.append(_probe_policy_determinism())
    probes.append(_probe_cold_warm(model, registry, tmp_root / 'cache', image, args.repeats))

    gating = [p for p in probes if p['verdict'] in ('PASS', 'FAIL')]
    passed = all(p['verdict'] == 'PASS' for p in gating)
    report = {
        'qualification': 'HG-ESR-NET execution engine (ROADMAP 18.11 Phase 8)',
        'overall': 'PASS' if passed else 'FAIL',
        'gating_probes': len(gating),
        'probes': probes,
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.json_out:
        with open(args.json_out, 'w') as handle:
            handle.write(rendered + '\n')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
