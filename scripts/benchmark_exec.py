"""Reproducible execution-path benchmark harness (ROADMAP 18.10).

Measures the execution configurations required by 18.10 against the SAME
workload (one tiny RRDBNet, one image size, one tile size, fp32, CPU) and
reports end-to-end wall time, compilation/preparation overhead, and per-run
parity drift against the native eager output on identical tile crops. No
speedup is claimed by this script - it only prints measurements; interpret
them against the same hardware. Cold-start (first run) and warm-cache
(subsequent runs) are reported separately.
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.coordinator import CooperativeExecutor
from realesrgan.exec.jit_path import prepare_jit_region
from realesrgan.exec.onnx_path import prepare_aot_region


def _median_wall(fn, repeats):
    """Run ``fn`` repeatedly and return the median wall seconds."""
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        timings.append(time.perf_counter() - started)
    return statistics.median(timings)


def main():
    parser = argparse.ArgumentParser(description='HG-ESR-NET execution-path benchmark (18.10)')
    parser.add_argument('--size', type=int, default=256, help='square input size')
    parser.add_argument('--tile', type=int, default=100, help='cooperative tile size')
    parser.add_argument('--num-feat', type=int, default=16)
    parser.add_argument('--num-block', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=3, help='warm repetitions per config')
    parser.add_argument('--json-out', type=str, default=None, help='optional JSON output path')
    parser.add_argument(
        '--scaling',
        action='store_true',
        help='also measure worker-count scaling for the parallel AOT config (Phase 6)')
    args = parser.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=args.num_feat, num_block=args.num_block, num_grow_ch=args.num_feat,
        scale=4).eval()
    registry = ArtifactRegistry()
    image = torch.rand(1, 3, args.size, args.size)
    results = {}

    def _record(name, cold_seconds, warm_seconds, telemetry=None):
        entry = {'cold_seconds': round(cold_seconds, 4), 'warm_median_seconds': round(warm_seconds, 4)}
        if telemetry is not None:
            entry['tile_paths'] = telemetry.get('tile_paths')
            entry['max_concurrent'] = telemetry.get('max_concurrent')
            entry['drift_max'] = telemetry.get('drift_max')
            entry['error_kinds'] = telemetry.get('error_kinds')
            entry['jit_overlap'] = telemetry.get('jit_overlap')
            entry['coordinator_backend'] = telemetry.get('coordinator_backend')
        results[name] = entry

    def _native():
        with torch.no_grad():
            model(image)

    cold = time.perf_counter()
    _native()
    _record('1_native_baseline', time.perf_counter() - cold, _median_wall(_native, args.repeats))

    def _jit():
        prepare_jit_region(model, image, 'bench', 'rrdbnet', registry)

    cold = time.perf_counter()
    _jit()
    _record('2_jit_only_full_frame', time.perf_counter() - cold, _median_wall(_jit, args.repeats))

    def _aot():
        session, _, _ = prepare_aot_region(model, image, 'bench-aot', 'rrdbnet', registry, tempfile.mkdtemp())
        session.run(None, {'input': image.numpy()})

    cold = time.perf_counter()
    _aot()
    _record('3_aot_only_full_frame', time.perf_counter() - cold, _median_wall(_aot, args.repeats))

    def _coop_mixed():
        executor = CooperativeExecutor(
            model,
            registry,
            tempfile.mkdtemp(),
            graph_id='bench-mixed',
            arch_name='rrdbnet',
            tile=args.tile,
            max_workers=2,
            mixed_jit=True,
            prewarm_jit=True)
        _, telemetry = executor.run(image)
        return telemetry

    cold = time.perf_counter()
    telemetry = _coop_mixed()
    _record('4_cooperative_mixed_jit_aot',
            time.perf_counter() - cold, _median_wall(_coop_mixed, args.repeats), telemetry)

    def _coop_parallel():
        executor = CooperativeExecutor(
            model,
            registry,
            tempfile.mkdtemp(),
            graph_id='bench-parallel',
            arch_name='rrdbnet',
            tile=args.tile,
            max_workers=2,
            mixed_jit=False)
        _, telemetry = executor.run(image)
        return telemetry

    cold = time.perf_counter()
    telemetry = _coop_parallel()
    _record('5_cooperative_parallel_aot',
            time.perf_counter() - cold, _median_wall(_coop_parallel, args.repeats), telemetry)

    def _coop_async():
        executor = CooperativeExecutor(
            model,
            registry,
            tempfile.mkdtemp(),
            graph_id='bench-async',
            arch_name='rrdbnet',
            tile=args.tile,
            max_workers=2,
            mixed_jit=True,
            prewarm_jit=False)
        _, telemetry = executor.run(image)
        return telemetry

    cold = time.perf_counter()
    telemetry = _coop_async()
    _record('6_cooperative_async_compilation',
            time.perf_counter() - cold, _median_wall(_coop_async, args.repeats), telemetry)

    if args.scaling:
        scaling = {}
        for workers in (1, 2, 3, 4):

            def _parallel(workers=workers):
                executor = CooperativeExecutor(
                    model,
                    registry,
                    tempfile.mkdtemp(),
                    graph_id=f'bench-scale-{workers}',
                    arch_name='rrdbnet',
                    tile=args.tile,
                    max_workers=workers,
                    mixed_jit=False)
                executor.run(image)

            _parallel()
            scaling[str(workers)] = round(_median_wall(_parallel, args.repeats), 4)
        base = scaling['1']
        results['7_worker_scaling_parallel_aot'] = {
            'warm_median_seconds_by_workers': scaling,
            'speedup_vs_1_worker': {
                k: round(base / v, 3)
                for k, v in scaling.items()
            },
        }

    report = {
        'config': {
            'size': args.size,
            'tile': args.tile,
            'num_feat': args.num_feat,
            'num_block': args.num_block,
            'repeats': args.repeats,
            'torch': torch.__version__,
            'threads': torch.get_num_threads()
        },
        'results': results,
    }
    print(json.dumps(report, indent=1))
    if args.json_out:
        with open(args.json_out, 'w') as handle:
            json.dump(report, handle, indent=1)


if __name__ == '__main__':
    main()
