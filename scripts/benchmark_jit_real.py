"""Real-model JIT matrix: measured JIT vs eager vs AOT on a real checkpoint (Gap S3).

Closes the round-3 survey gap S3 (docs/BOTTLENECK-ANALYSIS.md section 11):
the bounded JIT cache, prewarm shapes, and shape-gated dispatch were proven
on the mini workload, but never measured on a real checkpoint the way
section 10 measured the AOT paths. This script runs the SAME real checkpoint
through the three paths and records cold/warm timings, parity drift, and
the multi-shape cache behavior (does a second shape silently recompile? B1/B3).

Default model is 8x-BoyMeBob-Redux (CC-BY-NC-SA-4.0, fetched by
scripts/fetch_test_model.py, never committed). Default input is a recorded
crop of inputs/GT4_Screenshot.jpg so runs are reproducible.

Usage:
    python scripts/benchmark_jit_real.py [--model PATH] [--crop 256] [--tile 128]
        [--repeats 3] [--json OUT.json]

The script never claims speedups it did not measure; the durable narrative
lives in docs/BENCHMARK-EXEC.md and docs/BOTTLENECK-ANALYSIS.md.
"""
import argparse
import cv2
import json
import numpy as np
import statistics
import sys
import tempfile
import time
import torch

from realesrgan.exec.api import ArtifactRegistry, CooperativeExecutor
from realesrgan.universal_loader import load_sr_model

DEFAULT_MODEL = 'weights/test-models/8x-BoyMeBob-Redux.pth'
DEFAULT_INPUT = 'inputs/GT4_Screenshot.jpg'
CROP_TOP = 300
CROP_LEFT = 300


def load_crop(path, crop, top=None, left=None):
    """Recorded-region crop of the input image, normalized to a float tensor.

    The default crop region is the same recorded 1024x576 window section 10
    used; ``crop``-sized crops fit the sandbox memory cgroup, matching the
    tile-granularity the engine actually executes.
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f'cannot read input image: {path}')
    h, w = img.shape[:2]
    top = CROP_TOP if top is None else top
    left = CROP_LEFT if left is None else left
    top = min(top, max(0, h - crop))
    left = min(left, max(0, w - crop))
    tile = img[top:top + crop, left:left + crop]
    rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)


def timed(fn, repeats):
    """Median wall-clock of ``repeats`` runs plus every raw reading."""
    readings = []
    output = None
    for _ in range(repeats):
        started = time.perf_counter()
        output = fn()
        readings.append(time.perf_counter() - started)
    return output, statistics.median(readings), readings


def measure_eager(model, tensor, repeats):
    """Native eager fp32 reference: warm median only (eager has no cold state).

    Inference only: without ``no_grad`` the autograd graph retains every
    block's activations and a 23-block 8x RRDBNet blows the memory cgroup -
    the engine paths all run under ``no_grad`` so this measures the same thing.
    """
    with torch.no_grad():
        _, median, raw = timed(lambda: model(tensor), repeats)
    return {'warm_median_s': median, 'raw_s': raw}


def measure_aot(model, tensor, cache, repeats):
    """AOT fp32: cold export+first invoke, then warm median via execute_tile."""
    registry = ArtifactRegistry(cache_dir=cache)
    executor = CooperativeExecutor(
        model, registry, cache, graph_id='jit-matrix-aot', tile=int(tensor.shape[-1]), parity=False, mixed_jit=False)
    started = time.perf_counter()
    _, first = executor.execute_tile(tensor)
    cold = time.perf_counter() - started
    with torch.no_grad():
        _, warm_median, raw = timed(lambda: executor.execute_tile(tensor)[0], repeats)
    return {
        'cold_s': cold,
        'warm_median_s': warm_median,
        'raw_s': raw,
        'first_path': first['tile_path'],
        'first_drift_max': first['drift_max'],
    }


def measure_jit(model, tensor, cache, repeats, edge_tensor=None):
    """JIT fp32: async compile wait, warm median, drift, and edge-shape behavior."""
    registry = ArtifactRegistry(cache_dir=cache)
    executor = CooperativeExecutor(
        model,
        registry,
        cache,
        graph_id='jit-matrix-jit',
        tile=int(tensor.shape[-1]),
        parity=True,
        parity_sample=1,
        mixed_jit=True)
    started = time.perf_counter()
    _, first = executor.execute_tile(tensor)
    first_latency = time.perf_counter() - started
    ready = False
    compile_s = None
    if executor._jit_context is not None and executor._jit_context['event'].wait(timeout=900.0):
        ready = True
        compile_s = (first.get('jit_warmup') or {}).get('compile_seconds')
    _, warm = executor.execute_tile(tensor)
    result = {
        'compile_ready': ready,
        'compile_s': compile_s,
        'first_call_s': first_latency,
        'first_path': first['tile_path'],
        'warm_path': warm['tile_path'],
    }
    if warm['tile_path'] != 'jit':
        result['note'] = 'JIT artifact never became warm for this shape - recorded, not claimed'
    else:
        with torch.no_grad():
            _, warm_median, raw = timed(lambda: executor.execute_tile(tensor)[0], repeats)
        result['warm_median_s'] = warm_median
        result['raw_s'] = raw
        result['drift_max'] = max(first['drift_max'], warm['drift_max'])
        result['jit_cache_shapes'] = [list(k) for k in executor._jit_models.keys()]
    if edge_tensor is not None:
        _, edge_tel = executor.execute_tile(edge_tensor)
        result['edge'] = {
            'shape': list(edge_tensor.shape),
            'path': edge_tel['tile_path'],
            'note': ('shape-gated dispatch: a non-compiled shape must go AOT/eager, '
                     'never a silent recompile (B3)'),
        }
    return result


def measure_pipeline(model_path, tile, repeats, tmp_cache):
    """End-to-end RealESRGANer wiring: eager tile_process vs cooperative opt-in."""
    from realesrgan.utils import RealESRGANer

    image = cv2.imread(DEFAULT_INPUT, cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    top = min(CROP_TOP, max(0, h - tile))
    left = min(CROP_LEFT, max(0, w - tile))
    crop = image[top:top + tile, left:left + tile]

    eager = RealESRGANer(scale=None, model_path=model_path, tile=tile, tile_pad=10, pre_pad=0, show_tile_progress=False)
    with torch.no_grad():
        (eager_out, _), eager_median, eager_raw = timed(lambda: eager.enhance(crop), repeats)
    coop = RealESRGANer(
        scale=None,
        model_path=model_path,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        show_tile_progress=False,
        cooperative=True,
        cooperative_cache_dir=tmp_cache)
    with torch.no_grad():
        (coop_out, _), coop_median, coop_raw = timed(lambda: coop.enhance(crop), repeats)
    drift = float(np.abs(eager_out.astype(np.float64) - coop_out.astype(np.float64)).max())
    tel = coop.cooperative_telemetry
    return {
        'tile': tile,
        'eager_wall_median_s': eager_median,
        'eager_wall_raw_s': eager_raw,
        'cooperative_wall_median_s': coop_median,
        'cooperative_wall_raw_s': coop_raw,
        'tile_paths': tel['tile_paths'],
        'jit_tiles': tel['jit_tiles'],
        'aot_tiles': tel['aot_tiles'],
        'eager_tiles': tel['eager_tiles'],
        'drift_max': drift,
        'parity_verified_tiles': tel['parity_verified_tiles'],
        'parity_skipped_tiles': tel['parity_skipped_tiles'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--input', default=DEFAULT_INPUT)
    parser.add_argument(
        '--crop',
        type=int,
        default=None,
        help='input crop edge (default: tile + 2x tile_pad, the padded tile the engine executes)')
    parser.add_argument('--tile', type=int, default=128)
    parser.add_argument('--tile_pad', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--cache', default=None, help='artifact cache dir (default: a temp dir)')
    parser.add_argument('--json', default=None, help='write the raw results to this JSON file')
    parser.add_argument('--skip_pipeline', action='store_true', help='skip the end-to-end wiring run')
    parser.add_argument(
        '--skip_jit',
        action='store_true',
        help='skip the JIT phase (torch.compile of a deep '
        'generator can exceed a bounded memory cgroup at large tile sizes)')
    args = parser.parse_args()

    cache = args.cache or tempfile.mkdtemp(prefix='hg-jit-matrix-')
    crop = args.crop or args.tile + 2 * args.tile_pad
    model, meta = load_sr_model(args.model, device='cpu', use_extra_arches=None)
    print(
        f'model: {args.model} (backend={meta.get("backend")}, arch={meta.get("arch")}, '
        f'scale={meta.get("scale")})',
        file=sys.stderr)
    tensor = load_crop(args.input, crop)
    edge_tensor = tensor[:, :, :crop - 8, :crop - 8]
    results = {
        'model': args.model,
        'input': args.input,
        'crop': crop,
        'tile': args.tile,
        'tile_pad': args.tile_pad,
        'repeats': args.repeats,
        'torch': torch.__version__,
    }
    print('measuring eager...', file=sys.stderr)
    results['eager'] = measure_eager(model, tensor, args.repeats)
    print('measuring AOT...', file=sys.stderr)
    results['aot'] = measure_aot(model, tensor, cache, args.repeats)
    if not args.skip_jit:
        print('measuring JIT...', file=sys.stderr)
        results['jit'] = measure_jit(model, tensor, cache, args.repeats, edge_tensor=edge_tensor)
    else:
        results['jit'] = {'skipped': 'per --skip_jit'}
    if not args.skip_pipeline:
        print('measuring pipeline wiring...', file=sys.stderr)
        results['pipeline'] = measure_pipeline(args.model, args.tile, args.repeats, cache)
    print(json.dumps(results, indent=2))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'written: {args.json}', file=sys.stderr)


if __name__ == '__main__':
    main()
