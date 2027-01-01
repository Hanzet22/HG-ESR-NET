# Execution-Path Benchmark (Roadmap 18.10)

Measured with `scripts/benchmark_exec.py` on the reference harness below.
Per 18.10 honesty rules: same workload and hardware for every configuration,
cold-start reported separately from warm-cache medians, and **no speedup
claim** - the tiny reference model and image are too small for tile
parallelism to beat a single fused full-frame pass; the point of this
increment is correctness of mixed-path cooperation, not wins.

## Harness

- Model: `RRDBNet(num_feat=16, num_block=1, scale=4)`, random weights, fp32, eval
- Input: 1x3x256x256 random image; cooperative tile size 100 (9 tiles: 4 interior 100x100, 5 edge tiles)
- CPU: 5 threads, torch 2.16.0+cpu, onnxruntime 1.32.0 (dynamic axes, opset 17), Rust coordinator shared library built and active (`rust-prototype`)
- Warm numbers: median of 3 repetitions after the cold run

## Results (measured)

| # | Configuration (18.10) | Cold (s) | Warm median (s) | Path evidence |
| --- | --- | --- | --- | --- |
| 1 | Native eager baseline (full frame) | 0.406 | 0.284 | - |
| 2 | JIT-only, full frame (`torch.compile` static) | 5.280 | 0.136 | cold = B3 compile cost |
| 3 | AOT-only, full frame (ONNX Runtime dynamic) | 0.672 | 0.136 | dynamic-shape export |
| 4 | Cooperative mixed JIT+AOT (prewarmed JIT) | 0.938 | 0.593 | 4 tiles `jit` + 5 tiles `aot`, `max_concurrent=2`, drift 3.7e-08 |
| 5 | Cooperative parallel AOT-only (2 workers) | 0.660 | 0.522 | 9 tiles `aot`, drift 4.5e-08 |
| 6 | Cooperative async compilation (JIT warms during run) | 0.529 | 0.515 | 2 tiles `jit` + 7 tiles `aot`, `jit_overlap=true`, drift 3.7e-08 |

## Reading the numbers

- Config 4-6 are slower than the full-frame paths at this size because
  per-tile parity (an extra eager pass per tile) and stitching dominate at
  100px tiles on a 16-feature model. The measured value here is the
  mixed-path machinery: both compilation paths participate in one inference,
  the coordinator schedules real concurrent work, and parity drift stays at
  float32 epsilon (~4e-08).
- JIT cold start (config 2, 5.3s for the tiny model) remains the B3 cost;
  AOT cold start is ~0.7s including export. The cooperative async run
  (config 6) hides part of the JIT compile inside AOT tile execution
  (`jit_overlap=true`).
- Edge tiles (50/60px) never dispatch to JIT: the compiled artifact's shape
  signature is 100x100, and a mismatched shape would trigger a silent
  recompile (B3), so they go to AOT and the decision is recorded.

## Reproduce

```bash
python scripts/benchmark_exec.py --size 256 --tile 100 --repeats 3 --json-out bench.json
```

Interpret results only against the same hardware and workload.

## Phase 6 additions: bounded memory + measured scaling (V1.4.6)

Bounded-memory mode (`bounded_memory=True`) submits tiles lazily through the
coordinator's bounded queue and memory budget: the budget is
`max_tile_cost x (max_workers + 2)`, so committed in-flight tile memory can
never exceed that bound regardless of image size, and the feeder records
every admission rejection (`backpressure_hits`) instead of hiding it.

Worker-count scaling, same harness, config 5 (parallel AOT, warm medians):

| Workers | Warm median (s) | Speedup vs 1 worker |
| --- | --- | --- |
| 1 | 0.665 | 1.00x |
| 2 | 0.535 | 1.24x |
| 3 | 0.458 | 1.45x |
| 4 | 0.448 | 1.49x |

Honest reading: scaling saturates around 1.5x because each tile also pays a
native-eager parity pass (double compute per tile) and the tiny model leaves
the 5-core CPU mostly idle; this matches the earlier thread-scaling finding
B5 (1 to 4 threads = 2.7x on the full-frame path). Measure before claiming
more.

Reproduce with `python scripts/benchmark_exec.py --scaling`.
