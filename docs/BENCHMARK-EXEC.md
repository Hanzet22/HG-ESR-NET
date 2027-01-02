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

## V1.5.3 measurements: converted fp16 AOT and multi-shape prewarm mixed

Config 9 (`--fp16`, `9_aot_fp16_converted`) and config 10
(`10_multi_shape_prewarm_mixed`), same tiny RRDBNet reference workload,
250x250 input, tile 100, repeats 3, torch 2.16.0+cpu, ORT 1.32.0:

| Config | Cold (s) | Warm median (s) | Notes |
| --- | --- | --- | --- |
| 1 native eager | 0.3954 | 0.2457 | baseline |
| 2 JIT full frame | 5.5530 | 0.1249 | cold = torch.compile |
| 3 AOT fp32 full frame | 0.6988 | 0.1005 | fastest warm path |
| 9 AOT fp16 (converted) | 0.2866 | 0.3652 | drift vs fp32 native 8.7e-05 |
| 10 multi-shape prewarm mixed | 0.5987 | 0.4995 | 4/9 tiles on JIT (tile paths include edge shapes), drift 4.5e-08 |

Honest readings:

- **The converted fp16 path is SLOWER than fp32 AOT on this CPU stack**
  (0.365s vs 0.100s warm). That is exactly why the SPM-driven precision plan
  labels fp16 artifacts as CONVERTED execution: the half-precision graph buys
  nothing on a CPU that computes in fp32 internally, and native fp16 speed is
  never claimed. On hardware with real fp16 execution the tradeoff differs -
  measure there before claiming anything.
- Multi-shape prewarm makes JIT coverage deterministic across edge-tile
  shapes (config 10 covers every tile shape, not just the first crop), at the
  cost of extra synchronous compile time in the cold run.

Reproduce with `python scripts/benchmark_exec.py --fp16`.

## Real-model cross-Python matrix: 2x-GameUpV2-TSCUNet-Small (V1.5.4 analysis)

Measured with a standalone harness (one real game screenshot from `inputs/`,
center-cropped to a recorded 1024x576 region; official Kim2091 torch `.pth`
and ONNX op17 fp32/fp16 artifacts; direct-paste tiling; the video model's
5-frame input fed one replicated frame). Full tables, drift measurements,
and honesty readings live in `docs/BOTTLENECK-ANALYSIS.md` section 10.

Headline numbers (warm median seconds, Python 3.12, torch 2.16 / ORT 1.32):

| Config | warm (cold) | Reading |
| --- | --- | --- |
| native eager fp32 t256 | 45.0 (46.1) | official torch arch |
| AOT fp32 t256 | 48.6 (49.2) | ~8% SLOWER than eager on this Swin-based model (B9) |
| AOT fp16 (converted) t256 | 68.9 (70.5) | ~40% slower than fp32; drift max 0.0026 (0.67 LSB) |
| AOT fp32 t128 | 57.0 (58.6) | tile 256 wins 15-20%; t128 peak RSS 0.9GB vs 1.4GB |
| AOT fp16 (converted) t128 | 84.5 (83.1) | worst config; same drift behavior |

Cross-Python 3.10-3.14 varied within about +/-10% for every config, and the
3.10 outlier tracks its older torch wheel, not the interpreter (B11).
This matrix is analysis input for V1.5.4; it is not part of the
`scripts/benchmark_exec.py` harness (which stays on the self-contained
RRDBNet mini workload).

## V1.5.4 measurements: sampled parity + integrity memo + persistent cache

Driven by findings B7/B10: config 11 adds sampled parity (`parity_sample=4`,
same graph, tile, workers, and prewarm as config 4) and the harness now
shares one cache dir across cooperative configs so warm runs measure the
real warm path (full-key registry lookup with the stat-validated integrity
memo instead of a re-export into a fresh tempdir).

| Config | warm (cold) | Parity accounting | drift max |
| --- | --- | --- | --- |
| 4 cooperative mixed (full parity) | 0.510 (0.975) | 9/9 tiles verified | 3.7e-08 |
| 11 cooperative mixed (sampled parity=4) | 0.319 (0.398) | 3 verified, 6 skipped, all recorded | 3.2e-08 |

Honest readings: sampled parity is 37% faster warm with statistically
identical drift - the verification gate stays honest (every 4th tile plus
telemetry counting the skipped ones) without paying a full eager shadow on
every tile. Cold also drops because fewer shadow forwards run ahead of the
first tile. The integrity memo's win is invisible at this workload's tiny
artifact sizes and only becomes measurable on real multi-MB artifacts; it
is verified by tests, not claimed as a speedup here.

Reproduce with `python scripts/benchmark_exec.py` (config 11 runs by
default).

## V1.5.5 measurements: event-driven dispatch + bounded ORT session cache

Driven by finding B10's structural half: the coordinator's worker and feed
threads now wait on a condition instead of sleep-polling (proven by a test
that fails if `time.sleep` is ever called in the dispatch path), with
bounded waits so a lost wakeup costs a re-check, never a hang; in-flight
counting moved to task creation so the drained check can never see a
phantom task. ORT sessions are cached per (artifact path, stat stamp,
thread config) in a bounded LRU (`MAX_CACHED_SESSIONS=4`) with hit/miss/
eviction counters - a re-exported artifact is never served from a stale
session.

Measured on this workload (same sandbox, config 4): warm 0.544s vs 0.510s
before - within run-to-run noise. Honest reading: on the RRDBNet mini
workload the warm path is compute-bound (eager shadow + tile kernels), so
neither change shows wall-clock movement here. The session cache matters
where artifacts are real-sized: opening a session on the 81MB TSCUNet fp32
ONNX measured 0.700s cold against 0.128ms from the cache (~5000x), i.e.
every cooperative run over a production artifact previously paid a full
session-open per executor instantiation and now pays it once. The dispatch
change is about liveness and the 18.7 Rust-boundary contract (event-driven
signaling replaces busy-wait), verified by tests rather than claimed as a
speedup on this workload.

## V1.5.6 measurements: zero-copy IOBinding invoke feed + auto tile policy (B8/B10)

Finding B10's feed half: `invoke` now binds a contiguous fp32 CPU tensor
straight into the ORT session at its own data pointer (no numpy conversion,
no hidden internal copy) and reads the output back as a measured zero-copy
view of the ORT-allocated buffer - `OrtValue.numpy()` was verified to share
memory with the PyCapsule-owned buffer, and the view survives binding
collection. Every run is counted (`invoke_stats()`: `zero_copy_runs`,
`bound_after_copy_runs`, `copied_runs`); a strided tile crop needs one
explicit contiguity copy and that copy is counted, never hidden. Sessions
without an IOBinding interface (test doubles, older runtimes) fall back to
the recorded copied feed.

Isolated measurement (81MB TSCUNet fp32 ONNX, tile 128 crop, interleaved
24 reps, 4 ORT threads): current strided numpy feed median 1228ms
(p25 1160 / p75 1272, min 1068) vs IOBinding feed median 1261ms
(p25 1193 / p75 1292, min 1159) - within run-to-run noise. Honest reading:
on compute-bound tiles the host-side feed is secondary (as B10 already
classified it); the feed change buys explicit contiguity, a measured
zero-copy output view, and per-run counters - the foundation for the Rust
core's zero-copy contract (18.7) - not a wall-clock speedup here. On the
RRDBNet mini workload config 4 warm measured 0.507s vs 0.544s before
(within noise) and config 11 warm 0.373s vs 0.314s (within noise), with
drift unchanged (3.2e-08) - the IOBinding feed is numerically identical to
the numpy feed (bitwise 0.0 on the isolated probe).

Finding B8's policy half: `CooperativeExecutor(tile_policy='auto')` owns
the tile time/memory tradeoff as a deterministic function of observable
state (OOM or errors at the limit -> floor 64; bounded memory or clean
state -> 128, the B8 reference optimum; backpressure above the limit ->
256, fewer larger tiles cut dispatch overhead). The default stays
`tile_policy='fixed'`: an explicit caller tile is never silently replaced,
and the resolved decision (`requested_tile`, `resolved_tile`, reason) is
recorded in `telemetry['tile_policy']`. Benchmark config
`12_cooperative_auto_tile_policy` (new, default): requested tile 100 was
resolved to 128 with the reason recorded, warm 0.285s on this workload.
Reproduce with `python scripts/benchmark_exec.py` (configs 11 and 12 run
by default).

## V1.5.7 measurements: event-driven dispatch + zero-copy buffer contract at the Rust boundary (18.7)

The Rust coordination core gains the same event contract the Python side got
in V1.5.5, additively: `hg_coord_wait_dispatch(handle, timeout_ms)` blocks on
the core's condition until a dependency-ready task exists, the new
`hg_coord_set_feed_done` flag drains it, or the timeout elapses - replacing
the caller-side poll loop at the boundary. And the zero-copy contract the
IOBinding feed established (V1.5.6) now crosses the FFI: `hg_coord_
add_task_with_buffer(handle, region, deps, ptr, bytes)` records the tile
buffer's data pointer and its REAL byte length - the budget is charged real
bytes instead of the caller's estimate - and the core never dereferences,
reads, or writes the buffer. A hardening found by the tests: a task
completed while still queued is dropped from the queue, never re-dispatched
(enforced identically in the Rust core and the Python fallback).

Isolated C-ABI measurement (300 tasks, 2 workers, 100us busy work per task,
300us feed gap, 3 repeats each, interleaved): poll dispatch median 125.4ms
with ~606 dispatch calls vs event-driven wait_dispatch median 135.2ms with
~302 wait calls. Honest reading: the event contract HALVES the boundary
wakeup count (the structural 18.7 goal - the core wakes workers, the caller
no longer spins), but on this micro-workload of tiny tasks the condvar wake
latency costs ~8% wall-clock; for real compute-bound tiles (tens of
milliseconds each) that latency is negligible. On the RRDBNet mini workload
config 4 warm measured 0.529s (vs 0.507s before, within noise), config 11
0.371s and config 12 0.343s - the end-to-end wall-clock stays within noise
while every tile is now budgeted at its real byte size (`buffer_registered_
tasks`: 9 and 4) and the drained workers sleep in the core instead of
polling.

## V1.5.9 measurements: real-model JIT matrix + tile_process wiring (Gaps S3/S1)

The round-3 survey named two unmeasured gaps: a real-model JIT matrix (S3 -
everything JIT was proven on the mini workload only) and the engine-to-
pipeline wiring (S1 - the cooperative paths were reachable only through
realesrgan.exec, never from the CLI inference users actually run). Both are
closed this increment; `scripts/benchmark_jit_real.py` reproduces every
number below on the fetched checkpoint.

Setup: 8x-BoyMeBob-Redux (ESRGAN / 23-block RRDBNet family, CC-BY-NC-SA-4.0,
sha256-verified download), one recorded crop of inputs/GT4_Screenshot.jpg,
torch 2.16.0+cpu, ORT 1.32.0, fp32. Tile numbers are per padded tile (tile +
2x tile_pad); warm = median of 2; the sandbox CPU is shared, so cross-process
noise is on the order of the measurements themselves - only same-process
medians are compared.

Per-tile isolated phases (same process, interleaved):

| Tile | eager warm | AOT cold | AOT warm | JIT compile | JIT warm | drift |
| --- | --- | --- | --- | --- | --- | --- |
| 128 (pad 148) | 3.11s | 7.62s | 2.14s | skipped (memory) | - | 0.0 |
| 64 (pad 84) | 1.09s | 4.16s | 0.73s | 36.1s | 1.77s | 8.6e-07 |

Findings, honestly:

- **AOT warm beats eager by ~31-33% at both tile sizes** on this real deep
  generator - the opposite direction of the TSCUNet/Swin reading (B9, where
  the official ONNX artifact was ~8% slower), so the AOT-vs-eager sign is
  architecture-dependent and must be measured per model, never assumed.
- **JIT (torch.compile) is slower than eager at these tile sizes on CPU**
  (1.77s vs 1.09s warm at tile 64) and costs ~36s of one-time compile per
  shape. The B3 shape gate held exactly: a second shape (76x76 edge) was
  dispatched AOT with no silent recompile, and the compiled artifact joined
  the bounded LRU cache via the single-tile harvest path.
- **JIT compile memory is real**: compiling the 148-pad shape exceeded the
  4 GB sandbox cgroup (OOM-killed); tile 64 compiled fine. Record, not
  claim: JIT on CPU is for workloads whose tiles are big enough to amortize
  both the compile time and the guard overhead - none measured here.

End-to-end pipeline wiring (RealESRGANer(cooperative=True), one tile per
enhance): steady cooperative wall ~3.7-4.3s vs eager ~2.2-2.8s at tile 128.
The overhead is almost exactly the parity shadow forward: with
parity_sample=1 every tile is ALSO run through the eager model for
verification, so verify-every-tile costs roughly one extra eager pass per
tile. Parity verified every tile, drift at most 1 LSB on the uint8 output.
No end-to-end speedup is claimed: on this sandbox the run-to-run noise is
the same order as the difference, and the honest reading is that
cooperative mode buys verified-parity mixed execution and recorded
decisions, while its speed depends on the per-model AOT-vs-eager sign above
and the parity budget the caller accepts.

Also measured while chasing an OOM in the AOT cold path: exporting the
23-block model with grad mode left on retained the full autograd graph
(over 4 GB peak, OOM-killed in the 4 GB cgroup); under torch.no_grad() the
same export peaks around 1.65 GB. `export_dynamic_onnx` now always runs
under no_grad (V1.5.9) - export is pure inference tracing and never needed
the graph.
