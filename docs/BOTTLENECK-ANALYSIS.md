# Bottleneck Analysis for Cooperative JIT/AOT Execution (V1.4.0)

> Status: measured analysis. Every number below was produced on a single
> reproducible workload (methodology in section 1) and is used only to rank
> bottlenecks and justify design decisions for ROADMAP section 18
> (Cooperative Real-Time Hybrid JIT/AOT Execution and Rust Coordination Core).
> No speedup is claimed beyond what was measured on this workload and hardware;
> section 18.10 requires per-target re-measurement before any performance claim.

## Contents

1. [Methodology](#1-methodology)
2. [Where the time goes](#2-where-the-time-goes)
3. [Three execution paths measured](#3-three-execution-paths-measured)
4. [Shape dynamism: the hard AOT constraint](#4-shape-dynamism-the-hard-aot-constraint)
5. [Parallelism: what scales and what does not](#5-parallelism-what-scales-and-what-does-not)
6. [Granularity and dispatch overhead](#6-granularity-and-dispatch-overhead)
7. [Bottleneck-to-design mapping](#7-bottleneck-to-design-mapping)
8. [V1.4.x increment plan](#8-v14x-increment-plan)

---

## 1. Methodology

| Item | Value |
| --- | --- |
| Hardware | CPU-only sandbox, 5 logical cores |
| PyTorch | 2.16.0+cpu |
| ONNX Runtime | 1.32.0 (installed for the AOT comparison) |
| Model | RRDBNet (self-contained `archs2/` implementation), `num_feat=32`, `num_block=2`, `num_grow_ch=32`, `scale=4`, random weights, saved to `.pth` and exported to `.onnx` |
| Input | 256x256 uint8 RGB noise image |
| Tiling | `tile=128`, `tile_pad=10`, `pre_pad=0` (unless stated) |
| Timing | `time.perf_counter()` around `RealESRGANer.enhance()`; stage timing via method wrappers; hotspots via `cProfile` |
| Honesty | The random-weight model is structurally representative of the Real-ESRGAN family but its absolute kernel times are not production figures. Ratios between paths on the same model/input are the evidence used here. |

Raw measurements: `/tmp/bn/profile_results.json` (session scratch; the tables
below are the durable record).

---

## 2. Where the time goes

Stage timing of `enhance()` at `tile=128` (4 tiles):

| Stage | Time | Share of total |
| --- | --- | --- |
| Model forward (all tiles) | 0.590 s | 97.6% |
| Tile paste / finalize (`_paste_tile_final`) | 0.013 s | 2.2% |
| Pre-process (`pre_process`) | < 0.001 s | < 0.2% |
| Everything else (normalize, bookkeeping) | 0.001 s | < 0.2% |

`cProfile` internal-time ranking across the whole run:

| Function | tottime | Share of profiled time |
| --- | --- | --- |
| `torch.conv2d` (144 calls, 36 per tile) | 0.532 s | 83% |
| `torch._C._nn.upsample_nearest2d` (8 calls) | 0.037 s | 5.8% |
| `torch.cat` (96 calls) | 0.024 s | 3.7% |
| `leaky_relu_` (108 calls) | 0.013 s | 2.0% |
| `_paste_tile_final` (4 calls) | 0.007 s | 1.1% |
| All Python-side orchestration combined | < 0.02 s | < 3% |

**Finding B1:** the pipeline is kernel-dominated. Python overhead, tensor
copies between stages, and host-side pre/post-processing are noise. Any
JIT/AOT effort must target the tensor kernels themselves; rewriting Python
orchestration is not where the time is.

---

## 3. Three execution paths measured

Same model, same input, same `tile=128`, 5-core CPU:

| Path | First call (cold) | Warm call | Warm speedup vs eager |
| --- | --- | --- | --- |
| Native eager PyTorch (baseline) | - | 0.605 s | 1.00x |
| JIT - `torch.compile(dynamic=False)` | **26.677 s** | 0.546 s | 1.11x |
| AOT - ONNX Runtime, dynamic-shape export | 0.441 s | 0.420 s | 1.44x |

Numerical parity (eager vs ONNX Runtime, uint8 output): `max_abs = 1.0`
(one LSB), `mean_abs = 3e-6`. Real but bounded drift; the artifact registry
(section 18.8) must carry precision metadata so consumers can decide whether
one-LSB drift is acceptable for their workload.

**Finding B2 (AOT-first is justified):** the precompiled artifact is both the
fastest warm path (1.44x) and the cheapest cold path (0.44 s vs 26.7 s for
JIT). This directly supports the ROADMAP 18.5 policy "AOT-first where
compatible".

**Finding B3 (JIT pays for specialization, not for the common case):**
`torch.compile` delivers a smaller warm gain (1.11x) and a 44x cold-start
penalty on this workload. JIT is therefore justified only for regions/artifacts
that AOT cannot cover - exactly the ROADMAP 18.5 "JIT where specialization is
needed" rule - and its cost must be amortized via the artifact registry and
asynchronous warm-up (18.5, 18.6), never paid on the latency-critical path
(18.9).

---

## 4. Shape dynamism: the hard AOT constraint

A static-shape ONNX export (`148x148` fixed) **fails at runtime on edge
tiles**: tiling a 256x256 input with `tile=128, tile_pad=10` produces interior
tiles of 148x148 but clipped edge tiles of 138x138, and the static artifact
rejects the second shape outright (`INVALID_ARGUMENT: index 2 Got: 138
Expected: 148`).

Re-exporting with symbolic `height`/`width` axes (dynamic-shape AOT) removes
the failure and is the 1.44x path measured above.

**Finding B4:** any AOT artifact strategy that bakes one tile shape will break
on real images. Dynamic-shape artifacts (or per-shape specializations registered
in the artifact cache) are mandatory for the tiled pipeline. This is the
concrete, measured instance of ROADMAP 18.5 "Dynamic-shape AOT where possible"
and 18.8 "Static or dynamic shape constraints... specialization guards".

---

## 5. Parallelism: what scales and what does not

Forward time at `tile=128` while varying `torch.set_num_threads`:

| Threads | Forward time | Scaling |
| --- | --- | --- |
| 1 | 1.779 s | 1.0x |
| 2 | 1.073 s | 1.66x |
| 4 | 0.659 s | 2.70x |

**Finding B5:** intra-op (within-kernel) parallelism scales near-linearly up
to the core count and already saturates the CPU. Adding inter-tile task
concurrency on the same device would contend for the same cores, not add
throughput. The Rust coordinator's parallel-workload value (18.4.2, 18.6) is
therefore in **multi-device, multi-stream, and mixed-path scheduling** (for
example AOT region on one backend while JIT compilation of another region
proceeds), not in stacking tile tasks on an already-saturated single device.

---

## 6. Granularity and dispatch overhead

- Tile-size sweep (total `enhance()` time, 256x256 input): `tile=0`
  (whole image) 1.176 s; `tile=128` 0.605 s; `tile=64` 0.769 s.
- Tiny-op dispatch microbenchmark: a 1x3x8x8 `Conv2d` call costs ~0.01 ms
  per invocation.

**Finding B6:** granularity has a real optimum - tiling at 128 is 1.94x
faster than whole-image processing (memory locality), while over-fragmenting
to 64 gives 27% of that gain back as per-tile overhead. Per-op dispatch cost
is tiny for real kernels but would dominate if graph regions were split at
single-operator granularity. Both observations confirm ROADMAP 18.4.1's
"minimize unnecessary graph fragmentation" and 18.4.2's task-granularity
guardrail; region boundaries should group whole residual blocks or larger.

---

## 7. Bottleneck-to-design mapping

| # | Bottleneck (measured) | Design decision for section 18 |
| --- | --- | --- |
| B1 | 98% of time in model forward; host side < 3% | JIT/AOT effort targets tensor kernels; Rust coordinator stays a coarse-grained scheduler (18.7) and never owns per-op tensor work |
| B2 | AOT warm 1.44x, cold only 0.44 s | AOT-first policy (18.5); artifact registry (18.8) is a phase-1/2 priority, not an afterthought |
| B3 | JIT warm 1.11x but 44x cold start | JIT reserved for regions AOT cannot cover; asynchronous warm-up + full compatibility-key caching; never on the latency-critical path (18.5, 18.6, 18.9) |
| B4 | Static-shape AOT rejects edge tiles (148 vs 138) | Dynamic-shape artifacts with validated shape constraints are mandatory for the tiled pipeline (18.5, 18.8) |
| B5 | Intra-op threads saturate the CPU (2.7x at 4 threads) | Parallel workload partitioning targets multi-backend/multi-stream cooperation; do not stack tile tasks on one saturated device (18.4.2, 18.6) |
| B6 | Granularity optimum (tile 128 > 64 > whole); per-op dispatch ~0.01 ms | Graph regions group whole blocks; task granularity kept coarse; FFI crosses per region/batch, never per op (18.4.1, 18.4.2, 18.7) |
| - | uint8 parity drift max 1 LSB (eager vs ORT) | Precision/numerical metadata recorded per artifact; drift surfaced, never hidden (18.8, 18.10) |

---

## 8. V1.4.x increment plan

Ordered to satisfy the ROADMAP 18.11 acceptance-gate phases, each increment
landing behind its gate evidence:

1. **V1.4.1 - Execution contract (Phase 1):** graph/region/task metadata
   types, backend-neutral execution contract, dependency and error model,
   reference tests. No execution yet.
2. **V1.4.2 - Graph analysis and partitioning (Phase 2):** trace-based graph
   normalization of supported architectures, supported/unsupported region
   identification with block-level granularity (B6), boundary tensor
   contracts.
3. **V1.4.3 - Separate execution paths (Phase 3):** AOT path first (ONNX
   Runtime, dynamic-shape, B2/B4), then JIT path with the compatibility-key
   artifact registry (B3, 18.8); correctness and parity gates per path.
4. **V1.4.4 - Rust coordinator prototype (Phase 4):** coarse-grained
   Rust/Python interface, queues, events, bounded resource accounting
   (18.7, 18.9).
5. **V1.4.5+ - Cooperative execution, parallel workload, real-time
   adaptation (Phase 5-8):** mixed-path graphs (18.3), multi-backend
   scheduling (B5), telemetry and the full benchmark matrix of 18.10.

Each phase must re-run this document's benchmark matrix on its real target
hardware before any performance statement is made (18.10, 18.12).

---

## 9. Round-2 analysis: bottlenecks of the built engine (V1.5.4)

Re-measured after the 10-phase arc and the SPM-driven precision increments
(V1.4.1-V1.5.3) landed. Methodology additions: `cProfile` over the mixed-path
cooperative executor (RRDBNet mini workload of `scripts/benchmark_exec.py`)
and a tile-size sweep; plus a real-model cross-Python matrix (section 10).
Every number below was measured on the same CPU sandbox as sections 1-8.

**Finding B7 (verification cost is a first-class bottleneck):** in parity
mode the cooperative executor shadows a full native eager forward for EVERY
tile, computes float64 drift per tile, and re-hashes the artifact file
(sha256) on every registry lookup. In the mixed-path profile, cumulative
`max_abs_drift` time reached 0.44s against 0.53s of actual ORT compute -
the verification math costs about 80% of the backend work it verifies.
Parity gating is correct (18.5, 18.8) but paying it on every tile of every
run is a policy choice, not a requirement: sampled verification with the
verified tile indices recorded in telemetry keeps the gate honest while
removing most of the cost.

**Finding B8 (granularity optimum is model-dependent and measurable):** for
the RRDBNet mini workload the cooperative path peaks at tile=128 (0.309s
mixed-parity warm) against 0.678s whole-image and 0.340s at tile=64 - B6
confirmed on the new engine. The 2x-GameUpV2-TSCUNet-Small matrix (section
10) shows the same direction: tile 256 beats tile 128 by 15-20% warm on
ORT paths, while tile 128 peaks at ~0.9GB RSS against ~1.4GB. Tile size is
a time/memory tradeoff that a runtime policy can and should own.

**Finding B9 (AOT advantage is architecture-dependent - never claim it
universally):** full-frame AOT fp32 is 1.44x faster than eager for RRDBNet
(B2) but for the Swin-based TSCUNet the official ONNX fp32 artifact is ~8%
SLOWER than the official torch eager path (48.6s vs 45.0s warm at tile 256,
same image, same sandbox). An artifact being precompiled does not make it
faster; per-architecture measurement decides (18.10, 18.12).

**Finding B10 (host-side copies and poll-wait are real but secondary):**
`invoke` converts torch -> numpy -> ORT -> numpy -> torch per tile
(cumulative `numpy.asarray` 0.63s in the mixed profile), and the prototype
coordinator's worker threads poll with 0.5-1.0ms sleeps (0.53s cumulative).
Both are optimization targets for the Rust coordination core (18.7):
event-driven signaling and IOBinding-style zero-copy feeds, in that order
of measured impact. Status: the Python half is done - V1.5.5 replaced
sleep-polling with condition waits and V1.5.6 landed the IOBinding
zero-copy feed with per-run copy counters; the isolated measurement
(`docs/BENCHMARK-EXEC.md` section V1.5.6) confirms the host-side feed is
within noise on compute-bound tiles, so the remaining B10 upside lives at
the Rust boundary.

**Finding B11 (interpreter version is not a bottleneck):** across Python
3.10-3.14 with the same model, image, and tile size, warm times vary within
about +/-10%, and the 3.10 outlier tracks its older torch wheel (2.14 vs
2.16), not the interpreter. Cross-version support (2.2) costs nothing at
runtime; effort should not be spent "optimizing for a Python version".

---

## 10. Real-model cross-Python matrix: 2x-GameUpV2-TSCUNet-Small

A video (5-frame) Swin-based model by Kim2091 (CC-BY-NC-SA-4.0), run on one
center-cropped 1024x576 region of a real game screenshot from `inputs/`
(GT4_Screenshot.jpg; the crop is recorded - the full frame exceeds the
sandbox memory cgroup on the eager path). Official artifacts from the
author's release: torch `.pth` for the native path, ONNX op17 fp32 and fp16
for the AOT paths. Warm = median of 3 full tiled passes (2 for the matrix),
direct-paste stitching. Raw JSON: session scratch
(`/tmp/bn2_<py>_<config>.json`); tables below are the durable record.

Warm median seconds (cold in parentheses), tile 256 vs tile 128:

| Python | torch / ORT | native fp32 t256 | AOT fp32 t256 | AOT fp16 t256 | AOT fp32 t128 | AOT fp16 t128 |
| --- | --- | --- | --- | --- | --- | --- |
| 3.10 | 2.14.1 / 1.23.2 | 49.5 (48.3) | 48.6 (51.0) | 78.1 (79.2) | 60.3 (58.5) | 90.8 (92.0) |
| 3.11 | 2.16.0 / 1.32.0 | 45.5 (44.3) | 46.9 (48.1) | 66.8 (68.1) | 58.3 (60.7) | 82.5 (85.3) |
| 3.12 | 2.16.0 / 1.32.0 | 45.0 (46.1) | 48.6 (49.2) | 68.9 (70.5) | 57.0 (58.6) | 84.5 (83.1) |
| 3.13 | 2.16.0 / 1.32.0 | 45.3 (46.0) | 49.2 (47.5) | 69.8 (70.5) | 58.4 (57.5) | 82.9 (82.5) |
| 3.14 | 2.16.0 / 1.32.0 | 46.4 (44.2) | 47.6 (47.2) | 68.2 (66.3) | 54.8 (58.0) | 81.1 (83.8) |

Measured drift (fp16 vs fp32 stitched output, same tile size, Python 3.12):
max abs 0.0026 (0.67 of one 8-bit LSB), mean abs 0.0001 - comfortably
inside the 0.01 tolerance and the visual check shows no tiling seams.

Readings: fp16-converted is ~40% slower than fp32 on this CPU stack (same
honesty conclusion as the RRDBNet measurements - on CPU, fp16 artifacts are
converted execution and buy no speed); tile 256 beats tile 128 by 15-20%
warm while tile 128 holds peak RSS near 0.9GB against 1.4GB; the AOT fp32
artifact is ~8% slower than the official eager path (B9); interpreter
version is within noise (B11). Peak RSS for the tile-256 configs sat at
about 1.4GB across all five interpreter versions.

---

## 11. Round-3 survey: what the engine does NOT touch yet (V1.5.8)

Re-surveyed after the V1.5.4-V1.5.7 increments landed, looking for the
largest unmeasured gaps instead of re-tuning measured ones:

**Gap S1 (largest): the engine is not wired into the real inference
pipeline.** `realesrgan.utils.RealESRGANer.tile_process` - the path every
CLI/inference user actually runs - still executes every tile with plain
eager torch. The cooperative engine is reachable only through
`realesrgan.exec` (and, since V1.5.8, the one-call `run_cooperative` entry).
`tile_process` owns semantics the engine does not have yet: per-tile padding
(`tile_pad`), OOM retry at reduced sub-tile size, direct numpy canvas
pasting, and background tiling. Wiring the engine in behind an explicit
opt-in (default stays eager, never a silent substitution) is the next arc;
parity must be measured against the eager pipeline on real checkpoints
before any claim.

**Gap S2: accelerator evidence is still pending hardware.** Phase 9's
cross-device dispatch, parity vs single-device, and per-tile device
telemetry are implemented and unit-tested (including the V1.5.8 device-tile
sampled parity gate), but real-accelerator numbers require hardware
(docs/QUALIFICATION.md note 7). The multi-device tile rule is recorded in
the policy with its evidence status, never claimed.

**Gap S3: B1 (full-image JIT recompiles) and B3 (cold JIT compile cost)
remain structurally addressed but unmeasured on real checkpoints.** The
bounded JIT cache and prewarm shapes are proven on the mini workload; a
real-model JIT matrix (like section 10 did for AOT) is unmeasured.

Measured this round (V1.5.8): no new wall-clock claims. The increment adds
the device-aware tile rule (recorded, pending hardware), the device-tile
sampled parity gate (unit-tested), and the public one-call entry
(`run_cooperative`, additive 1 symbol); benchmark configs are unchanged.

---

## 12. Round-4 closure: real-model JIT matrix (S3) and the pipeline wiring (S1) (V1.5.9)

Both actionable gaps from the round-3 survey are closed this increment; gap
S2 (accelerator numbers) remains honestly pending real hardware.

**S3 closed - real-model JIT matrix.** The JIT path is now measured on a
real deep generator (8x-BoyMeBob-Redux, 23-block RRDBNet family) exactly the
way section 10 measured the AOT paths. The full table and readings live in
docs/BENCHMARK-EXEC.md (V1.5.9 section); the short version: AOT warm beats
eager by ~31-33% per tile at both measured tile sizes on this model, while
JIT (torch.compile) warm is ~62% slower than eager at tile 64 and costs ~36s
of one-time compile per shape - and compiling the larger (148-pad) shape
exceeded a 4 GB memory cgroup. The B3 shape gate held on the real model: a
non-compiled edge shape dispatched AOT, never a silent recompile. The
architecture-dependence of the AOT-vs-eager sign (B9 said ~8% slower for the
Swin-based TSCUNet, this RRDBNet says ~31% faster) is now recorded as a
measured-per-model property, not an assumption.

**S1 closed - the engine is wired into the real pipeline.**
`RealESRGANer` accepts an explicit `cooperative=True` opt-in (CLI:
`--cooperative`, with `--cooperative_parity_sample N`). The pipeline keeps
every semantic it owns - per-tile padding (tile_pad), OOM retry at reduced
sub-tile size, direct numpy canvas pasting, background tiling, alpha
handling - and swaps ONLY the per-tile model call for
`CooperativeExecutor.execute_tile` (new single-tile seam): JIT when the
compiled artifact is warm and the shape signature matches, else AOT (session
prepared lazily once and reused while its registry record stays valid), else
eager, with sampled parity and classified fallbacks. The default stays eager;
`cooperative=True` refuses fp16 (the validated JIT dispatch is fp32-only and
converted-fp16 AOT is labeled, not claimed) and refuses .onnx checkpoints
(those already execute on ONNXRuntime directly). Every decision lands in
`cooperative_telemetry` / the CLI summary line - never hidden. An engine
error that escapes the executor's own classification contract is recorded as
an explicit eager fallback and answered with the eager forward, so a tile is
never lost.

Two hardening fixes fell out of the measurements (both found by the OOM
killer, both behavior-preserving on healthy hosts):

- `export_dynamic_onnx` now runs under `torch.no_grad()` - exporting a deep
  generator with grad mode on retained the autograd graph and OOM-killed a
  4 GB cgroup (over 4 GB peak vs ~1.65 GB with the guard).
- A broken `spandrel_extra_arches` install (non-ImportError at import time,
  e.g. an arch file calling a torch API removed in a newer torch) used to
  abort the whole spandrel branch and leave even MAIN-REGISTRY models
  unloadable through the archs2/ fallback. The loader now degrades to the
  main registry with the reason logged - an optional dependency can never
  poison every load.

Measured this round (V1.5.9): the tables in docs/BENCHMARK-EXEC.md. Still
open: S2 (accelerator evidence pending hardware), and JIT-on-CPU remains a
recorded non-win at these tile sizes.
