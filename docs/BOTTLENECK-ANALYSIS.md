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
