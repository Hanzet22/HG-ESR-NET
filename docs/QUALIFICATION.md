# Execution-Engine Qualification (ROADMAP 18.11 Phase 8)

This document records the production qualification run of the cooperative
JIT/AOT execution engine (V1.4.1-V1.4.8) plus the documented limitations.
Every number below is measured on the qualification machine, not claimed.

Reproduce with:

```bash
python3 scripts/qualify_exec.py --json-out qual.json
```

The script exits non-zero if any gating probe FAILs.

## Qualification machine

| Item | Value |
| --- | --- |
| OS | Linux x86_64 (glibc 2.41) |
| Python | 3.12.16 |
| torch | 2.16.0+cpu |
| onnxruntime | 1.32.0 (Azure + CPU providers) |
| CPU threads used | 5 |
| Coordinator backend | rust prototype (`libhg_coordinator.so`, falls back to Python queue when absent) |
| Drift tolerance | 0.05 (DEFAULT_DRIFT_TOLERANCE) |
| Workload | tiny RRDBNet (feat 16, block 1), 1x3x250x250 input, tile 100, fp32, CPU |

## Gating probes - all PASS

| Probe | Result | Measured |
| --- | --- | --- |
| `parity_native_vs_aot` | PASS | max abs drift 3.7e-08 (tolerance 0.05) |
| `parity_mixed_path` | PASS | drift 0.0388 (tolerance 0.05); 4 JIT + 5 AOT tiles, zero error kinds |
| `bounded_memory_limits` | PASS | inflight_peak 6 == bound (2 workers + 4 queue slots); 9/9 tiles completed; 128 backpressure hits |
| `failure_recovery` | PASS | tampered ONNX artifact quarantined on lookup; fresh-registry cold re-export recovered; policy pressure (backpressure 0.9 > 0.5) downgraded to native fallback with parity |
| `policy_determinism` | PASS | identical RuntimeState -> identical path + verbatim reason, twice |
| `environment` | PASS | matrix recorded above |

## Cold/warm timings (MEASURED, not claims)

| Path | Cold (s) | Warm median (s) |
| --- | --- | --- |
| native eager | - | 0.2033 |
| AOT (ONNX Runtime) | 0.3167 | 0.0762 |
| JIT (torch.compile) | 0.4470 | 0.1316 |

Reading: warm AOT is the fastest measured path, which is why the adaptive
policy (Phase 7) defaults warm-AOT runs to AOT and cold runs to AOT (cold
export 0.32s vs cold JIT compile 0.45s). JIT wins only once compiled, and the
mixed-path executor exploits that for interior tiles while edges stay AOT.

## Failure recovery behaviour (verified)

- **Artifact tampering**: appending bytes to a registered ONNX artifact makes
  `registry.lookup` return `None` and flips the stored record to
  `quarantined` with an integrity-mismatch reason. A fresh registry (process
  restart model) re-exports cold and recovers.
- **Policy downgrade**: a monitor observing backpressure ratio 0.9 makes the
  adaptive policy return NATIVE with the reason recorded verbatim; the
  executor then runs sequential eager tiles and reports
  `policy_fallback: True` with `coordinator_backend: 'none-native-fallback'`.
- **Backend failure**: when the Rust `.so` is missing, `build_coordinator`
  transparently uses the Python task queue with an identical protocol; when a
  tile's AOT/JIT path fails, the classified error kind is recorded and the
  run falls back per-tile (see `docs/BENCHMARK-EXEC.md`).

## Documented limitations

1. **Mixed-path drift is close to tolerance.** The measured 0.0388 drift for
   the mixed run is within the 0.05 tolerance but an order of magnitude above
   pure-AOT drift; JIT-compiled tiles re-specialize per shape, so larger
   models could drift further. The parity gate downgrades any tile that
   exceeds tolerance to AOT with a recorded decision.
2. **Rust coordinator is a prototype.** It schedules (queue, budget, cycle
   detection, dispatch) but does not execute tensors; execution stays in
   Python. CI machines without the built `.so` automatically use the Python
   queue (`scripts/build_coordinator.sh` builds it).
3. **CPU-only measurements.** Every number here is CPU (torch 2.16.0+cpu,
   ORT CPU provider). CUDA/CoreML/TensorRT paths are unmeasured; TensorRT
   provider is deliberately excluded from session providers.
4. **Bound semantics.** The bounded-memory limit is bytes of tile cost, not
   tile count, so small edge tiles pack more per slot; `inflight_peak` is
   capped at workers + queue capacity (6 here), verified by the probe.
5. **Cold JIT first-use latency.** torch.compile adds ~0.45s cold per shape
   signature; shapes outside the prewarmed signature compile inline on first
   use unless the policy keeps them on AOT.
6. **Qualification covers the tiny RRDBNet workload.** Real models ( larger
   RRDBNet, DAT, SPAN, RealPLKSR) change absolute timings but not the gating
   semantics; re-run the script on target hardware for per-model numbers.
7. **Accelerator execution (Phase 9) is unmeasured here.** The device
   orchestrator is proven on this machine for probing, deterministic
   planning, explicit unsupported-device fallback, and orchestrator-vs-plain
   parity; actual cross-device dispatch evidence requires a machine with a
   real accelerator and is documented as pending hardware.
