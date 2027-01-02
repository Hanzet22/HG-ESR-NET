# Version History

This file tracks what changed between versions of **HG-ESR-NET**, so future
updates (V1.3, V2, etc) have a clear record of what came before and why.

Format: newest first. Each entry lists what changed, not implementation
detail - see git commit history / `ATTRIBUTIONS.md` for the technical and
attribution specifics.

---

## V1.6.7

Rust core expansion (V1.6.7, Phase D of the JIT/AOT maturing plan, ROADMAP
18.7): the Rust coordination core takes over the two 18.7 responsibilities
it did not yet own, both strictly coordination-only - no tensor data, no
model loading, no kernels cross the FFI:

- **Run statistics**: the coordinator now aggregates added/submitted/
  dispatched/completed/cancelled task counters, queue-full and budget
  admission rejections, and the committed-bytes peak; `hg_coord_stats`
  returns them through a fixed-layout snapshot struct mirrored by a ctypes
  Structure (`CoordStats`), and `RustBridge.run_stats()` surfaces them to
  Python (returning None - never a guess - when the shared library is
  absent or predates the symbol, the additive-boundary pattern from V1.5.7).
- **Telemetry aggregation**: a new `TelemetryCore` in Rust
  (`hg_tel_new/record_tile/record_region/...`) counts per-tile execution
  paths, error kinds, per-region effective paths, drift samples (drift
  crosses as a caller-scaled fixed-point integer so the FFI stays
  integer-only and allocation-free), and monotonic elapsed time.
  `realesrgan/exec/telemetry_core.py` wraps it behind a protocol with an
  identical pure-Python implementation (`build_telemetry_core()`), so the
  executor's telemetry now records which aggregation backend is live
  (`telemetry_core: 'rust-prototype' | 'python-fallback'`) and appends a
  `core_stats` snapshot to every run - a Rust FFI failure mid-run degrades
  to no-op recording with `degraded: True`, recorded evidence rather than a
  worker exception. A real FFI bug was caught building this: an undeclared
  restype on `hg_tel_new` truncated the 64-bit handle to 32 bits and
  segfaulted the first executor run - all handle-returning symbols now
  declare `restype = c_void_p`.

**Honest composition measurement** (the 18.7 planning target is ~20% Rust /
80% Python by code): the coordination core is currently 1,083 Rust lines
against 24,643 Python engine lines (~4.2% Rust) - well below the target,
and per 18.7's own rule the deviation stands documented instead of chasing
the percentage by reimplementing model loading or GPU kernels. New suite
`ESR Test/test_exec_rust_expansion.py` (9 tests + Rust-side unit tests for
stats and telemetry, wired into CI with a cargo build + cargo test step
that makes CI exercise the Rust core for the first time).

## V1.6.6

Mixed-region execution (V1.6.6, Phase C of the JIT/AOT maturing plan,
ROADMAP 18.6 + 18.11 gate 5): tile-level mixed dispatch is elevated to
**first-class regions**. The new `realesrgan/exec/regions.py` partitions a
run's tiles into regions that receive ONE path decision, ONE classified
fallback, and ONE set of per-region metrics - the gate-5 unit ("JIT and AOT
regions participate in one inference graph"). Two partition modes:
`'tile'` (default - one region per tile, the exact pre-V1.6.6 behavior,
zero silent change) and `'shape'` (tiles grouped by exact shape signature,
first-seen order: interior tiles share one JIT-friendly region, edge tiles
group into their own dynamic-AOT regions). With `region_mode='shape'` the
dispatcher pins each region's path at its first tile - JIT only for an
ALREADY-warm artifact (a pinned region never triggers a mid-run compile),
else the AOT session, else native eager - and a classified failure of a
pinned path routes ONLY that region to native eager with one explicit
FALLBACK decision; sibling regions keep their paths. Telemetry gains
`region_mode`, per-region `regions` entries (pinned `path` AND
`effective_path`, so fallback evidence stays explicit), and
`mixed_region_used`. **Honest measurement**: on the mixed-shape reference
workload (300x224, tile 128 - 6 tiles, 4 distinct shapes) shape-mode output
is bit-identical to tile-mode (cross-mode drift 0.000e+00) and wall-clock
times are equal within noise - this phase is a contract/telemetry/fallback
structure win, not a claimed speed win. New suite
`ESR Test/test_exec_regions.py` (9 tests, wired into CI) covering
partitioning, region dispatch, scoped region fallback with evidence, and
the gate-5 run where a prewarmed JIT region and AOT regions share one
inference. Also fixed here: the frozen public-API symbol set
(`test_exec_api.py`) was missing the two V1.6.4 additions
(`INT8_DRIFT_TOLERANCE`, `convert_aot_int8`) - the API policy allows adding
symbols between minor versions, so the frozen set now lists them.

## V1.6.5

Dynamic-shape AOT maturity (V1.6.5, Phase B of the JIT/AOT maturing plan,
ROADMAP 18.5): the AOT path now carries a complete **shape-constraint
contract**. The parameterized half already existed - `export_dynamic_onnx`
pins rank + channels and leaves H/W symbolic - and is now completed by the
other half: `export_static_onnx` produces a fully pinned artifact on explicit
request, keyed `shape_mode='static'` + `shape_signature` (per-shape cache
entries, warm hits only for the identical signature), and
`shape_constraint_reason()` validates every feed's rank and pinned axes
against the session's declared constraints BEFORE the backend sees it - a
violation is reported as BACKEND_FAILURE with a precise per-axis reason
instead of a raw ORT error, and a session without usable shape metadata skips
the pre-check honestly. `CooperativeExecutor` gains `aot_shape_mode`
('dynamic' default - zero behavior change - or 'auto': a run whose crops are
provably uniform exports one static artifact pinned to that shape, mixed edge
tiles keep dynamic; execute_tile in auto mode keys one static artifact per
signature). A real bug was caught building this: warm in-process session
reuse ignored the shape signature, so a static 64x64 session would have been
reused for a 96x96 crop and silently pushed tiles to eager - reuse is now
signature-aware. **Honest measurement**: on CPUExecutionProvider (torch
2.16 + ORT 1.32, RRDBNet f32b4, ABAB-interleaved) static and dynamic invoke
latency are equal within noise (169.63 vs 169.89 ms/tile) - static artifacts
exist for the shape-constraint contract and for backends where pinning helps,
never as a claimed speed win, so 'auto' stays opt-in. New suite
`ESR Test/test_exec_static_shape.py` (12 tests, wired into CI); full exec
battery 87/87 PASS.

Follow-up in the same release (log-driven, from the real 21-model Colab
batch log): **machine-readable model classification for by-design
rejections**. Frame-stacked video ONNX exports (TSCUNet's 15-channel input,
5-D frame sequences) previously failed batch runs as plain ValueErrors -
counted FAILED with return code 1 and no way to distinguish them from real
bugs. The loader now raises `OnnxRejectionError` (a ValueError subclass, so
every existing handler keeps working) with a stable `classification`
attribute (`VIDEO_STACK_MODEL = 'video_stack'`) from all four video
rejection sites; the CLI catches it at RealESRGANer construction, prints
`MODEL_CLASSIFICATION=video_stack` on stdout and exits with the dedicated
code `EXIT_VIDEO_STACK = 3` - a batch runner greps the marker (or watches
the exit code) and auto-skips the model instead of counting it FAILED.
New suite `ESR Test/test_video_stack_classification.py` (9 tests,
wired into CI) covering both video rejection classes, the ValueError
backward-compat guarantee, non-video rejections staying plain, and an
end-to-end CLI subprocess run asserting rc=3 + marker.

## V1.6.4

INT8 AOT execution (V1.6.4, Phase A of the JIT/AOT maturing plan): the exec
engine's AOT path now produces **genuinely quantized int8 artifacts** -
`onnxruntime.quantization.quantize_dynamic(QInt8)` over the fp32 export - so
an SPM `--precision int8` request runs on real int8 weights instead of being
relabeled fp32. The converter follows the fp16 contract exactly: a candidate
artifact is accepted only after it loads in onnxruntime and answers a
zero-input probe, and a failed quantization is recorded as an explicit
fallback decision with no artifact registered. Drift is measured, not
assumed: the reference harness (tiny RRDBNet, 64/120/250 inputs) shows max
abs drift ~1.7e-03, two orders above fp16's 8.6e-05 because every weight is
rounded to 8 bits, so `INT8_DRIFT_TOLERANCE = 0.02` (~12x headroom) joins
`drift_tolerance_for()` and the drift gate now picks the measured tolerance
per dtype key automatically - no caller-side tolerance juggling. `int8` joins
`SUPPORTED_AOT_DTYPE_KEYS`, unsupported families (uint8, fp8e4m3) fall back
to int8 first with the reason recorded, the int8 artifact is a distinct cache
entry alongside fp32/fp16 (full compatibility key), JIT stays honestly
fp32-only with the skip reason in telemetry, and a new 12-test suite
`ESR Test/test_exec_int8.py` (wired into CI) covers resolver, conversion,
quantization-failure honesty, warm cache, distinct entries, per-dtype
tolerance, and executor runs. Full battery: 67 exec-precision/onnx/coordinator
suites PASS.

Same version, second front - **log-driven loader fixes** from the user's
real 21-model Colab batch run (branch `Hanzet22-patch-4`, `text Log Error.txt`).
Two of the four FAILED entries were genuine repo bugs, both reproduced
against the actual public checkpoints and fixed: (1) the official
`edsr_baseline_x4-6b446fab.pt` loaded fine via archs2/ but the EDSR module
never stored a scale attribute, so the run died with 'Could not infer scale
from checkpoint' - EDSR now stores `self.scale` like its sibling archs AND a
generic `_probe_torch_scale()` eager zero-input probe infers the factor for
any arch that lacks the attribute (honest None on grayscale/awkward/failing
models, never a guess); (2) KAIR's `imdn_x4.pth` stores a bare upsampling
conv (`model.2.weight`, pixel_shuffle in forward) which the IMDN detector
rejected outright - detect/build now branch on both variants (KAIR plain vs
ofsoundof Sequential) and both load with correct scale. The other two
failures are not bugs: the TSCUNet frame-stacked 15-channel ONNX is the
honest video-stack rejection working as designed (needs the model's dedicated
video tool), and the PBRify 404 was a wrong asset name in the batch URL
(hyphens vs underscores - the correct asset is
`4x-PBRify_UpscalerV4.pth`, verified HTTP 200, 140 MB). New suite
`ESR Test/test_archs2_log_fixes.py` (8 tests, wired into CI) covers both
fixes plus probe edge cases.

## V1.6.3

Test-suite reorganization: all 68 root `test_*.py` suites move into the new
**`ESR Test/`** folder (root stays clean, code + docs + scripts only). Each
moved suite bootstraps the repo root onto `sys.path` before its imports, so
`python "ESR Test/test_x.py"` works from the repo root exactly like before;
sibling-suite imports and `__file__`-relative CLI/script invocations were
re-pointed at the new layout. `scripts/run_all_checks.py` (60-entry manifest),
the CI workflow's direct suite invocations, `setup.cfg` per-file-ignores (the
`?` glob stands for the space in the folder name, which flake8's parser
rejects literally) and the README quickstarts were updated to the new paths.
Along the way two real latent bugs surfaced and were fixed: `--diffusion`
image runs crashed with `UnboundLocalError: model_path` at a duplicated
legacy restorer block that always rebuilt a second `RealESRGANer` (the
guarded SPM-precision block below it already does the job) - `--diffusion`
is now build-once like every other backend; and `test_run_manifest.py`
invoked the CLI through a script-relative root. Full battery:
53/60 suites PASS, the 7 remaining failures are the documented sandbox
gaps (jax, flax, ffmpeg, spandrel_extra_arches/torch.jit), unchanged from
main.

---

## V1.6.2

Cooperative-executor containment hardening (ROADMAP 18.5/18.7 "never swallowed,
never silently substituted"): an exception that escaped the classified per-tile
handlers - a native shadow forward, a task-id lookup, a canvas stitch write -
used to kill the tile worker threads and the run still returned success with a
silent all-zero canvas (measured: 0/4 tiles completed, empty ``error_kinds``).
Both cooperative loops are now contained: the worker classifies the escape as
``backend_failure``, reports the tile as ``zero-filled`` (the canvas default)
with a FALLBACK decision, and stays alive for the remaining tiles; the feed
loop costs a refused task registration to exactly that one tile and always
sets the drain condition in a ``finally`` so workers can never hang on an
abandoned feed. Two regression tests pin the contract: a hostile model that
raises in every worker thread (all tiles honestly zero-filled with recorded
evidence) and a one-shot failure (one zero-filled tile, the other three still
on their real paths).

---

## V1.6.1

Container/format maturity for the universal loader - the explicit extension
contract grows from 4 to 11 extensions, and the content-based detection that
was already the loader's rule now covers every one of them. **New containers:**
`.bin` (the HuggingFace `pytorch_model.bin` convention), `.pkl` (legacy pickle
state_dicts), `.pth.tar`/`.pt.tar` (legacy dual-extension saves) - all torch
zip or pickle bytes the loader already executes, now first-class documented
members of the contract (`supported_extensions()`); `.npz` numpy weight
archives get a real load path (arrays converted to a torch state_dict,
non-array payloads skipped, an array-less archive rejected) with zip-entry
sniffing that distinguishes npz from torch zip (both start with the PK magic;
npz carries `.npy` entries and no `data.pkl`); and `.ort` - ONNXRuntime's
optimized format - gets its own content verdict from the ORTM magic at offset
4, wired through the same ONNXRuntime path as `.onnx` (routing in
`RealESRGANer`, the `--model_info` view, and the URL canonicalizer all accept
the new verdict). **Hardening:** empty files, missing paths and directories
are rejected with clear diagnoses before any reader runs; a truncated or
corrupt safetensors header is caught by a header-length-vs-file-size check
instead of crashing inside the reader; known-foreign extensions (.tflite,
.engine/.plan, .xml, .pdparams, .gguf) fail up front with an actionable
conversion pointer instead of a cryptic torch.load pickle error (Keras/TF and
Flax checkpoints are intentionally absent from that list - they have their own
backends). The exec-AOT image gate now accepts every torch-container
extension (.bin/.pkl/.safetensors/.npz included), since all of them compile to
the same torch modules. `test_format_support.py` pins the whole surface: 16
checks including a 7-container round-trip of one real tiny RRDBNet (forward
parity vs the reference on every container), wrong-name detection (npz named
.pth, torch zip named .npz), onnx-vs-ort output identity, and the honest
rejection messages.

---

## V1.6.0

The cooperative execution engine is wired into the real inference pipeline
and measured on a real checkpoint - closing the two actionable gaps the
round-3 survey recorded (S1 wiring, S3 real-model JIT matrix). **Gap S1:**
``RealESRGANer`` gains an explicit ``cooperative=True`` opt-in (CLI
``--cooperative`` + ``--cooperative_parity_sample N``): the pipeline keeps
every semantic it owns (tile_pad, OOM retry at reduced sub-tile size, canvas
pasting, alpha handling) and swaps only the per-tile model call for the new
``CooperativeExecutor.execute_tile`` single-tile seam - JIT when the compiled
artifact is warm and the shape signature matches, else AOT (session prepared
lazily once, reused while its registry record stays valid), else eager, with
sampled parity and classified fallbacks recorded in ``cooperative_telemetry``
and the CLI summary line. Default stays eager; fp16 and .onnx checkpoints are
refused up front with the reason. **Gap S3:** ``scripts/benchmark_jit_real.py``
measures eager / AOT / JIT on the sha256-verified 8x-BoyMeBob-Redux deep
generator - AOT warm beats eager by ~31-33% per tile at both tile sizes, JIT
(torch.compile) warm is ~62% slower than eager at tile 64 plus ~36s compile
per shape, and the B3 shape gate held (edge shapes dispatch AOT, never a
silent recompile). Two hardening fixes found by the OOM killer: AOT export
now runs under ``torch.no_grad()`` (grad-mode tracing retained the autograd
graph and OOM-killed a 4 GB cgroup), and a broken ``spandrel_extra_arches``
install degrades to the spandrel main registry with the reason logged instead
of making every checkpoint unloadable. 17 new tests (9 wiring + 3 loader
hardening + harness); the full readings are recorded in
``docs/BENCHMARK-EXEC.md`` and ``docs/BOTTLENECK-ANALYSIS.md`` section 12.
## V1.5.10

**Added**:
- V4 temporal stabilization prototype: `temporal_stabilize()` in
  `realesrgan/video_metrics.py` - blends each enhanced frame with a
  flow-warped previous frame (V4 approach (a) from the research note);
  scene cuts reset the blend chain; strength=0 bit-identical; honest
  limitations documented (ghosting, flow on enhanced sequence, no
  occlusion reasoning, no quality claim - the TWE benchmark must
  measure before trusting). The V4 measurement gate (TWE +
  segmented MAD from V1.5.9) is the tool that validates or falsifies
  this prototype.
- `--resize_filter smart`: the section 8.1.4 resolver is now wired
  into the CLI - when "smart" is given instead of a named filter,
  `filter_resolver.resolve_and_resize()` auto-selects from the scale
  direction with an auditable R1-R10 rule trail (previously
  library-only).

**Changed**: none (the stabilization is opt-in via a function call,
  not wired into the CLI video path - the 15.9 benchmark must measure
  first; --resize_filter smart changes behavior only when explicitly
  requested).

---

## V1.5.9

The first feature cycle on the merged tree, plus the first individual
record of the 2027-01-01 multi-backend work that the V1.5.8 merge
summary named only in passing - everything measured or skipped
honestly, nothing claimed beyond what a suite asserts.

**Added**:
- V4 measurement gate (docs/research/V4-TEMPORAL-CONSISTENCY.md 2d):
  `temporal_warping_error()` and `segmented_temporal_stability()` in
  `realesrgan/video_metrics.py`. The flow is estimated from the
  INPUT/reference stream, never a pipeline's output (Farneback
  default), so over-smoothing cannot zero the metric - anti-gaming
  verified: a gaussian-blurred copy of the moving-square clip halves
  the MAD proxy while twe_mean stays exactly 3.000000, 0.0000% apart.
  Scene-cut-aware segmentation: cut pairs (SceneCutDetector pairs,
  threshold 28.0) are excluded from every aggregate and reported as
  counts; segments between cuts carry their own twe_mean / MAD pair -
  metrics never aggregate across cuts (15.9), pinned by
  `test_video_metrics_twe.py`.
- Section 8.1.3 closure: `edge_mask()` / `guided_fusion()` /
  `adaptive_sharpen()` in `realesrgan/jax_math.py` - the family's last
  bullet without an entry point ("Edge-aware fusion and mask-guided
  blending"), composed on the 8.1.2 gradient operators; FILTER_OPS
  gains the `edge_fusion` entry. Honest scope: a HEURISTIC edge mask,
  NOT a segmentation; continuous feathered alpha per 8.1.4's seam
  rule; `sharpen_amount=0` is an exact passthrough.
- Exec engine -> video CLI (ROADMAP 18 -> 15): `--exec` routes the SR
  model's per-tile inference through the CooperativeExecutor while the
  read -> enhance -> write loop stays the sequential reference's.
  `process_video_exec()` in `realesrgan/video_engine.py` dispatches
  per tile to JIT (ready + shape match) -> ONNX AOT -> native eager,
  every decision recorded, with the adaptive policy, bounded queue and
  default 2-worker pool. Parity asserted, not claimed:
  `test_exec_video.py` asserts max abs diff == 0 on every frame vs the
  same command without `--exec`. Honest notes: exec tiles are exact
  crops (no tile_pad reflection), ONNX-session models run native eager
  per tile (no state_dict to re-export), and `--vfi` interpolates
  BEFORE the exec engine (it optimizes SR tiles, not VFI).
- STRE V5 contract (ROADMAP 15.6 / 15.6.1): `realesrgan/video_stre.py`
  - `STRERequest` (timestamped source pairs plus the 15.6.1 controls),
  the `STREngine` ABC, the honest deterministic `ChainedSTREBaseline`
  (repeat runs bit-identical, endpoints SR(source) bit-exact),
  `validate_stre_output()`, and `audit_joint_claim()` enforcing
  section 15.12 rule 7 - a sequential VFI + ImageSR chain is NOT joint
  reconstruction and declares False BY STRUCTURE (`test_video_stre.py`
  covers it).
- Cross-backend exec verification: `test_exec_cross_backend.py`
  extends the cross-framework bit-identity matrix to the exec engine's
  AOT path - the tiny exact model runs through the REAL loading paths
  (torch / onnx / tf-h5 / flax) and then through coordinator + bounded
  pool with tile=20 covering interior AND edge tile shapes, all
  through the frozen `realesrgan.exec.api` surface (EXEC_API_VERSION
  stays 1); the AOT refusals of the non-torch adapters are measured,
  not assumed.
- AMT research record: `docs/research/AMT-ADAPTER.md` (ROADMAP 15.4.3)
  - RESEARCH ONLY, NOT IMPLEMENTED. 12 candidate sources checked with
  evidence: every downloadable AMT artifact is a PyTorch `.pth` (no
  verifiable ONNX export exists anywhere), and the official code AND
  weights are CC BY-NC 4.0 - any derived export inherits it, which is
  why no third VFI adapter ships. The DIY export probe ran end-to-end
  (two hard constraints: /16 multiples, both sides >= 128), and the
  verified input contract (img0/img1 NCHW RGB plus the live `embt`
  time input, the t=0/t=1 short-circuit architecturally mandatory) is
  recorded for a future permissive adapter; shipped adapters stay
  RIFE (MIT) and FILM (Apache-2.0).
- SPM CLI surface: `--precision <registry-key>` resolves against this
  machine BEFORE any model loads, `--spm-report` prints the
  capability/precision report and exits, and the run manifest records
  `spm_precision` - requested / effective / accumulation /
  execution_path / warnings stay distinguishable on purpose (V1.3.31
  recorded `--precision`; `--spm-report` had no entry until now).
- Transformer real-weights: `test_transformer_archs.py` downloads small
  OFFICIAL checkpoints (SwinIR classical-SR x2, Swin2SR x2) and proves
  load-and-run through the universal loader + RealESRGANer (shape/
  dtype, determinism, aHash sanity); network failures SKIP, DAT stays
  registry-level (no CI-suitable direct URL for its weights).
- Coverage audit: `docs/MODEL-ARCH-COVERAGE.md` plus the machine-
  readable `docs/arch-coverage.json` - the 2010-2027 audit with
  evidence-labeled counts of 49 SUPPORTED / 1 SUPPORTED-EXTRA / 4
  VIA-ONNX / 28 MISSING timeline entries.
- Cross-framework conformance: `test_cross_framework.py` - the same
  tiny exact model in six representations (torch .pth, onnx, tf-h5,
  tf-savedmodel, flax-instance, flax-checkpoint) through the REAL
  backend routing, all 15 pairs bit-identical (max|diff| = 0).

**Changed**:
- `docs/BACKENDS.md` carries the 7-backend checkpoint inventory
  (torch/spandrel, archs2 fallback, safetensors, ONNXRuntime, TF/Keras,
  JAX/Flax, Diffusion) plus the CooperativeExecutor row, the fixed
  routing order (TF structural -> ONNX content -> Flax -> torch),
  honest per-backend limitations (exec AOT requires a torch state_dict
  - ONNX-session models execute native eager with per-tile parity
  recorded), and the SPM capability/precision section.
- `docs/FAQ.md` gains four entries: `--exec` semantics (dispatch,
  policy, parity, the honest tile_pad/ONNX caveats), the AMT skip
  decision (the CC BY-NC blocker plus the research record), the SPM
  disclosure via `--precision` / `--spm-report` / manifest
  `spm_precision`, and the architecture-coverage pointers; the
  notebook gains the "Exec engine demo (ROADMAP 18)" section alongside
  the multi-backend loading and diffusion sections.
- Verification plumbing: the regression runner's manifest stands at
  the merge's 59 suites and CI keeps the two exec gates (conformance +
  coordinator); the five new suites of this cycle run standalone.

**Fixed** - the Mitchell outer-branch note (from the multi-backend
cycle; no earlier entry covered it): the FAQ explains why
`--resize_filter mitchell` looks softer at the same size - Mitchell-
Netravali kernels do not vanish at |x|=1 (w(1) = B/6, the outer
branch always contributes), so an identity-scale resize is a mild blur
BY DEFINITION; the `jax_math` registry marks `mitchell`/`bspline`/
`robidoux` non-interpolating for exactly this reason, and the FAQ and
resolver steer identity-preserving resizing to interpolating filters
(`catmullrom` / `keys` / `lanczos3`).

---

## V1.5.8

Phase 9 continuation and the round-3 survey. Device-tile sampled parity
closes the Phase 9 parity gap: every ``parity_sample``-th tile assigned to
an accelerator is verified against the CPU eager shadow forward with the
cross-device drift recorded, a drift beyond tolerance keeps the native
output, and an unverified device failure still falls back to CPU eager -
the multi-device path now proves parity instead of asserting it. The tile
policy gains a device-aware rule (more than one eligible device -> larger
tiles to amortize per-tile handoff; recorded with its pending-hardware
evidence status). A public one-call entry, ``run_cooperative(model,
image)``, assembles registry + executor + SPM checkpoint-driven precision
so the engine is reachable without hand-assembly - while the survey
(docs/BOTTLENECK-ANALYSIS.md section 11) records honestly that the real
``RealESRGANer.tile_process`` pipeline is NOT yet wired to the engine and
names that as the next arc. 8 new tests (146 exec tests total);
EXEC_API_VERSION stays 1, additive-only (1 new symbol).

Phase 9 continuation and the round-3 survey (main line), then a branch
merge with no feature changes: the multi-backend/video-stack branch
(patch-3) merged with the exec-engine branch (Mistral's PR #45,
V1.4.1-V1.5.7) - the tree now carries BOTH the cooperative JIT/AOT
execution engine (ROADMAP 18, all 10 phases + Rust coordinator) AND the
video stack (15) + multi-backend loaders (3/8) + jax_math (8.1) + neural
VFI (RIFE/FILM) + coverage audit + 43+ test suites. The two branches were
complementary, so nothing was rewritten and no feature changed hands; the
only work in this version is aligning the tooling and docs with the
combined tree - the regression runner's manifest now covers every
top-level test suite (14 exec-engine suites added; the
coordinator/precision/verification trio runs at a 600s timeout), CI gains
the two critical exec gates (conformance + coordinator), and ROADMAP 18
records the implementation status of the V1.4.1-V1.5.7 arc.

---

## V1.5.7

Event-driven dispatch and the zero-copy buffer contract at the Rust
boundary (18.7). The coordination core gains `hg_coord_wait_dispatch`
(blocks on the core condition until a ready task, feed-done, or timeout -
workers sleep in the core instead of the caller polling) plus
`hg_coord_add_task_with_buffer`: a tile's REAL byte length becomes the
budget cost and only the data pointer value crosses the FFI - the core
never dereferences the buffer. The Python fallback implements the
identical protocol, and hardening found by tests: a task completed while
still queued is dropped, never re-dispatched. Measured honestly: the event
contract halves boundary wakeups (~606 -> ~302 on the isolated C-ABI
micro-workload) at ~8% wall-clock cost for tiny tasks - negligible for
compute-bound tiles; end-to-end benchmark configs stay within noise.
6 new Rust tests (13 total) and 5 new bridge tests (138 exec tests
total); the C ABI grows additively and older shared libraries keep
working through recorded fallbacks.

---

## V1.5.6

Zero-copy IOBinding invoke feed (finding B10) and the auto tile policy
(finding B8). `invoke` binds a contiguous fp32 CPU tensor straight into the
ORT session at its own data pointer and returns a measured zero-copy view
of the ORT-allocated output buffer; every run is counted
(`invoke_stats` / `reset_invoke_stats` - zero-copy, bound-after-contiguity-
copy, or copied feed, never guessed). Isolated measurement on the 81MB
TSCUNet fp32 ONNX: within noise on compute-bound tiles - recorded honestly;
the win is explicit contiguity, the verified zero-copy output view, and the
Rust-boundary foundation. `CooperativeExecutor(tile_policy='auto')` owns the
B8 tile time/memory tradeoff deterministically (OOM/errors -> 64, bounded
memory or clean -> 128, backpressure -> 256) with the decision recorded in
telemetry; the default `fixed` never overrides an explicit caller tile.
Benchmark config 12 (auto tile policy) runs by default. 10 new tests
(133 exec tests total); EXEC_API_VERSION stays 1, additive-only
(3 new symbols).

---

## V1.5.5

**Event-driven dispatch + bounded ORT session cache (ROADMAP 18.4.2, 18.6, 18.7; finding B10)**

- Event-driven dispatch: the coordinator's workers and feed wait on a condition instead of sleep-polling - the feed notifies after each submit and on drain, completing workers notify after releasing queue budget, and every wait is bounded so a lost wakeup costs a re-check, never a hang. In-flight counting moved to task creation so the drained check can never see a phantom task. A test fails the suite if `time.sleep` is ever called in the dispatch path; telemetry records `event_driven_dispatch` and `dispatch_waits`.
- Bounded ORT session cache: `open_session` caches sessions per (artifact path, stat stamp, intra-op thread config) in an LRU of `MAX_CACHED_SESSIONS=4` with hit/miss/eviction counters (`session_cache_stats`, `reset_session_cache`) - a re-exported artifact is never served from a stale session. Measured on a production-sized artifact: opening a session on the 81MB TSCUNet fp32 ONNX costs 0.700s cold vs 0.128ms cached (~5000x); every cooperative run previously paid a full session-open per executor instantiation and now pays it once. On the RRDBNet mini workload the warm path stays compute-bound, so wall-clock is within noise there - recorded honestly rather than claimed.
- 7 new tests in `test_exec_dispatch.py` (123 exec tests total). EXEC_API_VERSION stays 1 - additive-only (2 new public symbols).

## V1.5.4

**Verification budget: sampled parity, integrity memo, persistent warm path (ROADMAP 18.5, 18.8, 18.10; findings B7/B10)**

- Sampled parity: `CooperativeExecutor(parity_sample=N)` verifies every N-th tile with the native shadow forward + drift gate and records `parity_verified_tiles` / `parity_skipped_tiles` / `parity_sample` in telemetry - the default (1) is the pre-V1.5.4 verify-every-tile behavior, and failures on unverified tiles still fall back to the native output, never to a missing tile. Measured on the benchmark workload: config 11 (sample=4) runs warm in 0.319s against 0.510s for full parity (37% faster) with statistically identical drift (3.2e-08).
- Integrity memo: artifact registry lookups hash through `sha256_of_file_cached`, a stat-validated memo (mtime_ns + size) with hit/miss/invalidation counters (`integrity_memo_stats`, `reset_integrity_memo`) - a changed or tampered file is still re-hashed and quarantined; the residual same-stat content swap is documented, not hidden.
- Persistent warm path: the benchmark harness shares one artifact cache dir across the cooperative configs so warm runs measure the real warm path (full-key lookup + memo) instead of re-exporting into a fresh tempdir every call.
- Recorded the round-2 bottleneck analysis (B7-B11) and the real-model 2x-GameUpV2-TSCUNet-Small cross-Python 3.10-3.14 fp16/fp32 tile-256/128 matrix in `docs/BOTTLENECK-ANALYSIS.md` (sections 9-10).
- 8 new tests in `test_exec_verification.py` (116 exec tests total). EXEC_API_VERSION stays 1 - additive-only (3 new public symbols).

## V1.5.3

**Measured fp16/multi-shape benchmark + checkpoint-driven precision (ROADMAP 18.10, 3.3, 3.4)**

- `resolve_for_checkpoint(state_dict)`: audits a checkpoint's storage dtypes with the SPM validator (3.3) and resolves execution precision against them - `requested=None` honestly follows the checkpoint's own precision, and mixed-dtype checkpoints add a recorded warning. `resolve_execution_precision` forwards `model_dtype` into the SPM resolution.
- `CooperativeExecutor(precision_request='auto')`: the executor audits its own model's checkpoint and follows its storage precision; the telemetry precision plan now carries `checkpoint_dtypes` / `checkpoint_mixed` alongside requested/effective/accumulation. Honesty fix in the plan: an fp16 AOT artifact is ALWAYS flagged converted (the artifact is produced by graph conversion), not only in the fallback branch.
- Benchmark harness (`scripts/benchmark_exec.py --fp16`): config 9 measures the converted fp16 AOT path (cold convert + warm invoke + drift) and config 10 the multi-shape prewarm mixed config with tile-shape coverage. Measured honest finding recorded in `docs/BENCHMARK-EXEC.md`: the converted fp16 path is SLOWER than fp32 AOT on CPU (0.365s vs 0.100s warm) - exactly why converted execution is labeled, never claimed native.
- 3 new tests (108 exec tests total). EXEC_API_VERSION stays 1 - additive-only.

## V1.5.2

**SPM / JIT / AOT maturation (ROADMAP 18.5, 3.1, 18.10)**

- JIT: the in-process compiled-model cache is now bounded - `max_jit_shapes` (default 4) with LRU eviction, and every eviction records the evicted shape signature and reason in telemetry (`jit_cache_evictions`), never silently dropped. New `prewarm_shapes` compiles extra shape signatures (edge tiles included) synchronously before the run, and tile dispatch now consults the whole cache - so multi-shape workloads get deterministic JIT coverage instead of only the first-crop shape.
- SPM integration: `DeviceOrchestrator.from_capability()` builds the requested device order from SPM capability discovery (accelerators first, CPU last) - SPM's StackCapability is the single source of truth for what the stack exposes, while per-tile eligibility stays gated by `probe_devices` with the explicit recorded fallback. `CooperativeExecutor(precision_request=...)` resolves the requested precision through the SPM resolver and surfaces the full `PrecisionPlan` (requested/effective/accumulation/converted/reasons/warnings) in `telemetry['precision']`; an explicit `dtype_key` argument still wins.
- AOT: `report_artifact_cache(cache_dir)` reports the on-disk artifact cache (count, total bytes, per-file breakdown) so cache hygiene across dtype keys is measurable instead of invisible; missing directories report zero.
- 10 new tests in `test_exec_maturation.py` (105 exec tests total). EXEC_API_VERSION stays 1 - additive-only.

## V1.5.1

**SPM-driven precision selection in the execution engine (ROADMAP 3.4, 3.5)**

- Added `realesrgan/exec/precision.py`: the SPM-resolver-to-engine bridge. `resolve_execution_precision` resolves a requested precision against real stack capabilities (SPM 3.4) and returns a `PrecisionPlan` where requested, effective, and accumulation precision stay distinguishable with every fallback reason recorded. An fp16 ONNX artifact on a CPU stack is labeled CONVERTED execution (ORT computes with fp32 accumulation internally) - never presented as native fp16 (3.5, 11.6).
- `prepare_aot_region` now supports `dtype_key='fp16'`: fp32 dynamic-axes export converted to a verified fp16 graph (`convert_aot_fp16`, proven converters tried in order, each candidate accepted only after loading in ORT and answering a zero-input probe); a failed conversion registers nothing and records the decision instead of faking a pass. The 8-field artifact key already distinguishes dtype, so fp32 and fp16 artifacts coexist as separate cache entries.
- `invoke` casts the feed to the session's declared input type and returns fp32 tensors, so stitching and drift math keep fp32 accumulation for every artifact precision. `CooperativeExecutor.run(dtype_key='fp16')` runs end-to-end; JIT dispatch is honestly skipped for non-fp32 artifacts with a recorded reason (torch.compile has no validated half path).
- Measured on the reference harness: fp16-vs-native max abs drift 8.6e-05 across 64/120/250 inputs (fp32 accumulation inside ORT); `FP16_DRIFT_TOLERANCE` set to 0.01 (>100x headroom).
- 11 new tests in `test_exec_precision.py` (95 exec tests total). EXEC_API_VERSION stays 1 - additive-only extension of the frozen surface.

## V1.5.0

**Phase 10 - Stable public execution API (ROADMAP 18.11, amended)**

- Added `realesrgan/exec/api.py`: the versioned public contract of the execution engine (EXEC_API_VERSION = 1) - 35 frozen symbols covering contracts, execution, AOT, JIT, adaptation, devices, and analysis, re-exported from the package.
- Added `test_exec_api.py`: the frozen-symbol-set test (exact `__all__` equality, version constant, per-symbol importability, package re-export identity, missing-symbol AttributeError). Any change to the public surface now fails CI, so the API cannot drift silently.
- Added `docs/EXECUTION-API.md`: quick start, compatibility guarantees (additive-only within API v1; removals/renames/behavior changes require EXEC_API_VERSION 2), deprecation policy, and the symbol inventory.
- 5 new tests (84 exec tests total). First minor-bump since V1.4.0: the execution engine now has a stable public API.

## V1.4.9

**Phase 9 - Multi-device orchestration (ROADMAP 18.11, amended)**

- Added `realesrgan/exec/devices.py`: `probe_devices()` reports the device classes actually available (torch CUDA plus ORT providers mapped to canonical names, CPU always last); `DeviceOrchestrator` is a deterministic round-robin tile planner over eligible devices, where a requested-but-unavailable device produces an explicit CPU fallback with the reason recorded per tile (SPM honesty: never a silent substitution, never a fabricated accelerator).
- `CooperativeExecutor` accepts `orchestrator`: tiles are pre-assigned deterministically before dispatch, non-CPU assignments execute through a device-neutral handoff (`_run_device_tile`: crop moved to the device, executed, output moved back; any device-side failure is classified BACKEND_FAILURE and falls back to CPU eager - recorded, never hidden). Telemetry adds `tile_devices`, `device_reasons`, `device_fallbacks`, `eligible_devices`, `available_devices`, `multi_device_used`.
- 7 new tests in `test_exec_devices.py` (79 exec tests total). Accelerator execution evidence requires real hardware and is documented as a limitation in `docs/QUALIFICATION.md`; this machine proves probing, planning, explicit fallback, and orchestrator-vs-plain parity.

## V1.4.8

**Phase 8 - Production qualification (ROADMAP 18.11)**

- Added `scripts/qualify_exec.py`: the Phase 8 qualification harness running the hardware/backend matrix (python/torch/onnxruntime versions, providers, coordinator backend) plus the regression suite as gating probes - native-vs-AOT parity, mixed-path (JIT+AOT) parity, bounded-memory limits (inflight peak vs workers+queue bound), failure recovery (tampered artifact quarantined, cold re-export recovers, policy pressure downgrades to native fallback with parity), and policy determinism. JSON report, non-zero exit on any FAIL.
- Added `docs/QUALIFICATION.md`: measured qualification results (all gating probes PASS, drift 3.7e-08 AOT / 0.0388 mixed vs 0.05 tolerance, inflight_peak 6 == bound) plus cold/warm timings and a documented limitations section (mixed-path drift near tolerance, Rust coordinator is a scheduler prototype, CPU-only measurements, bytes-not-tiles bound semantics, cold JIT first-use latency, tiny-model workload scope).
- No engine code changes - qualification only.

## V1.4.7

**Phase 7 - Real-time adaptation (ROADMAP 18.11)**

- Added `AdaptiveExecutionPolicy` (POLICY_VERSION 2): a deterministic, reproducible rule chain that maps `RuntimeState` (shape signature, warm/cold AOT + JIT, backpressure ratio, recent error kinds, device class) to an execution path (AOT / JIT / NATIVE). Fixed rule order: OOM in window, mean backpressure over limit (0.5), error count at/over limit (2), warm AOT, warm JIT only, both cold defaults to AOT. The policy only decides - it never executes and never hides errors (SPM honesty).
- Added `PressureMonitor`: sliding observation window (8 observations) of backpressure ratios and per-run error batches; both decay as clean runs arrive.
- `CooperativeExecutor` now accepts `policy` / `monitor`: consults the policy each run, downgrades to a safe sequential native fallback (`policy_fallback: True`, `coordinator_backend: 'none-native-fallback'`) when pressure is detected, and reports telemetry back to the monitor after each run.
- In-process warm caches in the executor: AOT session reuse is gated on a registry integrity re-check each run (quarantine still works), JIT compiled models are cached per exact shape signature (including models that finish compiling mid-run from the async warm-up slot).
- 11 new tests in `test_exec_policy.py` (72 exec tests total).

## V1.4.6

**Added** - Phase 6 parallel workload execution with bounded memory and measured scaling (ROADMAP 18.4.2, 18.11 gate 6):
- `CooperativeExecutor` streaming scheduler: tiles are submitted lazily
  through the coordinator's bounded queue and memory budget instead of all
  up front. With `bounded_memory=True` the budget is
  `max_tile_cost x (max_workers + 2)`, so committed in-flight tile memory
  stays bounded regardless of image size; admission rejections are counted
  in telemetry (`backpressure_hits`), never hidden, and workers drain
  correctly when the queue is momentarily empty (no lost tiles, no
  premature exit).
- Bounded-memory telemetry: `inflight_peak`, `backpressure_hits`,
  `bounded_memory` - the peak in-flight count and every backpressure event
  are observable evidence for the 18.11 gate 6 "bounded memory" criterion.
- `scripts/benchmark_exec.py --scaling`: worker-count scaling measurement
  (1-4 workers) for the parallel AOT configuration with cold run excluded
  and warm medians; measured 1.24x at 2 workers, 1.45x at 3, 1.49x at 4 on
  the 5-core reference harness - documented in `docs/BENCHMARK-EXEC.md`
  with an honest saturation reading (per-tile parity doubles compute and
  the tiny model underutilizes the CPU; matches thread-scaling finding B5).

## V1.4.5

**Added** - Phase 5 cooperative graph execution: JIT and AOT regions participate in one inference graph (ROADMAP 18.5, 18.10 gate 5):
- `CooperativeExecutor` mixed-path dispatch: a tile runs on the JIT path only
  when the compiled artifact is ready AND the tile's exact shape matches the
  artifact's shape signature (a mismatched shape would trigger a silent
  torch.compile recompile - finding B3 - so it goes to AOT instead and the
  reason is recorded). Prewarm mode makes the mix deterministic; async
  warm-up still gates mid-run dispatch through a ready event.
- Per-tile path telemetry (`tile_paths`, `jit_tiles`, `aot_tiles`,
  `mixed_path_used`) plus per-tile parity against the native eager crop on
  every path; a JIT tile beyond drift tolerance is ARTIFACT_MISMATCH and a
  raised JIT error is COMPILATION_FAILURE - both fall back with the decision
  recorded as explicit fallback evidence (18.11 gate 5 acceptance).
- `scripts/benchmark_exec.py`: the 18.10 benchmark harness for
  configurations 1-6 (native baseline, JIT-only, AOT-only, cooperative
  mixed, cooperative parallel, cooperative async compilation) with
  cold/warm separation and per-run drift; measured results documented in
  `docs/BENCHMARK-EXEC.md` with no speedup claims - the tiny reference
  workload measures correctness of the mixed-path machinery, not wins.

## V1.4.4

**Added** - Phase 4: the Rust coordination core, the JIT path, and cooperative execution where AOT and JIT are active in the same wall-clock window (ROADMAP 18.4, 18.5, 18.7, 18.11 gate 4):
- `rust/coordinator/`: a zero-dependency Rust crate implementing the
  coarse-grained coordination core - dependency DAG with Kahn cycle
  detection, a bounded work queue with explicit backpressure, memory-budget
  admission control, completion events, and cancellation that releases
  queued costs. It never touches tensor data. A coarse C ABI
  (`hg_coord_*`) exposes it across the FFI boundary, and `cargo test`
  covers dependency order, backpressure, budget rejection, cycles,
  cancellation, threaded waiting, and the C ABI round trip.
- `realesrgan/exec/jit_path.py`: the torch.compile JIT path with full
  compatibility keys that include the input shape signature (static
  specialization means every new shape is a new artifact - finding B3),
  metadata-kind registry records, honest cold-start cost reporting, a
  classified COMPILATION_FAILURE fallback, and `warm_jit_async` background
  warm-up so compilation overlaps tile execution (18.5 async preparation).
- `realesrgan/exec/coordinator.py`: the ctypes bridge to the Rust
  coordinator with a pure-Python fallback that speaks the identical task
  protocol (the active backend is always reported in telemetry - no silent
  substitution), plus the `CooperativeExecutor`: exact non-overlapping
  tiles dispatched through the coordinator to a bounded worker pool, AOT
  execution with per-tile parity against the native eager path on the
  identical crop, classified per-tile fallback (drift or backend failure
  never swallowed), async JIT warm-up beside the workers, and telemetry
  that proves the overlap (backend, decisions, tile latencies, observed
  max concurrency, error kinds, max drift, JIT overlap flag).
- `realesrgan/exec/artifacts.py`: `ArtifactKey` gained an optional
  `shape_signature` field and `ArtifactRecord`/registry gained the
  `artifact_kind` distinction (binary artifacts keep full integrity
  verification; metadata records carry the key only).
- Rust build helper `scripts/build_coordinator.sh`; the compiled shared
  library stays out of the repository (gitignored), and every Rust-specific
  test skips cleanly when the library has not been built.

## V1.4.3

**Added** - Phase 3 separate execution paths: the AOT path with a hardened ONNX Runtime backend and the compilation artifact registry (ROADMAP 18.5, 18.8, 18.11 gate 3):
- `realesrgan/exec/artifacts.py`: `ArtifactKey` - the full compatibility key
  (graph id, arch, weights hash, compiler + version, SPM dtype key, shape
  mode, device class; never a filename or model name) - plus `ArtifactRecord`
  and `ArtifactRegistry` with integrity verification on every lookup:
  missing files and tampered content are quarantined with a recorded reason
  instead of silently reused, and quarantined records stay visible for
  telemetry (18.8, 18.9, 18.10).
- `realesrgan/exec/onnx_path.py`: the measured-findings-driven AOT backend.
  Dynamic-axes export (finding B4 - the 148-vs-138 edge-tile rejection is now
  impossible), session options with validated thread counts, parity checking
  against the native path with a drift tolerance gate, and classified
  failures (BACKEND_FAILURE for backend errors, ARTIFACT_MISMATCH when drift
  exceeds tolerance) - never swallowed errors, never silent substitution
  (18.5, 18.9). `prepare_aot_region` reports an `ExecutionDecision` for both
  the cold export path and the warm cache-hit path.
- `realesrgan/exec/__init__.py`: public exports for the registry, analysis,
  and contract layers.
- `test_exec_onnx_path.py`: 10 reference tests on a real tiny RRDBNet - the
  B4 edge-tile regression (148 and 138 both execute), native parity within
  tolerance, cold/warm registry flow, weights-change key separation, tamper
  quarantine, key completeness, weights-hash determinism, classified backend
  failure, drift-gate mismatch, and shape-mismatch detection.

---

## V1.4.2

**Added** - Phase 2 graph analysis and region partitioning (ROADMAP 18.11 gate 2):
- `realesrgan/exec/analysis.py`: turns a live PyTorch module into a validated
  `GraphContract`. The module is symbolically traced (torch.fx), real tensor
  shapes are propagated (ShapeProp), and top-level structure is grouped into
  block-level regions (finding B6 - contiguous leaf modules merge; residual
  blocks stay whole). Functional ops (cat, interpolate, residual add) are
  attributed to the region that consumes their result, resolved to a fixpoint,
  so skip connections become real DAG edges with per-edge tensor specs instead
  of a fake linear chain. Spatial dims are recorded as dynamic per finding B4;
  dtype keys come from the SPM format registry; region supported paths are
  inferred only from an explicit operator allowlist (B2/B3) - containers are
  structure, not operators, and unknown ops stay native-only. Untraceable
  models raise a clear error instead of producing a guessed partition. The
  analysis executes the model exactly once, under no_grad, for inspection -
  it is not an inference API (honesty gate test).
- `realesrgan/exec/contracts.py`: `DependencyEdge` now carries the tensor
  `spec` it passes, and graph IO validation is per-edge - multi-input regions
  (residual concats, skip links) no longer trip the cross-product false
  positives; spec-less edges keep the single-input/single-output check.
- `test_exec_analysis.py`: 10 reference tests on a real tiny RRDBNet -
  block-level regions (stem/body/coda), skip-connection DAG edges, dynamic
  spatial dims, SPM registry dtype keys, AOT eligibility for allowlisted
  regions, native-only for unknown ops, determinism, untraceable-model error,
  and the inspection-only honesty gate.

---

## V1.4.1

**Added** - the Phase 1 execution contract for cooperative JIT/AOT execution (ROADMAP 18.11 gate 1):
- `realesrgan/exec/contracts.py`: the backend-neutral execution contract -
  `TensorSpec` (SPM dtype keys, rank, static/dynamic dims - dynamic dims are
  first-class per the measured edge-tile failure, finding B4), `RegionSpec`
  (block-level granularity per finding B6), `ExecutionPath` (native/jit/aot/
  fallback), `ExecutionDecision` (recorded path + reason - no silent
  substitution, 18.5), `DependencyEdge` and `GraphContract` (producer-consumer
  DAG with Kahn cycle detection, edge/IO dtype-and-shape compatibility checks,
  topological order), `ShapeDynamism`, and the six distinct `ExecutionErrorKind`
  classifications from 18.9. The contract layer validates and reports only:
  it imports no framework code and executes no operators (honesty gate test).
- `realesrgan/exec/__init__.py`: public exports.
- `test_exec_contracts.py`: 12 reference tests - valid-graph pass, cycle
  reporting, duplicate ids, dangling edges, incompatible edge dtypes, the
  static 138-vs-148 shape mismatch as a contract rejection, dynamic/static
  compatibility, decision reasonability, error-kind completeness, and the
  description-only honesty gate.

---

## V1.4.0

**Added** - the measured bottleneck analysis that seeds the V1.4.x JIT/AOT line (ROADMAP 18):
- `docs/BOTTLENECK-ANALYSIS.md`: an evidence-first analysis of where inference
  time actually goes, measured on a reproducible CPU workload (tiny RRDBNet,
  256x256, tile=128, torch 2.16.0+cpu, ONNX Runtime 1.32.0). Findings: the
  model forward is 98% of end-to-end time (torch.conv2d alone 83% of profiled
  time); the AOT path (ONNX Runtime, dynamic-shape) is the fastest warm path
  (1.44x vs eager) with a cheap cold start (0.44 s); the JIT path
  (torch.compile) gains 1.11x warm but pays a 44x cold-start penalty; a
  static-shape AOT artifact rejects edge tiles (148 vs 138), making
  dynamic-shape artifacts mandatory; intra-op threads already saturate the
  CPU, so coordinator parallelism must target multi-backend cooperation; and
  granularity has a real optimum (tile=128 beats tile=64 and whole-image).
  Each finding maps to a ROADMAP 18 design decision, and section 8 lays out
  the V1.4.1-V1.4.5+ increment plan aligned to the 18.11 acceptance-gate
  phases. No speedup is claimed beyond what was measured on this workload
  and hardware (ROADMAP 18.10/18.12).
- `test_bottleneck_analysis.py`: acceptance gates - sections present, the
  three measured paths recorded, the dynamic-shape failure documented, the
  honesty disclaimer enforced, and the B1-B6 mapping plus the phase plan
  complete.

---

## V1.3.36

**Added** - the reproducible Google Colab demo (ROADMAP 17):
- `colab/HG_ESR_NET_Demo.ipynb`: an end-to-end, user-configurable notebook
  covering 17.2-17.8 - inference-only runtime setup (no basicsr), checkpoint
  selection with SPM audit + `--model_info` inspection BEFORE inference,
  `--precision`/`--tile`-configurable inference, manifest-reconciled results
  preview and Drive export, bounded workspace cleanup, a troubleshooting
  table (OOM vs exit 137 vs interrupt vs unreadable input), and the 17.8
  acceptance-gate checklist mapping each gate to its 16.7 evidence source.
- The notebook drives the committed CLIs; it does not reimplement inference.
- `test_colab_notebook.py`: 5 gates - strict nbformat 4 JSON, 17.1-17.8
  section markers, code cells compile, committed-CLI usage, and a
  no-secrets check.
## V1.3.35

**Added** - the SPM efficiency technique catalog (ROADMAP 6):
- `realesrgan/spm/efficiency.py`: 21 techniques across 6.1-6.5 - sparsity
  (unstructured, structured, 2:4 hardware patterns, metadata/indexing
  overhead as a first-class caveat), pruning (magnitude, channel/block,
  Deep Compression, SparseGPT, Wanda, dense reconstruction), distillation
  (teacher/student, compact SR students, post-compression recovery),
  mixture-of-experts (structure, precision placement, serving overhead),
  and memory/communication (KV-cache precision, FlashAttention-style
  tiling, optimizer-state compression, gradient compression,
  bandwidth-aware loading).
- Honesty metadata per technique: `training_required` (never
  inference-ready when true) and `sr_relevance` (direct / indirect /
  catalog_only). Enforced rule: MoE entries are catalog-only because
  HG-ESR-NET models are dense.
- Sparsity entries record the gap between theoretical operation reduction
  and measured speedup instead of quoting one number.
- CLI: `python -m realesrgan.spm --efficiency`.
- 7 new tests.
## V1.3.34

**Added** - the format registry completes ROADMAP 4 coverage (33 -> 55 formats):
- ROADMAP 4.1: DLFloat (1S/6E/9M, no subnormals; the 31/32 bias discrepancy in
  secondary sources is recorded, not hidden), posit<16,2>/posit<32,2> with
  quire notes, takum-16 (CoNGA 2024), block floating point (BFP16), and
  Flexpoint as a new `shared_exponent` family.
- ROADMAP 4.2: fixed-point Q7.8/Q15.16/Q31.32 (new `fixed` family with an
  explicit `fraction_bits` field), dynamic fixed point (fraction width kept as
  side metadata), and uint3.
- ROADMAP 4.4: product/additive quantization, AQLM, QuIP/QuIP# (dialect
  linkage), QTIP, VPTQ, and the GGUF block quantization family (Q8_0, Q4_K,
  Q5_K, Q6_K) with block sizes, scale placement, and real bits-per-weight
  instead of bare bit labels.
- Resolver: every new key has a fallback chain; the shared-exponent family
  must record its scale and fixed formats validate their fraction width.
- 5 new tests; the SPM suite grows accordingly.

## V1.3.33

**Added** - the SPM hardware paradigm registry (ROADMAP 7):
- `realesrgan/spm/hardware.py`: 9 processing paradigms covering ROADMAP
  7.1-7.8 - digital matrix/dataflow (GPU Tensor Cores, TPU systolic),
  DSP/edge, FPGA, analog in-memory compute, SRAM-CIM/HBM-PIM,
  neuromorphic, photonic, and emerging number systems (posit, takum,
  LNS, RNS, stochastic computing, double-double).
- Backend honesty statuses on every paradigm: `available` (shipping
  adapter), `partial` (third-party runtime device layer only), `none`
  (cataloged, no path, none implied). Enforced rule: `research` maturity
  can never claim `available` - cataloging is not a backend claim.
- Analog IMC entries record the effective-precision caveats (ADC/DAC
  conversion, device variation, drift, endurance) instead of headline
  precision numbers.
- CLI: `python -m realesrgan.spm --hardware` prints the registry with
  validation problems and the backend-honesty grouping.
- 7 tests covering registry coherence, section coverage, honesty
  mapping, the research-never-claims-backends rule, and metadata
  validation.



## V1.3.32

**Added** - the SPM quantization method catalog (ROADMAP 5):
- `realesrgan/spm/methods.py`: 16 methods with targets, granularity,
  calibration/training requirements, and runtime overhead - PTQ (static/
  dynamic), weight-only/activation-only/weight-and-activation, QAT with
  the straight-through estimator and fake quantization, the outlier-aware
  family (LLM.int8, SmoothQuant, SpQR, Hadamard incoherence processing),
  GPTQ/AWQ weight-only error compensation, NF4/QLoRA low-bit fine-tuning,
  stochastic rounding, and delayed (amax-history) scaling.
- `recommend_methods(audit, resolution)`: honest inference-time advice.
  Only training-free methods are ever recommended, every entry carries a
  *why*, no-runtime stacks get deferred advice instead of invented
  answers, and the recommendation never quantizes anything (ROADMAP
  11.8) - producing a quantized checkpoint stays an explicit offline
  operation.
- `python -m realesrgan.spm --methods`: prints the full catalog as JSON;
  checkpoint audit reports now include `applicable_methods` per request.
- 9 new tests (59 SPM+CLI total): catalog coherence, ROADMAP 5 flagship
  presence with honest requirements, validation catches, per-storage
  recommendations, deferred no-torch advice, and a training-free
  guarantee across every storage/resolution pair.

---

## V1.3.31

**Added** - SPM-driven `--precision` on the inference CLI (ROADMAP 3.4,
3.7, and the 11.8 decide/execute split):
- `inference_realesrgan.py` gains `--precision <registry-key>` (all 33
  SPM keys offered dynamically). The request is resolved against the
  real machine before the model loads; the resolved engine ``half``
  flag is applied, and the log line names requested, effective,
  accumulation, execution path, and what the engine will execute.
- Honesty rules preserved end to end: a request whose effective
  precision is not fp16/fp32 (e.g. natively-supported bf16) still runs
  - as fp32 - with an explicit adapter-limitation warning; conversion
  and unavailable paths pass their warnings through; `--precision`
  overrides `--fp32` with a recorded notice; no-SPM environments fall
  back to the legacy fp16/fp32 switch with a warning.
- The run manifest records `precision` (engine-executed) plus a new
  `spm_precision` block (requested/effective/accumulation/execution
  path/warnings), so every run shows both the decision and the
  execution (ROADMAP 16 manifest discipline).
- 9 new tests (50 SPM+CLI total) with injectable fake capabilities:
  legacy behavior preservation, native/fallback/conversion/unavailable
  mappings, the adapter-limitation warning, unknown-key failure, and
  the no-SPM fallback.

---

## V1.3.30

**Added** - SPM checkpoint audit and conversion validation (ROADMAP 3.3,
3.6, and the checkpoint-validation bullet of 5):
- `realesrgan/spm/validation.py`: `audit_checkpoint()` inspects a state
  dict's storage dtypes without touching tensor data (per-registry-key
  counts, unknown-encoding capture, mixed-precision detection,
  bookkeeping dtypes excluded from the dominant-dtype vote);
  `validate_conversion()` validates the resolver's conversion story
  against what the checkpoint stores and issues honest verdicts - `ok`,
  `conversion_required`, or `lossy_quantization` (quantizing at load
  needs calibration data and is never done silently, ROADMAP 11.8);
  `audit_and_validate()` composes both with one resolution.
- `python -m realesrgan.spm <model.pth>`: checkpoint audit mode. Loads
  with `weights_only=True`, unwraps `state_dict`/`params_ema`/`params`
  containers, and reports the audit plus fp32/fp16 conversion validation
  against this machine's discovered capability. torch imports lazily;
  the no-argument report mode stays torch-free.
- 9 new tests (41 SPM total) with torch-free tensor stand-ins: dtype
  counting, mixed-precision flags, unknown-encoding capture, dominant
  dtype voting, all three conversion verdicts, and the no-torch
  informational path.

---

## V1.3.29

**Added** - SPM registry expansion (ROADMAP 4.2/4.3/4.4): the precision
registry grows from 25 to 33 formats, closing the explicitly listed gaps.
- Integers: `int16` (now also dtype-probed by capability discovery),
  `int7`, `int6`, `int5`, `int3` - the sub-byte family bridges through
  `int8` in the resolver with `int32` accumulation.
- Block-scaled: `mxfp6` (OCP MX, E3M2/E2M3 element layouts sharing one
  E8M0-scaled block format - the element encoding alone is not the
  format) and `mxint8` (int8 elements with E8M0 block scales every 32
  elements).
- Codebook: `nf4` opens the codebook family (4-bit NormalFloat,
  quantile-matched levels, weight-only) - the resolver labels it
  conversion-only, never native.
- `python -m realesrgan.spm` sample requests extended
  (mxfp6/int8/nf4), and 6 new tests cover the block-scale metadata,
  the codebook family, and the sub-byte fallback bridge (32 total).

Still open in ROADMAP 4: fixed-point Q formats, posit/takum/DLFloat
research number systems, and the wider codebook families (PQ/AQ,
AQLM/QuIP#/QTIP/VPTQ, GGUF K-quants) plus the 5 quantization *methods*
of ROADMAP 5.

---

## V1.3.28

**Added** - the SPM core (Supporting Precision Mechanism, ROADMAP 3.1/3.2/3.4/3.5):
- `realesrgan/spm/formats.py`: a 25-entry precision-format registry with exact
  encoding metadata (bits, exponent/mantissa widths, bias, signedness,
  finite-only flags, scale formats, standards, dialect lineage). IEEE
  binaries, NVIDIA TF32 (19-bit encoding in a 32-bit container), OCP FP8
  (E4M3/E5M2), the FNUZ dialects, FP6/FP4/FP3 minifloats, and the block-scaled
  MXFP4 vs NVFP4 identities kept distinct (block 32 vs 16, e8m0 vs fp8e4m3
  scale), plus the integer family. Import-light: no torch required.
- `realesrgan/spm/capability.py`: honest hardware/software stack discovery.
  Every dtype flag comes from a real `torch.zeros` probe on a real device
  handle (CPU/CUDA/ROCm/MPS/XPU); an unavailable accelerator is reported as
  absent, never assumed. torch/onnxruntime/jax are all optional and
  injectable, so the module imports cleanly in bare tooling and CI.
- `realesrgan/spm/resolver.py`: the precision resolver. It keeps requested,
  effective, and accumulation precision distinguishable, walks deterministic
  fallback chains (every non-terminal format has one), labels conversion-only
  formats honestly (never claimed native), records a reason for every
  decision and a warning for every silent-would-be conversion (checkpoint
  dtype mismatch, fp16-on-cpu kernel gaps, no-torch = NOT applied).
- `python -m realesrgan.spm`: a JSON capability/resolution report for the
  running stack (stack versions, devices, per-format resolutions for a sample
  request set) for manifests, CI, and debugging.
- 26 new tests (registry coherence and bit-layout sums, MXFP4 != NVFP4,
  FNUZ dialect identity, capability probing with fake torch stacks, resolver
  fallback/conversion/unavailable paths, chain coverage, JSON round-trip).

SPM decides, never executes (ROADMAP 11.8): it reports what the stack can
honor and why; execution wiring comes in the following increments.

---

## V1.3.27

**Added** - the PyAV transport is wired into the CLI (ROADMAP 15.3):
- `--av_transport {cv2,av,auto}` for --video. `av` preserves per-frame PTS
  (VFR sources keep their timing - the mux no longer invents constant
  timing), stream-copies audio and carries rotation; `cv2` stays the
  default CFR baseline; `auto` picks PyAV when importable. Missing PyAV
  with `av` explicitly requested fails fast with the install command;
  `--vfi` and `--video_mode pipelined` still run on the cv2 transport with
  honest warnings, and records always name the transport actually used.
- Video manifest records gain `transport`, `vfr_preserved` and
  `audio_copied`.
- test_video_cli_av.py: audio stream-copied through the real CLI, auto
  selection logging, the cv2 baseline's documented video-only output,
  the --vfi combination fallback, and a genuinely VFR clip proving
  per-frame PTS preservation end-to-end (12 checks).

**Changed** - docs/VIDEO-ENGINE.md, README, and the ROADMAP 15.11 status
no longer list CLI transport wiring as an open gap.

---

## V1.3.26

**Added** - ONNXRuntime hardening:
- Strict model contract: multi-input models, channels-LAST (NHWC) inputs,
  fixed batch != 1, and integer-I/O quantized exports are rejected with real
  diagnoses before any session is created; multi-output models load with a
  warning naming the ignored outputs; declared input dtypes are mapped
  explicitly (float32/float16/float64).
- Runtime control: --onnx_providers (unknown providers rejected with the
  available list instead of silent ORT demotion; CPU always kept as a
  fallback), --onnx_threads (intra_op_num_threads), --onnx_graph_opt
  (disable/basic/extended/all), and gpu_id -> provider device_id mapping.
- test_onnx_conformance.py: real-export contract rejection tests, provider/
  session-option checks, a dynamic INT8-quantized model running end-to-end
  through RealESRGANer, and real-model conformance - the official Ani4K v2
  .onnx export matches its own .pth checkpoint at PSNR 96.8 dB / SSIM 1.0000.
- docs/ONNX-SUPPORT.md gains the strict-model-contract and runtime-control
  sections; ROADMAP 17.3 status updated to match.

---

## V1.3.25

**Added** - full development slice of ROADMAP section 15 (native video):
- `realesrgan/video_av_transport.py` (15.3): optional PyAV transport -
  per-frame PTS carried through decode -> inference -> encode on a
  1/90000 time base, VFR delta patterns preserved (the mux no longer
  invents constant timing), packet-level audio stream copy with an aac
  re-encode fallback, rotation + color fields carried; honest dropped
  list reported per run. Library API; the CLI default stays the cv2 CFR
  path and --av-transport is not wired yet.
- `realesrgan/video_umrs.py` (15.7): stdlib-only UMRS core - byte-bounded
  channels with blocking put (backpressure), adaptive scheduler with
  rolling stage throughput and clamped prefetch sizing, cooperative
  cancellation with prompt wake, per-pool memory ledger with monotonic
  peaks, and a classified OOM retry guard whose adjustments are always
  logged.
- `realesrgan/video_vfi.py` (15.4): InterpolationEngine contract (V3
  start) with the deterministic LinearBlendVFI baseline, SceneCutDetector,
  and a lazy (frame, pts) stream with scene-cut midpoint replication;
  neural adapters (RIFE/FILM/AMT) remain future work behind the same
  interface - interpolation quality is unproven.
- `realesrgan/video_validation.py` (15.8): eight structured validators
  (container, frame count, timestamps incl. VFR-as-info and duplicate-PTS
  errors, duration tolerance, dimensions, chroma warning, aHash content
  ordering, A/V sync) behind validate_video(); wired into the CLI via
  --check-output (report, do not destroy).
- `realesrgan/video_metrics.py` + `scripts/video_benchmark.py` (15.9):
  PSNR with a finite cap, from-scratch global SSIM, and the
  temporal_stability / motion_intensity MAD pair; a selftest comparing
  three clearly-differentiated pipelines (baseline, VFI-then-SR,
  SR-then-VFI) with explicit no-LPIPS/VMAF/GT scope notes.
- CLI video mode: --video, --video_mode sequential|pipelined, --vfi
  FACTOR ((N-1)*FACTOR+1 semantics), --check-output; per-video records in
  --run_manifest and a separate video summary line. --video_mode
  pipelined dispatches to the real V2 engine.
- `process_video_pipelined()` (15.11 V2): the sequential stages on
  dedicated threads over bounded UMRS channels - adaptive window, memory
  ledger, OOM shrink-and-retry (never silent), cooperative cancellation,
  decode==infer==write reconciliation, pixel-identical to the sequential
  reference; stress-tested on 600 frames, window=1, 149 deterministic OOM
  recoveries, three cancel points, and negative checks proving the
  corruption checker flags injected loss/duplication.
- Notebook video section (upload/synthetic sample, CLI run, validation +
  preview, troubleshooting), `docs/VIDEO-ENGINE.md`, README video
  subsection, and a CI video-stack smoke step.

**Verified**
- Full-stack integration suite (validate_video + scene-integrity hash
  compare, the cv2-vs-av VFR contrast on the same clip, audio copy vs the
  documented no-audio info path); stress suite green x3 (no lost/
  duplicated/reordered frames in any run); every video suite green across
  repeated runs including a de-flaked cancellation test (synchronous
  in-wrapper cancel, not a wall-clock watchdog).

---

## V1.3.24

**Added**
- Native video engine V0/V1 baseline (`realesrgan/video_engine.py`, ROADMAP
  15.11): cv2 decode -> framewise image SR -> encode streamed on in-memory
  frames - bounded in-flight window, no per-frame image files, fps preserved,
  written-vs-read frame-count validation, and completed/partial/failed
  statuses with clean writer release on Ctrl+C. Honest gaps documented
  in-module: CFR-only (no timestamp side channel for VFR yet), container
  side data (audio/subtitles/rotation) dropped, no temporal consistency
  (V4+). `test_video_engine.py` covers an mp4v end-to-end run through the
  ONNX path, ffmpeg-generated h264 decode breadth, the no-codec failure
  path, an injected mid-stream interrupt, and a mid-stream model failure.
- `--run_manifest PATH` in `inference_realesrgan.py` (ROADMAP 16.5): a JSON
  run record written atomically after the batch - run-level reconciliation
  counts plus one record per input (status, classified reason, output path
  and dimensions, per-image seconds, EXIF flag); failures classified per
  16.4 (CUDA OOM / runtime error / not readable / save-validation failure).
  `test_run_manifest.py` drives the real CLI end-to-end. ROADMAP 15.11 and
  16.5 carry matching implementation-status notes.

---

## V1.3.23

**Added**
- ONNXRuntime inference path: checkpoints are detected by content (magic
  bytes), never by file name - a real `.onnx` file arriving under a `.pth`
  name no longer crashes `torch.load` with `invalid load key, '\x08'`.
  `RealESRGANer` routes `.onnx` models through an ONNXRuntime adapter that
  keeps the existing tiling, OOM retry and alpha handling; scale is inferred
  from the graph (or a probe run); frame-stacked video ONNX models (e.g.
  TSCUNet 15-ch = 5 stacked frames) are rejected with clear guidance;
  `--model_info` inspects ONNX sessions (needs the optional `onnxruntime`
  package).
- Transactional output writing (`realesrgan/io_safe.py`): every output and
  comparison image is written to a temp file, re-open-validated (decodes,
  geometry) and published with an atomic replace - a failed save never
  leaves a partial file under the final name.
- Workload preflight and stage telemetry (`realesrgan/telemetry.py`): an
  advisory `[preflight]` estimate per run (canvas and per-tile memory,
  warning above the 1 GiB CPU threshold) plus a final `[timing]` roll-up
  (load / infer / save wall-clock).
- New docs, tests and artifacts: `docs/VERIFIED-MODEL-URLS.md` (15-model
  verified URL manifest for batch `--dfl` runs; the one frame-stacked video
  model is documented as excluded), the `notebooks/HG-ESR-NET-Full-Demo.ipynb`
  Colab demo (all inference runs through the repo CLI), `test_onnx_path.py` /
  `test_io_safe.py` / `test_telemetry.py` / `tests/test_formats.py` (19-test
  pytest suite) / `test_onnx_fp16.py` (fp16 ONNX end-to-end: the probe picks
  the session's float16 dtype, the adapter serves fp32 and fp16 callers, and
  `half=True` is correctly ignored on the ONNX path; the ONNX smoke step
  joined the CI matrix), README + FAQ documentation of the ONNX path, and
  ROADMAP 17.3 / 17.7 status notes.

**Changed**
- `--model_url` / `--dfl` hardening: cache extensions are sniffed from the
  file's magic bytes, stale cache entries written under a wrong name are
  renamed on reuse, `.part` partial downloads are never served, and an HTTP
  404 fails with a `ModelURLError` carrying the release page link.

**Verified**
- The ONNX path end-to-end against a real 2x image ONNX export through the
  CLI (`--dfl` -> download -> ONNXRuntime -> saved output), plus
  `test_onnx_path.py` (synthetic export, format detection, video-model
  rejection).

---

## V1.3.22

**Added**
- New `Comparison/` demo set built on the maintainer's own original inputs
  (replacing the removed V1.3.15 set): 6 model candidates x 7 demo inputs,
  42 plain after-images at a 1600 px long edge, rendered with `-s 4 --fp32`
  on CPU. Includes two monster renders (Hall_TKJ 3048x4064 -> 12192x16256)
  for SwinIR 8x and ESRGAN 8x.

**Verified**
- CPU OOM behaviour characterized across tile sizes on a ~6 GB box: tile
  512 kills DAT/ESRGAN-8x/SwinIR in-kernel (no Python OOM handler can
  fire), tile 256 fits the 4x models, the 8x models need tile 64-128 plus
  `MALLOC_ARENA_MAX=1` for the 12 MP input; the out_dtype canvas
  prevention path from V1.3.16 held throughout (zero canvas-side OOMs).

---

## V1.3.21

**Removed**
- Cleared all demo media to make room for the maintainer's own original
  files: everything in `inputs/` is deleted (including `.gitkeep`, so the
  folder leaves the repo until the originals are uploaded), and the whole
  `Comparison/` tree (the old two-model result set plus the temporary
  `Comparison/_candidates/` 6-model review set) is deleted.
- README x3 updated: `inputs/` is described as the empty default input
  folder instead of shipping a demo set. ATTRIBUTIONS.md's demo-media
  section is kept as historical record (the three external demo images
  stay credited; `assets/showcase/` remains the maintainer's own).

---

## V1.3.20

**Changed**
- The `Tests` CI workflow now runs inside Debian containers, so the whole
  test environment (all five Python versions in the matrix) is pure Debian
  instead of the runner's Ubuntu userland. GitHub does not offer
  Debian-hosted runners, so the container is the supported way to get a
  Debian job environment; a small apt step (git, ca-certificates,
  libsqlite3) prepares the bare container before checkout. Python 3.11-3.14
  run on `debian:trixie` (the setup-python CPython 3.14 build needs GLIBC
  2.38+, which bookworm cannot provide); Python 3.10 also stays on Debian
  via an `uv`-installed interpreter, because setup-python publishes no
  CPython 3.10 build for any Debian release (3.10 is EOL). Security
  workflows (Bandit, CodeQL, OSV-Scanner, Scorecard) stay on the plain
  runner because several of them are Docker-based and cannot run nested
  inside a container.

**Verification**
- `actionlint` passes on the updated workflow.

---

## V1.3.19

**Changed**
- `Comparison/` now holds plain upscaled results ("after" images) instead
  of side-by-side before/after composites - one clean, editable PNG per
  demo input per model, named after the input (`<input-stem>.png`),
  downscaled to a 1600 px long edge as before. The `--compare` command
  itself is untouched; only the committed demo set changed. To compare,
  open the matching file from `inputs/` next to it.
- Both model sets re-rendered from scratch (RealPLSKR 4x and BoyMeBob 8x,
  all 7 demo inputs, `--fp32 --tile 128` on CPU); `Comparison/README.md`
  updated to match.
- New attribution: the three demo inputs that are not the maintainer's own
  work (OC Furry Dragon via Furbooru, Gintan city photo via @FurryGintan,
  FurMony lineup via @furmony) are now credited in ATTRIBUTIONS.md's new
  "Demo images & derived media" section; all other demo/showcase/Comparison
  media is the maintainer's own.

---

## V1.3.18

**Changed**
- Refined V1.3.17's opt-in into true universal-loader semantics:
  `spandrel_extra_arches` stays out of the default requirements (it is
  still never installed for you), but when the user installs it, the
  universal loader registers its architectures **automatically** - no
  per-run flag needed. The loader simply uses whatever the environment
  provides.
- `use_extra_arches` (`load_sr_model` / `RealESRGANer` /
  `spandrel_arch_names`) is now tri-state: `None` (default) =
  auto-detect, `False` = guarantee the non-commercial / restrictively
  licensed architectures never load this run (commercial hosting;
  `cog_predict.py` passes this explicitly), `True` = like auto but warns
  when the package is missing.
- CLI: `--extra_arches` replaced by `--no_extra_arches` - the only flag
  still needed is the one that excludes the restrictive architectures.
- Missing-package case logs a one-time debug line instead of a warning
  (nothing was requested); docs updated (README ×3, ATTRIBUTIONS.md).

**Verification**
- 3.14 (package installed): default run reports 52 architectures, no flag.
- 3.10 (package absent): default run reports 42 architectures, silent.
- `--no_extra_arches` on 3.14: restrictive architectures stay out.

---

## V1.3.17

**Changed**
- `spandrel_extra_arches` is no longer a default dependency and can no
  longer activate implicitly: it was removed from `requirements.txt` (it
  stays available via `pip install .[extra-arches]`) and the universal
  loader now requires an explicit `--extra_arches` (CLI) /
  `use_extra_arches=True` (`load_sr_model` / `RealESRGANer` / `spandrel_arch_names`)
  request per run to install its non-commercial / restrictively licensed
  architectures. `--list_archs`, `--model_info` and the normal inference
  path all honor the flag.
- Dev tests opt in explicitly (`use_extra_arches=True`); every architecture
  they check lives in spandrel's main registry, so CI stays green without
  the optional package.

## V1.3.16

**Changed**
- CPU OOM recovery: the output finalization inside `RealESRGANer.enhance()`
  now runs one row-strip at a time and `denormalize_from_unit_float()` scales
  in float32 whenever the range is exactly representable (float64 only for
  32-bit integer scales), removing the several-gigabyte float64 full-output
  copies that previously got large 8x jobs killed by the OS on constrained
  CPU machines. Tiled inference pastes each upscaled tile straight into the
  final `out_dtype` canvas instead of accumulating a float32 tensor canvas,
  so peak memory is now one output-sized canvas plus per-tile temporaries.
- Tiled and non-tiled runs are pixel-identical (verified bit-exact against
  real checkpoints); a warning now fires when a no-tile CPU run would
  allocate a >1 GB canvas, pointing at `--tile`.
- Proof on a 5-core / ~6 GB constrained CPU box: every demo input now
  completes with the 8x model at `--tile 128`, including the largest
  (1154x1539 in, 9232x12312 out, ~113 MP) that was previously OS-killed;
  the remaining ceiling is the per-tile forward pass itself, so high-scale
  models want a smaller `--tile` there. `Comparison/8x-BoyMeBob-Redux/`
  now covers all 7 inputs.
- `test_image_modes.py` check 9 covers all of the above with a stub model
  (no checkpoint needed).

## V1.3.15

**Added**
- `Comparison/`: before/after images of the demo set generated with
  `--compare` from two OpenModelDB models - `4x-PurePhoto-RealPLSKR` (all 7
  inputs) and `8x-BoyMeBob-Redux` (the two inputs whose 8x output fits in
  constrained CPU memory, ~12 MP; the larger ones need more RAM or a GPU).
  Files are downscaled to a 1600 px long edge to keep the repo light;
  `Comparison/README.md` documents the layout and the regeneration command.

## V1.3.14

**Added**
- `--model_info MODEL`: inspects a checkpoint through the universal loader
  and exits - prints backend, auto-detected architecture, upsampling scale
  and parameter count without running inference. Accepts a local path or a
  direct checkpoint URL (cached like `--model_url`); asserted in every CI
  matrix job.
- The Replicate demo (`cog.yaml` + `cog_predict.py`) now runs **HG-ESR-NET**
  instead of the upstream Real-ESRGAN stack it was still carrying: the
  environment is Python 3.11 with torch 2.1, spandrel 0.4.2 and safetensors
  (no basicsr, no gfpgan - both were already dropped from the package), and
  the predictor takes any direct checkpoint URL with the architecture
  auto-detected, applying the same image reading (CMYK/TGA correction), EXIF
  orientation and save fallback as the CLI. Verified end-to-end on CPU with
  a stub `cog` module (the real package is install-only via its own binary).
- READMEs (EN/ID/CN) gained a short `Replicate / cog` subsection.

## V1.3.13

**Added**
- `--compare`: saves a side-by-side before/after image
  (`<name>_compare.png`) for every input - the original is resized to the
  upscaled height (aspect preserved), alpha is composited over white,
  everything is converted to 8-bit BGR, and a white separator column
  splits the two sides for zoom-in comparisons. The README now ships a
  Showcase section (EN/ID/CN) with two examples generated by it.
- `--jpg_quality` / `--webp_quality`: forwarded to both the OpenCV and
  Pillow writers for JPEG/WebP outputs (WebP above 100 means lossless;
  omitting the flags keeps each writer's default).
- `--face_enhance` (GFPGAN) now works with the wide-dtype loader: inputs
  are converted to 8-bit BGR before GFPGANer sees them (16-bit/float
  rescaled through the shared normalization helpers, LA/RGBA alpha
  composited over white) instead of being passed through raw, which
  crashed or overflowed facexlib's 8-bit code paths.
- `test_image_modes.py` gained check 8 covering all of the above, and the
  CI smoke test now also runs `--compare` and asserts the comparison
  image.

## V1.3.12

**Added**
- File formats OpenCV ships no codec for now load through a Pillow fallback
  (`_read_image_pillow()` in `inference_realesrgan.py`). TGA is the proven
  case: in these builds `cv2.imread` returns None and `cv2.imwrite` raises,
  so a TGA input used to be skipped entirely and a TGA output crashed.
  Palette, bilevel and CMYK images are flattened the same way the cv2 path
  does, and 3/4-channel data is reordered into the BGR/BGRA layout the
  pipeline uses, so colors survive the round trip. EXR stays unsupported
  (no codec on either side without an extra dependency) and is skipped
  with a clear message.
- Verified file formats: multi-page TIFF (first page), 16-bit RGB PNG,
  16-bit RGBA TIFF, Radiance HDR, WebP with alpha and the remaining Pillow
  color modes (YCbCr, LAB, PA, 32-bit signed gray) all load correctly;
  HSV is not storable in any image file, so it has no reader path.

**Fixed**
- Radiance HDR (.hdr) no longer comes out nearly black for dim scenes:
  the float branch of `normalize_to_unit_float()` had a 0-65535 convention
  tier that scaled physical luminance values (e.g. max 492) down by 65535
  before the model ever saw them. Floats above 255 are now normalized by
  their own maximum, which keeps bright-enough model input; the 0-1 and
  0-255 conventions keep their tiers.
- `_save_image()` no longer crashes on extensions OpenCV has no writer
  for - `cv2.imwrite` raises there instead of returning False, so the
  call is guarded and the Pillow fallback handles the save.
- `test_image_modes.py` gained checks 6-7 covering all of the above; they
  run in every CI matrix job (Python 3.10-3.14).

## V1.3.11

**Added**
- Wide bit-depth support in `RealESRGANer.enhance()`: dtype-based
  normalization replaces the old `np.max(img) > 256` heuristic. Unsigned
  integers (8/16/32-bit and wider), non-negative signed integers, and floats
  (16/32/64-bit) are all normalized by their true scale and the output is
  cast back to the input dtype. Two real bugs this fixes: 16-bit images whose
  samples never exceed 256 were misread as 8-bit (half brightness), and float
  images in the standard [0, 1] convention were divided by 255 (nearly-black
  output). On the upper end, 32/64-bit outputs no longer crash the final
  `--outscale` resize (`safe_resize()` upcasts dtypes OpenCV cannot resize,
  e.g. uint32/float64) and no longer fail silently on save (`_save_image()`
  falls back to Pillow when `cv2.imwrite` returns False).
- CMYK input support in `inference_realesrgan.py`: cv2 decodes CMYK files as
  raw 4-channel data without converting, producing inverted/swapped colors;
  CMYK files are now converted to RGB via Pillow before upscaling. Palette
  (with transparency), grayscale+alpha (LA), bilevel (1-bit), 16-bit gray and
  float files were verified to decode correctly through cv2 and keep that
  path. Note: 128/256-bit images do not exist in any image format, so the
  supported set above is the complete one.
- `test_image_modes.py` (model-free unit checks for all of the above) runs in
  every CI matrix job (Python 3.10-3.14).

## V1.3.10

**Fixed**
- EXIF Orientation is now applied before upscaling. `cv2.imread` returns raw
  pixel order and ignores the tag, so phone photos shot in portrait
  (Orientation=6/8) were upscaled and saved sideways. The new
  `_apply_exif_orientation()` helper in `inference_realesrgan.py` rotates the
  numpy array into display orientation for all 8 EXIF values (verified
  pixel-identical against `PIL.ImageOps.exif_transpose`), while keeping the
  cv2-decoded pixels (16-bit depth and channel order unchanged).

**Changed**
- The CI smoke test now feeds an EXIF-Orientation-6 input and asserts the
  output is portrait (512x768), so the fix is proven in every matrix job
  (Python 3.10-3.14).

---

## V1.3.9

**Changed**
- Replaced the 9 bundled Real-ESRGAN demo images in `inputs/` with a new
  demo set of 7 photos: furry art (3D_Furry, OC_Dragon, FurMony_Character_List),
  a fursuit shot (Gintan_Standing_In_The_Middle_Of_The_City), a school
  hallway (Hall_TKJ), and portraits (Human_In_Photo_Effect plus a B&W
  variant). All verified loadable - grayscale and RGBA inputs are handled
  natively by the inference pipeline (alpha channel is upscaled alongside
  the image).
- READMEs (EN/ID/CN) describe the new demo set, and the example command in
  `cog_predict.py` no longer references a removed demo file.

---

## V1.3.8

**Added**
- The spandrel architecture registry is now fully exposed and verified instead
  of being described by a hardcoded "25+" claim:
  - `realesrgan/universal_loader.py` gains `spandrel_arch_names()`, returning
    the sorted names of every architecture registered with spandrel (42 with
    spandrel alone, 52 when the optional `spandrel_extra_arches` package is
    installed), plus a reusable `_ensure_spandrel_extras()` helper that
    replaced the install-once block previously inlined in `load_sr_model()`.
  - `python inference_realesrgan.py --list_archs` now prints the complete
    spandrel list first (with the count, or a clear message when spandrel is
    not installed), followed by the archs2/ fallback registry.
- `test_spandrel_archs.py` proves the claim end-to-end: it checks the exposed
  registry size and a required subset of well-known architectures, then
  round-trips 17 default-constructible spandrel architectures (OmniSR, DITN,
  CRAFT, Swift-SRGAN, DCTLSA, MixDehazeNet, ATD, DAT, MoSR, PLKSR, GRL,
  RetinexFormer, ESRGAN, RGT, DRCT, FDAT, SeemoRe) through the production
  `load_sr_model()` path - build, save, reload, compare outputs (state_dict
  equality for GRL, which re-generates non-persistent random hash tables on
  construction). Verified passing on Python 3.10 and 3.14.
- `.github/workflows/tests.yml` runs `test_spandrel_archs.py` in every matrix
  job (Python 3.10-3.14), so the architecture-support claim stays continuously
  verified on CI.

**Changed**
- READMEs (EN/ID/CN) now state the accurate support count (42/52) and point
  to `--list_archs` as the always-current full list instead of a static
  "25+" claim and an external link.

---

## V1.3.7

**Added**
- A Python 3.10-3.14 test matrix (`.github/workflows/tests.yml`) that runs on
  every push to / pull request against `main` (and on demand via
  `workflow_dispatch`), keeping the cross-version support claim continuously
  verified instead of relying on one-off manual checks:
  - Installs CPU-only torch/torchvision wheels for speed, then the remaining
    `requirements.txt`.
  - Downloads one real OpenModelDB checkpoint - **8x-BoyMeBob-Redux** (an 8x
    ESRGAN+ model by Joey, 64nf/23nb) - via the new dependency-free
    `scripts/fetch_test_model.py`, which resolves the pCloud share link and
    verifies the file's SHA-256 against OpenModelDB's published metadata; the
    model is cached between runs and never committed (CC-BY-NC-SA-4.0, not
    redistributable).
  - Runs `test_universal_loader.py` (environment + archs2 registry), the same
    script against the real model (auto-detect + build + dummy forward), and
    one end-to-end `inference_realesrgan.py` run (fp32, isolated `ci-smoke/`
    directories so the repo's bundled demo images in `inputs/` are untouched)
    over a generated 64x96 input, asserting the upscaled output PNG exists.
- Ignore `weights/`, `results/`, and `ci-smoke/` in `.gitignore` so test
  artifacts can never be committed by accident.

**Fixed**
- `setup.py`: `get_version()` executed the generated `realesrgan/version.py`
  with no explicit namespace and read the result back from `locals()` -
  relying on CPython's undocumented exec-into-frame-locals behavior, which
  PEP 667 removed in Python 3.13. Every `pip install` of the package
  therefore failed on Python 3.13 and 3.14 with `KeyError: '__version__'`
  (caught by the first run of the new test matrix; Python <= 3.12 was
  unaffected). The exec now targets an explicit dict, and installs work
  across the full 3.10-3.14 range.

---

## V1.3.6

**Fixed**
- Commit attribution: the V1.3.4 commit was authored with the default agent
  identity `Vibe Code <vibe@users.noreply.github.com>`, which GitHub resolves
  to the unrelated personal account with username `vibe` - making a stranger
  appear in the repository's contributor list. That commit is
  machine-generated agent work co-credited to Hanzet22; the `vibe` account
  holder has no involvement in and no access to this project.
  - Added a root `.mailmap` mapping that identity to the correct agent
    identity (`Vibe Nuage Agent <vibe@mistral.ai>`), so `git log`,
    `git shortlog`, and `git blame` display it correctly.
  - Added a commit-authorship note to `ATTRIBUTIONS.md` explaining the
    coincidence. GitHub's web UI attribution derives from the raw commit
    email and would only change via a history rewrite of `main`, which is
    deliberately not done for a cosmetic issue.

---

## V1.3.5

**Changed**
- Widened the supported Python range from 3.11–3.13 to **3.10–3.14**:
  - `setup.py`: classifiers now list 3.10 / 3.11 / 3.12 / 3.13 / 3.14, and
    `python_requires` is `>=3.10,<3.15`.
  - `requirements.txt` torch comment updated: Python 3.14 wheels (cp314)
    ship with torch 2.9.0+ (which is also the first torch release requiring
    Python >= 3.10, so the `torch>=2.2.0` floor kept working for 3.10–3.13
    and pip resolves a cp314 build automatically on 3.14; the floor was
    later raised to `torch>=2.4.0` when the V1.3 dependency refresh below
    was merged into this line).
  - README badges and dependency sections updated (EN / ID / CN).
- No source changes were needed: the codebase uses no syntax newer than
  Python 3.10 (no `tomllib`, no PEP 701 f-string nesting, no `match`, and
  the PEP 604 unions it uses are runtime-valid on 3.10).

---

## V1.3.4

**Added**
- Fifteen more model types in the `archs2/` fallback registry (all absent from
  spandrel 0.4.2), each transcribed from a permissively-licensed
  implementation with identical parameter names so released checkpoints load
  with strict key matching:
  - **SRCNN** (ECCV 2014) and **ESPCN** (CVPR 2016), from the
    Lornatang/SRCNN-PyTorch and Lornatang/ESPCN-PyTorch implementations
    (Apache-2.0; the original repos are unlicensed).
  - **FSRCNN** (ECCV 2016), from Lornatang/FSRCNN-PyTorch (Apache-2.0). The
    deconvolution stride (scale) is not recoverable from a checkpoint and
    defaults to 4.
  - **VDSR** (CVPR 2016), **RDN** (CVPR 2018), and **DDBPN** (CVPR 2018),
    from the official sanghyun-son/EDSR-PyTorch model files (MIT).
  - **DRRN** (CVPR 2017), from jt827859032/DRRN-pytorch (MIT).
  - **LapSRN** (CVPR 2017), from Lornatang/LapSRN-PyTorch (Apache-2.0, copy
    of the MIT original); returns the highest-resolution pyramid output and
    infers x2/x4/x8 from the number of levels present.
  - **ECBSR** (ACM MM 2021), from the official xindongzhang/ECBSR
    (Apache-2.0); eval-mode inference uses the official branch
    re-parameterization.
  - **SRFBN** (CVPR 2019), from the official Paper99/SRFBN_CVPR19 (MIT); the
    official `.cuda()` hardcode is replaced with device-aware allocation and
    only the final feedback step is returned.
  - **MetaSR** (CVPR 2019), from Lornatang/MetaSR-PyTorch (Apache-2.0);
    builds the weight-prediction pos_matrix internally (default x4, integer
    magnifications).
  - **RFDN** (ECCV 2020 Workshops), from the official njulj/RFDN (MIT).
  - **IMDN** (ACM MM 2019), from the official author's ofsoundof/IMDN (MIT;
    the better-known Zheng222 mirror is unlicensed).
  - **WDSR** (ECCV 2018), from ychfan/wdsr (MIT); `weight_norm` is re-applied
    at build time so the weight_g/weight_v decomposition loads strictly.
  - **DRLN** (2019), from the official saeed-anwar/DRLN (MIT), reusing the
    identical CARN helper blocks.
- All fifteen auto-detect from state_dict signatures (each name also works as
  a manual `--arch` override), are listed by `--list_archs`, and are credited
  with their license in `ATTRIBUTIONS.md`.
- Full cross-detection coverage: every new arch scores 1.0 on its own
  synthetic checkpoints and 0.0 on all other registered archs, including
  `params_ema`-wrapped and `module.`-prefixed variants.

**Deliberately excluded** (still unlicensed upstream): MemNet, the
Zheng222/IMDN mirror, yjn870/FSRCNN-pytorch, leftthomas/ESPCN,
JiahuiYu/wdsr_ntire2018, A2N, SAFMN.

---

## V1.3.3

**Added**
- Two more model types in the `archs2/` fallback registry (both absent from
  spandrel), transcribed from the official sanghyun-son/EDSR-PyTorch
  implementation (MIT) with identical parameter names:
  - **EDSR** (Enhanced Deep Residual Network, CVPRW 2017): single-scale
    x2/x3/x4/x8, including the EDSR-baseline releases and community variants -
    feature width, block count, and scale are auto-inferred from the
    checkpoint.
  - **MDSR** (Multi-scale Deep Super-Resolution, CVPRW 2017): one checkpoint
    carries all trained scales (standard releases: x2/x3/x4), selected at run
    time via `set_scale(index)`; the scale list is inferred from the
    checkpoint.
- Both auto-detect from state_dict signatures (`--arch edsr` / `--arch mdsr`
  also work as manual overrides), are listed by `--list_archs`, and are
  credited with their license in the "Fallback architectures implemented in
  this fork" section of `ATTRIBUTIONS.md`.

---

## V1.3.2

**Added**
- Two new model types in the `archs2/` fallback registry, so their
  checkpoints load even without spandrel installed:
  - **CARN** (Cascading Residual Network, ECCV 2018 - official
    nmhkahn/CARN-pytorch, MIT): x2/x3/x4/x8 single-scale, the CARN-M
    grouped-convolution variant, and the official multi-scale model.
  - **MSRN** (Multi-scale Residual Network, ECCV 2018 - official
    MIVRC/MSRN-PyTorch, MIT): x2/x3/x4 with feature width and block count
    auto-inferred from the checkpoint.
- Both are transcribed from the official implementations with identical
  parameter names, auto-detected from checkpoint state_dict signatures, and
  listed by `--list_archs` (`--arch carn` / `--arch msrn` also work as
  manual overrides).
- `ATTRIBUTIONS.md` now credits both architectures with their licenses in a
  dedicated "Fallback architectures implemented in this fork" section.

---

## V1.3.1

**Added**
- `--dfl` short alias for `--model_url` (*download from link*) - one short
  flag to hand the engine any model link.
- Share-link conversion is no longer Google Drive only. `--model_url`/`--dfl`
  now also auto-converts HuggingFace blob pages (`/blob/` -> `/resolve/`),
  CivitAI model pages (`civitai.com/models/<id>` -> the API download
  endpoint, honoring `?modelVersionId=`), GitHub/GitLab blob pages ->
  raw URLs, OneDrive / SharePoint / 1drv.ms share links (via the OneDrive
  shares API), and MediaFire file pages (the direct downloadNNN.mediafire.com
  link is scraped from the share page - strictly restricted to *.mediafire.com
  hosts, and deleted/captcha-gated files fail with a clear error). Direct
  links (GitHub releases, HuggingFace `resolve/`, any `https://...` file)
  continue to pass through unchanged.

**Security**
- `inference_realesrgan_video.py`: replaced `eval()` on the video's
  `avg_frame_rate` metadata with a safe fraction parser. A crafted video
  file could carry arbitrary Python in that metadata field, and `eval()`
  executed it (arbitrary code execution from an input file).
- `inference_realesrgan_video.py`: removed all `shell=True` / `os.system`
  ffmpeg invocations (sub-video splitting, frame extraction, .flv
  conversion). Filenames are user-controlled input and were previously
  re-parsed by a shell - a filename containing shell metacharacters could
  execute arbitrary commands. All ffmpeg calls are now list-form
  `subprocess.call` with no shell involved.
- `inference_realesrgan_video.py`: no longer runs `pip install` as an import
  side-effect when `ffmpeg-python` is missing - it raises a clear error
  instead (auto-installing packages on import is a supply-chain risk and
  breaks in sandboxes/offline environments).
- `model_url.py`: cache filenames are now the deterministic URL hash for
  ALL downloads, not just Google Drive. Previously, two different URLs
  sharing a basename (e.g. Drive serves every file as `download`, or
  `.../get?id=1` vs `.../get?id=2`) collided in `weights/from_url/` and the
  loader silently served the WRONG cached model. Extensions are now inferred
  from the file's magic bytes (ONNX / safetensors / torch) instead of the
  URL, so `.safetensors` downloads are no longer misnamed `.pth`.
- `SECURITY.md`: replaced the upstream template with the project's actual
  policy (supported versions, private vulnerability reporting, and an honest
  list of security-relevant behaviors: untrusted checkpoints, URL downloads,
  no telemetry).

**Fixed**
- `inference_realesrgan_video.py` no longer imports `basicsr` - it uses the
  universal loader like the image pipeline, matching the documented V1.2
  behavior (basicsr is an optional `train` extra, not an inference
  dependency). The video script was broken on a plain inference install.
- `inference_realesrgan_video.py`: `torch.cuda.synchronize()` is guarded so
  CPU-only runs do not crash; truncated ffmpeg frame reads now fail with a
  clear error instead of a confusing reshape error; GFPGAN import failure
  reports install instructions; unknown `--model_name` fails with a clear
  message instead of an `UnboundLocalError`.
- `inference_realesrgan_video.py`: multi-GPU worker count is clamped to at
  least 1 - on CPU-only machines `num_gpus * num_process_per_gpu` was 0 and
  `multiprocessing.Pool(0)` crashed video inference entirely (found by an
  end-to-end CPU test run). Sub-video splitting also no longer passes
  `-to` timestamps at/before `-ss` when a video is shorter than the worker
  count (ffmpeg rejected the command).
- `cog_predict.py`: unknown version raises a clear error (previously
  `AttributeError` on an unset upsampler), and a failed prediction no longer
  raises `UnboundLocalError` on the return path.
- `realesrgan/utils.py`: `model_path` given as an `http://` URL is now
  downloaded too (previously only `https://` was recognized and an http URL
  was treated as a local file path).
## V1.3

**Fixed**
- `gpu_id=0` (the first GPU) was silently ignored because of a truthiness
  check in `RealESRGANer.__init__` - multi-GPU users selecting GPU 0 got the
  default device instead. The check now uses `gpu_id is not None`.
- The universal-loader dni path (two-checkpoint weight interpolation, e.g.
  `realesr-general-x4v3` + its WDN variant) loaded the second checkpoint
  twice - the first load was built and immediately discarded, doubling load
  time and peak memory for large models. It now loads the second checkpoint
  exactly once, and fails with a clear error message when the two
  checkpoints do not share identical state_dict keys/shapes instead of
  crashing with a bare `KeyError`.
- `dni()` now uses `weights_only=True` first (with a loud fallback warning),
  consistent with the rest of the loader - untrusted checkpoints are no
  longer fully unpickled by default on the legacy explicit-arch path.
- `--face_enhance` without `gfpgan` installed now exits with a clear,
  actionable message instead of a raw `ModuleNotFoundError` traceback.

**Changed**
- `torch>=2.4.0` / `torchvision>=0.19.0` minimums - first releases with
  NumPy 2.x wheel support, so a fresh install can no longer mix a NumPy 2.x
  wheel with a torch build compiled against NumPy 1.x.
- `spandrel>=0.4.2`, `safetensors>=0.4.5` minimums refreshed to current
  stable releases.

---

## V1.2

**Added**
- RealCUGAN 3x and 4x support in the `archs2/` fallback registry (previously
  only 2x was implemented; 3x/4x now transcribed from the official
  bilibili/ailab source).
- `--model_url` - download a model directly from a link instead of requiring
  a local file first. Automatically converts Google Drive share links to
  direct-download links. Downloads are cached under `weights/from_url/`.
- `--log_level` and `--verbose` - structured logging with configurable
  verbosity (debug/info/warning/error), replacing scattered bare `print()`
  calls with consistent, timestamped, filterable log output.
- Automatic OOM recovery during tile processing: a tile that runs out of
  VRAM is now automatically retried at a reduced sub-tile size (split into
  quadrants, recursively) instead of the run silently continuing with
  corrupted output or crashing on an unrelated error.
- `torch.cuda.empty_cache()` called automatically between images in a batch
  run, reducing memory fragmentation across a long run.
- Official Python 3.13 support (`setup.py` classifiers and
  `python_requires` updated; verified against real Colab runs on 3.13).
- Run summary at the end of a batch (`N succeeded, N skipped, N failed`).

**Fixed**
- `spandrel_extra_arches` was never actually being activated - the
  integration called a non-existent API (`EXTRA_REGISTRY` /
  `MAIN_REGISTRY.add`) instead of the real one (`spandrel_extra_arches.install()`).
  Architectures under restrictive/non-commercial licenses are now properly
  available when that package is installed.
- `tile_process()`'s OOM handling previously just `print()`-ed the error and
  continued execution with no `output_tile` assigned - a silent failure mode
  that could crash on an unrelated `UnboundLocalError` or corrupt output with
  a stale tile from the previous iteration. Now raises a clear, actionable
  error after automatic retry is exhausted.

---

## V1.1

**Added**
- Confirmed and documented Spandrel's much broader architecture coverage
  than initially scoped (GRL, DITN, SeemoRe, MoSR, MoESR, DCTLSA, RCAN, and
  more all covered automatically, alongside categories like face
  restoration, inpainting, denoising, dejpeg, colorization, dehazing, and
  low-light enhancement).

**Fixed**
- `inference_realesrgan.py` crashed with `AttributeError: 'NoneType' object
  has no attribute 'shape'` when a non-image file (e.g. a video) was present
  in the input folder, since `cv2.imread()` silently returns `None` instead
  of raising. Now skipped with a clear warning instead of crashing the
  whole batch.
- Removed stray `.pyc` / `__pycache__` files that had been accidentally
  bundled into release zips; confirmed `.gitignore` covers them and fixed
  it to stop ignoring `version.py` (which this project intentionally commits
  so `import realesrgan` works without a build step first).

---

## V1.0

**Initial release** - forked from
[xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and rebuilt
around universal architecture support.

**Added**
- `realesrgan/universal_loader.py` - hybrid model loader: tries
  [Spandrel](https://github.com/chaiNNer-org/spandrel) first (25+
  architectures with automatic hyperparameter inference from the raw
  state_dict), falls back to a hand-written `archs2/` registry (RRDBNet,
  SRVGGCompact, RealCUGAN 2x) for anything Spandrel doesn't recognize, and a
  separate ONNXRuntime path for `.onnx` checkpoints.
- `--model_path` and `--arch` CLI flags - load any local checkpoint
  (`.pth` / `.ckpt` / `.pt` / `.safetensors`) with architecture
  auto-detected, with an optional manual override.
- `--list_archs` - list architectures known to the `archs2/` fallback.
- `test_universal_loader.py` - environment + model-loading sanity check
  script (import check, registry check, CUDA check, optional real-model
  load-and-forward-pass test).
- Python 3.11/3.12 support - `requirements.txt` and `setup.py` updated;
  `basicsr` made an optional `train` extra instead of a hard dependency
  (it's only needed for the original training pipeline, not inference).
- `ATTRIBUTIONS.md`, updated `CODE_OF_CONDUCT.md` and `LICENSE` (BSD-3-Clause,
  dual copyright) for the HG-ESR-NET fork.

**Verified**
- End-to-end tested on Google Colab (Tesla T4) across three architecture
  tiers: SRVGGCompact (lightweight), RRDBNet (medium), and HAT-L (heavy
  transformer-based) - all loading and running successfully via Spandrel
  with no manual architecture code required.
