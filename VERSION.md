# Version History

This file tracks what changed between versions of **HG-ESR-NET**, so future
updates (V1.3, V2, etc) have a clear record of what came before and why.

Format: newest first. Each entry lists what changed, not implementation
detail - see git commit history / `ATTRIBUTIONS.md` for the technical and
attribution specifics.

---

## V1.3.29

**Added** - the 12-agent technology wave: section 8.1 completion, neural VFI
breadth, and the multi-backend model-loading story (ROADMAP 3/8/15/17):

- Section 8.1.3 in jax_math.py: morphology() (cv2 elliptical kernels),
  denoise() (cv2 NLM as the validated library path; BM3D deliberately absent
  and method=bm3d raises rather than substituting), unsharp() (amount-clamped),
  registered as FILTER_OPS with per-bullet evidence (NLM PSNR 17.8 -> 25.6 dB
  measured). test_jax_math_filters.py (22 checks).
- Section 8.1.4 resolver: realesrgan/filter_resolver.py - the auditable
  R1-R10 rule policy (nearest identity passthrough, exact box <= 3x, triangle
  for noisy/>4x decimation, catmullrom sharpen-down, lanczos3 catch-alls,
  mandatory antialias on decimation, gaussian never) with explain() audit
  trails. Library API; continuous-mask blending recorded as future work.
  test_filter_resolver.py (32 checks).
- FilmOnnxVFI (video_vfi.py): the second neural InterpolationEngine - the
  Apache-2.0 FILM ONNX conversion (time/x0/x1 NHWC, 27 outputs, fused result
  'image'), SYMMETRIC padding to the probe-derived crash boundary. CLI
  --vfi_engine film. test_video_vfi_film.py (14 checks on real weights);
  docs/research/FILM-ADAPTER.md (verified primary + rejected candidates).
- Benchmark neural rows: --vfi_engine/--vfi_model/--vfi_factor add rows (d)/(e)
  to the selftest A/B; RIFE vs blend measured on real weights - the contract
  holds for any engine, quality is the model's own and is NOT ranked.
  test_video_benchmark_vfi.py (7 checks).
- Evidence records: docs/research/VFI-QUALITY-EVIDENCE.md (measured selftest
  runs on two synthetic scenes + a segmented MSD diagnostic - the controlled
  flash localizes exactly and cut protection proves engine-independent) and
  docs/research/V4-TEMPORAL-CONSISTENCY.md (the V4 bridge: candidates, the
  precise input-anchored TWE formula, scene-cut-aware aggregation, GT biases;
  the metric layer is the recommended first step, everything else gated).
- scripts/run_all_checks.py: regression runner over ALL top-level suites
  (36 at count; --list/--only/--skip/--no-network/--fail-fast, per-suite
  timeouts, Ctrl+C -> partial summary). Verified full-tree.
- CI: five new smoke steps (RIFE adapter, JAX Math registry, ONNX conformance
  with real-model download, benchmark VFI A/B, resolver rules).
- docs: docs/BACKENDS.md (the unified backend inventory + routing order),
  docs/MODEL-ARCH-COVERAGE.md + docs/arch-coverage.json (the 2010-2027
  audit: SUPPORTED 49 / EXTRA 1 / VIA-ONNX 4 / MISSING 28, evidence-backed),
  docs/research/FILM-ADAPTER.md, FAQ five technology entries, README
  diffusion/filters notes, ROADMAP 8.1/15.4/15.11 status refresh.

**Added** - multi-backend model loading (ROADMAP 3/8/15):
- TensorFlow/Keras backend (realesrgan/tf_backend.py): .h5 + SavedModel
  routing in RealESRGANer (structural detection ahead of the ONNX content
  check), strict contract (rank-4, 3-channel, float I/O, fixed-dims
  probe-validated), scale always caller-supplied; TF optional
  (tensorflow-cpu), the tf_export/numpy-2.6 pairing bug handled by a narrow
  documented shim. test_tf_backend.py (bit-exact vs nearest-2x on .h5 AND
  SavedModel, tiled too).
- JAX/Flax backend (realesrgan/jax_backend.py): Flax checkpoints behind the
  adapter surface with an EXPLICIT trust boundary - pre-built module
  instances are the safe path; module_path imports model code as explicit
  opt-in, logged as weights_only=False-equivalent. Scale required (param
  trees carry no graph). test_flax_backend.py.
- Diffusion adapter (realesrgan/diffusion.py): StableDiffusionUpscalePipeline
  behind the same enhance() surface, documented lossy 64x64 precondition,
  fp16/CUDA auto, minutes-per-image honesty, no quality claims. CLI --diffusion
  with --diffusion_model/--diffusion_prompt/--diffusion_steps/
  --diffusion_guidance (parser.errors vs --video/-n; torch-path flags log
  ignore-notes). test_diffusion.py (15) + test_diffusion_cli.py (13).
- SPM precision resolver wired into the CLI (realesrgan/spm.py + --spm/
  --spm-report): requested vs effective vs accumulation disclosure, fp16+
  torch-cpu -> fp32 citing slow_conv2d_cpu, ONNX follows the session dtype,
  exotic ROADMAP formats named-but-not-executable per section 10. Manifest
  gains the spm dict. test_spm.py (35) + test_spm_cli.py (5).
- test_cross_framework.py: the SAME tiny 2x model in torch, ONNX, TF (.h5 +
  SavedModel) and Flax (instance + checkpoint) - 15/15 pairwise outputs
  BIT-IDENTICAL (0 LSB) through the repo's real loading paths.
- test_transformer_archs.py: transformer support proven with real weights -
  SwinIR-M x2 (64.2 MB) and Swin2SR (65.6 MB) load via spandrel and run
  deterministically (asset-name corrections documented).

**Changed**
- docs: BACKENDS.md, MODEL-ARCH-COVERAGE.md, FAQ five entries, VIDEO-ENGINE
  resolver table, README diffusion/filters/transformer notes, ROADMAP
  8.1/15.4/15.11 status, notebook multi-backend section (42 cells; SPM/TF/
  Flax demos verified in-sandbox).

**Fixed**
- The Mitchell outer branch was missing its linear+constant terms - Catmull-Rom
  now matches Keys a=-0.5 exactly and PIL BICUBIC at 48.5 dB; smoothing cubics
  (mitchell/bspline/robidoux) honestly flagged interpolating=False. The
  conformance _Tiny 'identity conv' was actually a box filter (eye(3)
  broadcast) - now a true center-tap identity.

## V1.3.28

**Added** - new technology adapters (ROADMAP 15.4.2 neural VFI + 8.1 JAX Math):
- `RifeOnnxVFI` (realesrgan/video_vfi.py): the first neural
  InterpolationEngine - loads a user-supplied RIFE ONNX export
  (img0/img1/timestep[, scale] signature, e.g. the MIT-licensed v4.17-lite
  on HuggingFace; weights are NOT shipped) with /32 padding+crop, BGR<->RGB
  conversion, eager signature validation for local files, and the exact
  contract semantics (t=0/1 endpoints, determinism). CLI:
  --vfi_engine {linear-blend,rife} --vfi_model PATH_OR_URL (URLs cache like
  --model_url). test_video_vfi_rife.py: 12 checks on the real weights incl.
  motion synthesis, scene-cut no-network replication, and a CLI run to 23
  frames @ 48 fps.
- `realesrgan/jax_math.py` (section 8.1.1/8.1.2/8.1.4): the interpolation
  filter registry - Mitchell-Netravali family (B/C params), Keys cubics,
  Lanczos a=2/3/5, box/triangle/gaussian/nearest with pixel-center
  alignment, edge-replication and antialias widening; a numpy reference
  core plus a jax.image.resize backend restricted to NUMERICALLY VERIFIED
  mappings (jax 0.12 lanczos/cubic kernels deviate from the textbook
  definitions and are deliberately unmapped, documented in JAX_METHOD_MAP);
  section 8.1.2 gradient operators (Sobel/Scharr/Prewitt/Laplacian,
  cv2-backed per 8.1.5). CLI: --resize_filter applies the registry to the
  final --outscale resize. test_jax_math.py: 21 checks (identity/constant/
  box-exact analytics, PIL parity 41-48 dB, jax parity, edge ops vs cv2).
- Fix surfaced by the validation: the Mitchell outer branch was missing its
  linear+constant terms - Catmull-Rom now matches Keys a=-0.5 exactly and
  PIL BICUBIC at 48.5 dB.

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
