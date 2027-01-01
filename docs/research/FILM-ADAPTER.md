# FILM ONNX Adapter: research record (ROADMAP 15.4.3, second named family)

> Status: IMPLEMENTED. `FilmOnnxVFI` (realesrgan/video_vfi.py) wires a verified FILM ONNX
> export behind the `InterpolationEngine` contract; `test_video_vfi_film.py` is the
> conformance suite; `--vfi_engine film` is live in inference_realesrgan.py. This file is
> the research evidence behind that implementation: every candidate URL checked, the
> verified graph signature, the probe-derived size/padding rules, licenses, and the
> honest gaps. Research date: 2027-01-01.

## 1. What FILM needs (the contract the adapter must serve)

FILM (Frame Interpolation for Large Motion, Reda et al., SAIC et al. 2022,
https://github.com/google-research/frame-interpolation) is a feed-forward TF model:
`interpolator(time, x0, x1)` with `time` in [0, 1] (0.0 = x0, 1.0 = x1 - exactly this
repo's `t` convention), image samples in [0, 1], RGB channel order, and an internal
5-level flow pyramid built on /32 tiles. Unlike RIFE, the common exports are
TensorFlow-style: NHWC channel-last tensors, a rank-2 `time` input `[batch, 1]`, and -
for the ailia conversion below - 27 named outputs of which only `image` is the fused
result (the rest are flow/residual pyramids and warped intermediates).

## 2. Candidates checked

| # | Candidate | Verification result | Verdict |
|---|-----------|---------------------|---------|
| 1 | `https://storage.googleapis.com/ailia-models/film/film_net.onnx` (ailia-ai/ailia-models, `frame_interpolation/film/film.py` `WEIGHT_PATH`/`REMOTE_PATH`) | **HTTP 200, 139,474,502 bytes** downloaded to /tmp and parsed with `onnx.load(..., load_external_data=False)`; signature in section 3 | **VERIFIED - used by the adapter and the test suite** |
| 2 | Same bucket, `film_net.onnx.prototxt` | HTTP 200, 2,118,980 bytes; text Netron-sidecar confirms producer `tf2onnx 1.12.1`, opset 12 | evidence only |
| 3 | PINTO0309/PINTO_model_zoo `255_FILM` (`https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/255_FILM/resources_VGG.tar.gz`) | HTTP 200 reachable, but the tarball is **8,043,256,096 bytes** (contains tflite + saved_model + onnx) and the ONNX inside is **fixed-size 480x640 NCHW** (`INPUT_DIMS {1, 3, 480, 640}`, inputs `x0:0`/`x1:0` per the consuming code in iwatake2222/play_with_tflite `pj_tflite_other_film`) | **REJECTED for the adapter**: a fixed 480x640 export cannot serve arbitrary frame dimensions; NCHW is the wrong memory format for the TF-style FILM contract. Documented as the fallback for someone who needs exactly 480x640 |
| 4 | `https://huggingface.co/Comfy-Org/Frame-Interpolation` (`film_net_fp16.safetensors`, 68.9 MB) | Hosted fine, but it is a **safetensors PyTorch weight file, not ONNX** (the ComfyUI-Frame-Interpolation runtime loads it with torch) | REJECTED - not an ONNX export |
| 5 | `dajes/frame-interpolation-pytorch` release v1.0.2 (`film_net_fp32.pt`) | PyTorch **TorchScript** port of FILM (MIT repo, Apache-2.0 upstream weights) - not ONNX; the referenced conversion repo | REJECTED - not an ONNX export (search-index evidence only: GitHub code search shows an `export_film_onnx.py` in o5-null/VFI-gui claiming a TorchScript->ONNX export, but that repo's `models/film/` path does not exist as of research date and no release asset was verifiable, so no stable URL could be confirmed) |

Unauthenticated GitHub API calls for candidate 5's releases returned no assets; HuggingFace
model search for `film onnx` returned no ONNX FILM export at research date. Candidate 1 is
the only one that is both stably downloadable AND has a workable graph signature.

## 3. Verified graph signature (candidate 1)

`onnx.load('/tmp/film_net_ailia.onnx', load_external_data=False)`:

- producer `tf2onnx 1.12.1 b6d590`, opset `('', 12)`, ir_version 7
- **inputs** (3):
  - `time`: elem_type 1 (float32), shape `['unk', 1]` - rank 2, `[batch, 1]`
  - `x0`: float32, shape `['unk', 'unk', 'unk', 3]` - **NHWC**, dynamic H/W, channels last statically 3
  - `x1`: float32, same NHWC shape
- **outputs**: 27 named tensors - `backward_flow_pyramid_1..5`,
  `backward_residual_flow_pyramid_1..7`, `forward_flow_pyramid_1..5`,
  `forward_residual_flow_pyramid_1..7`, **`image`** (float32, NHWC, the fused result),
  `x0_warped`, `x1_warped`
- all dims dynamic except the pinned `3` (channels) and `1` (time)

This is the discriminator the adapter validates on: two rank-4 inputs with a **static
channel-last dim of 3** plus a rank<=2 time input. A channels-first NCHW export (RIFE:
`img0 [1, 3, 'h', 'w']`, verified on rife-v4.17-lite; or a plain SR model) pins the
channel dim at index 1 instead, so `FilmOnnxVFI` rejects it with an explicit
"NCHW, PyTorch-style" diagnosis rather than feeding it NHWC-style and producing garbage.
The checkpoint variant (VGG- vs L1-based interpolator) is not stated by the ailia
converter anywhere in their repo; the 139.5 MB fp32 size is consistent with the VGG
variant.

## 4. Probe evidence (onnxruntime CPU, direct session on the verified export)

Probes ran in /tmp against the real weights; numbers below are the actual runs.

**Time semantics (t direction).** Two random 64x96 RGB frames, `image` output MAE against
each source:

| t | MAE vs x0 | MAE vs x1 |
|------|-----------|-----------|
| 0.0 | **0.1444** | 0.3013 |
| 0.25 | 0.2260 | 0.2808 |
| 0.5 | 0.2725 | 0.2769 |
| 0.75 | 0.2811 | 0.2444 |
| 1.0 | 0.2953 | **0.1570** |

MAE-to-x0 rises and MAE-to-x1 falls monotonically with t: `time=0` is x0/frame_a,
`time=1` is x1/frame_b - identical to the repo's `t`. (A uniform-color probe is
inconclusive - FILM's fusion on flat fields overshoots badly - which is why the random-
frame MAE table is the cited evidence.)

**Size/padding requirement (the load-bearing probe).** The raw export does NOT accept
arbitrary sizes - ONNXRuntime fails inside
`dense_image_warp/.../gather-top_left/GatherV2` with `indices element out of data
bounds, idx=-2 must be within the inclusive range [-1, 0]`:

- FAIL at every probed square below 64: 8x8, 16x16, 24x24, 32x32, 40x40, 48x48, 56x56
- FAIL unpadded at odd/non-tiled sizes: 50x60
- OK at 64x64, 96x96, 128x128, and every probed non-square with a side >= 64:
  16x64, 16x128, 32x64, 32x96, 32x128, 48x64, 64x48, 48x96, 48x160, 80x80, 80x96,
  112x112, 160x48, 64x128, 64x32, 96x32, 128x16
- OK when small/odd frames are padded to a /32 multiple with a 64-px floor:
  50x60 -> 64x64, 51x61 -> 64x64

Derived rule implemented in `FilmOnnxVFI`: pad each side up to
`max(64, ceil(side / 32) * 32)`, SYMMETRIC mirroring (FILM's own TF preprocessing uses
`tf.pad(SYMMETRIC)`, and numpy `symmetric` - unlike `reflect` - stays valid when the pad
exceeds the frame, which the 64-px floor makes possible for tiny frames), then crop back.
Note the crash boundary is not a clean closed form (16x64 runs while 48x48 crashes; the
warp gather failure is at least partly data-dependent), so the adapter pads
unconditionally to the safe region instead of trying to run unpadded when a size looks
tolerable. This is documented behavior, not a proven minimal rule.

**Output range.** `image` can overshoot [0, 1] (probe: min -0.206, max 1.063 at t=0.5 on
structured frames) - the adapter clips before the uint8 round trip, like `RifeOnnxVFI`.

**Determinism.** Two identical runs on identical inputs: `np.array_equal` True
(onnxruntime CPU, fixed graph, no RNG).

**Motion sanity.** Moving-square center-of-mass (probe and conformance suite):
`com_x` at t = 0, 0.25, 0.5, 0.75, 1.0 = `[15.5, 56.9, 64.6, 72.5, 79.5]` - endpoints
ordered, all in-betweens inside the endpoints, midpoint strictly inside. FILM advances
the square forward monotonically (the trajectory is the model's own; quality belongs to
the 15.9 benchmark).

## 5. License

- Upstream FILM code and weights: google-research/frame-interpolation - **Apache-2.0**
  (LICENSE verified at the repo root).
- The ailia-models repo itself has no SPDX license at the root (GitHub reports
  NOASSERTION; LICENSE.md says the ailia *SDK samples* are commercial), **but** the
  per-model rule is explicit: "Each model folder contains the LICENSE file of the
  original repository the model was exported from" - and
  `frame_interpolation/film/LICENSE` is the full Apache-2.0 text (11,357 bytes,
  verified). The converted ONNX inherits Apache-2.0 from google-research's checkpoint.
- As with RIFE: weights are NOT shipped with this repo; the user points `--vfi_model`
  at the export they trust (local path or URL, URL downloads cache through
  `resolve_model_url` like `--model_url`).

## 6. What was implemented

- `FilmOnnxVFI(InterpolationEngine)` in realesrgan/video_vfi.py (name `'film-onnx'`),
  mirroring `RifeOnnxVFI`: lazy URL resolution via `resolve_model_url`, eager signature
  validation for local files (NHWC x0/x1 + time contract, NCHW/SR/timeless exports each
  get a specific diagnosis), direct ORT session, x0/x1 bound by name so a reordered
  graph cannot swap the sources, SYMMETRIC /32+64-floor padding, BGR<->RGB conversion,
  endpoint short-circuit (t<=0 -> `frame_a.copy()`, t>=1 -> `frame_b.copy()`), output
  clip + rint round trip back to the input dtype.
- `test_video_vfi_film.py` - conformance suite, 14 checks: signature rejection (missing
  path; single-input NCHW SR export; NCHW RIFE-style VFI export), engine contract
  (endpoints/dtype/shape/determinism/non-/32/odd-size/t-range), motion sanity, stream
  scene-cut integration (cut replicated, network called exactly (N-1) times), and the
  CLI `--vfi_engine film` path end-to-end (12-frame clip -> 23 frames, manifest record
  `completed`, engine name logged). The ~139 MB model downloads to /tmp and skips
  cleanly offline.
- inference_realesrgan.py: `--vfi_engine` gains `film`; `--vfi_model` help is now
  shared by both neural engines; the engine-construction block gains the film branch
  and an engine-specific require-message; the `parser.error` rule covers both engines.

**Test evidence (2027-01-01, this sandbox):** `test_video_vfi_film.py` - ALL FILM VFI
CHECKS PASSED (14 checks), model cached 139.5 MB. Regressions: `test_video_vfi_rife.py`
ALL RIFE VFI CHECKS PASSED (12 checks), `test_video_vfi.py` ALL VIDEO-VFI CHECKS
PASSED, `test_video_vfi_edges.py` ALL VIDEO-VFI EDGE CHECKS PASSED,
`test_video_cli.py` ALL VIDEO-CLI CHECKS PASSED. CLI error paths verified:
`--vfi_engine film` without `--vfi_model` -> `error: --vfi_engine film requires
--vfi_model PATH_OR_URL (a FILM ONNX export with the x0/x1/time NHWC signature).`

## 7. Honest gaps

- **Single verified URL.** The whole adapter leans on one conversion hosted in the
  ailia-models GCS bucket (`storage.googleapis.com/ailia-models/film/film_net.onnx`).
  It has been stable for years and the URL is reproducible from their committed
  `film.py`, but it is a third-party conversion - if it disappears, a future
  implementer re-runs section 2's search (the PINTO fixed-size export is the documented
  fallback, and the dajes TorchScript + a TorchScript->ONNX exporter is the documented
  DIY route).
- **Checkpoint variant not stated.** ailia does not record whether the export came from
  the VGG- or L1-based interpolator; the size strongly suggests VGG. No quality
  difference is claimed either way.
- **No quality claim.** Same honest scope as `RifeOnnxVFI`: the adapter proves
  contract, plumbing, and determinism; synthesis quality is the model's own and belongs
  to the section 15.9 benchmark (Vimeo-90K/Vid4 measurements are not run here).
- **CPU latency.** FILM (VGG-sized, ~139 MB fp32) is markedly heavier per frame than
  the 10 MB RIFE-lite export on CPUProvider; the conformance suite's CLI leg stays
  comfortably within its timeout on this sandbox, but large-resolution real footage is
  a GPU-first workload. No latency benchmark was recorded (that is the 15.9 harness's
  job).
- **Crash boundary not fully mapped.** The size probes establish the safe padding rule
  (>= 64 per side, /32 multiple) but the exact minimal tolerant region is data-dependent
  (the warp gather can fail on flow values the pyramid net emits for degenerate small
  inputs); the adapter therefore never feeds the raw export an unpadded frame outside
  the safe region.
- **fp16/other exports unvalidated.** Only the verified fp32 NHWC export was tested;
  fp16 conversions (e.g. community re-exports) may need their own signature/probe pass.
