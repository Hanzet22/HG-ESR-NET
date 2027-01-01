# Video ONNX Adapters: Frame-Stacked Video Models on Single Images

> Status: design note only — nothing here is implemented in the current release. It records candidate
> adapters, their failure modes, and the measurements required before any could ship. As with
> ROADMAP.md, inclusion is a roadmap target, not a claim that the feature exists or is validated.

## 1. Problem Statement

The image pipeline loads ONNX models via `load_onnx_model` (`realesrgan/universal_loader.py`), which
accepts a 4-D image input `[batch, 3, height, width]`. Frame-stacked video models instead concatenate
a temporal window on the channel axis: the GameUpV2 release's `GameUpV2_TSCUNet_Small.onnx`, verified
via `onnx.load` of the release asset, declares input `['batch_size', 15, 'height', 'width']` and
output `['batch_size', 3, 'out_height', 'out_width']` (producer `pytorch`) — 15 channels is a 5-frame
RGB stack, not an image. The loader rejects such models up front rather than letting ONNXRuntime fail
later with an unreadable shape error:

```
<model_path> is a frame-stacked video ONNX model: its input expects 15 channels
(5 stacked frames x RGB), not a single 3-channel image. This image pipeline cannot
run it as-is - use the model's dedicated video tool (e.g. Kim2091's SCUNet for
TSCUNet/SCUNet-video releases), a video backend, or a single-frame (3-channel)
export of the same model.
```

`ONNXSRModelAdapter` carries the same guard at call time, and 5-D frame-sequence inputs get a parallel
message. The maintainer's question: could an adapter synthesize the missing frames from one image by
replicating it? Mechanically yes; quality is an open measurement question (Section 3).

## 2. Candidate Adapter Designs

### a. Frame replication (pad the window with copies of the frame)

- **Mechanics:** repeat the image `channels // 3` times on the channel axis to build the
  `[1, 15, H, W]` tensor and call `session.run` as usual — implemented in `ONNXSRModelAdapter.__call__`
  before `session.run`; RealESRGANer's spatial tiling composes (each tile replicates independently).
- **Expected behavior:** the model sees a zero-motion window — every frame identical. Models must
  handle near-static regions in real footage, so plausible behavior on static content is reasonable.
- **Failure modes:** degenerate for motion-centric architectures — zero flow into alignment branches,
  per-frame degradation collapsed to identical copies outside the training distribution, temporal
  aggregation that may oversharpen, ghost, or boil textures. Unproven for TSCUNet checkpoints:
  hypothesis, not fact.

### b. Boundary (causal/first-last) padding

- **Mechanics:** in a real video run, boundaries are padded by replicating the first or last frame. As
  a single-image adapter this degenerates to (a): with no neighbors, every policy fills the window with
  the same frame; injecting synthetic temporal gradients would invent motion — worse than honest
  replication.
- **Relevance:** a window-boundary policy for the future video path (ROADMAP §15.3 requires explicit
  window size, overlap, padding, and boundary policy), not a distinct single-image design.

### c. True multi-frame input from video decode

- **Mechanics:** decode real frames and feed genuine windows — what these models were trained for. It
  belongs to ROADMAP §15's Direct Video Processing Engine (§15.2): timestamp-aware decode, bounded
  windows sized to the model (5 frames for TSCUNet), overlap/boundary policy per §15.3, temporal
  alignment, window batching, and UMRS memory accounting (§15.7).
- **Scope:** out of scope for the image CLI by design (§15.12 keeps the image SR path a compatibility
  baseline); until DVPE exists, the supported route is the video tool named in the rejection message.

## 3. Validation Plan (per §15.9 evidence discipline)

No quality claim can be made until measured; a successful `session.run` proves shape compatibility only.
Measure on real clips with ground truth (Vid4 / Vimeo-90K), recording protocol details per §15.9:
- **Spatial fidelity:** the model's own multi-frame run on a real clip (its supported path) vs. the
  adapter on the clip's individual frames — per-frame PSNR/SSIM/LPIPS.
- **Falsification:** if adapter output on static frames is worse than bicubic upscaling of the same
  frames, the adapter is falsified for its intended use and must not ship.
- **Temporal behavior:** run the adapter frame by frame over a real clip; measure flicker/warping error
  and texture boiling in static regions vs. the multi-frame output and the §15.5.1 framewise baseline.
- **In-distribution check:** feed an identical-frame sequence through the model's own multi-frame path
  and compare with the adapter — isolates whether a static window is in-distribution at all.

## 4. Licensing and Supported-Path Caveat

GameUpV2's release explicitly instructs that its models be used with Kim2091's SCUNet tool; the loader's
rejection message already points there. An in-repo adapter departs from the author's supported usage
path — the author's validation holds only for their runner, and adapter output is not comparable to the
release's published results. Per ROADMAP §15.12 rule 10, checkpoint usage terms are a separate
integration requirement; document this deviation as a first-class caveat.

## 5. Recommendation

- Keep the image pipeline rejecting frame-stacked video ONNX models by default; the current
  `load_onnx_model` and `ONNXSRModelAdapter` guards stay as they are.
- If an adapter is ever implemented, it must be an explicit opt-in flag (e.g. `--onnx-video-frames
  replicate`) that emits a warning stating the result is an unsupported adaptation with unmeasured
  quality — gated on the §15.9 measurements in Section 3 being recorded first.
- Boundary padding (b) belongs in DVPE's window policy (§15.3), not as a single-image hack; multi-frame
  support (c) is the correct long-term answer and what the rejection message should keep pointing at.
- **Not implemented.** This note is a roadmap target in the sense of ROADMAP §15; nothing above
  describes shipped behavior.
