# V4 Temporal Consistency: From the Framewise Baseline to Video-Aware SR

> Status: design note only — nothing here is implemented except the already-shipped `temporal_stability` /
> `motion_intensity` MAD pair in `realesrgan/video_metrics.py` and `scripts/video_benchmark.py`. As with
> ROADMAP.md, inclusion is a roadmap target, not shipped behavior.

## 1. Problem Statement

The video path today (`realesrgan/video_engine.py`, `process_video`) is framewise: every frame is enhanced
independently by the image SR model — the configuration ROADMAP §15.5.3 warns about. Independently
re-hallucinated detail flickers, boils textures, wobbles edges — and a smoother output can be *stably
wrong* (§15.5.3), so smoothness must never be read as fidelity.

What the benchmark CAN measure: the `temporal_stability` / `motion_intensity` MAD pair, reported as a pair
and never alone — smoothness relative to motion. What it CANNOT measure, named as such: **correctness**
(the pair cannot distinguish "consistently right" from "consistently wrong"); **GT-referenced quality** for
interpolated/enhanced frames (`--selftest` has no ground truth — nothing is fabricated); and **LPIPS /
DISTS / VMAF, temporal-warping error, tLPIPS** — out of scope, deps not shipped (`SCOPE_NOTES`); §2d below
is a proposal, not a shipped metric.

## 2. Candidate Approaches

### a. Temporal stabilization post-pass

- **Mechanics:** blend each enhanced frame with the previous OUTPUT frame warped by flow: `O'_t = alpha *
  O_t + (1 - alpha) * W(O_{t-1}, u_{t-1->t})` — cheapest option (needs flow, adds latency). **Evidence
  required:** the §3 gates. **Failure modes:** ghosting where the warped output smears over moved content,
  error accumulation, and the §15.5.3 "stably wrong" outcome — smoothing that lowers the MAD pair while
  moving away from truth.

### b. Temporal-batch adapters (video-aware windowed models)

- **Mechanics:** feed consecutive windows to a video-aware SR model (channel-stacked exports; the 15-channel
  TSCUNet case is analyzed in `docs/research/VIDEO-ONNX-ADAPTERS.md`; §15.4/§15.6 territory). The §15.3
  window plumbing this needs now EXISTS: `realesrgan/video_av_transport.py` `decode_frames` streams
  `FramePacket` records (uint8 BGR with `pts`, `pts_seconds`, duration, keyframe flag) from PyAV with a
  `timestamps_seconds` side channel — an engine can already pull bounded, timestamped windows without the
  file-per-frame intermediate §15.3 forbids; window size/overlap/boundary policy per §15.3, bounded buffers
  per §15.7. **Evidence required:** the §3 gates. **Failure modes:** zero-motion or boundary windows
  outside the training distribution (the replication-adapter question left open in
  VIDEO-ONNX-ADAPTERS.md), seams from a wrong overlap policy, memory blowup on large windows.

### c. Recurrent / video-native SR (BasicVSR++-class)

- **Mechanics:** NOT an `InterpolationEngine` adapter — that ABC (`realesrgan/video_vfi.py`) has the
  contract `interpolate(frame_a, frame_b, t) -> frame` (two frames in, one synthesized frame out). A
  recurrent video SR model needs a new engine contract beside it: window size/stride with overlap and
  boundary padding policy (§15.3); recurrent state carry with explicit reset rules (stream start, detected
  scene cut, OOM recovery per §15.7 — any reset changes output and must be recorded); one output frame per
  input `pts` (count == N, unlike VFI's `(N-1)*factor+1`, preserving VFR timing per §15.8); bounded buffers
  and memory accounting (§15.7). **Evidence required:** the §3 gates plus state-carry vs. reset ablations
  (recurrent state is the "stably wrong" risk class). **Failure modes:** state drift propagating artifacts
  across scenes, train/deploy distribution gap, memory growth, non-deterministic recovery after
  cancellation.

### d. Flicker-conditional quality gates (the measurement layer)

- **Mechanics:** extend `realesrgan/video_metrics.py` + `scripts/video_benchmark.py` with:
  1. **Flow-based temporal warping error (TWE).** With input frames `I_t`, `I_{t+1}`, output frames `O_t`,
     `O_{t+1}` at scale `s`: `u_t = FarnebackFlow(I_t, I_{t+1})` on the input grid
     (`cv2.calcOpticalFlowFarneback` — OpenCV, Apache-2.0, license-clean, no extra weights), then
     `TWE_t = mean over x of | O_{t+1}(x + s*u_t(x/s)) - O_t(x) |` over pixels where the advected coordinate
     lands inside the frame (bilinear sampling, 0-255 units like the MAD pair). Flow comes from the INPUT
     stream, never the output stream: flow between outputs lets over-smoothing zero the metric
     (self-referential gaming); input-anchored flow cannot be defeated by smoothing alone. Report TWE with
     mean flow magnitude — never one alone.
  2. **Scene-cut-aware aggregation.** Before any temporal aggregate: `cut_t = SceneCutDetector.score`
     (`realesrgan/video_vfi.py`; 64x36 grayscale MAD, default threshold 28.0). A pair `(t, t+1)` is included
     iff `cut_t < threshold`; straddling pairs are EXCLUDED and reported as counts (`pairs_total`,
     `pairs_cut_excluded`) — metrics never aggregate across cuts.
  3. **Baseline noise floor.** The same TWE on a bicubic `x s` upscale of the input stream: a candidate
     must beat this floor to claim a temporal improvement.
- **Evidence required:** none beyond determinism and a testable exclusion rule — every other approach is
  gated on this layer. **Failure modes:** Farneback flow error on large motion, occlusions, the documented
  SceneCutDetector bias — cut pairs are counts, never dropped.

## 3. Validation Plan (per §15.9)

- **Falsification:** (a) is falsified if the MAD pair improves while TWE rises above the bicubic floor or GT
  round-trip PSNR/SSIM drops below the framewise baseline (stably wrong); (b)/(c) are falsified if they
  beat the framewise baseline on neither axis, or on smoothness only.
- **GT strategy:** downscale-upscale round-trip — degrade a high-resolution source `H` via
  `L = bicubic_down(H, s)`, run the pipeline to `O`, score `O` against `H` with the shipped PSNR/SSIM. Known
  biases, stated honestly: the degradation is synthetic, codec- and sensor-blind, and re-encoding `L` adds a
  second degradation — models tuned on similar pairs score above their real-footage behavior. Hard limit:
  round-trip GT exists ONLY at source sample times — an interpolated frame at `t=0.5` has no true
  counterpart even here, so VFI temporal correctness is unmeasurable without true high-frame-rate sources
  (§15.9's Adobe240 class). Named, not hidden.
- **Protocol recording:** resolution, codec, fps, bit depth, checkpoint version, backend, device, precision,
  tile/window size, `--max-frames` — what `video_benchmark.py` records today.

## 4. Recommendation

- V4 temporal consistency stays a ROADMAP target; nothing above describes shipped behavior. The immediate,
  implementable step is (d): flow-based TWE (`cv2.calcOpticalFlowFarneback`) plus SceneCutDetector-aware
  aggregation in `realesrgan/video_metrics.py` / `scripts/video_benchmark.py` — every dependency already
  exists in-tree, converting today's smoothness-only pair into a motion-anchored, cut-segmented measurement
  layer.
- (a)/(b)/(c) are gated on that layer: no stabilization, windowed-adapter, or video-native SR work starts
  before TWE + scene-cut segmentation land and a framewise baseline is recorded.
- The existing MAD pair remains the only measured temporal quantity — report it as a pair, never alone.
- **Not implemented:** stabilization post-pass, temporal-batch adapters, VideoSREngine contract, TWE /
  scene-cut metrics. A roadmap target in the sense of ROADMAP §15.

## 5. Research Anchors

- ROADMAP §15.5.3 anchors: *Is There Tradeoff between Spatial and Temporal in Video Super-Resolution?*
  (2020): https://arxiv.org/abs/2003.06141 — *Temporal Kernel Consistency for Blind Video Super-Resolution*
  (2021): https://arxiv.org/abs/2108.08305 — *StableVSR* (2023): https://arxiv.org/abs/2311.15908 —
  *Stably Wrong* (2026): https://arxiv.org/abs/2612.08166 (ROADMAP sections cited inline above:
  §15.2-§15.4, §15.6-§15.9, §15.12)
- Repo artifacts: `realesrgan/video_metrics.py` (MAD pair), `scripts/video_benchmark.py` (harness,
  SCOPE_NOTES / SELFTEST_NOTES), `realesrgan/video_vfi.py` (`InterpolationEngine`, `SceneCutDetector`),
  `realesrgan/video_av_transport.py` (`FramePacket`, `decode_frames`), `realesrgan/video_engine.py`
  (`process_video`), `docs/research/VIDEO-ONNX-ADAPTERS.md` (frame-stacked window adapter analysis).
