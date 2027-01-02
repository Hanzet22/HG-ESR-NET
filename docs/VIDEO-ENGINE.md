# Video engine

`--video` mode runs the native video engine - the first tested slice of
[ROADMAP.md](../ROADMAP.md) §15 (V0 media foundation + V1 ImageSR baseline,
V2 pipelined hardening): a decode → inference → encode stream on in-memory
frames that reuses the image SR models unchanged. See also [README.md](../README.md)
and the §15.11 acceptance gates.

## Two engine modes

Both live in `realesrgan/video_engine.py` and share one result contract
(status `completed` / `partial` / `failed`, frames_read, frames_written,
elapsed, fps_in/fps_out, encoder, throughput_fps):

- **sequential** - `process_video()`: a plain read → enhance → write loop
  with at most two frames alive at any moment. This is the frozen reference
  path (§16.3): the pipelined mode must match it pixel-for-pixel, and
  `test_video_engine_v2.py` asserts that parity.
- **pipelined** - `process_video_pipelined()`: the same three stages on
  dedicated threads connected by UMRS bounded channels
  (`realesrgan/video_umrs.py`) with backpressure (frame count AND byte
  bounds, 256 MiB default budget), an adaptive in-flight window re-sized
  once after warm-up from measured decode/infer throughput, per-pool
  memory accounting, OOM shrink-and-retry, and cooperative cancellation.
  Output pixels are identical to the sequential run (deterministic
  per-frame models) - pick pipelined for throughput, sequential as the
  correctness baseline.

## Quick reference

```bash
python inference_realesrgan.py -i clip.mp4 --model_path weights/model.pth -o results/ --video   # sequential engine; output <name>_<suffix>.mp4 (or .avi)
python inference_realesrgan.py -i clip.mp4 --model_path weights/model.pth -o results/ --video --video_mode pipelined   # V2 pipelined engine, same pixels
python inference_realesrgan.py -i clip.mp4 --model_path weights/model.pth -o results/ --video --vfi 2   # double the frame rate: N sources -> (N-1)*2+1 frames
python inference_realesrgan.py -i clip.mp4 --model_path weights/model.pth -o results/ --video --check-output   # validate each output; report, never destroy
python inference_realesrgan.py -i folder/ --model_path weights/model.pth -o results/ --video --run_manifest run.json   # one JSON record per video job
```

- `--vfi FACTOR` interpolates BEFORE inference: each source interval yields
  FACTOR-1 synthesized frames, so N source frames become exactly
  `(N-1)*FACTOR + 1` output frames at source fps * FACTOR. The engine is
  `LinearBlendVFI` - a deterministic cross-fade with NO motion estimation:
  real motion shows ghosting, and the flag validates the engine contract,
  the stream plumbing, and scene-cut handling (cuts are detected and not
  blended across), not neural-VFI quality (`realesrgan/video_vfi.py`).
  `--video_mode pipelined` does not support `--vfi` yet - a warning says
  so and the run stays sequential. The engine is selectable:
  `--vfi_engine linear-blend` (default) or `--vfi_engine rife
  --vfi_model PATH_OR_URL` - a neural RIFE ONNX export (img0/img1/timestep
  signature, e.g. the MIT-licensed v4.17-lite on HuggingFace; weights are
  NOT shipped with this repo, URLs cache like --model_url). RIFE runs
  behind the same contract (endpoints exact, scene cuts replicated) and
  its synthesis quality is the model's own - measure it with the
  benchmark, do not assume it.
- The encoder chain is `mp4v` → `avc1` → `XVID`; the first `cv2.VideoWriter`
  that opens wins (avc1 encoding has no usable device on many Linux OpenCV
  builds). A caller that changes the frame count upstream passes the new
  rate to `process_video(..., fps_override=...)` so the container timing
  matches the stream.
- Each video job appends one record to the `--run_manifest` JSON
  ({input, status, reason, output, frames_read, frames_written, seconds,
  mode, vfi_factor, validation}); `--check-output` failures flip the
  record status to `validated-with-errors` - the file is kept
  (§15.8: report, do not destroy).

## PyAV transport

`realesrgan/video_av_transport.py` is the §15.3 timestamp/container slice:
`process_video_av()` carries a per-frame PTS side channel through decode →
inference → encode (1/90000 time base), preserves VFR delta patterns
instead of inventing constant timing, stream-copies the audio track
(packet-level; re-encodes to aac with a logged warning when the muxer does
not list the codec), and re-writes the display-matrix rotation plus color
primaries/transfer/matrix/range. `probe_media()` inventories container and
stream metadata read-only. **Wired into the CLI via `--av_transport`
{cv2,av,auto}`** (default `cv2` keeps the CFR baseline above; `av` runs
this transport and requires `pip install av`; `auto` picks PyAV when
importable). `--vfi` and `--video_mode pipelined` still run on the cv2
transport - combining them with `av` logs an honest warning and records
the transport actually used. Manifest records carry `transport`,
`vfr_preserved` and `audio_copied`. PyAV itself is
optional (`pip install av`); the module imports and the cv2 engine work
without it.

What stays dropped (the module's own honest list): subtitle streams
(inventoried, never written), frame-level side data beyond the display
matrix (SEI user data, closed captions - observed and reported by name),
chapters/attachments/container-level metadata, and 10/12-bit sources (decoded to 8-bit BGR).

### Filter resolver (section 8.1.4)

The `jax_math` FILTERS registry that `--resize_filter` draws from also has an
automatic selection layer: [`realesrgan/filter_resolver.py`](../realesrgan/filter_resolver.py).
`recommend_filter(w_in, h_in, w_out, h_out, purpose=..., noise_level=...)`
returns one filter plus the `antialias` value, an auditable `reason` naming
the rule that fired, and next-best `alternatives` (`explain()` dumps the full
per-rule audit trail); `resolve_and_resize()` runs recommendation +
`jax_math.resize` in one call. First match wins:

| ID | Condition | Method |
| --- | --- | --- |
| R1 | same-size passthrough | nearest |
| R2 | integer-factor downscale, max <= 3x | box |
| R3 | noisy downscale (noise_level >= 0.5) | triangle |
| R4 | aggressive decimation (> 4x) | triangle |
| R5 | purpose='sharpen-down' (pure downscale) | catmullrom |
| R6 | downscale general | lanczos3 |
| R7 | mixed-direction resize | lanczos3 |
| R8 | purpose='preview' (pure upscale) | triangle |
| R9 | purpose='photo-fast' (pure upscale) | catmullrom |
| R10 | upscale general | lanczos3 |

Honest scope: this is a documented policy, not a learned model, and it
selects ONE filter per call - 8.1.4's continuous-mask / weighted blending
of local methods is future work, deliberately not claimed here.

## Validation and benchmarking

`realesrgan/video_validation.py` - `validate_video(path, expected=...)`
runs eight checks, each returning an explicit CheckResult (skips are
explicit too): `opens` (container opens with a decodable video stream),
`frame_count` (decoded vs container metadata vs expectation - metadata is
inventory only), `monotonic_timestamps` (PTS gaps, duplicates, backward
stamps; a VFR pattern is reported as info, never silently forced to CFR),
`duration` (decoded vs container vs expected), `dimensions` (one size
across all frames), `pixel_format` (pix_fmt inventory; chroma-subsampled
input disclosed as a warning), `scene_integrity` (1:1 mean-hash order
compare of output vs input frames), `av_sync` (audio vs video duration
within 0.25 s). Checks that need PyAV degrade to an explicit `av-missing`
skip without it.

`scripts/video_benchmark.py` - `--ref gt.mp4 --test out.mp4` compares two
clips with bounded decodes (`--max-frames`, default 240) using PSNR
(capped at 100 dB for identical frames), single-scale global-average SSIM
(not MS-SSIM; not comparable to skimage/MATLAB numbers), and the temporal
proxies. `--selftest clip.mp4` runs three DIFFERENT pipelines (framewise
SR / VFI-then-SR / SR-then-VFI) over the same decoded frames with a tiny
deterministic 2x ONNX model. `temporal_stability` (consecutive-frame MAD
on the output) is only meaningful next to `motion_intensity` (the same
measure on the input) - the pair is always reported together, never
alone. Scope: no LPIPS/DISTS/VMAF and no ground-truth-referenced scores
beyond PSNR/SSIM; scope notes print with every table and land in `--json`.

## Honest limitations

| Area | cv2 CLI path (`--video`) | PyAV transport (library) |
| --- | --- | --- |
| Timing | CFR-only: VFR re-timed at the source's average fps | per-frame PTS preserved, VFR kept |
| Audio | dropped (cv2 exposes none) | stream-copied packet-level (aac fallback) |
| Subtitles / side data | dropped | subtitles, frame side data beyond the display matrix, chapters dropped |
| Color / rotation | dropped | primaries/transfer/matrix/range + rotation carried |
| Bit depth | 8-bit | 10/12-bit decoded to 8-bit |
| Temporal consistency | none - framewise ImageSR (V4+) | same framewise SR |

## Status vs ROADMAP §15.11

Satisfied: V0 (bounded in-memory buffers, no per-frame image files, media
inventory, reopen validation), V1 (framewise ImageSR on in-memory frames
reusing `RealESRGANer.enhance()` unchanged), V2 (bounded channels with
backpressure, adaptive window, memory accounting, OOM shrink-and-retry,
cancellation - with frame reconciliation so recovery never silently
reorders, loses, or duplicates), the §15.3 timestamp side channel (PyAV
transport), the §15.8 validator layer, and the §15.9 scoped benchmark.

Open - do not treat as done: subtitle/frame-side-data/chapter preservation
and >8-bit sources (even via `--av_transport av`), neural-VFI interpolation
quality (RIFE/FILM/AMT behind the
`InterpolationEngine` interface are future work), temporal consistency
(V4+), and STRE (V5).
