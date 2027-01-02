# VFI Quality Evidence: Measured 15.9 Selftest Runs, LinearBlendVFI vs RifeOnnxVFI

> Status: evidence record — every number below comes from runs executed for this document
> (2027-01-01, CPU sandbox): `scripts/video_benchmark.py --selftest` on two purpose-built
> synthetic clips, plus a hand-run segmented diagnostic. It adds no code, ships nothing, and
> makes no general quality claim — the synthesis quality is each model's own and these
> fixtures cannot rank engines for real footage (Section 5). Companion to
> `docs/research/V4-TEMPORAL-CONSISTENCY.md` (the §2d measurement-layer proposal this record
> previews by hand) and `docs/research/VIDEO-ONNX-ADAPTERS.md` (adapter-analysis voice).

## 1. What the harness can and cannot measure

`scripts/video_benchmark.py --selftest` runs three (five with `--vfi_engine rife`) DIFFERENT
pipelines over the same decoded input pixels — framewise SR (a), LinearBlendVFI→SR (b),
SR→LinearBlendVFI (c), and the RifeOnnxVFI mirrors (d)/(e) — per §15.2/§15.12 rule 7 these are
different pipelines, not re-orderings of one.

Measured today:

- **Frame-count contract.** `interpolate_stream` (`realesrgan/video_vfi.py`) yields exactly
  `(N-1)*factor+1` output frames for any engine honoring the `InterpolationEngine` contract —
  verifiable per run, engine-independent.
- **Throughput.** Wall time and frames/second per pipeline (NOT comparable across rows — row
  (a) includes decode, rows (b)-(e) run on pre-decoded frames, RIFE adds per-frame network
  inference with /32 padding).
- **The `temporal_stability` / `motion_intensity` MAD pair**
  (`realesrgan/video_metrics.py`): consecutive-output-frame MAD vs the same measure on the
  INPUT stream, reported as a pair and never alone — a smoothness-relative-to-motion proxy
  (§15.5.3-style).

Deliberately NOT measured, named as such:

- **No PSNR/SSIM rows for the synthesized frames.** Selftest rows have no ground truth; no
  quality number is fabricated. The round-trip GT protocol (V4 §3) exists only at source
  sample times — an interpolated frame at t=0.5 has no true counterpart even there.
- **No LPIPS/DISTS/VMAF, no temporal-warping error (TWE), no tLPIPS** — out of scope, deps
  not shipped, `SCOPE_NOTES` says so on every table.
- **No correctness of any kind.** The proxy says how smoothly the output changes, never
  whether the change matches the scene — "consistently right" and "consistently wrong" are
  indistinguishable to it.

## 2. Method and run protocol (recorded per §15.9)

**Fixtures** (built with cv2 for this record, `/tmp/vfi_evidence/`): two deterministic
96x64 scenes, 24.0 fps, mp4v (decoded fourcc FMP4), 24 frames each. A 16x16 bright square
(gray 220) on a dark ground (30), moving 3 px/frame left-to-right (x = 3·t, t = 0..23; right
edge 85 < 96, no exit/re-entry), y fixed:

1. `translational.mp4` — the square and nothing else: constant small displacement, no events.
2. `mixed.mp4` — the same square PLUS (i) global brightness 15·sin(2πt/24) (simulated
   exposure drift; per-frame delta ≤ ~3.9 gray levels, below the SceneCutDetector default
   threshold 28.0 by design) and (ii) a 1-frame full-field flash at t=12 (+80 gray levels,
   clipped) — a controlled "scene event". Decoded frame means: flash frame 116.04 vs
   neighbours 40.92 / 33.92.

**Runs.** `python3 scripts/video_benchmark.py --selftest <clip> --max-frames 24 --vfi_engine
rife --vfi_model /tmp/rife.onnx` (JSON captured per run). The harness re-encodes a bounded
trim so every row consumes identical decoded pixels; mp4v codec loss is inside every number
below. Tiny SR model: nearest-2x + identity conv ONNX (opset 17), outscale=2, so output
geometry is 192x128 and SR is temporally transparent — it cannot add or remove motion.

**RIFE model** (downloaded once for these runs): `rife-v4.17-lite.onnx`
(https://huggingface.co/archgod94/tellcue-models/resolve/main/rife-v4.17-lite.onnx),
10,587,467 bytes, sha256 `c0887c5a…41125889`, export signature `img0/img1 [1,3,h,w]` +
scalars `timestep`, `scale` — accepted by `RifeOnnxVFI`'s eager validation; 96x64 is already
/32-divisible so the adapter's padding is a no-op here. Environment: cv2 4.13.0,
onnxruntime 1.32.0, torch 2.16.0+cpu (tiny-SR export), CPU execution. Work dirs (ephemeral
sandbox paths, kept only for reproducibility of these runs): translational
`/tmp/video_benchmark_selftest_hazd4wja`, mixed `/tmp/video_benchmark_selftest_eu05ksri`.
Wall times are single-run CPU numbers on a 1.0-second clip — indicative, not reproducible
benchmarks.

## 3. Measured tables (verbatim harness output)

### 3.1 Translational clip (24 input frames)

| config                                                      | frames_out | wall_s | throughput_fps | temporal_stability | motion_intensity |
| ----------------------------------------------------------- | ---------- | ------ | -------------- | ------------------ | ---------------- |
| (a) framewise SR only - process_video baseline              | 24         | 0.160  | 149.8          | 2.9895             | 2.9845           |
| (b) vfi-then-sr (LinearBlendVFI factor=2 -> framewise SR)   | 47         | 0.172  | 272.9          | 1.5017             | 2.9845           |
| (c) sr-then-vfi (framewise SR -> LinearBlendVFI factor=2)   | 47         | 0.105  | 445.7          | 1.5017             | 2.9845           |
| (d) vfi-rife-then-sr (RifeOnnxVFI factor=2 -> framewise SR) | 47         | 0.504  | 93.2           | 1.5120             | 2.9845           |
| (e) sr-then-vfi-rife (framewise SR -> RifeOnnxVFI factor=2) | 47         | 1.332  | 35.3           | 1.4994             | 2.9845           |

### 3.2 Mixed clip (same square + exposure drift + 1-frame flash at t=12)

| config                                                      | frames_out | wall_s | throughput_fps | temporal_stability | motion_intensity |
| ----------------------------------------------------------- | ---------- | ------ | -------------- | ------------------ | ---------------- |
| (a) framewise SR only - process_video baseline              | 24         | 0.194  | 123.4          | 11.7450            | 11.7909          |
| (b) vfi-then-sr (LinearBlendVFI factor=2 -> framewise SR)   | 47         | 0.184  | 255.4          | 5.9042             | 11.7909          |
| (c) sr-then-vfi (framewise SR -> LinearBlendVFI factor=2)   | 47         | 0.132  | 355.9          | 5.9042             | 11.7909          |
| (d) vfi-rife-then-sr (RifeOnnxVFI factor=2 -> framewise SR) | 47         | 0.503  | 93.4           | 5.8929             | 11.7909          |
| (e) sr-then-vfi-rife (framewise SR -> RifeOnnxVFI factor=2) | 47         | 1.172  | 40.1           | 5.8925             | 11.7909          |

Both tables carry the harness's full scope-note block (no PSNR/SSIM without GT; MAD pair
never alone; codec loss inside every number; rows are different pipelines; throughput not
comparable across rows; RIFE quality is the model's own). The frame-count contract held on
every VFI row: 24 input frames → (24-1)·2+1 = 47 outputs, both engines, both scenes.

## 4. Deeper diagnostic: per-pair MSD segmented around the flash

The harness aggregates `temporal_stability` over ALL consecutive pairs and does not segment
— the scene-cut-aware aggregation of V4 §2d-2 is proposed, not shipped. To preview what it
would change, a hand-run diagnostic (cv2 + the in-tree `SceneCutDetector`, threshold 28.0)
computed the mean-SQUARE-difference (MSD, gray², decoded uint8) between consecutive OUTPUT
frames of rows (b) and (d), segmented by the detector's verdict on the INPUT stream.
Mapping: output pair t = (out_t, out_t+1), t = 0..45; a cut at input interval k excludes
output pairs {2k, 2k+1}; excluded pairs are reported individually, never averaged into a
segment. Input-interval MSD is reported alongside every segment — smoothness only reads
against motion, never alone.

### 4.1 Translational: no event → one segment, nothing excluded

Detector scores on the input stream: 3.0 on all 23 intervals (max 3.02) — no cuts, so all
46 output pairs aggregate as one segment (the no-cut branch of the §2d-2 rule).

| row | segment | n | MSD mean | median | min | max | input MSD mean (motion) |
| --- | ------- | - | -------- | ------ | --- | --- | ----------------------- |
| (b) blend | pairs t=0..45 | 46 | 140.14 | 139.94 | 135.72 | 143.52 | 560.75 (intervals k=0..22) |
| (d) rife  | pairs t=0..45 | 46 | 257.13 | 252.55 | 185.30 | 361.16 | 560.75 (intervals k=0..22) |

Per-pair MSD profiles (verbatim, t=0..45):

```
(b) blend: 138.6 140.5 139.1 139.9 139.2 138.9 138.1 139.6 135.7 141.1 138.6 139.1
           137.9 139.4 138.0 138.9 138.1 139.7 137.1 139.0 138.2 138.8 137.3 142.9
           141.1 142.9 139.5 142.4 139.5 141.2 142.7 141.2 141.0 141.3 141.1 143.0
           140.0 143.5 140.2 142.7 140.5 142.6 140.4 142.7 140.5 142.5
(d) rife:  241.3 277.3 254.2 213.5 278.0 250.9 200.4 286.2 243.7 264.5 188.3 320.4
           276.5 266.4 193.1 314.6 267.7 242.4 194.3 292.8 275.4 241.6 216.3 265.2
           353.0 190.5 195.6 322.3 361.2 185.3 206.3 296.9 357.6 188.9 239.8 248.1
           295.9 238.1 200.4 308.3 298.8 212.8 197.1 322.6 355.5 188.2
```

Blend's profile is near-constant and sits at 0.250 × the input-interval MSD (140.14 /
560.75) — exactly the half-step scaling law for constant velocity (MSD ∝ displacement²).
RIFE's profile oscillates (~190-200 vs ~280-360) and averages 0.459 × input: its
synthesized midpoints deviate from the source frames more, and unevenly, than a cross-fade
does. What that means for CORRECTNESS is not measurable here (Section 5).

### 4.2 Mixed: the flash is detected, excluded, and reported

Detector scores on the input stream: 3.0-7.8 everywhere except the flash intervals —
k=11 (flash entering) 76.7 and k=12 (flash leaving) 83.2, both ≥ 28.0 → two cuts. The
exposure drift alone did not false-trigger (its ≤ ~3.9-level per-frame delta rides below
the square-motion floor of ~3.0 and stays far under threshold — consistent with the
detector's documented bias profile). Excluded output pairs: t ∈ {22, 23, 24, 25}; pre =
t=0..21 (22 pairs), post = t=26..45 (20 pairs).

| row | pre-flash MSD (t=0..21) | post-flash MSD (t=26..45) | excluded pairs t=22..25 (verbatim) | input MSD pre / post / excluded intervals |
| --- | ----------------------- | ------------------------- | ---------------------------------- | ----------------------------------------- |
| (b) blend | mean 140.90, median 140.56, min 136.92, max 147.60 | mean 142.07, median 141.95, min 138.72, max 147.31 | 0.000000, 6142.65, 0.000000, 7255.38 | pre 561.93 (k=0..10) / post 573.48 (k=13..22) / k=11: 6143.88, k=12: 7252.28 |
| (d) rife  | mean 252.90, median 255.51, min 191.08, max 318.73 | mean 259.12, median 252.27, min 187.30, max 367.15 | 0.000000, 6145.27, 0.000000, 7255.38 | pre 561.93 (k=0..10) / post 573.48 (k=13..22) / k=11: 6143.88, k=12: 7252.28 |

Per-pair MSD profile around the flash (t=20..28, verbatim):

```
(b) blend: 143.3 147.6 | 0.0 6142.6 0.0 7255.4 | 144.8 143.1 141.2
(d) rife:  234.3 255.6 | 0.0 6145.3 0.0 7255.4 | 209.1 284.6 348.2
                            ^ cut-protected interval (excluded pairs)
```

Readings:

1. **Event handling is engine-independent.** `interpolate_stream`'s cut protection (§15.4.1)
   replicates frame_a across a detected cut BEFORE any engine is consulted, so the excluded
   pairs are essentially identical for blend and RIFE (6142.65 vs 6145.27; 7255.38 vs
   7255.38; the 0.000000 pairs are decoded-identical duplicate frames). The visible
   signature — motion frozen for one transition, then the full event jump, frozen again,
   then the exit jump — is the protection's own trade-off (it refuses to blend unrelated
   scenes and pays with a one-frame freeze), not an engine property.
2. **The event dominates the unsegmented aggregate.** The 4 excluded pairs (8.7% of pairs)
   carry 69.3% (blend) / 55.5% (rife) of the total consecutive-pair squared-difference sum.
   In MAD terms (the harness's statistic): the two jump pairs are 76.85 and 83.78 MAD —
   59.1% / 59.3% of the total MAD sum. A hand-computed segmented `temporal_stability` would
   read 2.6420 (blend) / 2.6296 (rife) against the shipped unsegmented 5.9042 / 5.8929.
   The harness cannot produce those numbers today — that gap is precisely V4 §2d-2.
3. **Pre and post segments are consistent with each other** (blend 140.90 vs 142.07; rife
   252.90 vs 259.12, against input 561.93 vs 573.48): the event is localized to the excluded
   pairs and does not smear into the segments — the property aggregation-across-cuts would
   destroy. Same decoded pixels, same factor, only the engine differs elsewhere.

## 5. Interpretation (honest)

- **Where blend and RIFE agree (measured):** the frame-count contract (47/47/47 on both
  scenes), and the MAD-pair proxy — on simple constant motion the pair is indistinguishable
  between engines (1.5017/1.5017/1.5120/1.4994; 5.9042/5.9042/5.8929/5.8925), and both
  halve row (a)'s output MAD, the expected signature of doubling frame rate with half-steps.
  At the scene event they agree by construction (shared, engine-independent cut protection).
- **Where they differ (measured here):** per-pair MSD structure. Blend is uniform and obeys
  the half-step scaling; RIFE oscillates and sits ~1.8× higher on translational (257.13 vs
  140.14). This is a difference in SYNTHESIS BEHAVIOR, not a quality verdict: MSD against
  crisp source frames rewards the cross-fade's ghost (a known, expected artifact on real
  motion) as much as it penalizes a sharp-but-displaced synthesis. The harness MAD pair
  cannot see this structure at all; the MSD diagnostic can, but also cannot rank it.
- **Where they are EXPECTED to differ but these clips do NOT demonstrate it:** occlusion,
  large displacement, non-rigid motion — RIFE's supposed advantages over blending. 3 px/frame
  at 96x64 with no occluders is squarely in the regime where both engines behave; nothing
  here tests the failure modes that motivate neural VFI.
- **The explicit limitation:** both scenes are synthetic, 96x64, single-object, integer
  motion, mp4v-lossy, with a near-identity SR stage. They were built to exercise the
  measurement contract (frame counts, the MAD pair, cut detection and segmentation) — not to
  rank engines. No number in this document transfers to real footage.

## 6. Conclusion: what a future evidence upgrade needs

1. **Ground truth for the interpolated frames themselves.** The round-trip protocol
   (`docs/research/V4-TEMPORAL-CONSISTENCY.md` §3) covers source sample times only and is
   degradation-biased (synthetic, codec/sensor-blind); correctness at t=0.5 needs true
   high-frame-rate sources (§15.9's Adobe240 class) with the protocol's biases recorded.
2. **The §2d measurement layer, shipped rather than hand-run:** input-anchored flow-based
   TWE (§2d-1 — flow estimated on the INPUT stream so smoothing cannot game it, reported
   with mean flow magnitude), scene-cut-aware aggregation (§2d-2 — this record's §4 is a
   manual preview of exactly that rule: `pairs_total` / `pairs_cut_excluded` counts,
   straddling pairs never averaged in), and the bicubic noise floor (§2d-3) so a
   smoothness claim must beat a deterministic baseline. Land it in
   `realesrgan/video_metrics.py` / `scripts/video_benchmark.py`.
3. **Perceptual metrics** (LPIPS/DISTS/VMAF) stay out of scope until their dependencies are
   an explicit, licensed part of the harness — MSD/MAD numbers must not be dressed up as
   perceptual quality.
4. **Real-footage fixtures with documented events** — hard cuts, occlusion, >10 px/frame
   motion — before any (d)/(e)-vs-(b)/(c) comparison is quoted as a ranking.

Nothing above changes shipped behavior: the harness measured what it can, this record
reports what it measured, and the engines' synthesis quality remains the models' own.

## 7. Run artifacts (ephemeral, quoted verbatim above)

- Fixtures: `/tmp/vfi_evidence/translational.mp4`, `/tmp/vfi_evidence/mixed.mp4`
- Harness JSON + logs: `/tmp/vfi_evidence/selftest_{translational,mixed}.{json,log}`
- Segmented diagnostic log: `/tmp/vfi_evidence/segmented_diagnostic.log`
- Harness work dirs: `/tmp/video_benchmark_selftest_hazd4wja` (translational),
  `/tmp/video_benchmark_selftest_eu05ksri` (mixed) — output mp4s of rows (a)-(e) live there
- RIFE model: `/tmp/rife.onnx` (sha256 above; re-downloadable from the URL in §2)

The sandbox will recycle `/tmp`; the durable record is this document.
