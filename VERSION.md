# Version History

This file tracks what changed between versions of **HG-ESR-NET**, so future
updates (V1.3, V2, etc) have a clear record of what came before and why.

Format: newest first. Each entry lists what changed, not implementation
detail - see git commit history / `ATTRIBUTIONS.md` for the technical and
attribution specifics.

---

## V1.3.30

**Added**
- **VQFR v1 + v2** (`realesrgan/archs2/vqfr_arch.py`, Apache-2.0) - the
  TencentARC VQ-dictionary blind face restoration pair, transcribed from the
  official repo covering BOTH inference networks with the exact demo configs:
  VQFRv1 (per-level VQ encoder/decoder, UpDownSample cond alignment,
  L2VectorQuantizerKmeans 1024x256 codebook) and VQFRv2 (Predict/Nearest
  token selection over the 16x16 codebook grid with the deformable
  TextureWarpingModule stack). All hyperparameters inferred from the
  checkpoint; einops replaced by exact view-preserving permutes, the CUDA-only
  deform-conv replaced by the torchvision op, timm trunc_normal_ transcribed
  verbatim. Registered as `vqfrv1` / `vqfrv2`; 12 regression tests.
  **Verified bitwise vs the official code on CPU: v1 + v2 forward and
  arch.build across Predict/Nearest - all max abs diff 0.0.**
- **SOUP-GAN** (`realesrgan/archs2/soupgan_arch.py`, BSD-3-Clause) - the Mayo
  2.5D MRI/CT thick-slice refinement GAN, structure-exact PyTorch transcription
  of the official TensorFlow SavedModels (Thick-to-thin + Thin-to-thin): 5
  attention branches blended by the official (B,5) attention_indexes Dot, a
  14-conv 32-channel 3x3x3 trunk, 5 re-blended output heads, global residual.
  Torch module names ARE the official TF variable names (conv3d..conv3d_37);
  new `scripts/convert_soupgan_tf.py` converts the SavedModels to .pth.
  Registered as `soupgan`; 8 regression tests. **Verified vs the official TF
  SavedModels on identical inputs: max abs diff ~7e-7 relative at the official
  0..10000 intensity scale on both models** (TF vs PyTorch CPU conv kernels
  differ, so this is a measured equivalence, honestly not bit-exact).
- **Anime4K** (`realesrgan/archs2/anime4k_arch.py`, MIT) - the bloc97 v3.2
  Upscale-CNN-x2 realtime anime family ported from the official GLSL shaders:
  S and M variants embedded verbatim (every float the exact shader decimal,
  float32 round trip 0.0), L/VL/UL loadable via the new
  `scripts/convert_anime4k_glsl.py` (GLSL parser with exact M*v product
  semantics, DAG wiring carried in the converter payload). Model-free family
  like FSR 1: `--arch anime4k` (+ `--arch-opt variant=s|m`), converter
  payloads auto-detect; scale 2. Registered as `anime4k`; 9 regression tests.
  **Verified against an independent literal emulation of the shader semantics
  (explicit taps, GLSL orientation, scatter pixel-shuffle): S/M/L all max abs
  diff <= 3e-07.**
- Universal loader wired for all three (fallback imports + docstring lists).

**Changed**
- ATTRIBUTIONS.md: at-a-glance count 44 -> 47; transcription-table rows for
  the three new files; roadmap rows VQFR / SOUP-GAN / Anime4K moved from
  documented-only to shipped; documentation-wave addendum updated (the
  remaining documented-only families: BasicVSR/EDVR, DiffBIR, StableSR,
  SUPIR, GPEN, MFQEv2.0, Self-Exemplar, KAN-SR, CinCGAN, NeRF-SR,
  DLSS 4 / FSR 4 / XeSS - each with its recorded reason: diffusion pipelines
  needing external SD checkpoints, no license, no official code, or per-scene
  optimization); licensing-note rows for the three new files.
- README x3: version badge 1.3.30 + fallback-registry lists extended.

**Image-section status**: every audited image family is now shipped or
documented-only with a recorded, verified reason.

---

## V1.3.29

**Changed**
- MambaIRv2 documentation wave: README x3 version badge 1.3.29 +
  fallback-registry lists extended through the MambaIRv2 wave
  (`mambairv2_arch.py`, CVPR 2025 attentive SSM, shipped in V1.3.28's
  code wave with the V1.3.28 ATTRIBUTIONS addendum). VERSION.md entry added
  retroactively for the record.

---

## V1.3.28

**Changed**
- ATTRIBUTIONS.md documentation wave for the remaining Full-Run audit
  rows: every family now has a re-verified (December 2026) license status
  plus its recorded source. Newly re-verified this wave: BasicVSR lineage
  (Apache-2.0, source = MMagic + Pami-VSR), DiffBIR (Apache-2.0 verified
  verbatim), StableSR (S-Lab 1.0), SUPIR (custom non-commercial),
  VQFR (Apache-2.0 code, weight license tracked in their issue #41),
  GPEN (no LICENSE - the author removed the README License section),
  Anime4K (MIT, shader-based, no .pth state_dict), SOUP-GAN (BSD-3,
  2.5D multi-slice), MFQEv2.0 (Apache-2.0, repo archived March 2025),
  Self-Exemplar (no LICENSE, MATLAB), KAN-SR (no official SR code at
  all), CinCGAN (no official repo, community impls unlicensed),
  NeRF-SR (no LICENSE, per-scene optimization - not loader-applicable),
  DLSS 4 / FSR 4 / XeSS (proprietary vendor weights). Shipped members of
  the audited table remain DPIR / MambaIR / LatticeNet (V1.3.27).

---

## V1.3.27

**Added**
- DPIR (Plug-and-Play Image Restoration with Deep Denoiser Prior, IEEE
  TPAMI 2021) in the `archs2/` fallback registry: `dpir_arch.py`,
  transcribed from the official MIT implementation (cszn/DPIR, "Copyright
  (c) 2020 Kai Zhang", verified verbatim December 2026). The DRUNet
  denoiser prior (UNetRes, bias-free, noise-level map concatenated as the
  extra input channel; released drunet_gray.pth / drunet_color.pth load
  strict) plus the parameter-free HQS loop with the official cv2 bicubic
  initialization, get_rho_sigma schedule, closed-form FFT data step
  (modern complex-torch utils_sisr verbatim), modulo-16 denoiser padding
  and the optional x8 self-ensemble. sf / kernel / noise level are
  run-time inputs. Verified bitwise vs the official code on CPU (trunk
  variants, schedule, data step, full 24-iteration loop with and without
  x8 - all max abs diff 0.0).
- MambaIR (ECCV 2024 state space model) in the `archs2/` fallback
  registry: `mambair_arch.py`, transcribed from the official Apache-2.0
  implementation (csguoh/MambaIR, LICENSE verified December 2026). The
  fused CUDA `mamba_ssm` dependency (not importable on CPU) is replaced by
  a pure-PyTorch transcription of the authors' own `selective_scan_ref`
  reference - same op sequence, documented deviation. Covers all released
  head variants (pixelshuffle SR x2/x3/x4, pixelshuffledirect lightweight,
  restoration '') and both residual connections, all hyperparameters
  inferred from the checkpoint. Verified bitwise vs the official code
  driven by its own selective_scan_ref on CPU (all max abs diff 0.0).
- LatticeNet (ECCV 2020 lightweight) in the `archs2/` fallback registry:
  `latticenet_arch.py`. The paper authors never released code; the only
  public PyTorch implementation (ymff0592/super-resolution) carries **no
  LICENSE file** (verified absent, 404, December 2026) - implemented with
  the NON-COMMERCIAL treatment and the source recorded in
  ATTRIBUTIONS.md per the no-license policy. Lattice Blocks with the CC
  mean+std attention and the backward TDM fusion; x2/x3/x4 scales
  inferred from the checkpoint. Verified bitwise vs the reference
  implementation on CPU (max abs diff 0.0).
- `tests/test_dpir_arch.py` (26 tests), `tests/test_mambair_arch.py`
  (18 tests) and `tests/test_latticenet_arch.py` (17 tests): registry
  round trips, detect confidence/rejection matrices, hyperparameter
  inference, official-quirk fidelity (CC unbiased std, LeakyReLU(0.05),
  x8 augment table, HQS schedule, SS2D manual-recurrence check).

**Changed**
- ATTRIBUTIONS.md: fallback-table rows for DPIR / MambaIR / LatticeNet;
  roadmap entries moved to shipped (DPIR, MambaIR) and verified-absent +
  NON-COMMERCIAL shipped (LatticeNet, source recorded despite no
  detectable license); licensing-note rows for the three new files;
  at-a-glance count 40 -> 43. README x3: version badge 1.3.27 + fallback
  registry lists extended.

---

## V1.3.26

**Added**
- RLFN (Residual Local Feature Network, ECCV 2022 Workshops / AIM,
  arXiv:2205.05674) in the `archs2/` fallback registry: `rlfn_arch.py`,
  transcribed from the official Apache-2.0 implementation
  (bytedance/RLFN, "Copyright 2022 ByteDance", verified against the
  LICENSE file in December 2026 - completing the roadmap's "partially
  verified" entry). Covers all three variants the authors released - RLFN
  (6 RLFB blocks, 52 features), RLFN_S (48 features) and the NTIRE 2022
  Efficient SR winner RLFN_Prune (4 blocks, separate mid_channels) - all
  inferred from the checkpoint. Verified bitwise-identical to the official
  code on CPU for all three variants (max abs diff 0.0).
- `tests/test_rlfn_arch.py` - 19 regression tests: registry round trip,
  detect confidence for all three variants, RFDB/RFDN cross-rejection in
  both directions, wrapped checkpoints, hyperparameter + scale inference,
  official LeakyReLU(0.05) slope, ESA dead-relu fidelity.

**Changed**
- README x3, `universal_loader.py` docstring + fallback log message, and
  `test_universal_loader.py` registry check now list RLFN; ATTRIBUTIONS.md
  gains the RLFN row and the roadmap entry moves from "partially verified /
  later" to shipped (V1.3.26).

---

## V1.3.25

**Added**
- MWCNN (Multi-level Wavelet-CNN, CVPR 2018 Workshops) in the `archs2/`
  fallback registry: `mwcnn_arch.py`, transcribed from the author's official
  PyTorch implementation (lpj0/MWCNN_PyTorch - the network class is named
  "BSR" there - plus model/common.py DWT/IWT/BBlock). Covers the official
  F160 configuration (the "MWCNN_Haart_SRx" models) plus community F64/RGB
  and BN variants via checkpoint inference; VDSR-style pre-upsample
  semantics (feed an already bicubic-upscaled image at target resolution,
  scale-agnostic, even H/W required). Verified bitwise-identical to the
  official code on CPU (max abs diff 0.0 at 32x32, 16x24, 48x40 inputs).
- **NON-COMMERCIAL flag**: neither official repo (lpj0/MWCNN MatConvNet nor
  lpj0/MWCNN_PyTorch) carries a LICENSE file or a license statement
  (verified December 2026) - implemented per the owner's standing decision
  and marked in ATTRIBUTIONS.md and the arch docstring.
- `tests/test_mwcnn_arch.py` - 18 regression tests: registry round trip,
  detect confidence matrix (F160 / F64 / RGB / BN / wrapped / rejection
  cases), hyperparameter inference, odd-size rejection, DWT/IWT round trip
  and channel layout.

**Changed**
- README x3, `universal_loader.py` docstring + fallback log message, and
  `test_universal_loader.py` registry check now list MWCNN; ATTRIBUTIONS.md
  gains the MWCNN row and the roadmap entry moves from "next wave - flagged"
  to shipped (V1.3.25 - NON-COMMERCIAL flagged).

---

## V1.3.24

**Added**
- BSRN (Blueprint Separable Residual Network, ECCV 2022 Workshops / AIM,
  arXiv:2205.05996) in the `archs2/` fallback registry: `bsrn_arch.py`,
  transcribed from the official MIT implementation (xiaom233/BSRN,
  "Copyright (c) 2022 Hoven Li", verified against the LICENSE file in
  December 2026). Covers both variants the authors released - BSRN
  x2/x3/x4 (ESDB blocks, Conv2d 1x1 pointwise) and BSRN-S (RFDNFINALB5:
  nn.Linear pointwise, RFDB blocks with the learnable cw gain) - verified
  bitwise-identical to the official code on CPU for all three shipped
  checkpoints (max abs diff 0.0 at x2/x3/x4 and BSRN-S x4).
- `tests/test_bsrn_arch.py` - 12 regression tests: registry round trip,
  detect confidence for both pointwise flavours, BSConvS rejection,
  wrapped-checkpoint loading, hyperparameter inference, output shape /
  determinism.

**Changed**
- README x3, `universal_loader.py` docstring + fallback log message, and
  `test_universal_loader.py` registry check now list BSRN; ATTRIBUTIONS.md
  gains the BSRN row and the roadmap entry moves from "later" to shipped.

---

## V1.3.23

**Added**
- Arbitrary-scale (continuous magnification) support in the `archs2/`
  fallback registry: `liif_arch.py` (LIIF, CVPR 2021) and `lte_arch.py`
  (LTE, CVPR 2022), transcribed from the official BSD-3-Clause
  implementations with strict key matching. Official configurations
  (edsr-baseline / edsr r32f256 / rdn-B encoders, lte-full) verified
  bitwise-identical to the official code on CPU - max abs diff 0.0 at x4
  and x2.5. RCAN/SwinIR-encoder variants are detected-and-rejected with a
  clear message until their follow-up stage. One LIIF/LTE checkpoint can
  upscale by any factor, including fractional scales, per call
  (`forward(x, out_scale=...)`).
- Model-type licensing research section in ATTRIBUTIONS.md: before each
  family from docs/Uncovered_SR_Models_Research.md is transcribed, the
  license its creator attached is recorded exactly as stated (verified
  December 2026) - the roadmap table covers LIIF, LTE, MWCNN, MambaIR,
  BasicVSR/++/EDVR, DiffBIR, StableSR, SUPIR, VQFR, GPEN, waifu2x, Anime4K,
  RLFN, BSRN, LatticeNet, SRFlow, ZSSR, TTSR, DPSR/DPIR, ISTA-Net.
- `tests/test_implicit_archs.py` - 16 regression tests: registry round trip
  (raw/params_ema/params/state_dict wrapping), detect-rejection matrix
  (LIIF vs LTE vs EDSR vs RCAN-encoder), float-scale output, chunked-query
  equivalence, output range/determinism.

**Changed**
- README x3, `universal_loader.py` docstring + fallback log message, and
  `test_universal_loader.py` registry check now list LIIF and LTE.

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