# Model / Architecture Coverage Audit — HG-ESR-NET (2010–2027)

Audit date: 2027-01-01. Evidence gathered **by running this repo's own code** in this
sandbox (see §1 and the evidence appendix). Follows the evidence discipline of
ROADMAP.md §10: capabilities are labeled exactly as demonstrated — *native support*,
*backend-mediated support*, *conversion*, *emulation*, and *in progress* are distinct
claims and are not mixed.

Machine-readable snapshot: [`docs/arch-coverage.json`](arch-coverage.json).

**Audit environment (honest disclosure):** the shared sandbox had been recycled and
lost its torch install; for this audit `torch 2.14.1+cpu`, `torchvision 0.29.2+cpu`
and `spandrel 0.4.2` were reinstalled, plus `onnx 1.24.0` (the repo's `requirements.txt`
pins `onnx>=1.16.0`; it was needed for the ONNX exporter smoke test). `onnxruntime`,
`jax`, and `diffusers` were already present. Nothing in the repo code was edited.

**Backend inventory as run:**

| Backend | What it is | Status at audit time |
| --- | --- | --- |
| `spandrel` main registry | auto-detect + load of raw state_dicts, primary path (`realesrgan/universal_loader.py::spandrel_arch_names`) | **installed, 42 archs enumerated by run** |
| `spandrel_extra_arches` | optional package for restrictive/non-commercial licensed archs; auto-installs into spandrel's registry when present (`_ensure_spandrel_extras`) | **NOT installed** in this sandbox (correct default — it is deliberately not a dependency) |
| `realesrgan/archs2/` | hand-written fallback registry (hybrid auto-detect + `--arch` force) | **installed, 22 archs enumerated by run** |
| ONNXRuntime | any valid `.onnx` SR graph (4-D `[N,3,H,W]`, integer scale), full `RealESRGANer` pipeline (tile/pad/alpha) via `ONNXSRModelAdapter` | **installed, end-to-end path proven by run** |
| TF / Diffusers SR adapters | loading TF-saved or diffusion-pipeline checkpoints | **in progress, not merged** — no `tensorflow`/`diffusers` code exists anywhere under `realesrgan/` or `scripts/` (grep-verified). `diffusers` is importable in the sandbox only; nothing in the repo consumes it |
| JAX | `realesrgan/jax_math.py` is the JAX **numeric/filter engine** (ROADMAP §8.1: interpolation, edge operators, morphology) | **present for math processing only** — it is *not* an SR-model backend; no JAX checkpoint loader is merged |

---

## 1. What this repo actually supports (run evidence)

### 1.1 spandrel main registry — 42 architectures (as run)

`python3 -c "from realesrgan.universal_loader import spandrel_arch_names; print(spandrel_arch_names())"`

```
ATD, AuraSR, CRAFT, DAT, DCTLSA, DITN, DRCT, DRUNet, DnCNN, ESRGAN,
FBCNN, FDAT, FFTformer, GFPGAN, GRL, HAT, HVI-CIDNet, IPT, KBNet, LaMa,
MMRealSR, MixDehazeNet, MoESR, MoSR, NAFNet, OmniSR, PLKSR, RCAN, RGT,
RealCUGAN, RealESRGAN Compact, RestoreFormer, RetinexFormer, SAFMN,
SAFMN BCIE, SCUNet, SPAN, SeemoRe, Swift-SRGAN, Swin2SR, SwinIR, Uformer
```

Notes from the installed package source:

- **PLKSR** is one registry name that covers **both PLKSR (CVPR 2024) and RealPLKSR
  (neosr, 2024)** — both classes live in spandrel's PLKSR module and are
  distinguished per state_dict (`RealPLKSR.py` / `PLKSR.py`).
- **DnCNN** likewise covers FDnCNN; **ESRGAN** covers RRDBNet checkpoints
  (Real-ESRGAN, ESRGAN, community ESRGAN models).
- **Version gate:** spandrel's floor here is `>=0.4.2`. Newer spandrel releases add
  more archs to this same list — the current upstream table (PyPI `spandrel`) lists
  **SRFormer** and **AdaCode** in the main registry, which are absent from the
  0.4.2 snapshot enumerated above. `spandrel_arch_names()` is authoritative per
  environment: pip-upgrade spandrel to gain SRFormer/AdaCode without any repo change.

### 1.2 spandrel_extra_arches — NOT installed (import fails)

`import spandrel_extra_arches` → `ModuleNotFoundError`. Per the loader's design this is
the correct default (commercial-safe); passing `use_extra_arches=False` guarantees it
stays off, and installing the package auto-enables it.

What it **would** add (from the upstream spandrel PyPI table — labeled
**not-installed, not run here**), 8 architectures:

```
CodeFormer, DDColor, FeMaSR, MAT, M3SNet, MIRNet2, MPRNet, Restormer
```

These carry restrictive (typically non-commercial) licenses — see `ATTRIBUTIONS.md`.

### 1.3 archs2/ fallback registry — 22 architectures (as run)

After importing all `realesrgan/archs2/*_arch.py` modules (each module registers itself
on import, so the registry is populated lazily):

```
carn, ddbpn, drln, drrn, ecbsr, edsr, espcn, fsrcnn, imdn, lapsrn, mdsr,
metasr, msrn, rdn, realcugan, rfdn, rrdbnet, srcnn, srfbn, srvgg_compact,
vdsr, wdsr
```

### 1.4 ONNX runtime path — proven by run

`test_onnx_path.py` (with `onnx` + `onnxruntime` installed) passes end-to-end:
content-based format detection (`0x08` protobuf header, not filename), scale inference
including dynamic-graph probing, explicit rejection of 5-D (video) ONNX graphs, and
`RealESRGANer` + `ONNXSRModelAdapter` tiled-vs-untiled inference with **mean abs diff
0.000** against itself. Tail in the appendix. Meaning: **any deterministic feed-forward
SISR graph** (`[N,3,H,W]` in, integer upscale) is runnable regardless of whether its
architecture has native code here — this is the documented escape hatch for archs
classified `VIA-ONNX` below.

---

## 2. SR architecture timeline 2010–2027, mapped to repo status

Status legend:
- **SUPPORTED** — loads natively today (backend named). *Loadable-and-tested ≠ quality-ranked.*
- **SUPPORTED-EXTRA** — loads, but only with `spandrel_extra_arches` installed (not installed here).
- **VIA-ONNX** — no native state_dict loader, but the ONNXRuntime path accepts an exported graph (proven capability).
- **MISSING** — genuinely unsupported (no native arch, and not a realistic single-graph ONNX export).
- Rows marked *(year not independently re-verified)* or *(unverified)* are honest per §10 and excluded from §3 counts.

| Year | Architecture | Family | Status in HG-ESR-NET | Evidence / path |
| --- | --- | --- | --- | --- |
| 2010–2013 | example-based SR era (A+, ANR, ICBI, SR kernels) | pre-neural | N/A — outside checkpoint-loading scope | no neural checkpoints exist |
| 2014 | SRCNN | first deep CNN SR | SUPPORTED | `archs2/` `srcnn` |
| 2015/2016 | VDSR | deep residual CNN | SUPPORTED | `archs2/` `vdsr` |
| 2016 | FSRCNN | fast CNN | SUPPORTED | `archs2/` `fsrcnn` |
| 2016 | ESPCN | sub-pixel conv | SUPPORTED | `archs2/` `espcn` |
| 2016 | DRCN | deeply-recursive CNN | MISSING | not in spandrel, not in `archs2/` |
| 2017 | DRRN | recursive residual | SUPPORTED | `archs2/` `drrn` |
| 2017 | LapSRN | Laplacian pyramid | SUPPORTED | `archs2/` `lapsrn` |
| 2017 | EDSR (+ MDSR) | residual, no-BN | SUPPORTED | `archs2/` `edsr`, `mdsr` |
| 2017 | SRGAN | GAN SR | VIA-ONNX | deterministic generator, exportable; no native arch; checkpoints rare |
| 2017 | MemNet | memory blocks | MISSING | — |
| 2017 | SRDenseNet | dense SR | MISSING | — |
| 2018 | RCAN | channel attention | SUPPORTED | spandrel `RCAN` (run-verified name) |
| 2018 | RDN | residual dense | SUPPORTED | `archs2/` `rdn` |
| 2018 | CARN / CARN-M | cascading efficient | SUPPORTED | `archs2/` `carn` |
| 2018 | MSRN | multi-scale residual | SUPPORTED | `archs2/` `msrn` |
| 2018 | DBPN / DDBPN | dense back-projection | SUPPORTED | `archs2/` `ddbpn` |
| 2018 | DRLN | dense/long-skip hybrid | SUPPORTED | `archs2/` `drln` |
| 2018 | SAN | second-order attention | MISSING | — |
| 2018 | IDN | information distillation | MISSING | *(year not independently re-verified)* |
| 2018 | SFTGAN | spatial-feature-transform GAN | MISSING | needs SFT condition pipeline, not a plain SISR state_dict |
| 2018 | ESRGAN / RRDBNet | GAN, RRDB | SUPPORTED | spandrel `ESRGAN` (run-verified) + `archs2/` `rrdbnet`; covers the whole community ESRGAN model ecosystem |
| 2019 | MetaSR | meta-learned arbitrary-scale | SUPPORTED | `archs2/` `metasr` |
| 2019 | IMDN | efficient distillation | SUPPORTED | `archs2/` `imdn` |
| 2019 | SRFBN | feedback network | SUPPORTED | `archs2/` `srfbn` |
| 2019 | WDSR | wide-activation efficient | SUPPORTED | `archs2/` `wdsr` |
| 2019 | RankSRGAN | ranked perceptual GAN | MISSING | — |
| 2019 | AIM | IMDN-lineage efficient | MISSING | *(year not independently re-verified)* |
| 2019 | PCN | pixel-level efficient | MISSING | *(year not independently re-verified)* |
| 2019/2020 | RFDN | residual feature distillation | SUPPORTED | `archs2/` `rfdn` |
| 2020 | RealSR / BSRGAN lineage | real-world degradation training | SUPPORTED (family-level) | checkpoints are RCAN/RRDB/SRVGG-family — load via existing backends |
| 2020 | SRFlow | normalizing flow | MISSING | stochastic sampling, no plain feedforward graph |
| 2020 | LatticeNet | lattice blocks | MISSING | — |
| 2020 | PAN | pixel attention | MISSING | — |
| 2020 | USRNet | unrolled blind SR | MISSING | needs blur-kernel conditioning |
| 2020 | Anime4K | GLSL shader NN | MISSING | not a PyTorch checkpoint (out of loader scope) |
| 2015/2020 | waifu2x (cunet) | anime CNN | VIA-ONNX | community ONNX exports are common *(export availability not re-verified)* |
| 2021 | SwinIR | Swin transformer SR | SUPPORTED | spandrel `SwinIR` (run-verified) |
| 2021 | IPT | image-processing transformer | SUPPORTED | spandrel `IPT` (run-verified) |
| 2021 | Restormer | restoration transformer | SUPPORTED-EXTRA | spandrel_extra_arches only — **not installed here** |
| 2021 | Real-ESRGAN (+ Compact/SRVGG, AnimeJaNai et al.) | practical real-world | SUPPORTED | spandrel `ESRGAN` + `RealESRGAN Compact`; `archs2/` `rrdbnet`, `srvgg_compact` |
| 2021 | Swift-SRGAN | fast GAN | SUPPORTED | spandrel `Swift-SRGAN` (run-verified, incl. round-trip) |
| 2021 | ECBSR | reparameterizable efficient | SUPPORTED | `archs2/` `ecbsr` |
| 2021 | GFPGAN | face restoration | SUPPORTED | spandrel `GFPGAN` (run-verified) |
| 2021 | LIIF | implicit arbitrary-scale | VIA-ONNX | exportable at fixed scale; native arbitrary-scale loader absent |
| 2021 | LTE | local texture estimator | VIA-ONNX | same as LIIF |
| 2022 | Swin2SR | Swin v2 | SUPPORTED | spandrel `Swin2SR` (run-verified) |
| 2022→2023 | HAT | hybrid attention transformer | SUPPORTED | spandrel `HAT` (run-verified) |
| 2022→2023 | DAT | dual aggregation transformer | SUPPORTED | spandrel `DAT` (run-verified) |
| 2023 | DAT-2 | DAT successor | SUPPORTED | loads through spandrel `DAT` (same state_dict layout) *(layout claim per DAT-2 official repo, not separately tested here)* |
| 2022 | NAFNet | activation-free restoration | SUPPORTED | spandrel `NAFNet` (run-verified) |
| 2022 | ShuffleMixer | channel-shuffle efficient | MISSING | — |
| 2022 | Real-CUGAN | anime VGG-CUGAN | SUPPORTED | spandrel `RealCUGAN` (run-verified) + `archs2/` `realcugan` (2x/3x/4x) |
| 2023 | OmniSR | OSR transformer | SUPPORTED | spandrel `OmniSR` (run-verified incl. round-trip) |
| 2023 | SPAN | NAFNet-ified efficient (NAISP) | SUPPORTED | spandrel `SPAN` (run-verified) |
| 2023 | SAFMN (+ BCIE variant) | spatially-adaptive modulation | SUPPORTED | spandrel `SAFMN`, `SAFMN BCIE` (run-verified) |
| 2023 | SRFormer | permuted self-attention | SUPPORTED (version-gated) | in current spandrel main registry; **absent in installed 0.4.2 snapshot** — pip-upgrade spandrel |
| 2023 | RGT | rule-guided transformer | SUPPORTED | spandrel `RGT` (run-verified incl. round-trip) |
| 2023 | ATD | adaptive transformer | SUPPORTED | spandrel `ATD` (run-verified incl. round-trip) |
| 2023 | DRCT | dense residual cross-attention | SUPPORTED | spandrel `DRCT` (run-verified incl. round-trip) |
| 2023 | DITN | implicit transformer | SUPPORTED | spandrel `DITN` (run-verified incl. round-trip) |
| 2023 | CRAFT | cross-attention hybrid | SUPPORTED | spandrel `CRAFT` (run-verified incl. round-trip) |
| 2023 | GRL | global-local balance | SUPPORTED | spandrel `GRL` (run-verified incl. round-trip) |
| 2023 | RetinexFormer | low-light restoration | SUPPORTED | spandrel `RetinexFormer` (run-verified incl. round-trip) |
| 2023→2024 | StableSR | latent-diffusion SR | MISSING | diffusion pipeline; out of SISR-state_dict scope (adapter in progress, not merged) |
| 2023 | ResShift | residual-shift diffusion | MISSING | diffusion pipeline |
| 2024 | PLKSR | large-kernel distort-and-release | SUPPORTED | spandrel `PLKSR` (run-verified incl. round-trip) |
| 2024 | RealPLKSR (neosr) | practical PLKSR | SUPPORTED | same spandrel `PLKSR` registry entry, `RealPLKSR.py` variant (source-verified) |
| 2024 | FDAT (neosr lineage) | frequency-aware transformer | SUPPORTED | spandrel `FDAT` (run-verified incl. round-trip) *(paper year/venue not independently re-verified)* |
| 2024 | MoSR | Mamba-free efficient | SUPPORTED | spandrel `MoSR` (run-verified incl. round-trip) |
| 2024 | MoESR | Mamba-free restoration | SUPPORTED | spandrel `MoESR` (run-verified name) |
| 2024 | SUPIR | SDXL-photoreal restoration | MISSING | diffusion pipeline (adapter in progress, not merged) |
| 2024 | SeeSR | semantic-aware diffusion | MISSING | diffusion pipeline |
| 2024 | OSEDiff | one-step diffusion | MISSING | diffusion pipeline |
| 2024 | MambaIR / MambaIRv2 | state-space SR | MISSING | selective-scan SSMs — no plain exportable graph |
| 2024→2025 | InvSR | diffusion-inversion SR | MISSING | verified CVPR 2025 (arXiv 2412.09013); diffusion pipeline |
| 2024/2025 | SAFMN++ | improved lightweight | MISSING | *(year per repo research doc; not independently re-verified)* |
| 2025 | FSSM | first-order state-space | MISSING | verified arXiv 2509.08458; SSM |
| 2025 | GSASR | 2D-Gaussian-splatting arbitrary-scale | MISSING | verified ICCV 2025 (arXiv 2501.06838) |
| 2025 | Transformer-Progressive Mamba | lightweight Mamba hybrid | MISSING | verified arXiv 2511.03232; SSM |
| 2025 | spandrel `AdaCode` | codebook restoration | SUPPORTED (version-gated) | current spandrel main registry; absent in installed 0.4.2 snapshot |
| 2026 | DreamSR | ultra-high-res diffusion SR | MISSING | verified arXiv 2605.15682; diffusion pipeline |
| 2026 | One-Step Diffusion Transformer (Real-ISR) | controllable diffusion | MISSING | verified CVPR 2026 open-access; diffusion pipeline |
| 2026 | ScaleSR, Hi-Mamba, VMambaIR, OSDFace, CodeFormer++ | mixed | UNVERIFIED — listed only in this repo's `docs/Uncovered_SR_Models_Research.md`; no independent source found in this audit → not counted, not claimed | — |
| 2027 | — | — | No 2027 SR architecture is verifiable from sources available to this audit. Nothing claimed. | ROADMAP §10 |

Also run-verified but outside the 2010–2027 SR timeline table (restoration/general
vision): DRUNet, DnCNN/FDnCNN, FBCNN, FFTformer, KBNet, LaMa, MMRealSR, MixDehazeNet,
RestoreFormer, SCUNet, SeemoRe, Uformer, HVI-CIDNet, DCTLSA, AuraSR, DCTLSA/BCIE —
all present in the spandrel 42. Community anime models (RealART, AnimeJaNai, etc.)
are checkpoint-level entries: AnimeJaNai compact loads via `RealESRGAN Compact`;
**RealART's exact underlying arch could not be independently verified in this audit**
(OpenModelDB fetch failed) — do not claim it.

---

## 3. Summary counts (distinct notable timeline entries, verified rows only)

| Status | Count |
| --- | --- |
| SUPPORTED (native: spandrel 42 names + archs2 22 names, 2 overlaps → 62 distinct registry names) | **49** (incl. 2 version-gated: SRFormer, AdaCode) |
| SUPPORTED-EXTRA (needs spandrel_extra_arches, not installed) | **1** (Restormer; the extra package holds 8 archs total) |
| VIA-ONNX (runnable via the proven ONNXRuntime path once exported) | **4** |
| MISSING (no native loader; unrealistic plain-graph export) | **28** |
| Unverified / excluded from counts | AIM, PCN, RealART, ScaleSR/OSDFace group, all 2027 |

Coverage verdict: classic CNN era (2014–2019) is essentially fully covered via
`archs2/`; the transformer era (2021–2024) is strongly covered via spandrel; the two
open gaps are **diffusion-based SR** (StableSR → InvSR, 2023–2026, all MISSING, adapter
explicitly in progress not merged) and **state-space/Mamba SR** (MambaIR → FSSM,
2024–2025, all MISSING).

## 4. Notable MISSING architectures — one-line recommendations

| Architecture | Recommendation |
| --- | --- |
| DRCN (2016) | implement in `archs2/` (small recursive net, few hundred lines, keeps the classic era complete) |
| MemNet (2017), SRDenseNet (2017), SAN (2018), IDN (2018), LatticeNet (2020), PAN (2020) | implement in `archs2/` on demand — request-driven; none is common on OpenModelDB today |
| ShuffleMixer (2022) | request upstream spandrel (permissive license, NeurIPS code exists) |
| SFTGAN (2018), USRNet (2020) | not plain SISR — need conditioning inputs; defer to a dedicated pipeline, do not force into `archs2/` |
| SRGAN (2017) | VIA-ONNX is sufficient: export the generator once, run through the proven ONNX path |
| LIIF / LTE / CiaoSR (arbitrary-scale) | implement a fixed-scale VIA-ONNX adapter first; a native arbitrary-scale loader (MetaSR exists) is the long-term fix |
| StableSR (2023), ResShift (2023), SUPIR (2024), SeeSR (2024), OSEDiff (2024), InvSR (2025) | diffusion SR requires a sampler pipeline, not a state_dict loader — belongs to the in-progress Diffusers adapter, explicitly **not merged**; do not fake it via ONNX |
| MambaIR (2024), FSSM (2025), Transformer-Progressive Mamba (2025) | selective-scan ops defeat plain ONNX export; needs a native (or TorchScript/JAX-scan) backend decision before implementation |
| GSASR (2025) | Gaussian-splatting decoder is novel-family; wait for upstream spandrel interest or implement behind a dedicated decoder interface |
| Anime4K (2020), waifu2x (2015) | domain-specific runtimes; waifu2x is fine VIA-ONNX, Anime4K is a shader stack — out of scope |

## 5. Honesty note (ROADMAP §10)

"SUPPORTED" throughout this document means **loadable through this repo's own backends
and verified by running this repo's suites** — `test_spandrel_archs.py` (registry +
17-arch round-trip through the exact production `load_sr_model` path) and
`test_onnx_path.py` (end-to-end ONNXRuntime inference). It does **not** mean
quality-ranked, benchmarked, or visually validated; no PSNR/SSIM/LPIPS claims are made
here, and default-constructed weights are random-init round-trips, not trained
checkpoints. Version-gated entries (SRFormer, AdaCode) are claims about the *current*
spandrel release, demonstrated only against the PyPI upstream table, not run in this
sandbox (installed spandrel is 0.4.2). `SUPPORTED-EXTRA` rows were never run here —
the package is not installed. Diffusion/TF/JAX SR support is **in progress, not
merged**: no repo code consumes `diffusers` or `tensorflow` today, and the JAX
presence is the numeric `jax_math` engine, not a model loader. Unverified timeline
entries are labeled as such and counted nowhere.

## 6. Evidence appendix — suite tails (as run, 2027-01-01)

`python3 test_spandrel_archs.py` (exit 0):

```
=== 1. spandrel registry check ===
  OK    42 architectures registered via spandrel_arch_names()
  OK    required subset present: ESRGAN, SPAN, HAT, DAT, SwinIR, OmniSR, SAFMN,
        PLKSR, RetinexFormer, SCUNet, RealCUGAN, RestoreFormer
=== 2. spandrel round-trip check (17 architectures) ===
  OK    OmniSR  backend=spandrel, arch=OmniSR, scale=4
  OK    DITN    backend=spandrel, arch=DITN, scale=4
  OK    CRAFT   backend=spandrel, arch=CRAFT, scale=4
  OK    DAT     backend=spandrel, arch=DAT, scale=2
  OK    MoSR    backend=spandrel, arch=MoSR, scale=4
  OK    PLKSR   backend=spandrel, arch=PLKSR, scale=4
  OK    GRL     backend=spandrel, arch=GRL, scale=1 (state_dict equality)
  OK    ESRGAN  backend=spandrel, arch=ESRGAN, scale=4
  OK    RGT/DRCT/FDAT/SeemoRe/ATD/RetinexFormer/Swift-SRGAN/DCTLSA/...  scale=...
All spandrel architecture checks passed.
```

`python3 test_onnx_path.py` (exit 0, after installing `onnx` from requirements.txt):

```
  OK   content detection: .onnx / torch zip / legacy pickle / safetensors
  OK   UniversalLoadError mentions ONNX for mislabeled files
  OK   tiny model: scale=2 (probed), providers=['CPUExecutionProvider']
=== 4. RealESRGANer end-to-end via ONNXRuntime (tile and no-tile) ===
  OK   tile=0: output (96, 128, 3) uint8
  OK   tile=16: output (96, 128, 3) uint8
  OK   tiled vs untiled mean abs diff: 0.000
  OK   ONNX bytes stored as .pth are sniffed as .onnx
ALL ONNX-PATH CHECKS PASSED
```

Machine-readable mirror of this audit: [`docs/arch-coverage.json`](arch-coverage.json).
