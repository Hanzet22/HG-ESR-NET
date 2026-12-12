# Uncovered Super-Resolution Model Types (2015–2026)

Research notes on image Super-Resolution (SR) architectures and model families that are **not yet covered** by the current support in **HG-ESR-NET**:

- **Spandrel** (primary loader, ~42 architectures, 52 with `spandrel_extra_arches`)
- **archs2/** fallback registry (RRDBNet, SRVGGCompact, RealCUGAN, CARN, MSRN, EDSR, MDSR, SRCNN, FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN, DDBPN, ECBSR, SRFBN, MetaSR, RFDN, IMDN, WDSR, DRLN, etc.)

This document focuses on notable models and architectural families from **2015 to 2026** that fall outside the above coverage. It is intended as a reference for potential future support, integration research, or documentation.

> **Note**: Spandrel evolves; some of the models listed below may be added in newer Spandrel versions. Always check the latest Spandrel README and source for the most up-to-date support list.

---

## 1. Classic CNN-based Models (2015–2018) — Partially Covered or Gaps

Many early models are already in `archs2/` or Spandrel. Remaining gaps include:

| Model | Year | Key Paper / Notes | Why Not Covered |
|-------|------|-------------------|-----------------|
| **DRCN** | 2016 | Deeply-Recursive Convolutional Network | Recursive structure; not in standard registries |
| **MemNet** | 2017 | Memory Network for image restoration | Persistent memory blocks |
| **IDN** | 2018 | Information Distillation Network | Lightweight distillation design |
| **CARN-M** | 2018 | Cascading Residual Network (mobile) | Variants of CARN may differ |
| **SAN** | 2018 | Second-order Attention Network | Non-local + second-order stats |
| **RCAN** | 2018 | Residual Channel Attention Network | Supported in recent Spandrel (check version) |

---

## 2. GAN & Perceptual Models (2018–2021)

Spandrel covers ESRGAN / Real-ESRGAN / BSRGAN family well. Gaps:

| Model | Year | Notes |
|-------|------|-------|
| **SRGAN** (original) | 2017 | Precursor to ESRGAN; often converted to RRDB |
| **ESRGAN+** variants | 2019+ | Some community variants may need extra detection |
| **RankSRGAN** | 2019 | Ranking-based perceptual loss |
| **SPSR** | 2020 | Structure-Preserving Super-Resolution |
| **RealSR** (non-ESRGAN arch) | 2020 | Some RealSR models use different backbones |

---

## 3. Transformer & Attention-based Models (2021–2024)

Spandrel has strong coverage: SwinIR, Swin2SR, HAT, DAT, SRFormer, RGT, OmniSR, SPAN, ATD, etc.

Remaining or newer gaps:

| Model | Year | Key Features | Status |
|-------|------|--------------|--------|
| **IPT** | 2021 | Image Processing Transformer | Supported in Spandrel |
| **Restormer** | 2021 | Multi-Dconv Head Transposed Attention | Extra arches |
| **GRL** | 2022 | Global & Local | Supported |
| **DRCT** | 2023 | Dual Residual Connection Transformer | Supported |
| **CRAFT** | 2023 | Cross-scale Attention | Supported |
| **Newer hybrid** | 2024–2026 | Various Mamba + Transformer hybrids | Often not yet in Spandrel |

---

## 4. Diffusion-based & Generative SR Models (2022–2026)

These are largely **not** covered by Spandrel (which focuses on deterministic CNN/Transformer loaders). They usually require specialized pipelines (tiling, ControlNet, latent diffusion, etc.).

| Model / Family | Year | Notes | Practical Notes |
|----------------|------|-------|-----------------|
| **StableSR** | 2023 | Latent diffusion + ControlNet | Needs SD pipeline |
| **SUPIR** | 2024 | SDXL-based restoration | Non-commercial research license |
| **DiffBIR** | 2023 | Blind image restoration | Multi-stage |
| **SeeSR** | 2024 | Semantic-aware | |
| **ScaleSR** | 2026 | Tiling-free 4K one-step pixel diffusion | Very recent |
| **FLUX Tile / ControlNet Upscale** | 2024–2026 | Generative upscaling | High VRAM, tunable denoise |
| **One-step diffusion SR** | 2024–2026 | Various distilled models | Fast but quality trade-offs |

---

## 5. Lightweight & Efficient Architectures (2020–2026)

| Model | Year | Focus |
|-------|------|-------|
| **IMDN** | 2019 | Already in archs2 |
| **RFDN** | 2020 | Already in archs2 |
| **LatticeNet** | 2020 | Lattice blocks |
| **BSRN** | 2022 | Blueprint Separable Residual Network |
| **PFT / CATANet** | 2025 | Progressive Focused / Content-Aware Token Aggregation |
| **Various MobileSR** | 2023–2026 | Designed for edge devices |

---

## 6. Video Super-Resolution & Temporal Models

Spandrel and the current loader are primarily for **single-image** SR. Video models are generally uncovered:

- **EDVR**, **BasicVSR**, **BasicVSR++**, **IconVSR**
- **VRT**, **RVRT**
- **AnimeSR** family
- Temporal-aware diffusion models

---

## 7. Arbitrary-Scale & Continuous Models

| Model | Year | Notes |
|-------|------|-------|
| **MetaSR** | 2019 | Already supported in archs2 |
| **LIIF** | 2021 | Local Implicit Image Function |
| **LTE** | 2022 | Local Texture Estimator |
| **CiaoSR** | 2023 | Continuous-scale |
| **Arbitrary-scale diffusion** | 2024+ | Emerging |

---

## 8. Other Specialized Families

- **Face-specific** beyond GFPGAN / CodeFormer / RestoreFormer (already in Spandrel / extra)
- **Anime / Illustration specialized** (beyond RealCUGAN / Anime4K ports)
- **Remote sensing / Satellite SR**
- **Medical image SR**
- **Text / Document SR** (e.g., for OCR improvement)
- **Mamba-based SR** (2024–2026) — state-space models replacing attention

---

## Recommendations for Future Support in HG-ESR-NET

1. **Priority for Spandrel alignment**: Keep Spandrel + `spandrel_extra_arches` up to date. Most deterministic SOTA models land here first.
2. **archs2 expansion**: Add detection for remaining classic models that still appear on OpenModelDB (DRCN, MemNet, IDN, SAN, LatticeNet, etc.).
3. **Diffusion support** (harder): Would require a separate inference path (not pure PyTorch `nn.Module` loading). Consider optional integration with Stable Diffusion pipelines or dedicated one-step models.
4. **Documentation**: Link popular community models that *do* work via current loaders (many ESRGAN/SwinIR/HAT variants already do).
5. **Testing**: Use `test_universal_loader.py` + OpenModelDB samples to verify new detections.

---

## References & Useful Resources

- [Spandrel GitHub](https://github.com/chaiNNer-org/spandrel)
- [OpenModelDB](https://openmodeldb.info)
- Awesome Super-Resolution lists (various GitHub repos)
- Papers with Code – Super Resolution
- Recent surveys on CNN / Transformer / Diffusion SR (2024–2026)

---

*Last updated: December 2026*  
*This is a living research document. Contributions welcome via PR.*
