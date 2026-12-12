# Full Research: Uncovered Super-Resolution Model Types (2015–2026)

## Executive Summary

Dokumen ini merupakan hasil riset komprehensif terhadap model-model dan keluarga arsitektur Super-Resolution (SR) yang **belum tercover** oleh HG-ESR-NET, dengan mempertimbangkan:
- **Spandrel** (primary loader, ~42+ arsitektur, 52+ dengan `spandrel_extra_arches`)
- **`archs2/`** fallback registry (RRDBNet, SRVGGCompact, RealCUGAN, CARN, MSRN, EDSR, MDSR, SRCNN, FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN, DDBPN, ECBSR, SRFBN, MetaSR, RFDN, IMDN, WDSR, DRLN, dll.)

Fokus pada rentang tahun **2015–2026**, mencakup model-model yang belum masuk ke dalam cakupan loader utama.

---

## 📊 Status Coverage HG-ESR-NET Saat Ini

### Sudah Tercover (Spandrel):
ESRGAN/RRDBNet, SRVGGCompact, SPAN, OmniSR, SAFMN, HAT, DAT, SwinIR, Swin2SR, SRFormer, RGT, DRCT, ATD, RealCUGAN, PLKSR/RealPLKSR, RestoreFormer, RetinexFormer, SCUNet, GRL, DITN, SeemoRe, MoSR, MoESR, DCTLSA, RCAN, FDAT, AuraSR, GFPGAN, CodeFormer, CRAFT, IPT, FeMaSR, MM-RealSR, Swift-SRGAN, AdaCode, KBNet, NAFNet, Restormer, FFTformer, M3SNet, MPRNet, MIRNet2, DnCNN, FDnCNN, DRUNet, FBCNN, DDColor, MixDehazeNet, LaMa, MAT

### Sudah Tercover (archs2/ fallback):
RRDBNet, SRVGGCompact, RealCUGAN 2x/3x/4x, CARN, MSRN, EDSR, MDSR, SRCNN, FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN, DDBPN, ECBSR, SRFBN, MetaSR, RFDN, IMDN, WDSR, DRLN

---

## 1. Classic CNN-based Models (2015–2018) — Gaps

| Model | Year | Key Paper / Notes | Status |
|-------|------|-------------------|--------|
| **DRCN** | 2016 | Deeply-Recursive Convolutional Network | ❌ Belum tercover |
| **MemNet** | 2017 | Memory Network for image restoration | ❌ Belum tercover |
| **IDN** | 2018 | Information Distillation Network | ❌ Belum tercover |
| **CARN-M** | 2018 | Cascading Residual Network (mobile variant) | ❌ Belum tercover |
| **SAN** | 2018 | Second-order Attention Network | ❌ Belum tercover |
| **RCAN** | 2018 | Residual Channel Attention Network | ✅ Sudah di Spandrel v0.4.1+ |
| **SRDenseNet** | 2017 | DenseNet-based SR | ❌ Belum tercover |
| **DnCNN** | 2017 | Denoising CNN (SR variant) | ✅ Sudah di Spandrel |
| **VDSR** | 2016 | Very Deep SR | ✅ Sudah di archs2/ |
| **DRCN** | 2016 | Deeply-Recursive Convolutional Network | ❌ Belum tercover |

---

## 2. GAN & Perceptual Models (2018–2021) — Gaps

| Model | Year | Notes | Status |
|-------|------|-------|--------|
| **SRGAN** (original) | 2017 | Precursor to ESRGAN | ❌ Belum tercover |
| **ESRGAN+** variants | 2019+ | Community variants | ❌ Belum tercover |
| **RankSRGAN** | 2019 | Ranking-based perceptual loss | ❌ Belum tercover |
| **SPSR** | 2020 | Structure-Preserving Super-Resolution | ❌ Belum tercover |
| **RealSR** (non-ESRGAN arch) | 2020 | Different backbones | ❌ Belum tercover |
| **Beby-GAN** | 2020 | GAN-based perceptual SR | ❌ Belum tercover |
| **USRNet** | 2020 | Unified SR network (deblur+SR) | ❌ Belum tercover |
| **DAN** | 2020 | Deformable Attention Network | ❌ Belum tercover |
| **PDNN** | 2020 | Progressive Dense Network | ❌ Belum tercover |
| **HiNet** | 2021 | Hierarchical network | ❌ Belum tercover |

---

## 3. Normalizing Flow-based SR (2020–2023) — MAJOR GAP

Keluarga ini **sepenuhnya belum tercover** oleh Spandrel karena arsitekturnya fundamentally berbeda (bukan CNN/Transformer deterministik).

| Model | Year | Notes | Status |
|-------|------|-------|--------|
| **SRFlow** | 2020 | Flow-based conditional distribution learning | ❌ Belum tercover |
| **HCFlow** | 2021 | Hierarchical Conditional Flow (unified SR + rescaling) | ❌ Belum tercover |
| **SRFlow-DA** | 2021 | SRFlow with Deep Convolutional Block | ❌ Belum tercover |
| **Noise Conditional Flow** | 2021 | Noise Conditional Flow Model for SR | ❌ Belum tercover |
| **LINF** | 2023 | Local Implicit Normalizing Flow (arbitrary-scale) | ❌ Belum tercover |
| **FS-NCSR** | 2022 | Frequency Separation NCSR | ❌ Belum tercover |

---

## 4. Transformer & Attention-based Models (2021–2024) — Partial Gaps

Spandrel sudah sangat kuat di area ini. Sisa celah:

| Model | Year | Key Features | Status |
|-------|------|--------------|--------|
| **IPT** | 2021 | Image Processing Transformer | ✅ Sudah di Spandrel |
| **Restormer** | 2021 | Multi-Dconv Head Transposed Attention | ✅ Sudah di Spandrel (extra) |
| **Uformer** | 2022 | U-shaped Transformer | ✅ Sudah di Spandrel |
| **NAFNet** | 2022 | Nonlinear Activation Free Network | ✅ Sudah di Spandrel |
| **SwinIR** | 2021 | Swin Transformer for SR | ✅ Sudah di Spandrel |
| **Swin2SR** | 2022 | Swin Transformer v2 | ✅ Sudah di Spandrel |
| **HAT** | 2023 | Hybrid Attention Transformer | ✅ Sudah di Spandrel |
| **DAT** | 2023 | Dual Aggregation Transformer | ✅ Sudah di Spandrel |
| **SRFormer** | 2023 | | ✅ Sudah di Spandrel |
| **RGT** | 2023 | | ✅ Sudah di Spandrel |
| **OmniSR** | 2023 | | ✅ Sudah di Spandrel |
| **SPAN** | 2023 | | ✅ Sudah di Spandrel |
| **ATD** | 2023 | | ✅ Sudah di Spandrel |
| **DRCT** | 2023 | Dual Residual Connection Transformer | ✅ Sudah di Spandrel |
| **CRAFT** | 2023 | Cross-scale Attention | ✅ Sudah di Spandrel |
| **GRL** | 2022 | Global & Local | ✅ Sudah di Spandrel |
| **DITN** | 2022 | | ✅ Sudah di Spandrel |
| **FDAT** | 2024 | | ✅ Sudah di Spandrel |
| **MoSR** | 2024 | Mamba Out Super-Resolution | ✅ Sudah di Spandrel |
| **MoESR** | 2024 | Mixture of Experts SR | ✅ Sudah di Spandrel |
| **SeemoRe** | 2024 | | ✅ Sudah di Spandrel |
| **PLKSR/RealPLKSR** | 2024 | | ✅ Sudah di Spandrel |
| **AuraSR** | 2024 | | ✅ Sudah di Spandrel |
| **DCTLSA** | 2024 | | ✅ Sudah di Spandrel |
| **RCAN** | 2018 | (baru ditambahkan v0.4.1) | ✅ Sudah di Spandrel |
| **EDT** | 2022 | Efficient Dual Transformer | ❌ Belum tercover |
| **TTSR** | 2020 | Texture Transformer | ❌ Belum tercover |
| **CSNLN** | 2020 | Cross-Scale Non-Local Network | ❌ Belum tercover |
| **NLN** | 2020 | Non-Local Network | ❌ Belum tercover |
| **Eastern** | 2022 | Edge-aware Transformer | ❌ Belum tercover |

---

## 5. Mamba & State-Space Models (2024–2026) — MAJOR GAP

Keluarga baru yang **hampir seluruhnya belum tercover**.

| Model | Year | Key Features | Status |
|-------|------|--------------|--------|
| **MambaIR** | 2024 | Simple baseline for image restoration with SSM | ❌ Belum tercover |
| **MambaIRv2** | 2024 | Attentive State Space Restoration | ❌ Belum tercover |
| **Hi-Mamba** | 2025 | Hierarchical Mamba for efficient SR | ❌ Belum tercover |
| **VMambaIR** | 2025 | Visual State Space Model for Image Restoration | ❌ Belum tercover |
| **MambaSR** | 2024 | Arbitrary-Scale SR with Mamba + FFT | ❌ Belum tercover |
| **S³Mamba** | 2024 | Scalable State Space Model for arbitrary-scale | ❌ Belum tercover |
| **MambaCSR** | 2024 | Compressed Image SR with SSMs | ❌ Belum tercover |
| **MambaLiteSR** | 2025 | Low-Rank Mamba with Knowledge Distillation | ❌ Belum tercover |
| **CUMC** | 2025 | Collaborative Mamba + CNN for lightweight SR | ❌ Belum tercover |
| **HFMN** | 2025 | High-frequency Mamba Network | ❌ Belum tercover |
| **DVMSR** | 2024 | Distillated Vision Mamba for Efficient SR | ❌ Belum tercover |
| **DRCM** | 2024 | Dense-Residual Convolutional Mamba | ❌ Belum tercover |
| **LaMamba** | 2026 | Layer-Aware Mamba for Remote Sensing | ❌ Belum tercover |
| **LFTransMamba** | 2025 | Hybrid Mamba-Transformer for Light Field | ❌ Belum tercover |
| **L²FMamba** | 2025 | Lightweight Light Field Mamba | ❌ Belum tercover |
| **HCM-Mamba** | 2026 | Hierarchical Cross-Modal Mamba for Thermal UAV | ❌ Belum tercover |

---

## 6. Diffusion-based & Generative SR (2022–2026) — MAJOR GAP

**Sepenuhnya belum tercover** karena memerlukan pipeline khusus (bukan pure PyTorch `nn.Module` loading).

### 6.1 Multi-Step Diffusion SR
| Model | Year | Notes |
|-------|------|-------|
| **StableSR** | 2023 | Latent diffusion + ControlNet |
| **SUPIR** | 2024 | SDXL-based restoration |
| **DiffBIR** | 2023 | Blind image restoration multi-stage |
| **SeeSR** | 2024 | Semantic-aware SR |
| **SR3** | 2021 | Image Super-Resolution via Iterative Refinement |
| **LDM-SR** | 2022 | Latent Diffusion Model for SR |
| **ResShift** | 2023 | Residual Shifting Diffusion |
| **S3Diff** | 2024 | Spectral-Guided Diffusion |

### 6.2 One-Step Diffusion SR (2024–2026)
| Model | Year | Notes |
|-------|------|-------|
| **SinSR** | 2024 | Single-step diffusion SR |
| **OSEDiff** | 2024 | One-Step Effective Diffusion |
| **RSD** | 2026 | One-Step Residual Shifting Diffusion (ICML) |
| **GuideSR** | 2025 | Single-step high-fidelity diffusion SR |
| **S³Diff (one-step)** | 2024 | One-step variant |
| **ScaleSR** | 2026 | Tiling-free 4K one-step pixel diffusion |

### 6.3 FLUX & ControlNet-based (2024–2026)
| Model | Year | Notes |
|-------|------|-------|
| **FLUX Tile / ControlNet Upscale** | 2024–2026 | Generative upscaling |
| **FLUX-SR** | 2025 | FLUX-based super-resolution |
| **Diffusion Prior SR** | 2024+ | Various distilled models |

### 6.4 Face-specific Diffusion
| Model | Year | Notes |
|-------|------|-------|
| **OSDFace** | 2025 | One-Step Diffusion for Face Restoration |
| **CodeFormer++** | 2026 | Blind Face Restoration with Deformable Registration |

---

## 7. Lightweight & Efficient Architectures (2020–2026) — Partial Gaps

| Model | Year | Focus | Status |
|-------|------|-------|--------|
| **IMDN** | 2019 | Information Multi-Distillation Network | ✅ Sudah di archs2/ |
| **RFDN** | 2020 | Residual Feature Distillation Network | ✅ Sudah di archs2/ |
| **LatticeNet** | 2020 | Lattice blocks | ❌ Belum tercover |
| **BSRN** | 2022 | Blueprint Separable Residual Network | ❌ Belum tercover |
| **SAFMN** | 2023 | Spatially-Adaptive Feature Modulation | ✅ Sudah di Spandrel |
| **RLFN** | 2022 | Residual Local Feature Network | ❌ Belum tercover |
| **PAN** | 2020 | Pixel Attention Network | ❌ Belum tercover |
| **PFT** | 2025 | Progressive Focused Transformer | ❌ Belum tercover |
| **CATANet** | 2025 | Content-Aware Token Aggregation | ❌ Belum tercover |
| **AR-RLFN** | 2025 | AutoRegressive Residual Local Feature Network | ❌ Belum tercover |
| **SLVR** | 2025 | Super-Light Visual Reconstruction | ❌ Belum tercover |
| **DRLN** | 2024 | Dual Residual and Large Receptive Field Network | ❌ Belum tercover |
| **MobileSR** | 2023–2026 | Various edge-optimized models | ❌ Belum tercover |
| **EdgeSR** | 2024 | Edge device optimized | ❌ Belum tercover |
| **TinySR** | 2024 | Ultra-lightweight SR | ❌ Belum tercover |
| **EfficientSR** | 2025 | NTIRE challenge winners | ❌ Belum tercover |
| **SAFMN++** | 2025 | Improved SAFMN (AIM 2025 winner) | ❌ Belum tercover |
| **RealSAFMN++** | 2025 | Real-world SAFMN++ | ❌ Belum tercover |

---

## 8. Video Super-Resolution (VSR) — MAJOR GAP

Loader saat ini untuk **single-image SR**. Video models umumnya **belum tercover**.

### 8.1 Classic/Early VSR
| Model | Year | Notes |
|-------|------|-------|
| **VESPCN** | 2017 | Video ESPCN |
| **TOFlow** | 2017 | Task-Oriented Optical Flow |
| **DUF** | 2018 | Dynamic Upsampling Filters |
| **RBPN** | 2019 | Recurrent Back-Projection Network |
| **EDVR** | 2019 | Enhanced Deformable Convolutional Networks |
| **PFNL** | 2019 | Progressive Fusion Network |
| **DAWN** | 2019 | Dual Attention Wavelet Network |

### 8.2 Recurrent VSR
| Model | Year | Notes |
|-------|------|-------|
| **BasicVSR** | 2021 | Baseline VSR |
| **BasicVSR++** | 2022 | Improved propagation & alignment |
| **IconVSR** | 2021 | Information-refill mechanism |
| **Bidirectional VSR** | 2021 | Various bidirectional variants |

### 8.3 Transformer-based VSR
| Model | Year | Notes |
|-------|------|-------|
| **VRT** | 2022 | Video Restoration Transformer |
| **RVRT** | 2022 | Recurrent Video Restoration Transformer |
| **PSRT** | 2022 | Pyramid Spatio-Temporal Transformer |
| **TTVSR** | 2022 | Trajectory-Aware Transformer VSR |

### 8.4 Anime / Specialized VSR
| Model | Year | Notes |
|-------|------|-------|
| **AnimeSR** | 2022 | Real-world animation VSR |
| **Real-ESRGAN AnimeVideo** | 2022 | Anime video (image model extended) |
| **CAIN** | 2020 | Channel Attention INN for VSR |
| **Zooming SlowMo** | 2020 | Space-time video SR |
| **TMNet** | 2021 | Temporal Multi-scale Network |

### 8.5 Diffusion-based VSR
| Model | Year | Notes |
|-------|------|-------|
| **SeedVR** | 2024 | Video restoration with diffusion |
| **Video Diffusion SR** | 2024+ | Various temporal-aware diffusion |
| **Flow-guided Diffusion VSR** | 2025 | Flow-guided video SR |

### 8.6 Arbitrary-Scale VSR
| Model | Year | Notes |
|-------|------|-------|
| **SAVSR** | 2024 | Scale-Adaptive VSR (AAAI) |
| **DCGU** | 2024 | Dynamic Context-Guided Upsampling |
| **USTVSRNet** | 2021 | Unconstrained Space-Time VSR |

---

## 9. Arbitrary-Scale & Continuous Models — Partial Gaps

| Model | Year | Notes | Status |
|-------|------|-------|--------|
| **MetaSR** | 2019 | Meta-upsampling | ✅ Sudah di archs2/ |
| **LIIF** | 2021 | Local Implicit Image Function | ❌ Belum tercover |
| **LTE** | 2022 | Local Texture Estimator | ❌ Belum tercover |
| **A-LIIF** | 2022 | Adaptive LIIF | ❌ Belum tercover |
| **CiaoSR** | 2023 | Continuous-scale SR | ❌ Belum tercover |
| **DIINN** | 2023 | Dual Interactive Implicit Neural Network | ❌ Belum tercover |
| **LINF** | 2023 | Local Implicit Normalizing Flow | ❌ Belum tercover |
| **SRNO** | 2023 | Super-Resolution Neural Operator | ❌ Belum tercover |
| **SADN** | 2023 | Scale-Aware Dynamic Network | ❌ Belum tercover |
| **IPF** | 2022 | Iterative Projection Filter | ❌ Belum tercover |
| **CiSR-GAN** | 2022 | Continuous Implicit SR GAN | ❌ Belum tercover |
| **UltraSR** | 2021 | Spatial Encoding for INR | ❌ Belum tercover |
| **IPE-LIIF** | 2021 | Integrated Positional Encoding LIIF | ❌ Belum tercover |
| **CrossSR** | 2022 | Cross Transformer for arbitrary-scale | ❌ Belum tercover |
| **IDM** | 2023 | Implicit Diffusion Models | ❌ Belum tercover |
| **LMF** | 2024 | Learnable Multi-scale Features | ❌ Belum tercover |
| **COZ** | 2024 | Coordinate-based Zero-shot | ❌ Belum tercover |
| **MoEISR** | 2023 | Mixture of Experts ISR | ❌ Belum tercover |
| **Thera** | 2023 | Thermal arbitrary-scale | ❌ Belum tercover |
| **FFEINR** | 2023 | Fast Feature Extraction INR | ❌ Belum tercover |
| **DuDoINet** | 2023 | Dual Domain Implicit Network | ❌ Belum tercover |
| **U-LIIF** | 2023 | Uncertainty-aware LIIF | ❌ Belum tercover |
| **Dual-ArbNet** | 2023 | Dual Arbitrary-scale Network | ❌ Belum tercover |
| **SG-SR** | 2024 | Scale-Guided SR | ❌ Belum tercover |
| **McASSR** | 2023 | Multi-scale Arbitrary-Scale SR | ❌ Belum tercover |
| **CuNeRF** | 2023 | CUDA Neural Radiance Field SR | ❌ Belum tercover |
| **MoTIF** | 2023 | Motion-aware Temporal Implicit Function | ❌ Belum tercover |
| **DIIF** | 2023 | Dynamic Implicit Image Function | ❌ Belum tercover |
| **SVAESR** | 2023 | Stochastic Variational Autoencoder SR | ❌ Belum tercover |
| **DIIN** | 2025 | Diffusion Iterative Implicit Networks | ❌ Belum tercover |
| **GB-LSR** | 2026 | Global Bandwidth Local Spectral Decoding | ❌ Belum tercover |
| **2D Gaussian Splatting SR** | 2025 | Generalized Gaussian Splatting for ASR | ❌ Belum tercover |
| **Self-Cascaded Diffusion ASR** | 2025 | Self-Cascaded Diffusion for ASR | ❌ Belum tercover |

---

## 10. Face Restoration & Face-specific SR — Partial Gaps

| Model | Year | Notes | Status |
|-------|------|-------|--------|
| **GFPGAN** | 2021 | Generative Facial Prior | ✅ Sudah di Spandrel |
| **CodeFormer** | 2022 | Codebook Lookup Transformer | ✅ Sudah di Spandrel (extra) |
| **RestoreFormer** | 2022 | | ✅ Sudah di Spandrel |
| **GPEN** | 2021 | GAN Prior Embedded Network | ❌ Belum tercover |
| **DFDNet** | 2020 | Deformable Face Dictionary Network | ❌ Belum tercover |
| **PSGAN** | 2020 | Pose-Robust SR | ❌ Belum tercover |
| **HiFaceGAN** | 2020 | Hierarchical GAN | ❌ Belum tercover |
| **DMDNet** | 2021 | Deformable Mixing Dictionary | ❌ Belum tercover |
| **OSDFace** | 2025 | One-Step Diffusion Face Restoration | ❌ Belum tercover |
| **CodeFormer++** | 2026 | Blind Face Restoration | ❌ Belum tercover |
| **FSRNet** | 2018 | Face Super-Resolution Network | ❌ Belum tercover |
| **FSRGAN** | 2018 | Face SR GAN | ❌ Belum tercover |
| **Super-FAN** | 2018 | Face Alignment Network | ❌ Belum tercover |
| **MSPGAN** | 2020 | Multi-Scale Pyramid GAN | ❌ Belum tercover |
| **GCFSR** | 2021 | Generative Component Face SR | ❌ Belum tercover |
| **VQFR** | 2022 | Vector-Quantized Face Restoration | ❌ Belum tercover |
| **CodeFormer-v2** | 2023 | Improved CodeFormer | ❌ Belum tercover |

---

## 11. Anime / Illustration Specialized SR — Partial Gaps

| Model | Year | Notes | Status |
|-------|------|-------|--------|
| **RealCUGAN** | 2022 | Anime image SR (2x/3x/4x) | ✅ Sudah di archs2/ |
| **Real-ESRGAN Anime** | 2021 | Anime model (6B) | ✅ Sudah di Spandrel |
| **Anime4K** | 2020 | Shader-based anime upscaling | ❌ Belum tercover |
| **waifu2x** | 2015 | Classic anime upscaler | ❌ Belum tercover |
| **2x-AnimeSharp** | 2021 | AnimeSharp V3/V4 | ❌ Belum tercover |
| **IllustrationJaNai** | 2024 | DAT2/ESRGAN variants | ❌ Belum tercover |
| **MangaJaNai** | 2024 | Manga-specific SR | ❌ Belum tercover |
| **YandereNeoXL** | 2021 | ESRGAN variant | ❌ Belum tercover |
| **UltraSharp** | 2021 | ESRGAN variant | ❌ Belum tercover |
| **UltraSharpV2** | 2025 | DAT2 variant | ❌ Belum tercover |
| **APISR** | 2024 | Anime Production SR | ❌ Belum tercover |
| **AnimeSR** | 2022 | Video anime SR | ❌ Belum tercover |
| **Real-ESRGAN AnimeVideo-v3** | 2022 | Anime video | ❌ Belum tercover |

---

## 12. Remote Sensing / Satellite SR — MAJOR GAP

| Model | Year | Notes |
|-------|------|-------|
| **SADN (RS)** | 2023 | Scale-Aware Dynamic Network for RS |
| **HAMD-RSISR** | 2025 | Hybrid Attention Multidictionary RSISR |
| **LaMamba** | 2026 | Layer-Aware Mamba for RS |
| **DiffFuSR** | 2025 | Diffusion for Sentinel-2 multispectral |
| **Sen4x** | 2025 | Hybrid single+multi image SR |
| **NeurOp-Diff** | 2025 | Neural Operator Diffusion for RS |
| **RSGAN** | 2020 | Remote Sensing GAN |
| **RS-ESRGAN** | 2021 | ESRGAN for remote sensing |
| **RS-SR** | 2022 | Various RS-specific SR |
| **MetaHSR** | 2026 | Meta-learning for Hyperspectral SR |
| **MossFuse** | 2024 | Self-Supervised Modality Decoupling |
| **Cs_Unet** | 2025 | Cross-range self-attention for HSI |
| **HPGC-Diff** | 2026 | Hybrid-Prior Guided Coupled Diffusion |
| **Hipandas** | 2025 | Joint Denoising and SR with PAN |

---

## 13. Medical Image SR — MAJOR GAP

| Model | Year | Notes |
|-------|------|-------|
| **NExpR** | 2024 | Neural Explicit Representation for fast arbitrary-scale |
| **MedGSSR** | 2025 | 3D Gaussian field for Med3DSR |
| **SRMRI** | 2026 | Diffusion-based MRI SR |
| **CHARMS** | 2025 | CNN-Transformer Hybrid for MRI |
| **MedDiT4SR** | 2026 | Diffusion Transformers for Medical SR |
| **DiffCode** | 2025 | Latent Diffusion with VQ Codebook |
| **Partial Diffusion MRI** | 2025 | Partial Diffusion Models for MRI |
| **Meta-SR (Medical)** | 2020 | Meta-SR for Brain MRI |
| **MIASSR** | 2021 | Medical Image Arbitrary Scale SR |
| **DuDoINet** | 2023 | Dual Domain Implicit Network (medical) |
| **U-LIIF** | 2023 | Uncertainty-aware LIIF (medical) |
| **Dual-ArbNet** | 2023 | Dual Arbitrary-scale Network (medical) |

---

## 14. Text / Document SR — MAJOR GAP

| Model | Year | Notes |
|-------|------|-------|
| **TextSR** | 2025 | Diffusion with Multilingual OCR Guidance |
| **DocWaveDiff** | 2026 | Wavelet U-Nets + Diffusion for documents |
| **NAF-DPM** | 2024 | Nonlinear Activation-Free Diffusion for documents |
| **DPDTRN** | 2024 | Dynamic Pixel-level Difficulty-aware Texture Reconstruction |
| **DocRevive** | 2026 | Unified Pipeline for Document Text Restoration |
| **MMDIR** | 2026 | Multimodal Instruction-Driven Document Restoration |
| **Task-driven Document SR** | 2024 | Multi-task learning for document scans |
| **TextZoom SR** | 2020 | Text Image SR with Swin Transformers |
| **PreP-OCR** | 2025 | Document Image Restoration + OCR |

---

## 15. Stereo SR (SSR) — MAJOR GAP

| Model | Year | Notes |
|-------|------|-------|
| **PASSRnet** | 2018 | Parallax Attention SR |
| **SR-ITM** | 2019 | Stereo Image SR + Tone Mapping |
| **iPASSR** | 2021 | Improved PASSR |
| **SSPSR** | 2021 | Stereo SR with Parallax Prior |
| **NCSSR** | 2022 | Non-Local Cross-Stereo SR |
| **HCASSR** | 2024 | Hybrid Cross-View Attention for lightweight SSR |
| **DIFFSSR** | 2025 | Differential Transformer for Stereo SR |
| **HTCANet** | 2023 | Hybrid Transformer CNN Attention for SSR |

---

## 16. Light Field SR (LFSR) — MAJOR GAP

| Model | Year | Notes |
|-------|------|-------|
| **resLF** | 2019 | Residual Network for LF SR |
| **LF-InterNet** | 2020 | Light Field Interpolation Network |
| **DistgSSR** | 2021 | Disentangling mechanism for LFSR |
| **DistgEPIT** | 2023 | Enhanced Disparity Learning |
| **LFTransMamba** | 2025 | Hybrid Mamba-Transformer for LFSR |
| **L²FMamba** | 2025 | Lightweight Light Field Mamba |
| **PDistg** | 2024 | Progressive Disentangling for Efficient LFSR |
| **EPIT** | 2022 | Epipolar Transformer for LFSR |
| **MTSR** | 2021 | Multi-Transformer for LFSR |

---

## 17. Hyperspectral Image SR (HSI-SR) — MAJOR GAP

| Model | Year | Notes |
|-------|------|-------|
| **MetaHSR** | 2026 | Meta-learning Dual-Branch Fusion Transformer |
| **MossFuse** | 2024 | Self-Supervised Modality Decoupling |
| **Cs_Unet** | 2025 | Cross-range self-attention for HSI |
| **HPGC-Diff** | 2026 | Hybrid-Prior Guided Coupled Diffusion |
| **Hipandas** | 2025 | Joint Denoising and SR with PAN |
| **GSA-SAN** | 2025 | Grouped Second-Order Spatial + Spectral Attention |
| **Unregistered HSI SR** | 2026 | Unmixing-based Abundance Fusion |

---

## 18. Other Specialized & Emerging Families

### 18.1 RAW / Sensor Data SR
| Model | Year | Notes |
|-------|------|-------|
| **RAW SR** | 2020+ | Various RAW-to-RGB SR |
| **SensorSR** | 2022 | Sensor-specific SR |
| **CameraSR** | 2019 | Camera-aware SR |

### 18.2 Point Cloud / 3D SR
| Model | Year | Notes |
|-------|------|-------|
| **PCSR** | 2021 | Point Cloud SR |
| **3D Gaussian Splatting SR** | 2025 | 3DGS-based SR |
| **MedGSSR** | 2025 | 3D Gaussian for Medical SR |

### 18.3 Event Camera SR
| Model | Year | Notes |
|-------|------|-------|
| **Event VSR** | 2023+ | Event camera video SR |
| **e-VSR** | 2024 | Event-based VSR |

### 18.4 Thermal / Infrared SR
| Model | Year | Notes |
|-------|------|-------|
| **HCM-Mamba** | 2026 | Thermal UAV SR |
| **ThermalSR** | 2023 | Various thermal SR |
| **InfraredSR** | 2022 | Infrared image SR |

### 18.5 Underwater / Hazy Image SR
| Model | Year | Notes |
|-------|------|-------|
| **UnderwaterSR** | 2021+ | Underwater image enhancement + SR |
| **DehazeSR** | 2022 | Dehazing + SR |

### 18.6 Night / Low-light SR
| Model | Year | Notes |
|-------|------|-------|
| **RetinexFormer** | 2023 | Low-light enhancement | ✅ Sudah di Spandrel |
| **HVI-CIDNet** | 2024 | Low-light enhancement | ✅ Sudah di Spandrel |
| **NightSR** | 2022 | Night-time SR |
| **LL-SR** | 2023 | Low-light SR |

---

## 19. Summary: Priority Matrix

### 🔴 Critical Gaps (High Impact, Not Covered)
1. **Diffusion-based SR** (multi-step & one-step): StableSR, SUPIR, DiffBIR, SeeSR, SinSR, OSEDiff, ResShift, ScaleSR
2. **Video SR**: EDVR, BasicVSR/BasicVSR++, IconVSR, VRT, RVRT, AnimeSR, SAVSR
3. **Mamba/SSM-based SR**: MambaIR, MambaIRv2, Hi-Mamba, VMambaIR, MambaSR, S³Mamba
4. **Normalizing Flow**: SRFlow, HCFlow, LINF
5. **Arbitrary-Scale**: LIIF, LTE, A-LIIF, SRNO, DIINN, LINF

### 🟡 Moderate Gaps (Medium Impact, Partially Addressed)
6. **Face Restoration**: GPEN, DFDNet, HiFaceGAN, VQFR, OSDFace
7. **Lightweight**: LatticeNet, BSRN, RLFN, PAN, SLVR, AR-RLFN
8. **Anime Specialized**: Anime4K, waifu2x, APISR, IllustrationJaNai, MangaJaNai
9. **Classic CNN**: DRCN, MemNet, IDN, SAN, SRDenseNet

### 🟢 Niche Gaps (Domain-Specific)
10. **Remote Sensing**: DiffFuSR, LaMamba, HAMD-RSISR, Sen4x
11. **Medical**: NExpR, MedGSSR, SRMRI, CHARMS, MedDiT4SR
12. **Text/Document**: TextSR, DocWaveDiff, DPDTRN, DocRevive
13. **Stereo**: HCASSR, DIFFSSR, HTCANet
14. **Light Field**: LFTransMamba, L²FMamba, DistgEPIT, PDistg
15. **Hyperspectral**: MetaHSR, MossFuse, GSA-SAN

---

## 20. Recommendations for HG-ESR-NET

### Short-term (High ROI)
1. **Update Spandrel**: Keep up-to-date untuk model-model baru (MambaIR, SAFMN++, dll.)
2. **archs2/ expansion**: Tambahkan deteksi untuk classic CNN (DRCN, MemNet, IDN, SAN, LatticeNet)
3. **Lightweight models**: RLFN, PAN, BSRN (populer di komunitas)

### Medium-term (Moderate Effort)
4. **Face restoration**: GPEN, VQFR, OSDFace (high demand)
5. **Anime specialized**: APISR, IllustrationJaNai (growing community)
6. **Arbitrary-scale**: LIIF, LTE (single-model flexibility)

### Long-term (High Effort, High Impact)
7. **Diffusion pipeline**: Separate inference path untuk diffusion models
8. **Video SR**: Temporal-aware loader dan processing pipeline
9. **Mamba/SSM**: New architecture family support
10. **Domain-specific**: Medical, Remote Sensing, Document (specialized pipelines)

---

## References

- Spandrel GitHub: https://github.com/chaiNNer-org/spandrel
- OpenModelDB: https://openmodeldb.info/
- Awesome Super-Resolution lists (various GitHub repos)
- Papers with Code – Super Resolution
- Arbitrary-Scale SR Survey: https://github.com/Weepingchestnut/Arbitrary-Scale-SR
- Holistic SR Review: https://github.com/AVC2-UESTC/Holistic-Super-Resolution-Review
- Diffusion SR Survey 2024-2026: https://jimmysue.github.io/surveys/diffusion-sr-2026/
- NTIRE Efficient SR Challenges (2022–2025)
- NTIRE Light Field SR Challenges (2023–2025)
- NTIRE Stereo SR Challenges (2023–2024)

---

*Last updated: December 2026*
*This is a living research document. Contributions welcome via PR.*
