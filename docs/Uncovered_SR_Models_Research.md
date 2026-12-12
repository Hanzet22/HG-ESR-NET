# Full Research: Super-Resolution Model Types & Families (2015–2026)

## Executive Summary

Dokumen ini adalah riset komprehensif terhadap **semua tipe dan keluarga model Super-Resolution (SR)** utama dari tahun **2015 hingga 2026**, beserta status coverage di **HG-ESR-NET**:

- **Spandrel** (primary, ~42+ arsitektur, 52+ dengan `spandrel_extra_arches`)
- **`archs2/`** fallback (classic CNN + beberapa lainnya)

Tujuan: gambaran lengkap evolusi arsitektur SR + identifikasi gap yang masih bisa ditambahkan.

---

## 📊 Status Coverage HG-ESR-NET Saat Ini

### Sudah Tercover (Spandrel + extra):
ESRGAN/RRDBNet, SRVGGCompact, SPAN, OmniSR, SAFMN, HAT, DAT, SwinIR, Swin2SR, SRFormer, RGT, DRCT, ATD, RealCUGAN, PLKSR/RealPLKSR, RestoreFormer, RetinexFormer, SCUNet, GRL, DITN, SeemoRe, MoSR, MoESR, DCTLSA, RCAN, FDAT, AuraSR, GFPGAN, CodeFormer, CRAFT, IPT, FeMaSR, MM-RealSR, Swift-SRGAN, AdaCode, KBNet, NAFNet, Restormer, FFTformer, M3SNet, MPRNet, MIRNet2, DnCNN, DRUNet, FBCNN, DDColor, MixDehazeNet, LaMa, MAT, dan lainnya.

### Sudah Tercover (archs2/):
RRDBNet, SRVGGCompact, RealCUGAN 2x/3x/4x, CARN, MSRN, EDSR, MDSR, SRCNN, FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN, DDBPN, ECBSR, SRFBN, MetaSR, RFDN, IMDN, WDSR, DRLN.

---

## Timeline Utama Model SR (2015–2026)

### 2015–2016: Awal Deep Learning SR
| Model | Year | Tipe | Status |
|-------|------|------|--------|
| **SRCNN** | 2015 | First deep CNN SR | ✅ archs2 |
| **FSRCNN** | 2016 | Faster SRCNN | ✅ archs2 |
| **ESPCN** | 2016 | Sub-pixel convolution | ✅ archs2 |
| **VDSR** | 2016 | Very Deep Residual | ✅ archs2 |
| **DRCN** | 2016 | Deeply-Recursive | ❌ |
| **SCN** | 2015 | Sparse Coding + CNN | ❌ |

### 2017: Residual & Recursive
| Model | Year | Tipe | Status |
|-------|------|------|--------|
| **SRGAN** | 2017 | First perceptual GAN SR | ❌ (precursor ESRGAN) |
| **LapSRN** | 2017 | Laplacian Pyramid | ✅ archs2 |
| **DRRN** | 2017 | Deep Recursive Residual | ✅ archs2 |
| **EDSR** | 2017 | Enhanced Deep Residual (NTIRE champion) | ✅ archs2 |
| **MemNet** | 2017 | Memory Network | ❌ |
| **SRDenseNet** | 2017 | DenseNet-based | ❌ |

### 2018: Attention & Dense
| Model | Year | Tipe | Status |
|-------|------|------|--------|
| **RCAN** | 2018 | Residual Channel Attention | ✅ Spandrel |
| **RDN** | 2018 | Residual Dense Network | ✅ archs2 |
| **DBPN / DDBPN** | 2018 | Dense Back-Projection | ✅ archs2 |
| **CARN / CARN-M** | 2018 | Cascading Residual | ✅ archs2 (CARN) |
| **MSRN** | 2018 | Multi-Scale Residual | ✅ archs2 |
| **IDN** | 2018 | Information Distillation | ❌ |
| **SAN** | 2018 | Second-order Attention | ❌ |
| **MDSR** | 2018 | Multi-scale EDSR | ✅ archs2 |

### 2019: GAN Perceptual Peak + Meta
| Model | Year | Tipe | Status |
|-------|------|------|--------|
| **ESRGAN** | 2019 | RRDB + Perceptual | ✅ Spandrel |
| **MetaSR** | 2019 | Arbitrary-scale Meta | ✅ archs2 |
| **IMDN** | 2019 | Information Multi-Distillation | ✅ archs2 |
| **RankSRGAN** | 2019 | Ranking perceptual | ❌ |
| **SRFBN** | 2019 | Feedback Network | ✅ archs2 |
| **RFDN** | 2019/20 | Residual Feature Distillation | ✅ archs2 |

### 2020: Lightweight & Real-World
| Model | Year | Tipe | Status |
|-------|------|------|--------|
| **RealSR / BSRGAN** | 2020 | Real-world degradation | ✅ (via ESRGAN family) |
| **SRFlow** | 2020 | Normalizing Flow | ❌ |
| **LatticeNet** | 2020 | Lattice blocks | ❌ |
| **PAN** | 2020 | Pixel Attention | ❌ |
| **USRNet** | 2020 | Unified (deblur+SR) | ❌ |
| **Anime4K / waifu2x** | 2020 | Anime specialized | ❌ |

### 2021: Transformer Era Starts
| Model | Year | Tipe | Status |
|-------|------|------|--------|
| **SwinIR** | 2021 | Swin Transformer SR | ✅ Spandrel |
| **IPT** | 2021 | Image Processing Transformer | ✅ Spandrel |
| **Restormer** | 2021 | Efficient Transformer | ✅ Spandrel (extra) |
| **GFPGAN** | 2021 | Face restoration | ✅ Spandrel |
| **LIIF** | 2021 | Local Implicit Image Function | ❌ |
| **BasicVSR** | 2021 | Video SR recurrent | ❌ |
| **Real-ESRGAN** | 2021 | Practical real-world | ✅ Spandrel |

### 2022: Hybrid Attention & Efficient
| Model | Year | Tipe | Status |
|-------|------|------|--------|
| **Swin2SR** | 2022 | Swin v2 | ✅ Spandrel |
| **HAT** | 2022/23 | Hybrid Attention Transformer | ✅ Spandrel |
| **DAT** | 2022/23 | Dual Aggregation Transformer | ✅ Spandrel |
| **NAFNet** | 2022 | Nonlinear Activation Free | ✅ Spandrel |
| **CodeFormer** | 2022 | Face codebook | ✅ Spandrel (extra) |
| **BasicVSR++** | 2022 | Improved VSR | ❌ |
| **VRT / RVRT** | 2022 | Video Transformer | ❌ |
| **RealCUGAN** | 2022 | Anime CUGAN | ✅ archs2 + Spandrel |
| **RLFN / BSRN** | 2022 | Lightweight | ❌ |

### 2023: Peak Transformer + Diffusion Rise
| Model | Year | Tipe | Status |
|-------|------|------|--------|
| **OmniSR / SPAN / SAFMN** | 2023 | Efficient Transformer/CNN | ✅ Spandrel |
| **SRFormer / RGT / ATD / DRCT** | 2023 | Advanced Transformer | ✅ Spandrel |
| **StableSR** | 2023 | Latent Diffusion SR | ❌ |
| **DiffBIR** | 2023 | Blind restoration diffusion | ❌ |
| **CiaoSR / LINF** | 2023 | Arbitrary-scale advanced | ❌ |
| **RetinexFormer** | 2023 | Low-light | ✅ Spandrel |

### 2024: Diffusion Dominance + Mamba Emergence
| Model | Year | Tipe | Status |
|-------|------|------|--------|
| **SUPIR** | 2024 | SDXL restoration | ❌ |
| **SeeSR / SinSR / OSEDiff** | 2024 | One-step / semantic diffusion | ❌ |
| **MambaIR / MambaIRv2** | 2024 | State Space Model | ❌ |
| **MoSR / MoESR / SeemoRe / PLKSR** | 2024 | Hybrid efficient | ✅ Spandrel |
| **AnimeSR / APISR** | 2024 | Anime specialized | ❌ |
| **SAVSR** | 2024 | Arbitrary-scale Video | ❌ |

### 2025–2026: One-Step Diffusion, Mamba Hybrid, Foundation Models
| Model / Family | Year | Tipe | Status |
|----------------|------|------|--------|
| **ScaleSR** | 2026 | Tiling-free 4K one-step diffusion | ❌ |
| **Hi-Mamba / VMambaIR / LFTransMamba** | 2025–2026 | Hierarchical / Hybrid Mamba | ❌ |
| **SAFMN++ / RealSAFMN++** | 2025 | Improved lightweight | ❌ |
| **FLUX Tile / ControlNet Upscale** | 2024–2026 | Generative diffusion | ❌ |
| **OSDFace / CodeFormer++** | 2025–2026 | Face diffusion | ❌ |
| **GSASR / 2D Gaussian Splatting SR** | 2025 | Gaussian Splatting ASR | ❌ |
| **Foundation Model / Agent-based SR** | 2025–2026 | Multimodal priors | ❌ |

---

## Kategori Arsitektur Utama (Ringkasan)

1. **CNN Residual / Dense** (2015–2019): SRCNN → EDSR → RCAN → RDN → ESRGAN  
   → Sebagian besar tercover.
2. **Attention & Transformer** (2021–2024): SwinIR → HAT → DAT → OmniSR/SPAN  
   → Spandrel sangat kuat di sini.
3. **Lightweight / Efficient** (2018–2026): CARN → IMDN → RFDN → SAFMN → BSRN/RLFN  
   → Partial.
4. **GAN Perceptual / Real-World** (2017–2022): SRGAN → ESRGAN → Real-ESRGAN  
   → Family utama tercover.
5. **Normalizing Flow** (2020–2023): SRFlow, HCFlow, LINF  
   → Full gap.
6. **Diffusion / Generative** (2022–2026): StableSR, SUPIR, one-step models, FLUX  
   → Full gap (butuh pipeline khusus).
7. **Mamba / SSM** (2024–2026): MambaIR dan turunan  
   → Full gap.
8. **Arbitrary-Scale / Implicit** (2019–2026): MetaSR, LIIF, LTE, CiaoSR  
   → Partial (MetaSR saja).
9. **Video SR** (2017–2026): EDVR, BasicVSR++, VRT, AnimeSR  
   → Full gap (loader saat ini SISR).
10. **Domain-Specific**: Face, Anime, Remote Sensing, Medical, Document, Stereo, Light Field, Hyperspectral, Thermal, dll.  
    → Mayoritas gap.

---

## Detail Gap Analysis (Expanded)

*(Bagian berikut memperluas analisis gap yang sudah ada sebelumnya)*

### Classic CNN Gaps
DRCN, MemNet, IDN, SAN, SRDenseNet, LatticeNet, PAN, RLFN, BSRN, dll.

### Normalizing Flow
SRFlow, HCFlow, LINF, dll. — arsitektur berbeda secara fundamental.

### Diffusion-based (MAJOR)
Multi-step (StableSR, SUPIR, DiffBIR, SeeSR), One-step (SinSR, OSEDiff, ScaleSR), FLUX-based.

### Mamba/SSM (MAJOR)
MambaIR, MambaIRv2, Hi-Mamba, VMambaIR, dan banyak hybrid 2025–2026.

### Video SR (MAJOR)
EDVR, BasicVSR/++, IconVSR, VRT, RVRT, AnimeSR, SAVSR, diffusion VSR.

### Arbitrary-Scale
LIIF, LTE, A-LIIF, CiaoSR, SRNO, DIINN, Gaussian Splatting variants.

### Domain-Specific
Face (GPEN, VQFR, OSDFace), Anime (waifu2x, Anime4K, APISR), Remote Sensing, Medical, Document, Stereo, Light Field, Hyperspectral, dll.

---

## Priority Recommendations

### High ROI (Short-term)
1. Update Spandrel + extra arches secara rutin.
2. Tambah classic yang masih sering muncul di OpenModelDB ke `archs2/` (DRCN, MemNet, IDN, SAN, LatticeNet, RLFN, BSRN).
3. Lightweight populer komunitas.

### Medium-term
4. Face restoration tambahan (GPEN, VQFR).
5. Anime specialized (APISR, dll.).
6. Arbitrary-scale dasar (LIIF/LTE).

### Long-term / High Effort
7. Separate pipeline untuk Diffusion models.
8. Video SR support (temporal).
9. Mamba/SSM architecture family.
10. Domain-specific loaders.

---

## References

- [Spandrel](https://github.com/chaiNNer-org/spandrel)
- [OpenModelDB](https://openmodeldb.info)
- Awesome Super-Resolution collections (ChaofWang, dll.)
- Papers with Code – Super Resolution
- Surveys: Diffusion SR (2024–2026), Holistic SR Review, Arbitrary-Scale SR
- NTIRE challenges (Efficient SR, VSR, Stereo, Light Field, dll.)

---

*Last updated: December 2026*  
*Living document — contributions welcome.*

---

# Addendum Part 2: Kategori yang Terlewat

## Kategori Tambahan yang Belum Tercover

### 1. Blind SR / Kernel Estimation
Model yang mengestimasi blur kernel & degradasi (bukan asumsi bicubic):
- **IKC** (2019, CVPR), **KernelGAN** (2019), **DAN** (2020), **DASR** (2021), **SRMD** (2018), **DLSR**, dll.
- Perlu pipeline khusus (kernel estimation intermediate).

### 2. Zero-Shot / Internal Learning SR
Belajar dari gambar itu sendiri (tanpa external dataset):
- **ZSSR** (2018), **MZSR** (2020), **RZSR**, **PAZS**, **TADASR**, dll.
- Inference lambat (training on-the-fly).

### 3. Burst / Multi-Frame SR
Menggabungkan multiple near-duplicate frames (burst photography):
- **DBSR**, **BIPNet**, **BSRT**, **Burstormer**, **BurstM**, dll.
- Input multi-frame, sering di RAW domain. Berbeda dari VSR.

### 4. INR Arbitrary-Scale — Tambahan
- **UltraSR**, **IPE-LIIF**, **CrossSR**, **CiSR-GAN**, **CLIT**, **CiaoSR**, **HIIF**, **OPE-SR**, dll.

### 5. Text-Guided / Language-Guided SR
Menggunakan text prompt / LLM / OCR guidance:
- **CoSeR**, **DaLPSR**, **PromptSR**, **TextSR**, **SRSR**, **DiffTSR**, dll.
- Umumnya diffusion-based + text encoder. Inference berat.

### 6. Reference-Based / Exemplar SR
Transfer texture dari gambar referensi eksternal:
- **SRNTT** (2019), **TTSR** (2020), **MASA-SR**, **C²-Matching**, **SSEN**, **DATSR**, dll.
- Perlu input gambar referensi tambahan.

### 7. Plug-and-Play / Test-Time Adaptation SR
- **DPSR**, **DPIR**, **SRTTA**, **UTAL**, **GSNR**, dll.
- Iterative optimization atau fine-tuning singkat di test time.

### 8. Real-World SR — Detail Tambahan
- Real-ESRGAN, BSRGAN, StableSR, ResShift, SinSR, SeeSR, SUPIR, DiffBIR, dll. (sebagian sudah disebutkan di bagian utama).

### 9. Knowledge Distillation / NAS / Quantization SR
Fokus efisiensi:
- **FALSR**, **NAS-SR**, **QuantNAS**, **QuantSR**, **PAMS**, **DSCLoRA**, TinySR, MobileSR, EdgeSR, dll.

### 10. RAW-to-RGB / Joint Demosaicing SR
Bekerja di RAW Bayer domain:
- **JDNDMSR**, **TENet**, **PyNet**, **HERN**, **UDDSFormer**, dll.

### 11. Event Camera / Spike Camera SR
Data neuromorphic (event stream / spike):
- Event Stream SR, **SpikeSR-Net**, **Spk2SRImgNet**, SNN-based, dll.
- Format data berbeda secara fundamental.

### 12–15. Thermal / Infrared / RGB-Guided Thermal / Underwater / Night SR
- Thermal: **TEN**, **DifIISR**, dll.
- RGB-Guided: **SwinFuSR**, **CoReFusion**, **MGNet**, dll.
- Underwater, Night/Low-light: berbagai CNN, diffusion, dan Retinex-based.

### 16. Point Cloud SR
Domain 3D (bukan gambar 2D):
- **PU-Net**, **MPU**, **PUGAN**, **Dis-PU**, **SnowflakeNet**, **PoinTr**, dll.
- Kemungkinan out-of-scope untuk HG-ESR-NET (fokus 2D).

### 17. Stereo / Multi-View SR
- **PASSRnet**, **iPASSR**, **HCASSR**, **DIFFSSR**, dll.
- Perlu stereo pair sebagai input.

### 18–24. Domain-Specific Tambahan
- **Face**: GPEN, VQFR, DFDNet, HiFaceGAN, FSRNet, OSDFace, dll.
- **Anime**: APISR, IllustrationJaNai, MangaJaNai, Anime4K, waifu2x, AnimeSR, dll.
- **Document/Text**: TextSR, TBSRN, DocWaveDiff, DocRevive, OCR-guided, dll.
- **Medical**: NExpR, MedGSSR, SRMRI, Diffusion Medical SR, dll.
- **Remote Sensing**: DiffFuSR, LaMamba, HAMD-RSISR, RS-SwinIR, SAR/LiDAR SR, dll.
- **Hyperspectral**: MetaHS, MossFuse, GSA-SAN, SSFTT, dll.
- **Light Field**: DistgEPIT, LFTransMamba, L²FMamba, LF-InterNet, ResLF, dll.

---

## Ringkasan Prioritas (dari Addendum)

### 🔴 Critical / High Priority
- Blind SR / Kernel Estimation (IKC, DAN, DASR, SRMD)
- Burst / Multi-Frame SR
- Face Restoration tambahan (GPEN, VQFR, DFDNet)
- Anime SR (APISR, waifu2x, Anime4K)

### 🟡 Moderate Priority
- Zero-Shot / Internal Learning (ZSSR, MZSR)
- INR Arbitrary-Scale tambahan
- Text-Guided SR
- Reference-Based SR
- Plug-and-Play / TTA
- Document / Text SR
- RAW-to-RGB joint
- Thermal / Infrared

### 🟢 Niche / Lower Priority
- Event / Spike Camera
- Point Cloud SR (3D)
- Stereo / Multi-View
- Knowledge Distillation / NAS / Quantization
- Medical, Remote Sensing, Hyperspectral, Light Field, Underwater, Night (bisa sebagian dicover real-world SR umum)

---

*Addendum Part 2 digabungkan — total cakupan sekarang lebih lengkap (25+ kategori).*
*Last updated: December 2026*
