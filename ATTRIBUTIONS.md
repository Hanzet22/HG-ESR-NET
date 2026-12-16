# Attributions & Credits

This project is a fork of **Real-ESRGAN**, modified to add universal
architecture support (auto-detecting and loading 25+ super-resolution
architectures from any `.pth` / `.safetensors` / `.ckpt` checkpoint).
None of the architecture detection/inference code in this fork was written
from scratch where a suitable open-source implementation already existed -
it stands entirely on the work of the projects and people below.

## Contents

- [At a glance](#at-a-glance)
- [Original project](#original-project)
- [Universal architecture loading](#universal-architecture-loading)
- [Individual architectures (via Spandrel)](#individual-architectures-via-spandrel--spandrel_extra_arches)
- [Fallback architectures (`archs2/`)](#fallback-architectures-implemented-in-this-fork-archs2)
- [Model-type licensing research (staged roadmap)](#model-type-licensing-research-staged-roadmap)
- [This fork's own additions](#this-forks-own-additions)
- [Demo images & derived media](#demo-images--derived-media)
- [Licensing note](#licensing-note)
- [Commit authorship note](#commit-authorship-note)

## At a glance

| Component | Role in this fork | License |
|---|---|---|
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | Base project (training pipeline kept untouched) | BSD-3-Clause |
| [BasicSR](https://github.com/XPixelGroup/BasicSR) | Reference implementations behind the `archs2/` registry | Apache-2.0 |
| [Spandrel](https://github.com/chaiNNer-org/spandrel) | Primary architecture-detection / loading engine | MIT |
| [spandrel_extra_arches](https://pypi.org/project/spandrel-extra-arches/) | Optional extra architectures (opt-in install) | MIT package; bundled arch code restrictive |
| [OpenModelDB](https://openmodeldb.info) | Optional checkpoint browse/download utility | community project |
| `realesrgan/archs2/` | 47 hand-transcribed fallback architectures (incl. the arbitrary-scale LIIF/LTE pair, the wavelet MWCNN, the reference-based texture transformer TTSR, the NON-COMMERCIAL SRFlow/ClassSR/PromptIR/AirNet/ISTA-Net/LatticeNet group, the deep-unfolding USRNet, the plug-and-play DPIR denoiser-prior loop, the SSM MambaIR / MambaIRv2 attentive-SSM pair, the neural-operator SRNO, the compressed-domain FBCNN, the zero-shot ZSSR, the microscopy DFCAN, the anime waifu2x family, the VQFR v1+v2 VQ-dictionary face-restoration pair, the SOUP-GAN 2.5D MRI/CT slice-refinement GAN, and the model-free AMD FSR 1 + Anime4K realtime-anime CNN pair) | MIT / Apache-2.0 / BSD-3-Clause per architecture; MWCNN, ClassSR, PromptIR, AirNet, ZSSR, ISTA-Net and LatticeNet are non-commercial - see table below |
| Demo media in `inputs/` / `assets/showcase/` | Maintainer's own originals, 3 external images credited below | see [Demo images](#demo-images--derived-media) |

## Original project

**Real-ESRGAN**
Xintao Wang, Liangbin Xie, Chao Dong, Ying Shan
https://github.com/xinntao/Real-ESRGAN
License: BSD-3-Clause
> Wang, Xintao, Liangbin Xie, Chao Dong, and Ying Shan. "Real-ESRGAN: Training
> real-world blind super-resolution with pure synthetic data." ICCVW 2021.

This fork keeps Real-ESRGAN's original training pipeline
(`realesrgan/models/`, `realesrgan/data/`) untouched and still credited to
the authors above. Only the inference/model-loading path was rebuilt.

## Universal architecture loading

**BasicSR**
Xintao Wang, Liangbin Xie, Ke Yu, Kelvin C.K. Chan, Chen Change Loy, Chao Dong
https://github.com/XPixelGroup/BasicSR
License: Apache-2.0
Reference implementations of RRDBNet, EDSR, RCAN, SRResNet, SwinIR, and the
`arch_util.py` helpers (`pixel_unshuffle`, residual blocks, etc.) that this
fork's `archs2/` fallback registry is based on.

**Spandrel**
chaiNNer team (Joey Ballentine / joeyballentine, RunDevelopment, and
contributors)
https://github.com/chaiNNer-org/spandrel
License: MIT
The primary architecture-detection and loading engine used by this fork
(`realesrgan/universal_loader.py`). Spandrel auto-detects architecture and
hyperparameters directly from a checkpoint's state_dict and is what makes
this project's "one loader for 25+ architectures" goal actually work -
extracted from and built on model support originally implemented in
**chaiNNer** (https://github.com/chaiNNer-org/chaiNNer).

**spandrel_extra_arches**
chaiNNer team
https://pypi.org/project/spandrel-extra-arches/
License: MIT (package) - bundles architecture code released under a mix of
restrictive / non-commercial licenses. Kept out of the default requirements
in this fork for that reason - it is never installed for you. Installing it
is itself the explicit choice: once present in the environment, the
universal loader registers its architectures automatically (universal
behavior, no per-run flag). To guarantee those architectures can never
load - e.g. for commercial hosting - pass `--no_extra_arches` (CLI) or
`use_extra_arches=False` (API). See the [licensing note](#licensing-note)
before using them beyond personal or non-commercial projects.

**OpenModelDB**
The OpenModelDB community / contributors
https://openmodeldb.info
Used in this fork only as an optional convenience utility (`openmodeldb`
PyPI package) for browsing/downloading/converting checkpoint formats - not
for architecture detection or inference, which is handled by Spandrel.

## Individual architectures (via Spandrel / spandrel_extra_arches)

Every architecture below is detected and run through Spandrel or
spandrel_extra_arches, not reimplemented in this fork. Credit goes to each
architecture's original authors; see the linked papers/repos for full
citations.

| Architecture | Authors / Paper |
|---|---|
| ESRGAN / RRDBNet | Wang et al., "ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks" (ECCVW 2018) |
| SRVGGNetCompact | Xintao Wang et al. (Real-ESRGAN project) |
| SPAN | Cheng Wan et al., "Swift Parameter-free Attention Network" |
| OmniSR | Hang Wang et al., "Omni Aggregation Networks for Lightweight Image Super-Resolution" |
| SAFMN | Long Sun et al., "Spatially-Adaptive Feature Modulation for Efficient Image Super-Resolution" |
| RCAN | Yulun Zhang et al., "Image Super-Resolution Using Very Deep Residual Channel Attention Networks" (ECCV 2018) |
| EDSR | Bee Lim et al., "Enhanced Deep Residual Networks for Single Image Super-Resolution" (CVPRW 2017) |
| SRResNet / SRGAN | Christian Ledig et al., "Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network" (CVPR 2017) |
| HAT | Xiangyu Chen et al., "Activating More pixels in Image Super-Resolution Transformer" |
| DAT | Zheng Chen et al., "Dual Aggregation Transformer for Image Super-Resolution" |
| SwinIR | Jingyun Liang et al., "SwinIR: Image Restoration Using Swin Transformer" |
| Swin2SR | Marcos V. Conde et al., "SwinV2 Transformer for Compressed Image Super-Resolution and Restoration" |
| SRFormer | Yupeng Zhou et al., "SRFormer: Permuted Self-Attention for Single Image Super-Resolution" |
| RGT | Zheng Chen et al., "Recursive Generalization Transformer for Image Super-Resolution" |
| DRCT | Yi-Hsin Chen et al., "DRCT: Saving Image Super-Resolution away from Information Bottleneck" |
| ATD | Leheng Zhang et al., "Transcending the Limit of Local Window: Advanced Super-Resolution Using Adaptive Token Dictionary" |
| Real-CUGAN | bilibili / ailab, https://github.com/bilibili/ailab |
| PLKSR / RealPLKSR | Dongheon Lee et al., "Partial Large Kernel CNNs for Efficient Super-Resolution" |
| RestoreFormer | Zhouxia Wang et al., "RestoreFormer: High-Quality Blind Face Restoration From Undegraded Key-Value Pairs" |
| RetinexFormer | Yuanhao Cai et al., "Retinexformer: One-stage Retinex-based Transformer for Low-light Image Enhancement" |
| SCUNet | Kai Zhang et al., "Practical Blind Denoising via Swin-Conv-UNet and Data Synthesis" |
| GRL | Yawei Li et al., "Efficient and Explicit Modelling of Image Hierarchies for Image Restoration" (CVPR 2023) |
| DITN | Bin Chen et al., "Dual Interactive Transformer Network for Efficient Image Super-Resolution" |
| SeemoRe | Eduard Zamfir et al., "See More Details: Efficient Image Super-Resolution by Experts Mining" - note: the seemoredetails reference implementation is released under CC BY-NC-SA 4.0 (academic/non-commercial); confirm the license of any specific checkpoint before commercial use |
| MoSR / MoESR | Mixture-of-experts-based super-resolution architectures available via Spandrel |
| DCTLSA | Zheng Wang et al., "DCT-based Local and Sparse Attention" family of efficient SR architectures |

Everything in this table is reachable automatically once Spandrel and (for
restrictively-licensed entries) spandrel_extra_arches are installed - none
of it required writing custom architecture code in this fork. Spandrel's
own README documents any per-architecture license notes in more detail than
this table does; check there for anything not covered above.

For the complete and current list of architectures Spandrel supports
(this fork does not hardcode which ones are available - it's whatever
version of spandrel/spandrel_extra_arches you have installed), see:
https://github.com/chaiNNer-org/spandrel#supported-architectures

## Fallback architectures implemented in this fork (`archs2/`)

The architectures below are NOT available in Spandrel, so this fork carries
its own transcription in the `realesrgan/archs2/` fallback registry (used
when Spandrel is not installed or cannot recognize a checkpoint). The layer
definitions follow the official implementations as closely as possible -
credit and licensing belong to the original authors. All transcriptions keep
the official module/parameter names so released checkpoints load with
strict key matching.

| Architecture | Authors / Paper | Official code | License | File in `archs2/` | Notes |
|---|---|---|---|---|---|
| CARN | Namhyuk Ahn, Byungkon Kang, Kyung-Ah Sohn - "Fast, Accurate, and Lightweight Super-Resolution with Cascading Residual Network" (ECCV 2018) | https://github.com/nmhkahn/CARN-pytorch | MIT | `carn_arch.py` | x2/x3/x4/x8 single-scale, CARN-M grouped-conv variant, official multi-scale model |
| MSRN | Juncheng Li, Faming Fang, Kangfu Mei, Guixu Zhang - "Multi-scale Residual Network for Image Super-Resolution" (ECCV 2018) | https://github.com/MIVRC/MSRN-PyTorch | MIT | `msrn_arch.py` | x2/x3/x4 DIV2K releases; feature width and block count inferred from the checkpoint |
| EDSR / MDSR | Bee Lim, Sanghyun Son, Heewon Kim, Seungjun Nah, Kyoung Mu Lee - "Enhanced Deep Residual Networks for Single Image Super-Resolution" (CVPRW 2017) | https://github.com/sanghyun-son/EDSR-PyTorch | MIT | `edsr_arch.py`, `mdsr_arch.py` | EDSR: single-scale + baseline releases and community variants (sizes inferred). MDSR: one checkpoint carries all scales, selected at run time via `set_scale(index)` |
| SRCNN | Chao Dong, Chen Change Loy, Kaiming He, Xiaoou Tang - "Learning a Deep Convolutional Network for Image Super-Resolution" (ECCV 2014) | https://github.com/Lornatang/SRCNN-PyTorch | Apache-2.0 (original repo unlicensed) | `srcnn_arch.py` | pre-upsample model: feed an already bicubic-upscaled image, output keeps its size |
| FSRCNN | Chao Dong, Chen Change Loy, Xiaoou Tang - "Accelerating the Super-Resolution Convolutional Neural Network" (ECCV 2016) | https://github.com/Lornatang/FSRCNN-PyTorch | Apache-2.0 (original repo unlicensed) | `fsrcnn_arch.py` | the deconvolution stride (scale) is not recoverable from a checkpoint and defaults to 4 |
| ESPCN | Chao Dong, Chen Change Loy, Kaiming He, Xiaoou Tang - "Efficient Sub-Pixel Convolutional Neural Network" (CVPR 2016) | https://github.com/Lornatang/ESPCN-PyTorch | Apache-2.0 (original repo unlicensed) | `espcn_arch.py` | the official output clamping to [0, 1] is kept |
| VDSR | Jiwon Kim, Jungwon Lee, Kyoung Mu Lee - "Accurate Image Super-Resolution Using Very Deep Convolutional Networks" (CVPR 2016) | https://github.com/sanghyun-son/EDSR-PyTorch (`src/model/vdsr.py`) | MIT | `vdsr_arch.py` | scale-agnostic via global residual learning |
| DRRN | Ying Tai, Jian Yang, Xiaoming Liu - "Image Super-Resolution via Deep Recursive Residual Network" (CVPR 2017) | https://github.com/jt827859032/DRRN-pytorch | MIT | `drrn_arch.py` | recursion depth defaults to the official 25 and is overridable; the reference model is grayscale |
| LapSRN | Wei-Sheng Lai, Jia-Bin Huang, Narendra Ahuja, Ming-Hsuan Yang - "Deep Laplacian Pyramid Networks for Fast and Accurate Super-Resolution" (CVPR 2017) | https://github.com/Lornatang/LapSRN-PyTorch (copy of https://github.com/twtygqyy/pytorch-LapSRN) | Apache-2.0 (original MIT) | `lapsrn_arch.py` | official forward returns one output per pyramid level; this transcription returns the highest-resolution one. Scale follows the number of levels (x2/x4/x8) |
| RDN | Yulun Zhang, Yapeng Tian, Yu Kong, Bineng Zhong, Yun Fu - "Residual Dense Network for Image Super-Resolution" (CVPR 2018) | https://github.com/sanghyun-son/EDSR-PyTorch (`src/model/rdn.py`) | MIT | `rdn_arch.py` | official RDNconfig A and B presets plus any compatible configuration - all sizes inferred from the checkpoint |
| DDBPN | Muhammad Haris, Gregory Shakhnarovich, Norikazu Otani - "Deep Back-Projection Networks for Super-Resolution" (CVPR 2018) | https://github.com/sanghyun-son/EDSR-PyTorch (`src/model/ddbpn.py`) | MIT | `ddbpn_arch.py` | scale recovered from the projection kernel size (6/8/12 -> x2/x4/x8); the DIV2K RGB mean of the official code is kept in its mean-shift layers |
| ECBSR | Xindong Zhang, Xintao Wang, Chao Dong, Ying Shan - "Edge-oriented Convolution Block for Real-time Super Resolution on Mobile Devices" (ACM MM 2021) | https://github.com/xindongzhang/ECBSR (`models/ecbsr.py` + `models/ecb.py`) | Apache-2.0 | `ecbsr_arch.py` | eval-mode inference re-parameterizes each ECB's five branches into a single 3x3 conv, exactly as in the official code |
| SRFBN | Yawei Li, Zhenyang Zhang, et al. - "Feedback Network for Image Super-Resolution" (CVPR 2019) | https://github.com/Paper99/SRFBN_CVPR19 (`models/srfbn_arch.py` + `blocks.py`) | MIT | `srfbn_arch.py` | official `FeedbackBlock.forward` hardcodes `.cuda()`; this transcription allocates on the input tensor's device. Only the final feedback step is returned; steps default to 4, scale follows the projection kernel (6/7/8/12 -> x2/x3/x4/x8) |
| MetaSR | Xuecai Hu, Haoyu Mu, Xiangyu Zhang, Zihua Wang, Leijian Huang, Yong Liu - "Meta-SR: A Magnification-Arbitrary Network for Super-Resolution" (CVPR 2019) | https://github.com/Lornatang/MetaSR-PyTorch | Apache-2.0 | `metasr_arch.py` | predicts upsampling kernels from sub-pixel coordinates at run time; integer magnifications only, default x4; [0, 1] input/output range |
| LIIF | Yinbo Chen, Sifei Liu, Shalini De Mello - "Learning Continuous Image Representation with Local Implicit Image Function" (CVPR 2021) | https://github.com/yinboc/liif | BSD-3-Clause | `liif_arch.py` | **arbitrary-scale**: one checkpoint upscales by any factor (x2, x3, x4, x1.5, ...). Encoders covered: EDSR baseline/r32f256, RDN. Official normalization ({sub: 0.5, div: 0.5}) applied inside forward so [0, 1] in/out matches the rest of archs2. RCAN/SwinIR encoders recognized-but-rejected until their stage |
| LTE | Jaewon Lee, Jihoon Yang, Sohyeon Lee, Doyeon Kim, Kyoung Mu Lee - "Local Texture Estimator for Implicit Representation Function" (CVPR 2022) | https://github.com/jaewon-lee-b/lte | BSD-3-Clause | `lte_arch.py` | **arbitrary-scale**, LIIF-class with local Fourier features (sharper texture). Official residual + normalization semantics kept. SwinIR encoders recognized-but-rejected until their stage |
| BSRN | Hoven Li et al. - "Blueprint Separable Residual Network for Efficient Image Super-Resolution" (ECCV 2022 Workshops / AIM, arXiv:2205.05996) | https://github.com/xiaom233/BSRN (`basicsr/archs/BSRN_arch.py` + `rfdnfinalB5_arch.py` + `Blocks.py` + `Upsamplers.py`) | MIT - "Copyright (c) 2022 Hoven Li" | `bsrn_arch.py` | Blueprint separable convs (Conv2d 1x1 pointwise + grouped depthwise). Covers both released variants: BSRN x2/x3/x4 (ESDB blocks) and BSRN-S (RFDNFINALB5: nn.Linear pointwise, RFDB blocks with the learnable cw gain). Inputs pass through the official 4x channel replication; BSConvS/DepthWiseConv variants (never released as checkpoints) are deliberately not claimed |
| RFDN | Jie Liu, Jie Tang, Gangshan Wu - "Residual Feature Distillation network for Lightweight Image Super-Resolution" (ECCV 2020 Workshops) | https://github.com/njulj/RFDN (`RFDN.py` + `block.py`) | MIT | `rfdn_arch.py` | upsampler includes ESA attention |
| IMDN | Zheng Hui, Xinbo Gao, Yunchu Yang, Xiumei Wang - "Lightweight Image Super-Resolution with Information Multi-distillation Network" (ACM MM 2019) | https://github.com/ofsoundof/IMDN (`models/IMDN.py` + `basicblock.py`) | MIT (official author's implementation; the better-known Zheng222/IMDN mirror is unlicensed) | `imdn_arch.py` | head / IMDBlocks / PixelShuffle layout of the official model |
| WDSR | Jiahui Yu, Yuhang He, Oscal T.-C. Chen - "Wide Activation for Efficient and Accurate Image Super-Resolution" (ECCV 2018) | https://github.com/ychfan/wdsr (`models/wdsr.py`) | MIT (NTIRE18 repo unlicensed) | `wdsr_arch.py` | weight-normalized convolutions; `weight_norm` is re-applied at build time so the weight_g/weight_v decomposition loads strictly |
| DRLN | Saeed Anwar, Nick Barnes - "DRLN: Densely Residual Learning for Image Super-Resolution" (2019) | https://github.com/saeed-anwar/DRLN (`TestCode/code/model/drln.py` + `ops.py`) | MIT | `drln_arch.py` | reuses the CARN helpers whose layouts are identical; the dilation-based channel-attention convolutions are declared locally |
| MWCNN | Pengju Liu, Hongzhi Zhang, Kai Zhang, Liang Lin, Wangmeng Zuo - "Multi-Level Wavelet-CNN for Image Restoration" (CVPR 2018 Workshops) | https://github.com/lpj0/MWCNN (MatConvNet, `Demo_SISR.m`) + https://github.com/lpj0/MWCNN_PyTorch (`model/mw.py` - class "BSR" - + `model/common.py` DWT/IWT/BBlock) | **No LICENSE in either official repo - all rights reserved (NON-COMMERCIAL, owner-approved transcription)** | `mwcnn_arch.py` | VDSR-style pre-upsample (bicubic-upscaled input at target resolution), scale-agnostic; official F160 models restore the grayscale Y channel, community F64/RGB variants covered via inference. 24-conv wavelet U-Net with Haar DWT/IWT (even H/W required). Official `iwt_init` hardcodes `.cuda()` - transcribed to allocate on the input device. Verified bitwise-identical to the official PyTorch code on CPU (max abs diff 0.0) |
| RLFN | Jie Liu, Jie Tang, Gangshan Wu - "Residual Local Feature Network for Efficient Super-Resolution" (ECCV 2022 Workshops / AIM, arXiv:2205.05674) | https://github.com/bytedance/RLFN (`model/rlfn.py` + `rlfn_s.py` + `rlfn_ntire.py` + `model/block.py`) | Apache-2.0 - "Copyright 2022 ByteDance" | `rlfn_arch.py` | Covers all three released variants: RLFN (6 RLFB blocks, 52 features), RLFN_S (48) and the NTIRE 2022 Efficient SR winner RLFN_Prune (4 blocks, separate mid_channels) - all sizes inferred from the checkpoint. Official ESA drops conv_max/conv3_ and its declared relu module is never called (parameter-less dead module kept for fidelity). Prefix layout (conv_1/block_i/conv_2) does not collide with the RFDN entry; detect() additionally rejects RFDB-style c4_r/c1_d keys both ways. Verified bitwise-identical to the official code on CPU (max abs diff 0.0) |
| TTSR | Chao Yang, Zhe An, Chen Liu, Yun Hu, Kai Huang - "Learning Texture Transformer Network for Image Super-Resolution" (CVPR 2020) | https://github.com/researchmm/TTSR (`model/TTSR.py` + `MainNet.py` + `SearchTransfer.py` + `LTE.py`, `utils.py` MeanShift) | MIT - "Copyright (c) 2022 Multimedia Research" | `ttsr_arch.py` | reference-based texture transformer: the official core takes four tensors (lr, lrsr, ref, refsr); the pipeline adds a self-reference mode ([0, 1] in/out) with MATLAB-style bicubic preprocessing equivalent to the official PIL `Image.BICUBIC`. The VGG19 LTE slices are declared under their original indices (slice1.0 / slice2.2 / slice2.5 / slice3.7 / slice3.10) so no pretrained download is needed. Scale is fixed at x4 by the three-stage PixelShuffle topology. Verified bitwise-identical to the official code on CPU (max abs diff 0.0) |
| SRFlow | Andreas Lugmayr, Martin Danelljan, Luc Van Gool, Radu Timofte - "SRFlow: Learning the Distribution of Exemplars in Normalizing Flows for Image Super-Resolution" (NeurIPS 2020) | https://github.com/andreas128/SRFlow (`code/models/modules/*`) | **No permissive license** - "Copyright (c) 2020 Huawei Technologies Co., Ltd.", CC BY-NC-SA 4.0, academic research only ("For commercial use, please contact Huawei Technologies Co., Ltd.") | `srflow_arch.py` | **NON-COMMERCIAL flagged**. Glow-style conditional flow over an RRDB encoder: ActNorm2d + InvertibleConv1x1 + CondAffineSeparatedAndCond + Split2d per level; the official DF2K_4X configuration (K=16, L=3, additionalFlowNoAffine=2, the split `L < levels - correction` quirk, stackRRDB blocks [1, 8, 15, 22] with concat) is inferred from the checkpoint shapes. Pipeline: stochastic SR via z ~ N(0, temperature), plus `sample()` (mean/std uncertainty maps over N samples - the uncertainty feature of this family) and `encode_nll()`. Verified bitwise vs the official code on CPU (encode, decode and the get_sr path - all max abs diff 0.0) |
| ClassSR | Xiangtao Kong, Xiangyuan Zhao, Ting Jiang, Xiaokang Chang, Lu Ma, Shengjin Zhang, Yapeng Lu, Yulun Zhang, Wangmeng Zuo - "ClassSR: A General Framework to Accelerate Super-Resolution Networks by Data Characteristic" (CVPR 2021) | https://github.com/Xiangtaokong/ClassSR (`codes/models/archs/classSR_rcan_arch.py` + `RCAN_arch.py` + `arch_util.py`) | **No LICENSE file in the official repo** - all rights reserved by default | `classsr_arch.py` | **NON-COMMERCIAL flagged**. Class-routed RCAN trio (36/50/64 features, 10 groups x 20 RCAB blocks) plus the CondNet classifier; per-sample hard routing (the official is_train=False path) with the softmax blend of all three nets exposed as `forward_blend()`; the classifier consumes x / 255 exactly as official. Verified bitwise on CPU (both routing paths, max abs diff 0.0) |
| USRNet | Kai Zhang, Luc Van Gool, Radu Timofte - "Deep Unfolding Network for Image Super-Resolution" (CVPR 2020) | https://github.com/cszn/USRNet (`models/network_usrnet.py` + `models/basicblock.py`) | MIT | `usrnet_arch.py` | deep unfolding: closed-form FFT data module + ResUNet prior + HyPaNet hyper-parameters over n_iter steps. The legacy `torch.rfft` / `torch.irfft` (torch <= 1.7) are replaced with the documented modern `fft2` / `ifft2` equivalent (identity roundtrip semantics, covered by a regression test); sf (scale factor) is a run-time input to the official model, not a weight - defaults to the released x4. Pipeline: kernel- and noise-aware (k=None -> delta kernel, sigma=None -> 0); `forward_official(x, k, sf, sigma)` keeps the official signature. Verified against the released usrnet.pth / usrnet_tiny.pth checkpoints (strict key matching, bounded outputs) and a float64 cross-check of the parameter-free data module |
| DPIR | Kai Zhang, Yawei Li, Wangmeng Zuo, Lei Zhang, Luc Van Gool, Radu Timofte - "Plug-and-Play Image Restoration with Deep Denoiser Prior" (IEEE TPAMI 2021, arXiv:2008.13751) | https://github.com/cszn/DPIR (`models/network_unet.py` UNetRes, `utils/utils_pnp.py`, `utils/utils_sisr.py`, `utils/utils_model.py`, `utils/utils_image.py`, `main_dpir_sisr.py`) | MIT - "Copyright (c) 2020 Kai Zhang (cskaizhang@gmail.com)" (verified verbatim December 2026) | `dpir_arch.py` | **plug-and-play with a deep denoiser prior**: the DRUNet (UNetRes, bias-free, nb=4, nc=[64,128,256,512], noise-level map concatenated as the extra input channel) plus the parameter-free HQS loop. Official semantics kept: cv2 INTER_CUBIC bicubic initialization (the shift_pixel classical-degradation path is caller-owned), `get_rho_sigma` schedule (iter_num=24, modelSigma1=49, modelSigma2=max(sf, noise*255), w=1), closed-form FFT data step (the official utils_sisr modern complex-torch version, transcribed verbatim - deliberately NOT shared with usrnet_arch whose port is the legacy view_as_real rewrite, so each stays bitwise-exact against its own source), modulo-16 ReplicationPad denoiser step (the official test_pad semantics; the official test-mode patch splitting is replaced by whole-image runs - bitwise-equal whenever the padded input fits the official 256 min_size window) and the optional x8 self-ensemble with the official augment/un-augment pattern. sf and the kernel are run-time inputs (non-blind: pass k=...); released drunet_gray.pth / drunet_color.pth load strict (keys m_head.weight / m_down{1,2,3}.{i}.res.* / m_tail.weight). Verified bitwise vs the official classes on CPU (trunk x4 variants, schedule, data step, full 24-iteration HQS loop with and without x8, cv2 init - all max abs diff 0.0) |
| SRNO | Mingxiang Wei, Zhangyang Gao, Yuanting Qiao, Ping Peng - "Super-Resolution Neural Operator" (CVPR 2023) | https://github.com/2y7c3/Super-Resolution-Neural-Operator (`models/sronet.py` + `galerkin.py` + `edsr.py`) | MIT | `srno_arch.py` | **arbitrary-scale neural operator**: LIIF-style local-ensemble queries through two Galerkin `simple_attn` blocks; unlike LIIF, coord is the full (H, W, 2) grid and cell is a scalar (2,) per image (official `datasets/wrappers.py`). The EDSR-baseline encoder (no_upsampling) is reused via the LIIF transcription (DRY import). Verified bitwise on CPU (max abs diff 0.0) |
| MambaIR | Hang Guo, Jinmin Li, Tao Dai, Zhihao Ouyang, Xudong Ren, Shuai Gu - "MambaIR: A Simple Baseline for Image Restoration with State-Space Model" (ECCV 2024, arXiv:2402.15648; MambaIRv2 CVPR 2025 shares the family) | https://github.com/csguoh/MambaIR (`basicsr/archs/mambair_arch.py`) | Apache-2.0 - "This project is released under the Apache 2.0 license" (LICENSE verified December 2026) | `mambair_arch.py` | **state space model (selective scan)**: SS2D 4-direction 2D scan (row/column-major + both reversed) inside VSSBlocks with per-channel skip_scale gates and RCAN-style CAB attention, ResidualStateSpaceGroups, PatchEmbed/UnEmbed tokenization. **GPU-dependency port**: the official `mamba_ssm` fused CUDA kernel (importable only on CUDA machines) is replaced by a pure-PyTorch transcription of `selective_scan_ref` - the official reference implementation the Mamba authors ship in the same file - keeping the exact op sequence (einsum order, float32 casts, delta_bias/softplus placement, per-step recurrence); DropPath/trunc_normal_/to_2tuple transcribed verbatim from timm (MIT), einops rearrange/repeat replaced by exact reshape/repeat_interleave equivalents. All released head variants covered: 'pixelshuffle' (classical SR x2/x3/x4), 'pixelshuffledirect' (lightweight, mlp_ratio=1.2, d_state=10) and '' (restoration, scale 1); 1conv/3conv residual connections; hyperparameters (embed_dim, depths, d_state, mlp_ratio, upscale, upsampler, resi_connection) all inferred from the checkpoint. `self.mean` is a plain attribute (never in a checkpoint) reconstructed from in_chans exactly as official. Verified bitwise vs the official code driven by its own selective_scan_ref on CPU (scan, all three head variants, both residual connections - all max abs diff 0.0) |
| MambaIRv2 | Hang Guo, Yong Guo, Yaohua Zha, Yulun Zhang, Wenbo Li, Tao Dai, Shu-Tao Xia, Yawei Li - "MambaIRv2: Attentive State Space Restoration" (CVPR 2025, arXiv:2411.15269) | https://github.com/csguoh/MambaIR (`basicsr/archs/mambairv2_arch.py` + `mambairv2light_arch.py`) | Apache-2.0 - "This project is released under the Apache 2.0 license" (LICENSE verified December 2026, same repo as MambaIR v1) | `mambairv2_arch.py` | **attentive state space model (window attention + single-scan selective scan)**: a Swin-style WindowAttention part plus the ASSM part, where the official Attentive State-space Equation adds a per-token semantic prompt to the scan's C matrix (`Cs = Cs + prompt`) before ONE single scan, and tokens are reordered by the SGN semantic-guided neighboring mechanism (gumbel-softmax routing over learned token dictionaries, sort + unfold/fold around the scan). The official repo ships two near-identical files that differ only in the feed-forward: ConvFFN (class MambaIRv2) and GatedMLP (class MambaIRv2Light) - both covered here with per-variant official keys; the released lightSR x2/x3/x4 weights are the Light class, classic SR (Base/Small/Large), Gaussian color denoising and JPEG CAR are the base class. **GPU-dependency port** (inherited from the MambaIR v1 transcription): the fused CUDA `mamba_ssm` kernel is replaced by the shared pure-PyTorch `selective_scan_ref` transcription imported DRY from `mambair_arch.py` (the K=1 grouped B/C path keeps the official op sequence). **Non-determinism note (official behavior, kept verbatim)**: the gumbel-softmax routing samples Gumbel noise each forward - the authors' own test configs run under `manual_seed: 10`, so seed the RNG for reproducible outputs. All heads covered ('pixelshuffle' x2/x3/x4, 'pixelshuffledirect', '' and 'nearest+conv'), and every hyperparameter (embed_dim, depths, per-stage num_heads, window_size from the odd-square bias table, d_state/inner_rank/num_tokens from the token-dictionary embeddings, mlp_ratio, convffn kernel, qkv_bias, resi_connection, base-vs-light variant) is inferred from the checkpoint. Verified bitwise vs the official files driven by the shared scan on CPU (10 configurations across both variants and all heads - max abs diff 0.0) |
| VQFR v1+v2 | Yue Wu, Yuqian Yang, et al. - "Towards Blind Face Restoration with Identity-Generative Hybrid Loss" (VQFR-v1, CVPR 2022) and "Blind Face Restoration with Vector Quantization Dictionary" (VQFR-v2, ICCV 2023) | https://github.com/TencentARC/VQFR (`vqfr/archs/vqfrv1_arch.py`, `vqfrv2_arch.py`, `vqganv1_arch.py`, `vqganv2_arch.py`, `quantizer_arch.py`, `ops/dcn`) | Apache-2.0 - "Copyright (C) 2022 THL A29 Limited, a Tencent company" (LICENSE verified verbatim December 2026); the pretrained-WEIGHT license is left open by the authors (their issue #41) | `vqfr_arch.py` | **VQ-dictionary blind face restoration, both official inference networks with the exact demo_util.py configs**: VQFRv1 (per-level VQ encoder/decoder with UpDownSample cond alignment and the L2VectorQuantizerKmeans 1024x256 codebook incl. the reservoir sampler, whose training-only branches never run in eval) and VQFRv2 (single-codebook Predict/Nearest token selection over a 1024x256 codebook on a 16x16 grid with the F.interpolate-based TextureWarpingModule stack). Both restore aligned 512x512 faces at scale 1. **Documented ports**: einops rearrange replaced by exact view-preserving permute/reshape equivalents (the get_feature view layout is kept so the decoder convs see the official memory layout bit for bit); the distutils LooseVersion gate and the CUDA-only modulated_deform_conv extension are replaced by the torchvision >= 0.9 branch the official code itself runs on every modern install; timm trunc_normal_ transcribed verbatim; sklearn codebook re-estimation is lazy-imported (training-only). All hyperparameters (base/level channels, block counts, attention flags, code_dim/num_code, cond channels, deformable groups, per-level rates from the UpDownSample conv presence) inferred from the checkpoint; spatial_size (the codebook grid, not stored in checkpoint keys) defaults to the official 16x16 and is overridable. Verified bitwise vs the official code on CPU (v1 forward + build, v2 forward + build across Predict/Nearest - all max abs diff 0.0) |
| SOUP-GAN | Kuan Zhang et al. (Mayo Radiology Informatics Lab) - "SOUP-GAN: Super-Resolution MRI Using Generative Adversarial Networks" (Bioengineering 8(2):73, 2022) | https://github.com/Mayo-Radiology-Informatics-Lab/SOUP-GAN (+ the KevinSR 0.1.20 PyPI sdist that carries the actual networks) | BSD-3-Clause - "Copyright (c) 2021, Mayo Radiology Informatics Lab" (LICENSE verified verbatim December 2026) | `soupgan_arch.py` | **2.5D thick-slice MRI/CT refinement GAN, structure-exact PyTorch transcription of the official TF SavedModels** (Thick-to-thin + Thin-to-thin - the official release ships TensorFlow SavedModels, no PyTorch code): the keras graph was dumped from the metadata embedded in saved_model.pb/keras_metadata.pb - 5 parallel attention branches (Conv3D 1->32 + ReLU, Conv3D 32->32 + ReLU, Conv3D 32->1 + ReLU, per-branch residual) blended by the (B,5) attention_indexes tensor through the official Dot(axes=-1), a 14-conv 32-channel 3x3x3 trunk, 5 output heads re-blended by the same indexes and a global residual add; the identity normalization/output Lambdas decoded from the serialized marshal bytecode. All 38 convs are 3x3x3 stride-1 same-padded (= torch Conv3d(padding=1) exactly, no padding port needed); torch module attribute names ARE the official TF variable names (conv3d..conv3d_37) so scripts/convert_soupgan_tf.py output loads strict with only the TF (k,k,k,in,out) -> torch (out,in,k,k,k) kernel permutation. **Honest scope note**: TF and PyTorch use different CPU conv kernels, so equality vs the official SavedModels is a measured max abs diff (~7e-7 relative at the official 0..10000 intensity scale on both models), not a bit-exact claim; forward() accepts the engine's (B,C,H,W) tensors with C channels treated as C slices, and the official attention_coeff(Z_FAC) schedule is included verbatim |
| Anime4K | bloc97 - "Anime4K: Real-Time Super-Resolution Algorithm for Anime" (v3.2 CNN family) | https://github.com/bloc97/Anime4K (`glsl/Upscale/Anime4K_Upscale_CNN_x2_S/M/L/VL/UL.glsl`) | MIT - "Copyright (c) 2019-2021 bloc97" (LICENSE verified verbatim December 2026) | `anime4k_arch.py` | **realtime anime upscaling CNN, ported from the official GLSL shaders** whose weights live inside the shader files as column-major mat4 rows: the S and M variants are embedded verbatim (every float is the exact decimal printed in the official shader, rounded back through float32 reproduces the converter tensors bit for bit; M is the canonical preset), and the dual-stream L/VL/UL variants load from checkpoints produced by `scripts/convert_anime4k_glsl.py`, which parses the GLSL with the exact M*v product semantics (weight[out][in_k] = arg[k*4+out]) and carries the save/binds/macro DAG wiring in its payload so one module executes every variant. relu-split inputs (max(v,0)/max(-v,0)), the raw un-relu'd MAIN sample with the verbatim zero fourth weight column (alpha channel padded with zeros), torch PixelShuffle(2) = the official Depth-to-Space cell mapping, replicate padding = mpv's CLAMP_TO_EDGE sampling, bilinear MAIN residual. Model-free family like FSR 1: no official .pth exists, detect() only claims converter payloads and the built-in variants are selected via `--arch anime4k` (+ `--arch-opt variant=s|m`); scale 2 (chain twice for x4 like the official mpv pipelines). Verified against an independent literal emulation of the shader semantics (explicit taps, GLSL orientation, scatter pixel-shuffle) on CPU: S/M/L all max abs diff <= 3e-07 |
| FBCNN | Jiaxi Jiang, Kai Zhang, Radu Timofte - "Towards Flexible Blind JPEG Artifacts Removal (FBCNN)" (ICCV 2021) | https://github.com/jiaxi-jiang/FBCNN (`models/network_fbcnn.py`) | Apache-2.0 | `fbcnn_arch.py` | compressed-domain restoration (scale 1): U-Net with QF-modulated QFAttention decoder blocks; predicts the quality factor (Sigmoid head) and accepts an external `qf_input` override (the official flexibility feature). `forward_official` returns (image, qf) exactly as official. Verified bitwise on CPU (image + quality factor + override path, max abs diff 0.0) |
| PromptIR | Vaishnav Potlapalli, Syed Waqas Zamir, Salman Khan, Fahad Shahbaz Khan - "PromptIR: Prompting for All-in-One Blind Image Restoration" (NeurIPS 2023) | https://github.com/va1shn9v/PromptIR (`net/model.py`) | **ACADEMIC PUBLIC LICENSE** (LICENSE.md) - non-commercial use permitted, commercial use requires contacting the authors (vaishnav.potlapalli@mbzuai.ac.ae) | `promptir_arch.py` | **NON-COMMERCIAL flagged**. All-in-one restoration (deblur / denoise / denoise-x3): Restormer-style transformer encoder/decoder with input-conditioned PromptGenBlock prompts at three decoder levels; the decoder=True released layout and the decoder=False build are both covered. The official einops `rearrange` calls are replaced with exact reshape/permute equivalents (torch-only module). Verified bitwise to the official code on CPU (max abs diff 0.0) |
| AirNet | Boyun Li, Xiangtao Liu, Kongxu Hu, Qi Li, Junjie Wen, Meng Qi, Zongze Zhang, Wangmeng Zuo - "All-in-One Image Restoration for Unknown Corruption" (CVPR 2022) | https://github.com/XLearning-SCU/2022-CVPR-AirNet (`net/encoder.py` + `net/DGRN.py` + `net/model.py` + `net/moco.py` + `net/deform_conv.py`) | **No LICENSE in the official repo** - all rights reserved by default | `airnet_arch.py` | **NON-COMMERCIAL flagged**. All-in-one restoration (noise / rain / haze, single network): CBDE contrastive degradation encoder (MoCo) feeds the degradation-guided DGRN restorer (SFT + modulated deformable conv). The official `mmcv.ops.modulated_deform_conv2d` dependency is replaced with a pure-PyTorch implementation of the same operator (interleaved `[y0, x0, ...]` offset layout, bilinear zero-outside sampling, sigmoid mask), documented in the file header and cross-checked in float64 against a naive reference; the MoCo key encoder / queue buffers are kept so the released checkpoints load strictly, with the queue size inferred from the checkpoint. The official training-branch `.cuda()` hardcode (like SRFBN's) is transcribed to device-safe allocation. Verified bitwise to the official code on CPU (eval path, strict re-load and the training branch - all max abs diff 0.0) |
| ZSSR | Assaf Shocher, Nadav Cohen, Michal Irani - ""Zero-Shot" Super-Resolution Using Deep Internal Learning" (CVPR 2018) | https://github.com/assafshocher/ZSSR (`ZSSR.py` + `configs.py`) | **The Weizmann Institute of Science Academic Non Commercial Software Code License** - (C) 2018 WIS and Yeda Research and Development; "...for academic and noncommercial use only..."; "For commercial use please e-mail Yeda at: info.yeda@weizmann.ac.il" | `zssr_arch.py` | **NON-COMMERCIAL flagged** (roadmap row previously said "terms pending" - now reviewed line by line). Zero-shot deep internal learning (Addendum #2 / #32): the official TF-1.x program trains one net per image, so no released checkpoints exist - the port covers the ZSSRNet conv stack (depth 8, width 64, global residual, official init stddev = sqrt(init_variance / prod(shape[0:3]))) plus the father/son self-supervised pipeline (gradual SR, blur-kernel son generation with the official zero-mean/unit-var normalization, geometric self-ensemble median fusion, back-projection). Documented deviations: MATLAB imresize -> torch bicubic; LR-policy slope fit -> fixed-schedule decay. Verified functionally (reconstruction beats bicubic after training, seed-deterministic, strict registry round trip) |
| LatticeNet | Xiaotong Luo, Yuan Xie, Yulun Zhang, Yanyun Qu, Cuihua Li, Yun Fu - "LatticeNet: Towards Lightweight Image Super-resolution with Lattice Block" (ECCV 2020) | no official code - transcribed from the only public PyTorch implementation https://github.com/ymff0592/super-resolution (`model/latticenet.py` + `model/common.py`) | **No LICENSE file in that repository** - all rights reserved by default (LICENSE fetch returns 404, verified December 2026) | `latticenet_arch.py` | **NON-COMMERCIAL flagged** (source recorded per the no-license policy). Lattice Blocks with the CC (Combination Coefficient) attention that fuses channel mean AND unbiased channel std through two parallel SE-style MLPs averaged as (ca_mean + ca_var)/2, backward Top-Down-Modulation fusion (T_tdm{i} on the deep path concatenated with L_tdm{i} on the shallow residuals, deepest-to-shallowest), LeakyReLU(0.05) throughout, DIV2K mean shift in/out. Scale (x2/x3/x4) follows the tail upsampler width; feature width and body-unit count inferred from the checkpoint; sub_mean/add_mean values are overwritten by the checkpoint on strict load. Verified bitwise vs the reference implementation on CPU for x2/x3/x4 (max abs diff 0.0) |
| FSR 1 | AMD FidelityFX Super Resolution Sample - "Copyright (c) 2021 Advanced Micro Devices, Inc." | https://github.com/GPUOpen-Effects/FidelityFX-FSR (`ffx-fsr/ffx_fsr1.h`, v1.20210629, float paths FSR_EASU_F / FSR_RCAS_F) | MIT (verified verbatim, December 2026) | `fsr1_arch.py` | **model-free real-time game upscaling family (Addendum #35)** - no weights at all: EASU (12-tap edge-adaptive spatial upsampling with the official direction/anisotropy shaping and min/max-of-4 dering clamp) + RCAS (5-tap robust contrast adaptive sharpening with the clip-limiting shared cross-channel lobe, FSR_RCAS_LIMIT = 0.25 - 1/16, sharpness in stops like FsrRcasCon). The shader's fast-approximate reciprocals are replaced by exact reciprocals (documented deviation); gather4 sampling is explicit clamped texel indexing. detect() never claims a state_dict - used explicitly via `--arch fsr1`. Cross-checked in float64 against independent scalar references (max diff < 1e-6, summation-order only) |
| ISTA-Net | Jian Zhang, Bernard Ghanem - "ISTA-Net: Interpretable Optimization-Inspired Deep Network for Image Compressive Sensing" (CVPR 2018) | https://github.com/jianzhangcs/ISTA-Net-PyTorch (`Train_CS_ISTA_Net.py`, classes BasicBlock / ISTANet) | **No LICENSE in the official repo** - all rights reserved by default | `istanet_arch.py` | **NON-COMMERCIAL flagged**. Optimization-inspired deep unfolding (Addendum #31), sibling of USRNet: 9 ISTA phases with lambda_step / soft_thr parameters, the forward/backward conv pairs and the soft-threshold prox; parameter names (fcs.<i>.*) kept identical so the released net_params_*.pkl checkpoints load strictly. The sampling matrix Phi and initialization Qinit stay run-time inputs (official signature `forward_official(Phix, Phi, Qinit)`); the image convenience path defaults to Phi = Qinit = I_1089 on 33x33 stride-32 blocks. Verified bitwise vs the official classes on CPU (max abs diff 0.0) |
| DFCAN | Chang Qiao et al. - "Evaluation and development of deep neural networks for image super-resolution in optical microscopy" (Nature Methods 2021) | https://github.com/qc17-THU/DL-SR (`src/models/DFCAN16.py` + `src/models/common.py`, official Keras/TF implementation of DFCAN/DFGAN) | MIT - "Copyright (c) 2021 Chang Qiao" | `dfcan_arch.py` | **microscopy / scientific SR family (Addendum #36)**: Fourier Channel Attention (|FFT|^0.8 + 1e-8, fftshift quadrant swap, bilinear resize to size_psc=128, global average, reduction-16 sigmoid gate) inside 4 ResidualGroups x 4 FCABs, erf-exact gelu, PixelShuffle upsampler, grayscale [0, 1] in/out. Released checkpoints are Keras .h5 (no PyTorch state_dict exists), so detect() matches the layer layout at moderate confidence; verified functionally (FFT helper vs numpy float64 reference, quadrant-swap semantics, contract tests) |
| waifu2x (upconv_7 / vgg_7 / upcunet / cunet) | nagadomi - waifu2x (Torch/Lua, `lib/srcnn.lua`) + the author's own PyTorch port https://github.com/nagadomi/nunif (`waifu2x/models/upconv_7.py`, `vgg_7.py`, `cunet.py`) | https://github.com/nagadomi/waifu2x | MIT - "Copyright (c) 2016 nagadomi" (waifu2x, weights covered per issue #478); nagadomi/nunif MIT (verified verbatim December 2026) | `waifu2x_arch.py` | **anime / illustration SR family (roadmap row "waifu2x (anime)")**: all four official architectures - upconv_7 (scale 2, offset 14), vgg_7 (scale 1, offset 7), the cascaded U-Net pair upcunet (scale 2, offset 36) and cunet (scale 1, offset 28, the default art model since November 2018) with SE blocks (reduction 8). Net output sizes follow the official `scale*H - 2*offset` valid-convolution semantics and `forward_full` reproduces the official whole-image path (replicate pad ceil(offset/scale) -> exactly scale*H). detect() matches the nunif state_dict layout (`net.*` Sequentials / `unet1.*`+`unet2.*` cascades). Note: Real-CUGAN's UpCunet2x generator derives from waifu2x cunet and shares the exact upcunet key/shape signature - auto-detect keeps realcugan (1.0) winning that documented tie; use `--arch waifu2x_upcunet` for the waifu2x pipeline semantics (z1 clamp + replicate padding), and realcugan detect was taught to reject the plain-conv cunet bottom. Verified bitwise on CPU against verbatim official nunif reference classes (max abs diff 0.0) |

## Model-type licensing research (staged roadmap)

docs/Uncovered_SR_Models_Research.md (branch `docs/uncovered-sr-models-research`)
lists every SR model family HG-ESR-NET does not cover yet. **Before any of
those families is transcribed into `archs2/`, the license its creator attached
to the official implementation is researched and recorded here** - exactly as
stated by the creators, not paraphrased. The attribution mechanism that
implements this:

1. Every arch file in `realesrgan/archs2/` opens with a docstring naming the
   official repository, the copyright line / license the creator attached, and
   the paper - so attribution travels with the code itself.
2. This section tracks the license status of every family on the staged
   roadmap (verified December 2026 via the repositories below). "Verified"
   means the LICENSE file / README license statement was read directly.
3. Families whose creators released **no license or a non-commercial license**
   are still implemented (the user's call, marked here and in the file
   header) - but you are responsible for respecting the creator's terms: do
   not use those checkpoints/code in a commercial product before checking
   with the creator, the same way spandrel_extra_arches architectures are
   treated.
4. `detect()` refuses checkpoint variants a stage cannot build yet, so an
   unsupported family never loads silently.

| Family / model | Official code | License as stated by the creator | Status | Stage |
|---|---|---|---|---|
| LIIF (arbitrary-scale) | https://github.com/yinboc/liif | **BSD-3-Clause** - "Copyright (c) 2020, Yinbo Chen" | Verified (LICENSE) | V1.3.23 - shipped |
| LTE (arbitrary-scale) | https://github.com/jaewon-lee-b/lte | **BSD-3-Clause** - "Copyright (c) 2022, jaewon-lee-b" | Verified (LICENSE) | V1.3.23 - shipped |
| MWCNN (wavelet) | https://github.com/lpj0/MWCNN (MatConvNet) + https://github.com/lpj0/MWCNN_PyTorch | **No LICENSE file in either official repo** - all rights reserved by default (no license statement in either README) | Verified absent (December 2026, both repos) | V1.3.25 - shipped - **NON-COMMERCIAL flagged** |
| MambaIR / MambaIRv2 (SSM) | https://github.com/csguoh/MambaIR | **Apache-2.0** - "This project is released under the Apache 2.0 license" | Verified (LICENSE file + README, December 2026) | shipped as `mambair_arch.py` (ECCV 2024) + `mambairv2_arch.py` (CVPR 2025; both official v2 files - the ConvFFN MambaIRv2 and the GatedMLP MambaIRv2Light - covered with per-variant official keys); the fused CUDA `mamba_ssm` kernel is replaced by the authors' own pure-PyTorch `selective_scan_ref`, documented in the file headers |
| BasicVSR / BasicVSR++ / EDVR (video) | source recorded: https://github.com/open-mmlab/mmagic (ex-MMEditing; the BasicSR-lineage video archs live there), original BasicVSR paper repo https://github.com/csdwren/Pami-VSR | **Apache-2.0** | Verified (repo, December 2026) | documented-only - not loader-applicable: multi-frame video pipelines (bidirectional propagation + flow alignment take a frame SEQUENCE, not a single image), so there is no single-image state_dict to auto-detect; sources recorded per the fallback documentation rule |
| DiffBIR (diffusion restoration) | https://github.com/XPixelGroup/DiffBIR | **Apache-2.0** - "This project is released under the Apache 2.0 license" (LICENSE verified verbatim, December 2026) | Verified (LICENSE) | documented-only - the restoration pipeline is a two-stage diffusion system (stage-1 SwinIR-ish denoiser + stage-2 ControlNet-guided Stable Diffusion), whose behaviour depends on the external SD checkpoint rather than a single self-contained state_dict; source recorded |
| StableSR (diffusion SR) | https://github.com/IceClear/StableSR | **S-Lab License 1.0** - "Redistribution and use should follow this license" - non-commercial, research-only (README + HF model card) | Verified (README/HF card, December 2026) | documented-only - **NON-COMMERCIAL flagged**, diffusion pipeline (SD-2.1 backbone) not loader-applicable; source recorded |
| SUPIR (SDXL restoration) | https://github.com/Fanghua-Yu/SUPIR | **Custom LICENSE** - "available for use, reproduction, and distribution strictly for non-commercial purposes" (verified verbatim, December 2026) | Verified (LICENSE) | documented-only - **NON-COMMERCIAL flagged**, SDXL-based pipeline (needs SDXL + SUPIR ckpts + face detector) not loader-applicable; source recorded |
| VQFR (face) | https://github.com/TencentARC/VQFR | **Apache-2.0** - "Copyright (C) 2022 THL A29 Limited, a Tencent company... VQFR is licensed under the Apache License Version 2.0 except for the third-party components listed below" (LICENSE verified verbatim December 2026); the pretrained-WEIGHT license is left open by the authors (tracked in their issues #41) | Verified (LICENSE, December 2026) | shipped as `vqfr_arch.py` (V1.3.30) - both official inference networks (VQFRv1 + VQFRv2, including the codebook/quantizer and the deformable-alignment stack) with all hyperparameters inferred from the checkpoint; the face-crop/paste-back helper stays external (users pair it with facexlib or the engine's own pipeline), the codebook is embedded in the main checkpoint, and the weight-license question only affects redistributing the .pth files, not the transcription |
| GPEN (face) | source recorded (no license is detectable): https://github.com/yangxy/GPEN | **No LICENSE file** - all rights reserved by default; the author even REMOVED the License section from the README (commit b611a9f), leaving no license statement at all | Verified absent (repo root listing + README, December 2026) | documented-only - **NON-COMMERCIAL flagged**: StyleGAN2-based face restoration (needs RetinaFace alignment, custom CUDA fused ops, GPEN ckpts); using its code/weights commercially requires the author's permission; source recorded per the fallback documentation rule |
| waifu2x (anime) | https://github.com/nagadomi/waifu2x (Torch/Lua) + the author's own PyTorch port https://github.com/nagadomi/nunif (**MIT**, verified verbatim December 2026) | **MIT** - author confirms it covers the weights in `models/` (issue #478) | Verified (LICENSE + issue + nunif LICENSE, December 2026) | shipped as `waifu2x_arch.py` (upconv_7 / vgg_7 / upcunet / cunet) |
| Anime4K (anime, real-time) | https://github.com/bloc97/Anime4K | **MIT** - "A short and simple permissive license" (LICENSE verified, December 2026) | Verified (LICENSE) | shipped as `anime4k_arch.py` (V1.3.30) - the v3.2 Upscale-CNN-x2 family ported from the official GLSL shaders (S/M embedded verbatim, L/VL/UL via scripts/convert_anime4k_glsl.py), model-free like FSR 1 with converter-payload auto-detection; the mpv chaining presets (clamp-highlights/restore/deblur passes) stay external like every other pipeline glue |
| RLFN (efficient) | https://github.com/bytedance/RLFN | **Apache-2.0** - "Copyright 2022 ByteDance" (file headers) | Verified (LICENSE, December 2026) | V1.3.26 - shipped |
| BSRN (efficient) | https://github.com/xiaom233/BSRN | **MIT** - "Copyright (c) 2022 Hoven Li" | Verified (LICENSE, December 2026) | V1.3.24 - shipped |
| TTSR (reference-based) | https://github.com/researchmm/TTSR | **MIT** - "Copyright (c) 2022 Multimedia Research" | Verified (LICENSE, December 2026) | shipped |
| SRFlow (uncertainty / normalizing flow) | https://github.com/andreas128/SRFlow | **CC BY-NC-SA 4.0** - "Copyright (c) 2020 Huawei Technologies Co., Ltd." - academic research only, commercial use requires contacting Huawei | Verified (LICENSE, December 2026) | shipped - **NON-COMMERCIAL flagged** |
| ClassSR (semantic / class-routed) | https://github.com/Xiangtaokong/ClassSR | **No LICENSE file** in the official repo - all rights reserved by default | Verified absent (December 2026) | shipped - **NON-COMMERCIAL flagged** |
| USRNet (deep unfolding) | https://github.com/cszn/USRNet | **MIT** | Verified (LICENSE, December 2026) | shipped |
| SRNO (neural operator, arbitrary-scale) | https://github.com/2y7c3/Super-Resolution-Neural-Operator | **MIT** | Verified (LICENSE, December 2026) | shipped |
| FBCNN (compressed-domain JPEG restoration) | https://github.com/jiaxi-jiang/FBCNN | **Apache-2.0** | Verified (LICENSE, December 2026) | shipped |
| PromptIR (all-in-one prompt) | https://github.com/va1shn9v/PromptIR | **ACADEMIC PUBLIC LICENSE** - non-commercial (LICENSE.md), commercial use requires contacting vaishnav.potlapalli@mbzuai.ac.ae | Verified (LICENSE.md, December 2026) | shipped - **NON-COMMERCIAL flagged** |
| AirNet (all-in-one restoration) | https://github.com/XLearning-SCU/2022-CVPR-AirNet | **No LICENSE file** in the official repo | Verified absent (December 2026) | shipped - **NON-COMMERCIAL flagged** |
| ZSSR (zero-shot) | https://github.com/assafshocher/ZSSR | **Weizmann Institute of Science Academic Non Commercial Software Code License** - "...for academic and noncommercial use only...", "For commercial use please e-mail Yeda at: info.yeda@weizmann.ac.il" | Verified verbatim (LICENSE, December 2026) | shipped - **NON-COMMERCIAL flagged** |
| FSR 1 (model-free game upscaling) | https://github.com/GPUOpen-Effects/FidelityFX-FSR | **MIT** - "Copyright (c) 2021 Advanced Micro Devices, Inc." | Verified verbatim (LICENSE, December 2026) | shipped |
| ISTA-Net (deep unfolding, CS) | https://github.com/jianzhangcs/ISTA-Net-PyTorch | **No LICENSE file** in the official repo | Verified absent (December 2026) | shipped - **NON-COMMERCIAL flagged** |
| DFCAN / SOUP-GAN (microscopy) | DFCAN: https://github.com/qc17-THU/DL-SR (**MIT** - "Copyright (c) 2021 Chang Qiao", verified verbatim); SOUP-GAN: https://github.com/Mayo-Radiology-Informatics-Lab/SOUP-GAN (**BSD-3-Clause**, verified December 2026) | DFCAN MIT shipped; SOUP-GAN BSD-3 | Verified (December 2026) | DFCAN shipped; SOUP-GAN shipped as `soupgan_arch.py` (V1.3.30) - structure-exact PyTorch transcription of the official TF SavedModels (Thick-to-thin + Thin-to-thin) with the TF-variable key layout and scripts/convert_soupgan_tf.py; the slice-stack input is handled by treating engine channels as slices, exactly like the official KevinSR wrapper |
| MFQEv2.0 (compressed video) | source recorded: https://github.com/RyanXingQL/MFQEv2.0 (official TPAMI'19 implementation; repo archived read-only March 2025, successor PowerQE) | **Apache-2.0** (repo sidebar + LICENSE, December 2026) | Verified (LICENSE) | documented-only - multi-frame compressed-video pipeline (bidirectional LSTM + quality map + MVrefine over frame sequences with QP metadata); not a single-image state_dict arch, so not loader-applicable; source recorded |
| DPIR (plug-and-play) | https://github.com/cszn/DPIR | **MIT** - "Copyright (c) 2020 Kai Zhang (cskaizhang@gmail.com)" (LICENSE read verbatim December 2026); the companion cszn/DPSR repo carries no LICENSE | DPIR Verified verbatim; DPSR verified absent | shipped as `dpir_arch.py` (DRUNet denoiser prior + the parameter-free HQS loop, official cv2 bicubic init and get_rho_sigma schedule; DPSR stays documented-later) |
| Self-Exemplar (Huang CVPR 2015) | source recorded (no license is detectable): https://github.com/jbhuang0604/SelfExSR | **No LICENSE file** - all rights reserved by default (repo root listing has no LICENSE; re-verified December 2026); MATLAB implementation (sr_demo.m) | Verified absent (December 2026) | documented-only - **NON-COMMERCIAL flagged**: classic internal-exemplar algorithm (no neural checkpoint at all), the official MATLAB source is recorded here per the fallback documentation rule; a PyTorch port would need the author's permission |
| KAN-SR (Kolmogorov-Arnold networks) | source recorded (no licensed official single-image code is detectable): SRKAN (Choi & Yu, ECCV-SGA 2024 workshop) has NO public official code at all; the closest public artifacts - hyperspectral HSR-KAN (https://github.com/Baisonm-Li/HSR-KAN) and pykan (https://github.com/KindXiaoming/pykan, MIT, generic KAN library, not an SR arch) - carry no SR-model code/license | - | Verified (December 2026) | deferred until licensed official single-image code exists; sources recorded per the fallback documentation rule |
| CinCGAN (unpaired) | source recorded (no official code is detectable): the CVPRW 2018 paper (Yuan et al., arXiv:1804.04204) never released an official repo; community PyTorch implementations exist (sangyun884/CinCGAN-pytorch, Junshk/CinCGAN-pytorch) but carry NO LICENSE | - | Verified (December 2026) | deferred - no official code to transcribe (unpaired degradation-aware training is a paradigm, not a loader arch); sources recorded per the fallback documentation rule |
| NeRF-SR (neural rendering) | source recorded: https://github.com/cwchenwang/NeRF-SR (official ACM MM 2022 implementation; arXiv:2112.01759) | **No LICENSE file** - all rights reserved by default (repo root listing has no LICENSE; verified December 2026) | Verified absent (December 2026) | documented-only - **NOT loader-applicable regardless of license**: a per-scene NeRF optimization (multi-view rays + supersampling), not a state_dict image-to-image network; source recorded per the fallback documentation rule |
| DLSS 4 / FSR 4 / XeSS (game upscaling) | sources recorded: NVIDIA DLSS (closed SDK + proprietary models, dlss-sdk), AMD FSR 4 (closed-source model inside AGS SDK), Intel XeSS (github.com/intel/xess - MIT SDK but the ML model binaries are proprietary) | Proprietary model weights - not redistributable, not transcribable | Verified (vendor documentation, December 2026) | the model-free open member of this family, AMD FSR 1.0 (EASU/RCAS, MIT), is **shipped as `fsr1_arch.py`**; DLSS 4 / FSR 4 / XeSS ML weights remain documented-only (weights are vendor-encrypted per-device; there is no open checkpoint and no license permitting transcription) |
| LatticeNet (efficient) | no official code; only public PyTorch implementation https://github.com/ymff0592/super-resolution (source recorded even though no license is detectable) | **No LICENSE file in that repository** - all rights reserved by default | Verified absent (raw LICENSE fetch returns 404, December 2026) | shipped as `latticenet_arch.py` - **NON-COMMERCIAL flagged**; the official authors (ECCV 2020) never released code, so the transcription is credited to the community implementation and flagged the same way as ClassSR/AirNet/ISTA-Net |

**Documentation-wave addendum (December 2026 - the remaining Full-Run rows):**
every family from the remaining audit table now carries a verified status +
recorded source above. Shipped from the table: DPIR (`dpir_arch.py`), MambaIR
(`mambair_arch.py`), LatticeNet (`latticenet_arch.py` - NON-COMMERCIAL),
MambaIRv2 (`mambairv2_arch.py`, V1.3.29) and, from the V1.3.30 image-section
completion wave, VQFR v1+v2 (`vqfr_arch.py`), SOUP-GAN (`soupgan_arch.py`) and
Anime4K (`anime4k_arch.py`). Documented-only (recorded source; not loader-applicable or no license):
BasicVSR/BasicVSR++/EDVR, DiffBIR, StableSR, SUPIR, GPEN, MFQEv2.0,
Self-Exemplar, KAN-SR, CinCGAN, NeRF-SR, DLSS 4 / FSR 4 / XeSS.

"Unverified" rows are checked right before their implementation wave begins -
the result goes here first, then the arch file carries it in its docstring
header. License research for the remaining niche families (event/spike
cameras, point cloud, thermal, RAW domain, text-guided, burst, quantum,
audio-SR, etc.) is done the same way, wave by wave.

## This fork's own additions

Written specifically for this fork, not derived from the projects above:

- `realesrgan/universal_loader.py` - the hybrid loader that tries Spandrel
  first, falls back to `archs2/`, and adds a separate ONNXRuntime path.
- `realesrgan/archs2/` - the hand-written fallback registry (RRDBNet,
  SRVGGCompact, RealCUGAN 2x/3x/4x, plus the 44 transcriptions in the
  [table above](#fallback-architectures-implemented-in-this-fork-archs2))
  used only when Spandrel cannot recognize a checkpoint. Layer definitions
  here follow the reference implementations in BasicSR / the official
  bilibili/ailab RealCUGAN repo (credited above) as closely as possible;
  the RealCUGAN network classes are transcribed from the official
  `upcunet_v3.py` source, keeping only the plain forward-pass path (not
  RealCUGAN's own custom tiling implementation - this fork tiles via
  `RealESRGANer`'s standard `tile_process()` instead).
- `realesrgan/model_url.py` - `--model_url` support: resolving a model link
  (including Google Drive share-link normalization) to a local cached file.
- `realesrgan/logging_setup.py` - centralized `--log_level` / `--verbose`
  logging configuration.
- The automatic OOM-retry logic in `realesrgan/utils.py`'s `tile_process()`.
- `test_universal_loader.py`, the `--model_path` / `--model_url` / `--arch` /
  `--list_archs` / `--log_level` / `--verbose` CLI additions in
  `inference_realesrgan.py`, and the requirements.txt / setup.py updates
  for Python 3.11/3.12/3.13 support.

See [VERSION.md](VERSION.md) for the version-by-version breakdown of when
each of these was added.

## Demo images & derived media

The demo inputs in `inputs/` are the maintainer's own originals
(Copyright (c) 2026, Muhammad Farhan (Hanzet22)), with three exceptions
credited here:

- [OC Furry Dragon](https://furbooru.org/images/75812)
- Photo of Gintan standing in the middle of the city, posted by [@FurryGintan](https://x.com/FurryGintan/status/2129106613990781051)
- FurMony character lineup, posted by [@furmony](https://x.com/furmony/status/2129515478083362871)

The rendered results derived from these inputs (the per-model sets under
`Comparison/`, shown side by side in [Repo-Test.md](Repo-Test.md)) are
generated by this fork's own inference code and distributed under the same
license as the rest of the repository.

Everything under `assets/showcase/` is the maintainer's own material.

For the historical record: an earlier demo set (V1.3.20 and before) used
different stock inputs; those were removed in V1.3.21 and the three external
images above are the only ones carried over into the current set.

## Licensing note

This fork mixes code and dependencies under **different licenses**:

| Code | License | Notes |
|---|---|---|
| Real-ESRGAN (this fork's base) | BSD-3-Clause | training pipeline kept intact |
| BasicSR | Apache-2.0 | only needed for training (`requirements.txt`'s `train` extra) |
| Spandrel | MIT | primary loading engine |
| `carn_arch.py` | MIT | transcribed from nmhkahn/CARN-pytorch |
| `msrn_arch.py` | MIT | transcribed from MIVRC/MSRN-PyTorch |
| `srcnn_arch.py`, `fsrcnn_arch.py`, `espcn_arch.py`, `lapsrn_arch.py`, `metasr_arch.py` | Apache-2.0 | transcribed from the Lornatang implementations |
| `vdsr_arch.py`, `rdn_arch.py`, `ddbpn_arch.py` | MIT | transcribed from sanghyun-son/EDSR-PyTorch model files |
| `liif_arch.py`, `lte_arch.py` | BSD-3-Clause | transcribed from yinboc/liif and jaewon-lee-b/lte |
| `bsrn_arch.py` | MIT | transcribed from xiaom233/BSRN ("Copyright (c) 2022 Hoven Li"; covers BSRN x2/x3/x4 and the BSRN-S RFDNFINALB5 variant) |
| `mwcnn_arch.py` | None (all rights reserved) | transcribed from the author's official lpj0/MWCNN_PyTorch - **NON-COMMERCIAL**: no LICENSE file exists in either official repo (lpj0/MWCNN, lpj0/MWCNN_PyTorch, both checked December 2026); do not use MWCNN arch code or checkpoints commercially without clearing it with the author (contact per the official README: lpj008@126.com) |
| `rlfn_arch.py` | Apache-2.0 | transcribed from bytedance/RLFN ("Copyright 2022 ByteDance"; covers RLFN, RLFN_S and the NTIRE 2022 RLFN_Prune variant) |
| `ttsr_arch.py` | MIT | transcribed from researchmm/TTSR ("Copyright (c) 2022 Multimedia Research") |
| `srflow_arch.py` | CC BY-NC-SA 4.0 | transcribed from andreas128/SRFlow ("Copyright (c) 2020 Huawei Technologies Co., Ltd.") - **NON-COMMERCIAL**: academic research only, commercial use requires contacting Huawei |
| `classsr_arch.py` | None (all rights reserved) | transcribed from Xiangtaokong/ClassSR - **NON-COMMERCIAL**: no LICENSE file in the official repo (checked December 2026) |
| `usrnet_arch.py` | MIT | transcribed from cszn/USRNet (legacy torch.rfft/irfft replaced by the documented modern fft2/ifft2 port, see the file header) |
| `srno_arch.py` | MIT | transcribed from 2y7c3/Super-Resolution-Neural-Operator |
| `fbcnn_arch.py` | Apache-2.0 | transcribed from jiaxi-jiang/FBCNN |
| `promptir_arch.py` | Academic Public License | transcribed from va1shn9v/PromptIR - **NON-COMMERCIAL** (commercial use requires contacting vaishnav.potlapalli@mbzuai.ac.ae) |
| `airnet_arch.py` | None (all rights reserved) | transcribed from XLearning-SCU/2022-CVPR-AirNet - **NON-COMMERCIAL**: no LICENSE file in the official repo (verified absent December 2026); the mmcv modulated-DCN dependency is replaced by a documented pure-PyTorch equivalent (see the file header) |
| `zssr_arch.py` | Weizmann Academic Non Commercial | transcribed from assafshocher/ZSSR - **NON-COMMERCIAL** (WIS/Yeda license read verbatim December 2026); the ZSSR module also carries the per-image training pipeline, since the official program trains one net per input |
| `fsr1_arch.py` | MIT | transcribed from GPUOpen-Effects/FidelityFX-FSR ffx_fsr1.h ("Copyright (c) 2021 Advanced Micro Devices, Inc.") - model-free EASU + RCAS port, no weights |
| `istanet_arch.py` | None (all rights reserved) | transcribed from jianzhangcs/ISTA-Net-PyTorch - **NON-COMMERCIAL**: no LICENSE file in the official repo (verified absent December 2026) |
| `dpir_arch.py` | MIT | transcribed from cszn/DPIR ("Copyright (c) 2020 Kai Zhang (cskaizhang@gmail.com)") - DRUNet prior + HQS loop; the legacy-free modern FFT utils are kept verbatim (see the file header for the deliberate non-sharing with usrnet_arch.py) |
| `mambair_arch.py` | Apache-2.0 | transcribed from csguoh/MambaIR; the mamba_ssm CUDA kernel dependency is replaced by the authors' own pure-PyTorch `selective_scan_ref` transcription (documented deviation, bitwise-verified) |
| `mambairv2_arch.py` | Apache-2.0 | transcribed from csguoh/MambaIR's two v2 files (`mambairv2_arch.py` ConvFFN + `mambairv2light_arch.py` GatedMLP); the mamba_ssm CUDA kernel dependency is replaced by the shared pure-PyTorch `selective_scan_ref` transcription (documented deviation, bitwise-verified); the gumbel-softmax token routing keeps the official stochastic inference semantics |
| `vqfr_arch.py` | Apache-2.0 | transcribed from TencentARC/VQFR (vqfrv1/vqfrv2/vqganv1/vqganv2/quantizer + the DCN base); einops replaced by exact view-preserving permutes, the CUDA-only modulated_deform_conv replaced by the torchvision op the official code uses on every modern install, timm trunc_normal_ transcribed verbatim; the pretrained-WEIGHT license is the authors' open question (issue #41) and only affects redistributing checkpoints |
| `soupgan_arch.py` | BSD-3-Clause | structure-exact transcription of the Mayo-Radiology-Informatics-Lab/SOUP-GAN TensorFlow SavedModels (Thick-to-thin + Thin-to-thin) with the TF-variable key layout; converted checkpoints are produced by scripts/convert_soupgan_tf.py (conversion-time TensorFlow only, inference is pure PyTorch) |
| `anime4k_arch.py` | MIT | ported from bloc97/Anime4K's GLSL shaders (S/M weight tables embedded verbatim, parsed by scripts/convert_anime4k_glsl.py which any L/VL/UL conversion also uses); model-free family, no official .pth exists |
| `latticenet_arch.py` | None (all rights reserved) | transcribed from ymff0592/super-resolution (the only public PyTorch LatticeNet) - **NON-COMMERCIAL**: no LICENSE file in that repository (verified absent, 404, December 2026); no official code was ever released by the paper authors |
| `dfcan_arch.py` | MIT | transcribed from qc17-THU/DL-SR ("Copyright (c) 2021 Chang Qiao") - Keras/TF official ported to PyTorch, microscopy SR |
| `waifu2x_arch.py` | MIT | transcribed from the author's own PyTorch port nagadomi/nunif ("nagadomi/nunif is licensed under the MIT License") and the original nagadomi/waifu2x (Torch/Lua, MIT - weights covered per issue #478); covers upconv_7, vgg_7, upcunet and cunet |
| `drrn_arch.py`, `ecbsr_arch.py`, `srfbn_arch.py`, `rfdn_arch.py`, `imdn_arch.py`, `wdsr_arch.py`, `drln_arch.py` | MIT | transcribed from their respective official implementations |
| spandrel_extra_arches | MIT package; bundled architecture code restrictive / non-commercial | review https://github.com/chaiNNer-org/spandrel/blob/main/libs/spandrel_extra_arches/README.md before using this in anything beyond a personal or non-commercial open-source project - some architectures inside it are not cleared for commercial use |

If you redistribute this fork, keep this file and check the license terms
of any architecture your users' checkpoints might trigger, particularly if
`spandrel_extra_arches` is installed.

## Commit authorship note

All machine-assisted commits in this fork's history (V1.3.1 onward) were
produced by the Vibe coding agent working under the repository owner's
direction, and carry `Co-authored-by: Hanzet22` in their commit message.
The V1.3.4 commit ("Add 15 model types to the archs2 fallback registry")
was written with the default agent identity
`Vibe Code <vibe@users.noreply.github.com>`. Because
`username@users.noreply.github.com` emails resolve to the account holding
that username, GitHub attributes that single commit to the unrelated
personal account `vibe` - that account holder is not a contributor to this
project and has no access to it.

The root `.mailmap` maps that identity to the correct agent identity
(`Vibe Nuage Agent <vibe@mistral.ai>`), so `git log`, `git shortlog`, and
`git blame` display it correctly. GitHub's web UI commit attribution is
derived from the raw commit email and would only change through a history
rewrite of `main`, which is deliberately not done for a cosmetic issue.