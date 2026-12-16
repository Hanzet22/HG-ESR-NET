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
| HAT | Xiangyu Chen et al., "Activating More Pixels in Image Super-Resolution Transformer" |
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
| RLFN | Jie Liu, Jie Tang, Gangshan Wu - "Residual Local Feature network for Efficient Super-Resolution" (ECCV 2022 Workshops / AIM, arXiv:2205.05674) | https://github.com/bytedance/RLFN (`model/rlfn.py` + `rlfn_s.py` + `rlfn_ntire.py` + `model/block.py`) | Apache-2.0 - "Copyright 2022 ByteDance" | `rlfn_arch.py` | Covers all three released variants: RLFN (6 RLFB blocks, 52 features), RLFN_S (48) and the NTIRE 2022 Efficient SR winner RLFN_Prune (4 blocks, separate mid_channels) - all sizes inferred from the checkpoint. Official ESA drops conv_max/conv3_ and its declared relu module is never called (parameter-less dead module kept for fidelity). Prefix layout (conv_1/block_i/conv_2) does not collide with the RFDN entry; detect() additionally rejects RFDB-style c4_r/c1_d keys both ways. Verified bitwise-identical to the official code on CPU (max abs diff 0.0) |
| TTSR | Chao Yang, Zhe An, Chen Liu, Yun Hu, Kai Huang - "Learning Texture Transformer Network for Image Super-Resolution" (CVPR 2020) | https://github.com/researchmm/TTSR (`model/TTSR.py` + `MainNet.py` + `SearchTransfer.py` + `LTE.py`, `utils.py` MeanShift) | MIT - "Copyright (c) 2022 Multimedia Research" | `ttsr_arch.py` | reference-based texture transformer: the official core takes four tensors (lr, lrsr, ref, refsr); the pipeline adds a self-reference mode ([0, 1] in/out) with MATLAB-style bicubic preprocessing equivalent to the official PIL `Image.BICUBIC`. The VGG19 LTE slices are declared under their original indices (slice1.0 / slice2.2 / slice2.5 / slice3.7 / slice3.10) so no pretrained download is needed. Scale is fixed at x4 by the three-stage PixelShuffle topology. Verified bitwise-identical to the official code on CPU (max abs diff 0.0) |
| SRFlow | Andreas Lugmayr, Martin Danelljan, Luc Van Gool, Radu Timofte - "SRFlow: Learning the Distribution of Exemplars in Normalizing Flows for Image Super-Resolution" (NeurIPS 2020) | https://github.com/andreas128/SRFlow (`code/models/modules/*`) | **No permissive license** - "Copyright (c) 2020 Huawei Technologies Co., Ltd.", CC BY-NC-SA 4.0, academic research only ("For commercial use, please contact Huawei Technologies Co., Ltd.") | `srflow_arch.py` | **NON-COMMERCIAL flagged**. Glow-style conditional flow over an RRDB encoder: ActNorm2d + InvertibleConv1x1 + CondAffineSeparatedAndCond + Split2d per level; the official DF2K_4X configuration (K=16, L=3, additionalFlowNoAffine=2, the split `L < levels - correction` quirk, stackRRDB blocks [1, 8, 15, 22] with concat) is inferred from the checkpoint shapes. Pipeline: stochastic SR via z ~ N(0, temperature), plus `sample()` (mean/std uncertainty maps over N samples - the uncertainty feature of this family) and `encode_nll()`. Verified bitwise vs the official code on CPU (encode, decode and the get_sr path - all max abs diff 0.0) |
| ClassSR | Xiangtao Kong, Xiangyuan Zhao, Ting Jiang, Xiaokang Chang, Lu Ma, Shengjin Zhang, Yapeng Lu, Yulun Zhang, Wangmeng Zuo - "ClassSR: A General Framework to Accelerate Super-Resolution Networks by Data Characteristic" (CVPR 2021) | https://github.com/Xiangtaokong/ClassSR (`codes/models/archs/classSR_rcan_arch.py` + `RCAN_arch.py` + `arch_util.py`) | **No LICENSE file in the official repo** - all rights reserved by default | `classsr_arch.py` | **NON-COMMERCIAL flagged**. Class-routed RCAN trio (36/50/64 features, 10 groups x 20 RCAB blocks) plus the CondNet classifier; per-sample hard routing (the official is_train=False path) with the softmax blend of all three nets exposed as `forward_blend()`; the classifier consumes x / 255 exactly as official. Verified bitwise on CPU (both routing paths, max abs diff 0.0) |
| USRNet | Kai Zhang, Luc Van Gool, Radu Timofte - "Deep Unfolding Network for Image Super-Resolution" (CVPR 2020) | https://github.com/cszn/USRNet (`models/network_usrnet.py` + `models/basicblock.py`) | MIT | `usrnet_arch.py` | deep unfolding: closed-form FFT data module + ResUNet prior + HyPaNet hyper-parameters over n_iter steps. The legacy `torch.rfft` / `torch.irfft` (torch <= 1.7) are replaced with the documented modern `fft2` / `ifft2` equivalent (identity roundtrip semantics, covered by a regression test); sf (scale factor) is a run-time input to the official model, not a weight - defaults to the released x4. Pipeline: kernel- and noise-aware (k=None -> delta kernel, sigma=None -> 0); `forward_official(x, k, sf, sigma)` keeps the official signature. Verified against the released usrnet.pth / usrnet_tiny.pth checkpoints (strict key matching, bounded outputs) and a float64 cross-check of the parameter-free data module |
| DPIR | Kai Zhang, Yawei Li, Wangmeng Zuo, Lei Zhang, Luc Van Gool, Radu Timofte - "Plug-and-Play Image Restoration with Deep Denoiser Prior" (IEEE TPAMI 2021, arXiv:2008.13751) | https://github.com/cszn/DPIR (`models/network_unet.py` UNetRes, `utils/utils_pnp.py`, `utils/utils_sisr.py`, `utils/utils_model.py`, `utils/utils_image.py`, `main_dpir_sisr.py`) | MIT - "Copyright (c) 2020 Kai Zhang (cskaizhang@gmail.com)" (verified verbatim December 2026) | `dpir_arch.py` | **plug-and-play with a deep denoiser prior**: the DRUNet (UNetRes, bias-free, nb=4, nc=[64,128,256,512], noise-level map concatenated as the extra input channel) plus the parameter-free HQS loop. Official semantics kept: cv2 INTER_CUBIC bicubic initialization (the shift_pixel classical-degradation path is caller-owned), `get_rho_sigma` schedule (iter_num=24, modelSigma1=49, modelSigma2=max(sf, noise*255), w=1), closed-form FFT data step (the official utils_sisr modern complex-torch version, transcribed verbatim - deliberately NOT shared with usrnet_arch whose port is the legacy view_as_real rewrite, so each stays bitwise-exact against its own source), modulo-16 ReplicationPad denoiser step (the official test_pad semantics; the official test-mode patch splitting is replaced by whole-image runs - bitwise-equal whenever the padded input fits the official 256 min_size window) and the optional x8 self-ensemble with the official augment/un-augment pattern. sf and the kernel are run-time inputs (non-blind: pass k=...); released drunet_gray.pth / drunet_color.pth load strict (keys m_head.weight / m_down{1,2,3}.{i}.res.* / m_tail.weight). Verified bitwise vs the official classes on CPU (trunk x4 variants, schedule, data step, full 24-iteration HQS loop with and without x8, cv2 init - all max abs diff 0.0) |
| SRNO | Mingxiang Wei, Zhangyang Gao, Yuanting Qiao, Ping Peng - "Super-Resolution Neural Operator" (CVPR 2023) | https://github.com/2y7c3/Super-Resolution-Neural-Operator (`models/sronet.py` + `galerkin.py` + `edsr.py`) | MIT | `srno_arch.py` | **arbitrary-scale neural operator**: LIIF-style local-ensemble queries through two Galerkin `simple_attn` blocks; unlike LIIF, coord is the full (H, W, 2) grid and cell is a scalar (2,) per image (official `datasets/wrappers.py`). The EDSR-baseline encoder (no_upsampling) is reused via the LIIF transcription (DRY import). Verified bitwise on CPU (max abs diff 0.0) |
| MambaIR | Hang Guo, Jinmin Li, Tao Dai, Zhihao Ouyang, Xudong Ren, Shuai Gu - "MambaIR: A Simple Baseline for Image Restoration with State-Space Model" (ECCV 2024, arXiv:2402.15648; MambaIRv2 CVPR 2025 shares the family) | https://github.com/csguoh/MambaIR (`basicsr/archs/mambair_arch.py`) | Apache-2.0 - "This project is released under the Apache 2.0 license" (LICENSE verified December 2026) | `mambair_arch.py` | **state space model (selective scan)**: SS2D 4-direction 2D scan (row/column-major + both reversed) inside VSSBlocks with per-channel skip_scale gates and RCAN-style CAB attention, ResidualStateSpaceGroups, PatchEmbed/UnEmbed tokenization. **GPU-dependency port**: the official `mamba_ssm` fused CUDA kernel (importable only on CUDA machines) is replaced by a pure-PyTorch transcription of `selective_scan_ref` - the official reference implementation the Mamba authors ship in the same file - keeping the exact op sequence (einsum order, float32 casts, delta_bias/softplus placement, per-step recurrence); DropPath/trunc_normal_/to_2tuple transcribed verbatim from timm (MIT), einops rearrange/repeat replaced by exact reshape/repeat_interleave equivalents. All released head variants covered: 'pixelshuffle' (classical SR x2/x3/x4), 'pixelshuffledirect' (lightweight, mlp_ratio=1.2, d_state=10) and '' (restoration, scale 1); 1conv/3conv residual connections; hyperparameters (embed_dim, depths, d_state, mlp_ratio, upscale, upsampler, resi_connection) all inferred from the checkpoint. `self.mean` is a plain attribute (never in a checkpoint) reconstructed from in_chans exactly as official. Verified bitwise vs the official code driven by its own selective_scan_ref on CPU (scan, all three head variants, both residual connections - all max abs diff 0.0) |
| MambaIRv2 | Hang Guo, Yong Guo, Yaohua Zha, Yulun Zhang, Wenbo Li, Tao Dai, Shu-Tao Xia, Yawei Li - "MambaIRv2: Attentive State Space Restoration" (CVPR 2025, arXiv:2411.15269) | https://github.com/csguoh/MambaIR (`basicsr/archs/mambairv2_arch.py` + `mambairv2light_arch.py`) | Apache-2.0 - "This project is released under the Apache 2.0 license" (LICENSE verified December 2026, same repo as MambaIR v1) | `mambairv2_arch.py` | **attentive state space model (window attention + single-scan selective scan)**: a Swin-style WindowAttention part plus the ASSM part, where the official Attentive State-space Equation adds a per-token semantic prompt to the scan's C matrix (`Cs = Cs + prompt`) before ONE single scan, and tokens are reordered by the SGN semantic-guided neighboring mechanism (gumbel-softmax routing over learned token dictionaries, sort + unfold/fold around the scan). The official repo ships two near-identical files that differ only in the feed-forward: ConvFFN (class MambaIRv2) and GatedMLP (class MambaIRv2Light) - both covered here with per-variant official keys; the released lightSR x2/x3/x4 weights are the Light class, classic SR (Base/Small/Large), Gaussian color denoising and JPEG CAR are the base class. **GPU-dependency port** (inherited from the MambaIR v1 transcription): the fused CUDA `mamba_ssm` kernel is replaced by the shared pure-PyTorch `selective_scan_ref` transcription imported DRY from `mambair_arch.py` (the K=1 grouped B/C path keeps the official op sequence). **Non-determinism note (official behavior, kept verbatim)**: the gumbel-softmax routing samples Gumbel noise each forward - the authors' own test configs run under `manual_seed: 10`, so seed the RNG for reproducible outputs. All heads covered ('pixelshuffle' x2/x3/x4, 'pixelshuffledirect', '' and 'nearest+conv'), and every hyperparameter (embed_dim, depths, per-stage num_heads, window_size from the odd-square bias table, d_state/inner_rank/num_tokens from the token-dictionary embeddings, mlp_ratio, convffn kernel, qkv_bias, resi_connection, base-vs-light variant) is inferred from the checkpoint. Verified bitwise vs the official files driven by the shared scan on CPU (10 configurations across both variants and all heads - max abs diff 0.0) |