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
| `realesrgan/archs2/` | 40 hand-transcribed fallback architectures (incl. the arbitrary-scale LIIF/LTE pair, the wavelet MWCNN, the reference-based texture transformer TTSR, the NON-COMMERCIAL SRFlow/ClassSR/PromptIR/AirNet/ISTA-Net group, the deep-unfolding USRNet, the neural-operator SRNO, the compressed-domain FBCNN, the zero-shot ZSSR, the microscopy DFCAN, the anime waifu2x family and the model-free AMD FSR 1) | MIT / Apache-2.0 / BSD-3-Clause per architecture; MWCNN, ClassSR, PromptIR, AirNet, ZSSR and ISTA-Net are non-commercial - see table below |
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
| RLFN | Jie Liu, Jie Tang, Gangshan Wu - "Residual Local Feature Network for Efficient Super-Resolution" (ECCV 2022 Workshops / AIM, arXiv:2205.05674) | https://github.com/bytedance/RLFN (`model/rlfn.py` + `rlfn_s.py` + `rlfn_ntire.py` + `model/block.py`) | Apache-2.0 - "Copyright 2022 ByteDance" | `rlfn_arch.py` | Covers all three released variants: RLFN (6 RLFB blocks, 52 features), RLFN_S (48) and the NTIRE 2022 Efficient SR winner RLFN_Prune (4 blocks, separate mid_channels) - all sizes inferred from the checkpoint. Official ESA drops conv_max/conv3_ and its declared relu module is never called (parameter-less dead module kept for fidelity). Prefix layout (conv_1/block_i/conv_2) does not collide with the RFDN entry; detect() additionally rejects RFDB-style c4_r/c1_d keys both ways. Verified bitwise-identical to the official code on CPU (max abs diff 0.0) |
| TTSR | Chao Yang, Zhe An, Chen Liu, Yun Hu, Kai Huang - "Learning Texture Transformer Network for Image Super-Resolution" (CVPR 2020) | https://github.com/researchmm/TTSR (`model/TTSR.py` + `MainNet.py` + `SearchTransfer.py` + `LTE.py`, `utils.py` MeanShift) | MIT - "Copyright (c) 2022 Multimedia Research" | `ttsr_arch.py` | reference-based texture transformer: the official core takes four tensors (lr, lrsr, ref, refsr); the pipeline adds a self-reference mode ([0, 1] in/out) with MATLAB-style bicubic preprocessing equivalent to the official PIL `Image.BICUBIC`. The VGG19 LTE slices are declared under their original indices (slice1.0 / slice2.2 / slice2.5 / slice3.7 / slice3.10) so no pretrained download is needed. Scale is fixed at x4 by the three-stage PixelShuffle topology. Verified bitwise-identical to the official code on CPU (max abs diff 0.0) |
| SRFlow | Andreas Lugmayr, Martin Danelljan, Luc Van Gool, Radu Timofte - "SRFlow: Learning the Distribution of Exemplars in Normalizing Flows for Image Super-Resolution" (NeurIPS 2020) | https://github.com/andreas128/SRFlow (`code/models/modules/*`) | **No permissive license** - "Copyright (c) 2020 Huawei Technologies Co., Ltd.", CC BY-NC-SA 4.0, academic research only ("For commercial use, please contact Huawei Technologies Co., Ltd.") | `srflow_arch.py` | **NON-COMMERCIAL flagged**. Glow-style conditional flow over an RRDB encoder: ActNorm2d + InvertibleConv1x1 + CondAffineSeparatedAndCond + Split2d per level; the official DF2K_4X configuration (K=16, L=3, additionalFlowNoAffine=2, the split `L < levels - correction` quirk, stackRRDB blocks [1, 8, 15, 22] with concat) is inferred from the checkpoint shapes. Pipeline: stochastic SR via z ~ N(0, temperature), plus `sample()` (mean/std uncertainty maps over N samples - the uncertainty feature of this family) and `encode_nll()`. Verified bitwise vs the official code on CPU (encode, decode and the get_sr path - all max abs diff 0.0) |
| ClassSR | Xiangtao Kong, Xiangyuan Zhao, Ting Jiang, Xiaokang Chang, Lu Ma, Shengjin Zhang, Yapeng Lu, Yulun Zhang, Wangmeng Zuo - "ClassSR: A General Framework to Accelerate Super-Resolution Networks by Data Characteristic" (CVPR 2021) | https://github.com/Xiangtaokong/ClassSR (`codes/models/archs/classSR_rcan_arch.py` + `RCAN_arch.py` + `arch_util.py`) | **No LICENSE file in the official repo** - all rights reserved by default | `classsr_arch.py` | **NON-COMMERCIAL flagged**. Class-routed RCAN trio (36/50/64 features, 10 groups x 20 RCAB blocks) plus the CondNet classifier; per-sample hard routing (the official is_train=False path) with the softmax blend of all three nets exposed as `forward_blend()`; the classifier consumes x / 255 exactly as official. Verified bitwise on CPU (both routing paths, max abs diff 0.0) |
| USRNet | Kai Zhang, Luc Van Gool, Radu Timofte - "Deep Unfolding Network for Image Super-Resolution" (CVPR 2020) | https://github.com/cszn/USRNet (`models/network_usrnet.py` + `models/basicblock.py`) | MIT | `usrnet_arch.py` | deep unfolding: closed-form FFT data module + ResUNet prior + HyPaNet hyper-parameters over n_iter steps. The legacy `torch.rfft` / `torch.irfft` (torch <= 1.7) are replaced with the documented modern `fft2` / `ifft2` equivalent (identity roundtrip semantics, covered by a regression test); sf (scale factor) is a run-time input to the official model, not a weight - defaults to the released x4. Pipeline: kernel- and noise-aware (k=None -> delta kernel, sigma=None -> 0); `forward_official(x, k, sf, sigma)` keeps the official signature. Verified against the released usrnet.pth / usrnet_tiny.pth checkpoints (strict key matching, bounded outputs) and a float64 cross-check of the parameter-free data module |
| SRNO | Mingxiang Wei, Zhangyang Gao, Yuanting Qiao, Ping Peng - "Super-Resolution Neural Operator" (CVPR 2023) | https://github.com/2y7c3/Super-Resolution-Neural-Operator (`models/sronet.py` + `galerkin.py` + `edsr.py`) | MIT | `srno_arch.py` | **arbitrary-scale neural operator**: LIIF-style local-ensemble queries through two Galerkin `simple_attn` blocks; unlike LIIF, coord is the full (H, W, 2) grid and cell is a scalar (2,) per image (official `datasets/wrappers.py`). The EDSR-baseline encoder (no_upsampling) is reused via the LIIF transcription (DRY import). Verified bitwise on CPU (max abs diff 0.0) |
| FBCNN | Jiaxi Jiang, Kai Zhang, Radu Timofte - "Towards Flexible Blind JPEG Artifacts Removal (FBCNN)" (ICCV 2021) | https://github.com/jiaxi-jiang/FBCNN (`models/network_fbcnn.py`) | Apache-2.0 | `fbcnn_arch.py` | compressed-domain restoration (scale 1): U-Net with QF-modulated QFAttention decoder blocks; predicts the quality factor (Sigmoid head) and accepts an external `qf_input` override (the official flexibility feature). `forward_official` returns (image, qf) exactly as official. Verified bitwise on CPU (image + quality factor + override path, max abs diff 0.0) |
| PromptIR | Vaishnav Potlapalli, Syed Waqas Zamir, Salman Khan, Fahad Shahbaz Khan - "PromptIR: Prompting for All-in-One Blind Image Restoration" (NeurIPS 2023) | https://github.com/va1shn9v/PromptIR (`net/model.py`) | **ACADEMIC PUBLIC LICENSE** (LICENSE.md) - non-commercial use permitted, commercial use requires contacting the authors (vaishnav.potlapalli@mbzuai.ac.ae) | `promptir_arch.py` | **NON-COMMERCIAL flagged**. All-in-one restoration (deblur / denoise / denoise-x3): Restormer-style transformer encoder/decoder with input-conditioned PromptGenBlock prompts at three decoder levels; the decoder=True released layout and the decoder=False build are both covered. The official einops `rearrange` calls are replaced with exact reshape/permute equivalents (torch-only module). Verified bitwise to the official code on CPU (max abs diff 0.0) |
| AirNet | Boyun Li, Xiangtao Liu, Kongxu Hu, Qi Li, Junjie Wen, Meng Qi, Zongze Zhang, Wangmeng Zuo - "All-in-One Image Restoration for Unknown Corruption" (CVPR 2022) | https://github.com/XLearning-SCU/2022-CVPR-AirNet (`net/encoder.py` + `net/DGRN.py` + `net/model.py` + `net/moco.py` + `net/deform_conv.py`) | **No LICENSE in the official repo** - all rights reserved by default | `airnet_arch.py` | **NON-COMMERCIAL flagged**. All-in-one restoration (noise / rain / haze, single network): CBDE contrastive degradation encoder (MoCo) feeds the degradation-guided DGRN restorer (SFT + modulated deformable conv). The official `mmcv.ops.modulated_deform_conv2d` dependency is replaced with a pure-PyTorch implementation of the same operator (interleaved `[y0, x0, ...]` offset layout, bilinear zero-outside sampling, sigmoid mask), documented in the file header and cross-checked in float64 against a naive reference; the MoCo key encoder / queue buffers are kept so the released checkpoints load strictly, with the queue size inferred from the checkpoint. The official training-branch `.cuda()` hardcode (like SRFBN's) is transcribed to device-safe allocation. Verified bitwise to the official code on CPU (eval path, strict re-load and the training branch - all max abs diff 0.0) |
| ZSSR | Assaf Shocher, Nadav Cohen, Michal Irani - ""Zero-Shot" Super-Resolution Using Deep Internal Learning" (CVPR 2018) | https://github.com/assafshocher/ZSSR (`ZSSR.py` + `configs.py`) | **The Weizmann Institute of Science Academic Non Commercial Software Code License** - (C) 2018 WIS and Yeda Research and Development; "...for academic and noncommercial use only..."; "For commercial use please e-mail Yeda at: info.yeda@weizmann.ac.il" | `zssr_arch.py` | **NON-COMMERCIAL flagged** (roadmap row previously said "terms pending" - now reviewed line by line). Zero-shot deep internal learning (Addendum #2 / #32): the official TF-1.x program trains one net per image, so no released checkpoints exist - the port covers the ZSSRNet conv stack (depth 8, width 64, global residual, official init stddev = sqrt(init_variance / prod(shape[0:3]))) plus the father/son self-supervised pipeline (gradual SR, blur-kernel son generation with the official zero-mean/unit-var normalization, geometric self-ensemble median fusion, back-projection). Documented deviations: MATLAB imresize -> torch bicubic; LR-policy slope fit -> fixed-schedule decay. Verified functionally (reconstruction beats bicubic after training, seed-deterministic, strict registry round trip) |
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
| MambaIR / MambaIRv2 (SSM) | https://github.com/csguoh/MambaIR | **Apache-2.0** - "This project is released under the Apache 2.0 license" | Verified (README) | later (GPU-only `mamba_ssm`) |
| BasicVSR / BasicVSR++ / EDVR (video) | https://github.com/open-mmlab/mmagic (ex-MMEditing) | **Apache-2.0** | Verified (repo) | later (multi-frame pipeline) |
| DiffBIR (diffusion restoration) | https://github.com/XPixelGroup/DiffBIR | **Apache-2.0** - "This project is released under the Apache 2.0 license" | Verified (LICENSE) | later (diffusion pipeline) |
| StableSR (diffusion SR) | https://github.com/IceClear/StableSR | **S-Lab License 1.0** - non-commercial, research-only | Verified (README/HF card) | later - NON-COMMERCIAL flagged |
| SUPIR (SDXL restoration) | https://github.com/Fanghua-Yu/SUPIR | **Custom LICENSE** - non-exclusive, non-commercial research grant | Verified (LICENSE) | later - NON-COMMERCIAL flagged |
| VQFR (face) | https://github.com/TencentARC/VQFR | **Apache-2.0** for code; pretrained-weight license left open by the authors (tracked in their issues) | Verified (README/setup.py) | later |
| GPEN (face) | https://github.com/yangxy/GPEN | **No LICENSE file** found (checked Dec 2026) | Verified absent | later - flagged |
| waifu2x (anime) | https://github.com/nagadomi/waifu2x (Torch/Lua) + the author's own PyTorch port https://github.com/nagadomi/nunif (**MIT**, verified verbatim December 2026) | **MIT** - author confirms it covers the weights in `models/` (issue #478) | Verified (LICENSE + issue + nunif LICENSE, December 2026) | shipped as `waifu2x_arch.py` (upconv_7 / vgg_7 / upcunet / cunet) |
| Anime4K (anime, real-time) | https://github.com/bloc97/Anime4K | **MIT** | Verified (LICENSE) | later (shader-based, separate path) |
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
| DFCAN / SOUP-GAN (microscopy) | DFCAN: https://github.com/qc17-THU/DL-SR (**MIT** - "Copyright (c) 2021 Chang Qiao", verified verbatim); SOUP-GAN: https://github.com/Mayo-Radiology-Informatics-Lab/SOUP-GAN (**BSD-3-Clause**) | DFCAN MIT shipped; SOUP-GAN remains a 2.5D thick-slice video pipeline | Verified (December 2026) | DFCAN shipped; SOUP-GAN later |
| MFQEv2.0 (compressed video) | https://github.com/RyanXingQL/MFQEv2.0 | **Apache-2.0** (verified via repo sidebar + LICENSE, December 2026) | Verified (LICENSE) | later (multi-frame video pipeline, not a single-image arch) |
| DPIR (plug-and-play) | https://github.com/cszn/DPIR | **MIT** - "Copyright (c) 2020 Kai Zhang (cskaizhang@gmail.com)" (LICENSE read verbatim December 2026); the companion cszn/DPSR repo carries no LICENSE | DPIR Verified verbatim; DPSR verified absent | later (DRUNet-prior HQS loop; DRUNet itself is reachable through Spandrel) |
| Self-Exemplar (Huang CVPR 2015) | https://github.com/jbhuang0604/SelfExSR | **No LICENSE file** found (checked December 2026); MATLAB implementation | Verified absent | documented - classic algorithm, MATLAB source; a PyTorch port would need the same NON-COMMERCIAL treatment if ever requested |
| KAN-SR (Kolmogorov-Arnold networks) | SRKAN (Choi & Yu) has no public official code; the hyperspectral HSR-KAN (https://github.com/Baisonm-Li/HSR-KAN) carries no LICENSE | - | Verified (December 2026) | deferred until licensed official single-image code exists |
| CinCGAN (unpaired) | No official repo - community PyTorch implementations (sangyun884/CinCGAN-pytorch, Junshk/CinCGAN-pytorch) carry no LICENSE | - | Verified (December 2026) | deferred - no official code to transcribe (unpaired is a training paradigm, not a loader arch) |
| NeRF-SR (neural rendering) | NeRF-SR (CVPR 2022) is a multi-view scene optimization pipeline, not a state_dict image-to-image network | - | Reviewed (December 2026) | documented - not loader-applicable (no checkpoint to auto-detect) |
| DLSS 4 / FSR 4 / XeSS (game upscaling) | NVIDIA DLSS (closed SDK + proprietary models), AMD FSR 4 (closed model), Intel XeSS (MIT SDK, proprietary ML models) | Proprietary model weights | Verified (vendor documentation, December 2026) | the model-free open member of this family, AMD FSR 1.0 (EASU/RCAS, MIT), is **shipped as `fsr1_arch.py`**; DLSS 4 / FSR 4 / XeSS ML weights remain documented-only |
| LatticeNet (efficient) | https://github.com/ymff0592/super-resolution (community impl) | No LICENSE visible | Unverified | later - flagged |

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
  SRVGGCompact, RealCUGAN 2x/3x/4x, plus the 40 transcriptions in the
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
