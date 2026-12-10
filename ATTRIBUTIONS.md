# Attributions & Credits

This project is a fork of **Real-ESRGAN**, modified to add universal
architecture support (auto-detecting and loading 25+ super-resolution
architectures from any `.pth` / `.safetensors` / `.ckpt` checkpoint).
None of the architecture detection/inference code in this fork was written
from scratch where a suitable open-source implementation already existed -
it stands entirely on the work of the projects and people below.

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
`use_extra_arches=False` (API). See the "Licensing note" below before
using them beyond personal or non-commercial projects.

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
| Swin2SR | Marcos V. Conde et al., "Swin2SR: SwinV2 Transformer for Compressed Image Super-Resolution and Restoration" |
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

## Fallback architectures implemented in this fork (archs2/)

The architectures below are NOT available in Spandrel, so this fork carries
its own transcription in the `realesrgan/archs2/` fallback registry (used
when Spandrel is not installed or cannot recognize a checkpoint). The layer
definitions follow the official implementations as closely as possible -
credit and licensing belong to the original authors.

**CARN - Cascading Residual Network**
Namhyuk Ahn, Byungkon Kang, Kyung-Ah Sohn - "Fast, Accurate, and Lightweight
Super-Resolution with Cascading Residual Network" (ECCV 2018)
https://github.com/nmhkahn/CARN-pytorch
License: **MIT** (official implementation)
Transcribed into `realesrgan/archs2/carn_arch.py`, keeping the official
module/parameter names so released checkpoints load with strict key
matching. Covers the x2/x3/x4/x8 single-scale models, the CARN-M
grouped-convolution variant, and the official multi-scale model.

**MSRN - Multi-scale Residual Network**
Juncheng Li, Faming Fang, Kangfu Mei, Guixu Zhang - "Multi-scale Residual
Network for Image Super-Resolution" (ECCV 2018)
https://github.com/MIVRC/MSRN-PyTorch
License: **MIT** (official implementation)
Transcribed into `realesrgan/archs2/msrn_arch.py` (including the official
`MeanShift`/`Upsampler` helpers), keeping the official module/parameter
names. Covers the x2/x3/x4 DIV2K releases; feature width and block count are
inferred from the checkpoint itself.

**EDSR - Enhanced Deep Residual Network / MDSR - Multi-scale Deep
Super-Resolution**
Bee Lim, Sanghyun Son, Heewon Kim, Seungjun Nah, Kyoung Mu Lee - "Enhanced
Deep Residual Networks for Single Image Super-Resolution" (CVPRW 2017)
https://github.com/sanghyun-son/EDSR-PyTorch
License: **MIT** (official implementation)
Transcribed into `realesrgan/archs2/edsr_arch.py` (EDSR plus the shared
`MeanShift`/`ResBlock`/`Upsampler` helpers) and `realesrgan/archs2/mdsr_arch.py`
(MDSR), keeping the official module/parameter names. EDSR covers the official
single-scale releases (edsr_x2/x3/x4, edsr_baseline_x2/x3/x4) and community
variants trained with the same codebase - feature width, block count, and
scale are inferred from the checkpoint. MDSR covers the multi-scale releases
(mdsr, mdsr_baseline): one checkpoint carries all trained scales, selected at
run time via `set_scale(index)`.

**SRCNN - Super-Resolution Convolutional Neural Network**
Chao Dong, Chen Change Loy, Kaiming He, Xiaoou Tang - "Learning a Deep
Convolutional Network for Image Super-Resolution" (ECCV 2014)
https://github.com/Lornatang/SRCNN-PyTorch
License: **Apache-2.0** (transcription source; original repo unlicensed)
Transcribed into `realesrgan/archs2/srcnn_arch.py` (features / map /
reconstruction). A pre-upsample model: feed an already bicubic-upscaled
image, the output keeps its size.

**FSRCNN - Fast Super-Resolution Convolutional Neural Network**
Chao Dong, Chen Change Loy, Xiaoou Tang - "Accelerating the Super-Resolution
Convolutional Neural Network" (ECCV 2016)
https://github.com/Lornatang/FSRCNN-PyTorch
License: **Apache-2.0** (transcription source; original repo unlicensed)
Transcribed into `realesrgan/archs2/fsrcnn_arch.py` (feature_extraction /
shrink / map / expand / deconv). The deconvolution stride (scale) is not
recoverable from a checkpoint and defaults to 4.

**ESPCN - Efficient Sub-Pixel Convolutional Neural Network**
Chao Dong, Chen Change Loy, Kaiming He, Xiaoou Tang - "Efficient Sub-Pixel
Convolutional Neural Network" (CVPR 2016)
https://github.com/Lornatang/ESPCN-PyTorch
License: **Apache-2.0** (transcription source; original repo unlicensed)
Transcribed into `realesrgan/archs2/espcn_arch.py` (feature_maps + sub-pixel
conv + PixelShuffle); the official output clamping to [0, 1] is kept.

**VDSR - Very Deep Super-Resolution**
Jiwon Kim, Jungwon Lee, Kyoung Mu Lee - "Accurate Image Super-Resolution Using
Very Deep Convolutional Networks" (CVPR 2016)
https://github.com/sanghyun-son/EDSR-PyTorch (src/model/vdsr.py)
License: **MIT** (official implementation)
Transcribed into `realesrgan/archs2/vdsr_arch.py` (sub_mean / add_mean / body
of conv+ReLU blocks). Scale-agnostic via global residual learning.

**DRRN - Deeply-Recursive Convolutional Network**
Ying Tai, Jian Yang, Xiaoming Liu - "Image Super-Resolution via Deep Recursive
Residual Network" (CVPR 2017)
https://github.com/jt827859032/DRRN-pytorch
License: **MIT** (official implementation)
Transcribed into `realesrgan/archs2/drrn_arch.py` (input / conv1 / conv2 /
output, all bias-free). The recursion depth defaults to the official 25 and
is overridable. The reference model is grayscale.

**LapSRN - Laplacian Pyramid Super-Resolution Network**
Wei-Sheng Lai, Jia-Bin Huang, Narendra Ahuja, Ming-Hsuan Yang - "Deep
Laplacian Pyramid Networks for Fast and Accurate Super-Resolution" (CVPR 2017)
https://github.com/Lornatang/LapSRN-PyTorch (copy of
https://github.com/twtygqyy/pytorch-LapSRN)
License: **Apache-2.0** (transcription source; original MIT)
Transcribed into `realesrgan/archs2/lapsrn_arch.py` (conv1 +
laplacian_pyramid_conv1..9). The official forward returns one output per
pyramid level; this transcription returns the highest-resolution output. The
scale follows from the number of pyramid levels present (x2/x4/x8).

**RDN - Residual Dense Network**
Yulun Zhang, Yapeng Tian, Yu Kong, Bineng Zhong, Yun Fu - "Residual Dense
Network for Image Super-Resolution" (CVPR 2018)
https://github.com/sanghyun-son/EDSR-PyTorch (src/model/rdn.py)
License: **MIT** (official implementation)
Transcribed into `realesrgan/archs2/rdn_arch.py` (SFENet1 / SFENet2 / RDBs /
GFF / UPNet). Covers the official RDNconfig A and B presets and any
compatible configuration - all sizes are inferred from the checkpoint.

**DDBPN - Deep Back-Projection Network**
Muhammad Haris, Gregory Shakhnarovich, Norikazu Otani - "Deep Back-Projection
Networks for Super-Resolution" (CVPR 2018)
https://github.com/sanghyun-son/EDSR-PyTorch (src/model/ddbpn.py)
License: **MIT** (official implementation)
Transcribed into `realesrgan/archs2/ddbpn_arch.py` (sub_mean / initial /
upmodules / downmodules / reconstruction / add_mean). The scale is recovered
from the projection kernel size (6/8/12 -> x2/x4/x8); the DIV2K RGB mean of
the official code is hardcoded in its mean-shift layers.

**ECBSR - Edge-oriented Convolution Block for Super-Resolution**
Xindong Zhang, Xintao Wang, Chao Dong, Ying Shan - "Edge-oriented Convolution
Block for Real-time Super Resolution on Mobile Devices" (ACM MM 2021)
https://github.com/xindongzhang/ECBSR (models/ecbsr.py + models/ecb.py)
License: **Apache-2.0** (official implementation)
Transcribed into `realesrgan/archs2/ecbsr_arch.py` (backbone of ECB blocks +
PixelShuffle upsampler). Eval-mode inference re-parameterizes each ECB's five
branches into a single 3x3 conv, exactly as in the official code.

**SRFBN - Feedback Network for Image Super-Resolution**
Yawei Li, Zhenyang Zhang, et al. - "Feedback Network for Image
Super-Resolution" (CVPR 2019)
https://github.com/Paper99/SRFBN_CVPR19 (models/srfbn_arch.py + blocks.py)
License: **MIT** (official implementation)
Transcribed into `realesrgan/archs2/srfbn_arch.py`. The official
`FeedbackBlock.forward` hardcodes `.cuda()`; this transcription allocates on
the input tensor's device. The official forward returns one output per
feedback step; only the final step is returned. Steps default to 4; scale
follows the projection kernel (6/7/8/12 -> x2/x3/x4/x8).

**MetaSR - Meta-Upscale Super-Resolution**
Xuecai Hu, Haoyu Mu, Xiangyu Zhang, Zihua Wang, Leijian Huang, Yong Liu -
"Meta-SR: A Magnification-Arbitrary Network for Super-Resolution" (CVPR 2019)
https://github.com/Lornatang/MetaSR-PyTorch
License: **Apache-2.0** (transcription source)
Transcribed into `realesrgan/archs2/metasr_arch.py` (conv1 / conv2 / trunk /
global_feature_fusion / pos_to_weight). Unlike the other archs, MetaSR
predicts its upsampling kernels from sub-pixel coordinates at run time;
forward(x) builds the weight-prediction matrix internally (default x4). Only
integer magnifications are supported, and inputs/outputs use the [0, 1]
range.

**RFDN - Residual Feature Distillation Network**
Jie Liu, Jie Tang, Gangshan Wu - "Residual Feature Distillation Network for
Lightweight Image Super-Resolution" (ECCV 2020 Workshops)
https://github.com/njulj/RFDN (RFDN.py + block.py)
License: **MIT** (official implementation)
Transcribed into `realesrgan/archs2/rfdn_arch.py` (fea_conv / B1..Bn RFDBs /
c / LR_conv / upsampler with ESA attention).

**IMDN - Information Multi-Distillation Network**
Zheng Hui, Xinbo Gao, Yunchu Yang, Xiumei Wang - "Lightweight Image
Super-Resolution with Information Multi-distillation Network" (ACM MM 2019)
https://github.com/ofsoundof/IMDN (models/IMDN.py + basicblock.py)
License: **MIT** (official author's implementation; the better-known
Zheng222/IMDN mirror is unlicensed)
Transcribed into `realesrgan/archs2/imdn_arch.py` (model.0 head, model.1.sub
IMDBlocks, model.2.0 PixelShuffle conv).

**WDSR - Wide Activation for Efficient Super-Resolution**
Jiahui Yu, Yuhang He, Oscal T.-C. Chen - "Wide Activation for Efficient and
Accurate Image Super-Resolution" (ECCV 2018)
https://github.com/ychfan/wdsr (models/wdsr.py)
License: **MIT** (transcription source; the NTIRE18 repo is unlicensed)
Transcribed into `realesrgan/archs2/wdsr_arch.py` (body / skip / shuf with
weight-normalized convolutions; weight_norm is re-applied at build time so
the weight_g/weight_v decomposition loads strictly).

**DRLN - Densely Residual Learning Network**
Saeed Anwar, Nick Barnes - "DRLN: Densely Residual Learning for Image
Super-Resolution" (2019)
https://github.com/saeed-anwar/DRLN (TestCode/code/model/drln.py + ops.py)
License: **MIT** (official implementation)
Transcribed into `realesrgan/archs2/drln_arch.py` (sub_mean.shifter / head /
b1..b20 / c1..c20 / upsample.up / tail), reusing the CARN helpers whose
layouts are identical; the dilation-based channel-attention convolutions are
declared locally.

## This fork's own additions

Written specifically for this fork, not derived from the projects above:
- `realesrgan/universal_loader.py` - the hybrid loader that tries Spandrel
  first, falls back to `archs2/`, and adds a separate ONNXRuntime path.
- `realesrgan/archs2/` - a small hand-written fallback registry (RRDBNet,
  SRVGGCompact, RealCUGAN 2x/3x/4x, plus the CARN, MSRN, EDSR, MDSR, SRCNN,
  FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN, DDBPN, ECBSR, SRFBN, MetaSR, RFDN,
  IMDN, WDSR, and DRLN transcriptions described in their own section above)
  used only when Spandrel cannot recognize a checkpoint. Layer definitions here follow the reference
  implementations in BasicSR / the official bilibili/ailab RealCUGAN repo
  (credited above) as closely as possible; the RealCUGAN network classes
  are transcribed from the official `upcunet_v3.py` source, keeping only
  the plain forward-pass path (not RealCUGAN's own custom tiling
  implementation - this fork tiles via `RealESRGANer`'s standard
  `tile_process()` instead).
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

The sample photos in `inputs/` exist as demo inputs, and the before/after
set in `Comparison/` (plus `assets/showcase/`) is derived from them. Three
of them are not the maintainer's own work and are credited here:

- `inputs/OC_Dragon.jpg` - OC Furry Dragon,
  https://furbooru.org/images/75812
- `inputs/Gintan_Standing_In_The_Middle_Of_The_City.jpg` - photo of Gintan
  standing in the middle of the city, posted by @FurryGintan,
  https://x.com/FurryGintan/status/2129106613990781051
- `inputs/FurMony_Character_List.jpg` - FurMony character lineup, posted by
  @furmony, https://x.com/furmony/status/2129515478083362871

Everything else under `inputs/`, `assets/showcase/`, and `Comparison/` is
the maintainer's own material (Copyright (c) 2026, Muhammad Farhan
(Hanzet22)), shared here as demo content for this project.

## Licensing note (please read before redistributing)

This fork mixes code and dependencies under **different licenses**:

- Real-ESRGAN (this fork's base): BSD-3-Clause
- BasicSR: Apache-2.0 (only needed for training, see `requirements.txt`'s
  `train` extra)
- Spandrel: MIT
- CARN (`realesrgan/archs2/carn_arch.py`): MIT - transcribed from the
  official nmhkahn/CARN-pytorch implementation
- MSRN (`realesrgan/archs2/msrn_arch.py`): MIT - transcribed from the
  official MIVRC/MSRN-PyTorch implementation
- SRCNN / FSRCNN / ESPCN / LapSRN / MetaSR
  (`realesrgan/archs2/{srcnn,fsrcnn,espcn,lapsrn,metasr}_arch.py`):
  Apache-2.0 - transcribed from the Lornatang implementations
- VDSR / RDN / DDBPN (`realesrgan/archs2/{vdsr,rdn,ddbpn}_arch.py`): MIT -
  transcribed from the official sanghyun-son/EDSR-PyTorch model files
- DRRN / ECBSR / SRFBN / RFDN / IMDN / WDSR / DRLN
  (`realesrgan/archs2/{drrn,ecbsr,srfbn,rfdn,imdn,wdsr,drln}_arch.py`):
  MIT - transcribed from their respective official implementations
- spandrel_extra_arches: MIT package, but **bundles architecture code under
  restrictive / non-commercial licenses**. Review
  https://github.com/chaiNNer-org/spandrel/blob/main/libs/spandrel_extra_arches/README.md
  before using this in anything beyond a personal or non-commercial
  open-source project - some architectures inside it are not cleared for
  commercial use.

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
