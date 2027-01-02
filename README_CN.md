<meta name="google-site-verification" content="8aqOp2TrB2EV2dHv2o4NywAKiPa4-DwUBgMTEMyxzcU" />
<p align="center">
  <img src="assets/New Project 14 [E30CFCE].png" height=120>
</p>

<div align="center">

# HG-ESR-NET

**通用架构超分辨率推理引擎**

[English](README.md) | [简体中文](README_CN.md) | [Bahasa Indonesia](README_ID.md) | [Bahasa Melayu](README_MY.md) | [日本語](README_JP.md)

[![License](https://img.shields.io/github/license/Hanzet22/HG-ESR-NET.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](#-依赖与安装)
[![Version](https://img.shields.io/badge/version-1.6.3-orange.svg)](VERSION.md)
[![Version](https://img.shields.io/badge/version-1.6.3-orange.svg)](VERSION.md)
[![Open issue](https://img.shields.io/github/issues/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)
[![Closed issue](https://img.shields.io/github/issues-closed/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)

</div>

**HG-ESR-NET** 是一个通用超分辨率推理引擎，基于 Real-ESRGAN 成熟的放大流程构建。
只需指向来自 OpenModelDB、HuggingFace 或你自己训练的任意 `.pth` /
`.safetensors` / `.onnx` / `.ckpt` 模型文件，它会自动检测架构、构建网络并运行推理 ——
无论是 ESRGAN、SPAN、OmniSR、SwinIR、HAT、DAT、RealCUGAN，还是 50 多种其他架构，使用方式完全相同。

## 📑 目录

- [🚀 30 秒快速开始](#-30-秒快速开始)
- [☁️ Google Colab 演示](#-google-colab-演示)
- [✨ HG-ESR-NET 新增了什么](#-hg-esr-net-新增了什么)
- [🔧 依赖与安装](#-依赖与安装)
- [⚡ 快速推理](#-快速推理)
- [🏰 支持的架构](#-支持的架构)
- [🎨 展示与对比渲染结果](#-展示与对比渲染结果)
- [📧 联系方式](#-联系方式)
- [🙏 基于以下项目 / 致谢](#-基于以下项目--致谢)

---

## 🚀 30 秒快速开始

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

使用任意模型文件放大整个文件夹：

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/your_model.pth -o results/
```

或直接通过分享链接（自动下载 + 缓存）：

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view" -o results/
```

架构与放大倍数自动检测 —— 无需配置，无需编写架构代码。

---

## ☁️ Google Colab 演示

无需在本地配置 Python 环境，即可在 Google Colab 中试用 **HG-ESR-NET**。

<p align="center">
  <a href="https://colab.research.google.com/gist/Hanzet22/c4af212bbde74136d554ca8917a448ba/hg-esr-net-demo.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="在 Google Colab 中打开 HG-ESR-NET 演示">
  </a>
</p>

演示 notebook 将引导你完成推理流程。使用自己的输入图片和兼容的模型 checkpoint，然后按顺序运行单元格以生成放大结果。

**快速提示：**
- 点击上方徽章打开 notebook。
- 按顺序运行设置和推理单元格。
- 根据提示上传自己的图片并选择或提供模型 checkpoint。
- 可用的 GPU 和运行时硬件取决于你的 Google Colab 会话。

---

## ✨ HG-ESR-NET 新增了什么

| 功能 | 说明 |
|---|---|
| **通用模型加载器** | 混合检测机制：优先使用 [Spandrel](https://github.com/chaiNNer-org/spandrel)（42 种架构，安装 `spandrel_extra_arches` 后为 52 种，直接从原始 state_dict 推断超参数），无法识别时回退到手写的 `archs2/` 注册表（RRDBNet、SRVGGCompact、RealCUGAN 2x/3x/4x、CARN、MSRN、EDSR、MDSR、SRCNN、FSRCNN、ESPCN、VDSR、DRRN、LapSRN、RDN、DDBPN、ECBSR、SRFBN、MetaSR、RFDN、IMDN、WDSR、DRLN） |
| **直接加载任意模型** | `--model_path` + 可选的 `--arch` 提示 —— 不再需要每次尝试新模型时手动修改推理脚本来添加 `nn.Module` |
| **通过链接下载模型** | `--model_url` / `--dfl` —— Google Drive、HuggingFace、CivitAI、GitHub/GitLab、OneDrive/SharePoint 和 MediaFire 的分享链接自动转换为直接下载，缓存于 `weights/from_url/` |
| **4 种模型格式** | 开箱即用支持 `.pth` / `.safetensors` / `.onnx` / `.ckpt`；ONNX 通过独立且清晰的 ONNXRuntime 路径运行（`load_onnx_model()`），而非强行通过 PyTorch 检测器 |
| **自动 OOM 恢复** | 显存不足的 tile 会自动以更小的子 tile 尺寸重试，而不会崩溃；批处理时在图片之间主动释放内存以减少碎片 |
| **结构化日志** | `--log_level` / `--verbose` —— 从仅输出错误，到每一项检测得分、缓存命中和重试尝试 |
| **支持 Python 3.10 - 3.14** | `requirements.txt` + `setup.py` 已更新；推理不再强制依赖 `basicsr`（可通过可选的 `pip install .[train]` 安装 —— 见 [Training](docs/Training.md)） |
| **健全性检查脚本** | `ESR Test/test_universal_loader.py` 验证你的环境（torch/spandrel/CUDA）和回退注册表，并可对真实模型文件执行 dummy forward pass，在你信任它之前先验证 |
| **保留 Real-ESRGAN 原有选项** | fp16/fp32 切换、tiling、pre-padding、GFPGAN 人脸增强 —— 全部原样保留 |

完整版本历史见 **[VERSION.md](VERSION.md)**。

---

## 🔧 依赖与安装

- Python 3.10、3.11、3.12、3.13 或 3.14
- [PyTorch >= 2.2](https://pytorch.org/)（GPU 推理建议使用 CUDA 版本）

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

训练附加依赖（仅微调时需要，推理不需要）：

```bash
pip install .[train]   # 安装 basicsr, facexlib, gfpgan
```

首次使用前的健全性检查：

```bash
python "ESR Test/test_universal_loader.py"
# 通过后，指向一个真实模型文件：
python test_universal_loader.py --model_path weights/your_model.pth
```

---

## ⚡ 快速推理

### 任意模型（OpenModelDB / HuggingFace / 你自己的）

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/your_model.pth -o results/
```

将 `-i` 指向包含你自己图片的任意文件夹 —— 默认的 `inputs/` 会在你放入文件时自动创建。
如果自动检测不明确，可手动指定：

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/model.pth --arch rrdbnet --scale 4
python inference_realesrgan.py --list_archs   # 列出回退注册表中的架构
```

### 通过链接下载模型（自动下载）

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view?usp=sharing" -o results/
```

`--dfl`（*download from link* 的缩写）是 `--model_url` 的简短别名。分享链接会自动转换为
直接下载链接 —— 不仅是 Google Drive，还包括：

- **HuggingFace** blob 页面 -> `.../resolve/...`
- **CivitAI** 模型页面 -> API 下载端点（支持 `?modelVersionId=`）
- **GitHub / GitLab** blob 页面 -> raw URL
- **OneDrive / SharePoint / 1drv.ms** 分享链接 -> OneDrive shares API
- **MediaFire** 文件页面 -> 自动提取直接下载链接（已删除或需要验证码的文件会报清晰错误）

直接链接无需转换即可使用。下载的文件缓存于 `weights/from_url/`，
使用相同 URL 再次运行时直接复用缓存，不会重复下载。

### Real-ESRGAN 官方模型（自动下载）

```bash
python inference_realesrgan.py -n RealESRGAN_x4plus -i inputs --face_enhance
```

<details>
<summary><strong>完整 CLI 参考</strong></summary>

```console
用法: python inference_realesrgan.py -n 模型名 -i 输入 -o 输出 [选项]...
  或: python inference_realesrgan.py --model_path 路径 -i 输入 -o 输出 [选项]...
  或: python inference_realesrgan.py --dfl 链接 -i 输入 -o 输出 [选项]...

  -h                   显示此帮助
  -i --input           输入图片或文件夹。默认: inputs
  -o --output          输出文件夹。默认: results
  -n --model_name      官方模型名称（自动下载）。设置 --model_path/--model_url 时忽略。
  --model_path         任意本地 .pth/.ckpt/.pt/.safetensors 模型文件路径。
  --model_url --dfl     通过链接下载模型（自动转换 Google Drive、HuggingFace、CivitAI、GitHub/GitLab、OneDrive/SharePoint、MediaFire 分享链接）。优先于 --model_path/-n。
  --arch               archs2/ 回退的可选架构提示。
  --scale              放大倍数。通常从模型文件自动检测。
  --list_archs         列出 archs2/ 回退架构名称后退出。
  -s, --outscale       图片最终放大倍数。默认: 4
  --suffix             输出图片文件名后缀。默认: out
  -t, --tile           Tile 大小，0 表示推理时不分块。默认: 0
  --face_enhance       是否使用 GFPGAN 增强人脸。默认: False
  --fp32               推理时使用 fp32 精度。默认: fp16（半精度）。
  --ext                图片扩展名。选项: auto | jpg | png。默认: auto
  --log_level          日志级别: debug | info | warning | error。默认: info。
  --verbose            --log_level debug 的快捷方式。
  --cooperative        可选开启：每个分块通过协作 JIT/AOT 引擎执行（仅限 torch
                       检查点、fp32）。已预热且形状匹配时走 JIT，否则 AOT，再否则
                       eager，带抽样一致性校验；填充、分块与 OOM 重试不变，所有
                       决策均予上报。默认：eager。
  --cooperative_parity_sample N
                       配合 --cooperative：每 N 个分块对照 eager 影子前向验证一次
                       （1 = 每个分块）。默认：1
```

</details>

结果写入 `results/` 文件夹。显存不足的 tile 会自动以更小的尺寸重试，
而不是导致整张图片失败 —— 详情见 [VERSION.md](VERSION.md)。

### Replicate / cog

`cog.yaml` 和 `cog_predict.py` 通过同一个通用加载器在
[Replicate](https://replicate.com) 上运行 **HG-ESR-NET**（Python 3.11、spandrel、
无 basicsr/gfpgan）。将 `model` 输入指向任意直接模型 URL —— 架构与放大倍数自动检测。
使用 `cog push r8.im/<你的用户名>/hg-esr-net` 推送你自己的副本。

---

## 🏰 支持的架构

| 来源 | 架构 |
|---|---|
| **Spandrel**（自动，无需配置） | 开箱即用 42 种，安装 `spandrel_extra_arches` 后 52 种 —— ESRGAN/RRDBNet、SRVGGCompact、SPAN、OmniSR、SAFMN、HAT、DAT、SwinIR、Swin2SR、SRFormer、RGT、DRCT、ATD、RealCUGAN (2x/2x_fast/3x/4x)、PLKSR/RealPLKSR、RestoreFormer、RetinexFormer、SCUNet、GRL、DITN、SeemoRe、MoSR、MoESR、DCTLSA 等 |
| **`archs2/` 回退**（手写，仅在 Spandrel 无法识别时使用） | RRDBNet、SRVGGCompact、RealCUGAN 2x/3x/4x、CARN (MIT, ECCV 2018)、MSRN (MIT, ECCV 2018)、EDSR 和 MDSR (MIT, CVPRW 2017)、SRCNN、FSRCNN、ESPCN (Apache-2.0)、VDSR、RDN、DDBPN (MIT)、LapSRN (Apache-2.0)、DRRN、ECBSR、SRFBN、RFDN、IMDN、WDSR、DRLN (MIT)、MetaSR (Apache-2.0) |

`python inference_realesrgan.py --list_archs` 会直接从已安装的注册表打印
完整且始终最新的列表。

限制性/非商业许可的架构位于独立的 `spandrel_extra_arches` 包中 ——
**不是**默认依赖，但只要它安装到环境中，通用加载器就会自动使用它（无需额外参数）。
传入 `--no_extra_arches`（或 `use_extra_arches=False`）可保证这些架构永远不会加载，
例如用于商业托管。在个人或非商业项目之外使用前，请阅读
[ATTRIBUTIONS.md](ATTRIBUTIONS.md) 中的许可说明。

---

## 🎨 展示与对比渲染结果

左（前）/ 右（后），使用新的 `--compare` 参数生成：

<p align="center">
  <img src="assets/showcase/furry-art-compare.png" width="48%" alt="Furry art 前后对比 (8x-BoyMeBob-Redux, 4x)">
  <img src="assets/showcase/bw-portrait-compare.png" width="48%" alt="黑白人像前后对比 (RealESRGAN_x2plus, 2x)">
</p>

左：furry art 输入图，使用社区模型
[8x-BoyMeBob-Redux](https://openmodeldb.info/models/8x-BoyMeBob-Redux)，`--outscale 4`。
右：黑白 RGBA 人像（对比图中 alpha 合成到白色背景上），使用官方
`RealESRGAN_x2plus`，`--outscale 2`。可随时使用 `--compare` 重新生成。

想看更多？**[Repo-Test.md](Repo-Test.md)** 以并排 Before/After 表格展示
6 个内置对比模型 x 7 个演示输入，每个模型的完整渲染结果在
[Comparison/](Comparison/README.md)。

---

## 📧 联系方式

关于 **HG-ESR-NET** 的问题或 issue：`farhanzet4@gmail.com` 或
`hypergarudatkj@gmail.com`。

关于本项目所基于的 Real-ESRGAN 原始项目的问题，请参阅下方致谢部分。

---

## 🙏 基于以下项目 / 致谢

HG-ESR-NET 是 **Real-ESRGAN** 的 fork，其推理/模型加载路径围绕通用架构检测器重建。
原始训练流程、论文和上游项目在下方完整致谢。每个架构和库的完整署名见
[ATTRIBUTIONS.md](ATTRIBUTIONS.md) —— 重新分发前请先阅读。

### Real-ESRGAN（原始项目）

> Wang, Xintao, Liangbin Xie, Chao Dong, and Ying Shan. "Real-ESRGAN:
> Training real-world blind super-resolution with pure synthetic data."
> ICCVW 2021.

[[论文](https://arxiv.org/abs/2107.10833)] &emsp; [[原始仓库](https://github.com/xinntao/Real-ESRGAN)]

[Xintao Wang](https://xinntao.github.io/), Liangbin Xie,
[Chao Dong](https://scholar.google.com.hk/citations?user=OSDCB0UAAAAJ),
[Ying Shan](https://scholar.google.com/citations?user=4oXBp9UAAAAJ&hl=en) -
腾讯 ARC Lab；中国科学院深圳先进技术研究院

<details>
<summary><strong>BibTeX</strong></summary>

```bibtex
@InProceedings{wang2021realesrgan,
    author    = {Xintao Wang and Liangbin Xie and Chao Dong and Ying Shan},
    title     = {Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data},
    booktitle = {International Conference on Computer Vision Workshops (ICCVW)},
    date      = {2021}
}
```

</details>

原始项目联系方式：`xintao.wang@outlook.com` 或 `xintaowang@tencent.com`。

### 本项目的核心依赖

| 项目 | 角色 |
|---|---|
| **[BasicSR](https://github.com/XPixelGroup/BasicSR)** (XPixelGroup) | `archs2/` 回退所基于的参考架构实现 |
| **[Spandrel](https://github.com/chaiNNer-org/spandrel)** (chaiNNer 团队) | 主要的架构自动检测与加载引擎 |
| **[OpenModelDB](https://openmodeldb.info)** | 用于浏览/下载/转换模型文件的可选工具 |

架构、作者、论文和许可条款的完整列表见
**[ATTRIBUTIONS.md](ATTRIBUTIONS.md)**。

### 推荐的相关项目

- [GFPGAN](https://github.com/TencentARC/GFPGAN) - 实用人脸修复
- [BasicSR](https://github.com/XPixelGroup/BasicSR) - 开源图像/视频修复工具箱
- [Spandrel](https://github.com/chaiNNer-org/spandrel) - 通用 PyTorch SR/修复模型加载
- [OpenModelDB](https://openmodeldb.info) - 社区模型数据库
