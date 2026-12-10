<meta name="google-site-verification" content="8aqOp2TrB2EV2dHv2o4NywAKiPa4-DwUBgMTEMyxzcU" />
<p align="center">
  <img src="assets/New Project 14 [E30CFCE].png" height=120>
</p>

<div align="center">

# HG-ESR-NET

**Universal Architecture Super-Resolution Inference Engine**

[English](README.md) | [简体中文](README_CN.md) | [Bahasa Indonesia](README_ID.md)

[![License](https://img.shields.io/github/license/Hanzet22/HG-ESR-NET.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](#-dependencies-and-installation)
[![Version](https://img.shields.io/badge/version-1.3.20-orange.svg)](VERSION.md)
[![Open issue](https://img.shields.io/github/issues/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)
[![Closed issue](https://img.shields.io/github/issues-closed/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)

</div>

**HG-ESR-NET** is a universal super-resolution inference engine, built on top
of Real-ESRGAN's proven upscaling pipeline and extended with a hybrid
architecture-detection layer that auto-loads **50+ SR/restoration
architectures** from a single checkpoint file - no manual arch code required.

Point it at any `.pth` / `.safetensors` / `.ckpt` model from OpenModelDB,
HuggingFace, or your own training run, and it detects the architecture,
builds the network, and runs inference - the same way for ESRGAN, SPAN,
OmniSR, SwinIR, HAT, DAT, RealCUGAN, and everything else it supports.

---

## ✨ What HG-ESR-NET adds

- **Universal model loader** (`realesrgan/universal_loader.py`) - hybrid
  detection: tries [Spandrel](https://github.com/chaiNNer-org/spandrel)
  first (42 architectures, 52 with `spandrel_extra_arches`, auto
  hyperparameter inference from the raw state_dict), falls back to a
  hand-written `archs2/` registry
  (RRDBNet, SRVGGCompact, RealCUGAN 2x/3x/4x, CARN, MSRN, EDSR,
  MDSR, SRCNN, FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN, DDBPN, ECBSR,
  SRFBN, MetaSR, RFDN, IMDN, WDSR, DRLN) for anything
  Spandrel doesn't recognize.
- **`--model_path` + `--arch`** - load *any* checkpoint directly, with an
  optional architecture hint for edge cases. No more hand-editing the
  inference script to add a new `nn.Module` every time you want to try a
  model from OpenModelDB.
- **`--model_url` / `--dfl`** - point at a link instead of a local file. Google
  Drive, HuggingFace, CivitAI, GitHub/GitLab, OneDrive/SharePoint, and
  MediaFire share links are auto-converted to direct downloads and cached
  under `weights/from_url/` for reuse.
- **`.pth` / `.safetensors` / `.onnx` / `.ckpt`** support out of the box.
  ONNX models run through a separate ONNXRuntime session (see
  `load_onnx_model()`), since an ONNX graph isn't a PyTorch state_dict and
  deserves an honest, separate code path rather than being forced through
  the same detector.
- **Automatic OOM recovery** - a tile that runs out of VRAM during
  processing is automatically retried at a reduced sub-tile size instead of
  corrupting output or crashing the whole run. Memory is also proactively
  freed between images in a batch to reduce fragmentation.
- **`--log_level` / `--verbose`** - structured, timestamped logging you can
  tune from quiet (errors only) to fully verbose (every architecture
  detection score, cache hit, and retry attempt).
- **Python 3.10 / 3.11 / 3.12 / 3.13 / 3.14 ready** - `requirements.txt` and `setup.py`
  updated; `basicsr` is no longer a hard dependency for inference (it's
  still used for the original training pipeline, now an optional
  `pip install .[train]` extra - see [Training](docs/Training.md)).
- **`test_universal_loader.py`** - a sanity-check script: verifies your
  environment (torch/spandrel/CUDA), the fallback registry, and can load +
  dummy-forward-pass a real checkpoint before you trust it in production.
- **fp16/fp32 toggle**, tiling, pre-padding, and the rest of Real-ESRGAN's
  original inference options are preserved as-is.

See **[VERSION.md](VERSION.md)** for the full version history.

---

## 🔧 Dependencies and Installation

- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- [PyTorch >= 2.2](https://pytorch.org/) (CUDA build recommended for GPU inference)

### Installation

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

Training extras (only needed if you're fine-tuning, not for inference):

```bash
pip install .[train]   # pulls in basicsr, facexlib, gfpgan
```

### Sanity check before first use

```bash
python test_universal_loader.py
# once that passes, point it at a real checkpoint:
python test_universal_loader.py --model_path weights/your_model.pth
```

---

## ⚡ Quick Inference

### Using any model (OpenModelDB / HuggingFace / your own)

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/your_model.pth -o results/
```

`inputs/` ships with a small demo set (furry art, a fursuit shot, a school
hallway, and portraits including a B&W one) - swap in your own photos any
time, or point `-i` at any path you like.

Architecture and scale are auto-detected. If detection is ambiguous, force
it manually:

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/model.pth --arch rrdbnet --scale 4
```

List architectures known to the fallback registry:

```bash
python inference_realesrgan.py --list_archs
```

### Using a model from a link (auto-download)

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view?usp=sharing" -o results/
```

`--dfl` (short for *download from link*) is the short alias of `--model_url`.
Share links are automatically converted to direct downloads - not just Google
Drive, but also:

- **HuggingFace** blob pages -> `.../resolve/...`
  (`https://huggingface.co/<owner>/<repo>/blob/main/4x-UltraSharp.pth`)
- **CivitAI** model pages -> API download endpoint
  (`https://civitai.com/models/<id>`, honors `?modelVersionId=` for a
  specific version)
- **GitHub / GitLab** blob pages -> raw URLs
- **OneDrive / SharePoint / 1drv.ms** share links -> OneDrive shares API
- **MediaFire** file pages -> resolved from the share page (the direct
  `downloadNNN.mediafire.com` link is extracted automatically; deleted or
  captcha-gated files fail with a clear error)

Direct links (GitHub releases, HuggingFace `resolve/` URLs, any `https://...`
file) work as-is. The downloaded file is cached under `weights/from_url/`, so
re-running with the same URL reuses it instead of downloading again.

### Using an official Real-ESRGAN checkpoint (auto-downloaded)

```bash
python inference_realesrgan.py -n RealESRGAN_x4plus -i inputs --face_enhance
```

```console
Usage: python inference_realesrgan.py -n MODEL_NAME -i infile -o outfile [options]...
   or: python inference_realesrgan.py --model_path PATH -i infile -o outfile [options]...
   or: python inference_realesrgan.py --dfl URL -i infile -o outfile [options]...

  -h                   show this help
  -i --input           Input image or folder. Default: inputs
  -o --output          Output folder. Default: results
  -n --model_name      Official model name (auto-downloaded). Ignored if --model_path/--model_url is set.
  --model_path         Path to any local .pth/.ckpt/.pt/.safetensors checkpoint.
  --model_url --dfl     Download a model from a link (Google Drive, HuggingFace, CivitAI, GitHub/GitLab, OneDrive/SharePoint, MediaFire share links auto-converted). Overrides --model_path/-n.
  --arch               Optional architecture hint for the archs2/ fallback.
  --scale              Upsampling scale. Usually auto-detected from the checkpoint.
  --list_archs         List archs2/ fallback architecture names and exit.
  -s, --outscale       The final upsampling scale of the image. Default: 4
  --suffix             Suffix of the restored image. Default: out
  -t, --tile           Tile size, 0 for no tile during testing. Default: 0
  --face_enhance       Whether to use GFPGAN to enhance face. Default: False
  --fp32               Use fp32 precision during inference. Default: fp16 (half precision).
  --ext                Image extension. Options: auto | jpg | png. Default: auto
  --log_level          Logging verbosity: debug | info | warning | error. Default: info.
  --verbose            Shortcut for --log_level debug.
```

Results are written to the `results/` folder. A tile that runs out of VRAM
is automatically retried at a reduced size rather than failing the whole
image - see [VERSION.md](VERSION.md) for details.

---

### Replicate / cog

`cog.yaml` and `cog_predict.py` run **HG-ESR-NET** on
[Replicate](https://replicate.com) through the same universal loader (Python
3.11, spandrel, no basicsr/gfpgan). Point the `model` input at any direct
checkpoint URL - architecture and scale are auto-detected. Push your own copy
with `cog push r8.im/<your-user>/hg-esr-net`.

## 🏰 Supported architectures

Handled automatically via Spandrel (no config needed): 42 architectures
out of the box, 52 with `spandrel_extra_arches` installed. That includes
ESRGAN/RRDBNet, SRVGGCompact, SPAN, OmniSR, SAFMN, HAT, DAT, SwinIR,
Swin2SR, SRFormer, RGT, DRCT, ATD, RealCUGAN (2x/2x_fast/3x/4x),
PLKSR/RealPLKSR, RestoreFormer, RetinexFormer, SCUNet, GRL, DITN, SeemoRe,
MoSR, MoESR, DCTLSA, and more. Run `python inference_realesrgan.py
--list_archs` to print the complete, always-current list straight from the
installed spandrel registry.

Hand-written fallback (`archs2/`, used only if Spandrel doesn't recognize a
checkpoint): RRDBNet, SRVGGCompact, RealCUGAN 2x/3x/4x, CARN (MIT, ECCV 2018),
MSRN (MIT, ECCV 2018), EDSR and MDSR (MIT, CVPRW 2017), SRCNN, FSRCNN, ESPCN
(Apache-2.0), VDSR, RDN, DDBPN (MIT), LapSRN (Apache-2.0), DRRN, ECBSR,
SRFBN, RFDN, IMDN, WDSR, DRLN (MIT), MetaSR (Apache-2.0).

Architectures under restrictive/non-commercial licenses are available via
the separate `spandrel_extra_arches` package - it is **not** a default
dependency, but the universal loader uses it automatically whenever it is
installed in the environment (no flag needed). Pass `--no_extra_arches`
(or `use_extra_arches=False`) to guarantee those architectures never load,
e.g. for commercial hosting. See the licensing note in
[ATTRIBUTIONS.md](ATTRIBUTIONS.md) before using them beyond personal or
non-commercial use.

---

## 🖼️ Showcase

Before (left) / after (right), generated with the new `--compare` flag:

<p align="center">
  <img src="assets/showcase/furry-art-compare.png" width="48%" alt="Furry art before/after (8x-BoyMeBob-Redux, 4x)">
  <img src="assets/showcase/bw-portrait-compare.png" width="48%" alt="B&W portrait before/after (RealESRGAN_x2plus, 2x)">
</p>

Left: `3D_Furry.jpg` with the community model
[8x-BoyMeBob-Redux](https://openmodeldb.info/models/8x-BoyMeBob-Redux) at
`--outscale 4`. Right: `Human_In_Photo_Effect_BW.png` (RGBA - the alpha is
composited over white in the comparison) with the official
`RealESRGAN_x2plus` at `--outscale 2`. Regenerate any time with
`--compare`.

---

## 📧 Contact

Questions or issues with **HG-ESR-NET**: `farhanzet4@gmail.com` or
`hypergarudatkj@gmail.com`.

For questions about the original Real-ESRGAN project this fork is based on,
see the credit section below.

---

## 🙏 Based on / Credits

HG-ESR-NET is a fork of **Real-ESRGAN**, with its inference/model-loading
path rebuilt around a universal architecture detector. The original
training pipeline, paper, and upstream project are fully credited below.
Full attribution for every architecture and library used is in
[ATTRIBUTIONS.md](ATTRIBUTIONS.md) - please read it before redistributing.

### Real-ESRGAN (original project)

> Wang, Xintao, Liangbin Xie, Chao Dong, and Ying Shan. "Real-ESRGAN:
> Training real-world blind super-resolution with pure synthetic data."
> ICCVW 2021.

[[Paper](https://arxiv.org/abs/2107.10833)] &emsp; [[Original repo](https://github.com/xinntao/Real-ESRGAN)]

[Xintao Wang](https://xinntao.github.io/), Liangbin Xie,
[Chao Dong](https://scholar.google.com.hk/citations?user=OSDCB0UAAAAJ),
[Ying Shan](https://scholar.google.com/citations?user=4oXBp9UAAAAJ&hl=en) -
Tencent ARC Lab; Shenzhen Institutes of Advanced Technology, Chinese Academy
of Sciences

```bibtex
@InProceedings{wang2021realesrgan,
    author    = {Xintao Wang and Liangbin Xie and Chao Dong and Ying Shan},
    title     = {Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data},
    booktitle = {International Conference on Computer Vision Workshops (ICCVW)},
    date      = {2021}
}
```

Original project contact: `xintao.wang@outlook.com` or `xintaowang@tencent.com`.

### Core dependencies this fork is built on

- **[BasicSR](https://github.com/XPixelGroup/BasicSR)** (XPixelGroup /
  Xintao Wang, Liangbin Xie, Ke Yu, Kelvin C.K. Chan, Chen Change Loy, Chao
  Dong) - reference architecture implementations the `archs2/` fallback is
  based on.
- **[Spandrel](https://github.com/chaiNNer-org/spandrel)** (chaiNNer team) -
  the primary architecture auto-detection and loading engine that powers
  this fork's universal model support.
- **[OpenModelDB](https://openmodeldb.info)** - optional convenience utility
  for browsing/downloading/converting model checkpoints.

See **[ATTRIBUTIONS.md](ATTRIBUTIONS.md)** for the complete list of
architectures, authors, papers, and license terms.

### Recommended related projects

- [GFPGAN](https://github.com/TencentARC/GFPGAN) - practical face restoration
- [BasicSR](https://github.com/XPixelGroup/BasicSR) - open-source image/video restoration toolbox
- [Spandrel](https://github.com/chaiNNer-org/spandrel) - universal PyTorch SR/restoration model loading
- [OpenModelDB](https://openmodeldb.info) - community model database
