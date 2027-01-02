<meta name="google-site-verification" content="8aqOp2TrB2EV2dHv2o4NywAKiPa4-DwUBgMTEMyxzcU" />
<p align="center">
  <img src="assets/New Project 14 [E30CFCE].png" height=120>
</p>

<div align="center">

# HG-ESR-NET

**Universal Architecture Super-Resolution Inference Engine**

[English](README.md) | [简体中文](README_CN.md) | [Bahasa Indonesia](README_ID.md) | [Bahasa Melayu](README_MY.md) | [日本語](README_JP.md)

[![License](https://img.shields.io/github/license/Hanzet22/HG-ESR-NET.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](#-dependencies-and-installation)
[![Version](https://img.shields.io/badge/version-1.6.7-orange.svg)](VERSION.md)
[![Version](https://img.shields.io/badge/version-1.6.7-orange.svg)](VERSION.md)
[![Open issue](https://img.shields.io/github/issues/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)
[![Closed issue](https://img.shields.io/github/issues-closed/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)

</div>

**HG-ESR-NET** is a universal super-resolution inference engine built on
Real-ESRGAN's proven upscaling pipeline. Point it at any
`.pth` / `.safetensors` / `.onnx` / `.ckpt` checkpoint from OpenModelDB,
HuggingFace, or your own training run - it detects the architecture, builds
the network, and runs inference. The same way for ESRGAN, SPAN, OmniSR,
SwinIR, HAT, DAT, RealCUGAN, and 50+ more.

## 📑 Contents

- [🚀 30-second quickstart](#-30-second-quickstart)
- [☁️ Google Colab Demo](#-google-colab-demo)
- [✨ What HG-ESR-NET adds](#-what-hg-esr-net-adds)
- [🔧 Dependencies and Installation](#-dependencies-and-installation)
- [⚡ Quick Inference](#-quick-inference)
- [🏰 Supported architectures](#-supported-architectures)
- [🎨 Showcase & comparison renders](#-showcase--comparison-renders)
- [📧 Contact](#-contact)
- [🙏 Based on / Credits](#-based-on--credits)

---

## 🚀 30-second quickstart

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

Upscale a folder with any model file:

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/your_model.pth -o results/
```

Or straight from a share link (auto-download + cache):

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view" -o results/
```

Architecture and scale are auto-detected - no config, no arch code.

---

## ☁️ Google Colab Demo

Try **HG-ESR-NET** in Google Colab without setting up a local Python environment.

<p align="center">
  <a href="https://colab.research.google.com/gist/Hanzet22/c4af212bbde74136d554ca8917a448ba/hg-esr-net-demo.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open HG-ESR-NET Demo in Google Colab">
  </a>
</p>

The demo notebook walks through the inference workflow in a hosted Colab
runtime. Use your own input images and a compatible model checkpoint, then
run the cells to generate upscaled results.

**Quick notes:**
- Open the notebook using the badge above.
- Run the setup and inference cells in order.
- Upload your own images and select/provide a model checkpoint as prompted.
- Runtime hardware and available GPU access depend on your Google Colab session.

---

## ✨ What HG-ESR-NET adds

| Feature | What you get |
|---|---|
| **Universal model loader** | Hybrid detection: [Spandrel](https://github.com/chaiNNer-org/spandrel) first (42 architectures, 52 with `spandrel_extra_arches`, hyperparameters inferred from the raw state_dict), then a hand-written `archs2/` registry (RRDBNet, SRVGGCompact, RealCUGAN 2x/3x/4x, CARN, MSRN, EDSR, MDSR, SRCNN, FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN, DDBPN, ECBSR, SRFBN, MetaSR, RFDN, IMDN, WDSR, DRLN) for anything Spandrel doesn't recognize |
| **Any checkpoint, directly** | `--model_path` + optional `--arch` hint - no more hand-editing the inference script to add a new `nn.Module` per model |
| **Model from a link** | `--model_url` / `--dfl` - Google Drive, HuggingFace, CivitAI, GitHub/GitLab, OneDrive/SharePoint, and MediaFire share links auto-converted to direct downloads, cached under `weights/from_url/` |
| **4 checkpoint formats** | `.pth` / `.safetensors` / `.onnx` / `.ckpt` out of the box; the format is detected from the file's bytes, not its extension, and ONNX runs through a separate, honest ONNXRuntime path (`load_onnx_model()`) instead of being forced through the PyTorch detector |
| **Automatic OOM recovery** | A tile that runs out of VRAM is retried at a reduced sub-tile size instead of crashing the run; memory is proactively freed between images in a batch |
| **Structured logging** | `--log_level` / `--verbose` - from errors-only to every detection score, cache hit, and retry attempt |
| **Python 3.10 - 3.14** | `requirements.txt` + `setup.py` updated; `basicsr` is no longer required for inference (optional `pip install .[train]` extra - see [Training](docs/Training.md)) |
| **Sanity check script** | `ESR Test/test_universal_loader.py` verifies your environment (torch/spandrel/CUDA), the fallback registry, and can dummy-forward-pass a real checkpoint before you trust it |
| **Real-ESRGAN options preserved** | fp16/fp32 toggle, tiling, pre-padding, GFPGAN face enhance - all as-is |

See **[VERSION.md](VERSION.md)** for the full version history.

---

## 🔧 Dependencies and Installation

- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- [PyTorch >= 2.2](https://pytorch.org/) (CUDA build recommended for GPU inference)

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

Training extras (only needed if you're fine-tuning, not for inference):

```bash
pip install .[train]   # pulls in basicsr, facexlib, gfpgan
```

Sanity check before first use:

```bash
python "ESR Test/test_universal_loader.py"
# once that passes, point it at a real checkpoint:
python test_universal_loader.py --model_path weights/your_model.pth
```

---

## ⚡ Quick Inference

### Any model (OpenModelDB / HuggingFace / your own)

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/your_model.pth -o results/
```

Point `-i` at any folder with your own images - the default `inputs/` is
created automatically when you add your files there. If auto-detection is
ambiguous, force it manually:

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/model.pth --arch rrdbnet --scale 4
python inference_realesrgan.py --list_archs   # list fallback-registry archs
```

### ONNX models

`.onnx` checkpoints run through a dedicated [ONNXRuntime](https://onnxruntime.ai)
path with the same tiling, pre-padding, and alpha handling as the PyTorch
pipeline. The checkpoint format is detected from the file's bytes, not its
extension - an ONNX file saved as `.pth` is diagnosed instead of crashing
with a pickle error.

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/your_model.onnx -o results/
python inference_realesrgan.py --model_info weights/your_model.onnx   # backend / input shape / scale / providers
```

- Requires the `onnxruntime` package (CPU) or `onnxruntime-gpu` (CUDA);
  `onnxruntime-gpu` is already in `requirements.txt` on non-macOS platforms.
- The upsampling scale is inferred from the graph, or from a tiny probe run
  when the export uses fully dynamic dimensions - pass `--scale` if the probe
  can't tell.
- For ONNX models the fp16 toggle doesn't apply - the input dtype follows
  what the session declares.
- Frame-stacked video ONNX models (e.g. TSCUNet's 15-channel 5-frame input)
  are rejected up front - single-image inference cannot feed them. See
  [docs/FAQ.md](docs/FAQ.md).

### A model from a link (auto-download)

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view?usp=sharing" -o results/
```

`--dfl` (short for *download from link*) is the short alias of `--model_url`.
Share links are auto-converted to direct downloads - not just Google Drive,
but also:

- **HuggingFace** blob pages -> `.../resolve/...`
- **CivitAI** model pages -> API download endpoint (honors `?modelVersionId=`)
- **GitHub / GitLab** blob pages -> raw URLs
- **OneDrive / SharePoint / 1drv.ms** share links -> OneDrive shares API
- **MediaFire** file pages -> direct `downloadNNN.mediafire.com` link
  extracted automatically (deleted or captcha-gated files fail with a clear
  error)

Direct links work as-is. Downloads are cached under `weights/from_url/`, so
re-running with the same URL reuses the file instead of re-downloading.

### An official Real-ESRGAN checkpoint (auto-downloaded)

```bash
python inference_realesrgan.py -n RealESRGAN_x4plus -i inputs --face_enhance
```

<details>
<summary><strong>Full CLI reference</strong></summary>

```console
Usage: python inference_realesrgan.py -n MODEL_NAME -i infile -o outfile [options]...
   or: python inference_realesrgan.py --model_path PATH -i infile -o outfile [options]...
   or: python inference_realesrgan.py --dfl URL -i infile -o outfile [options]...

  -h                   show this help
  -i --input           Input image or folder. Default: inputs
  -o --output          Output folder. Default: results
  -n --model_name      Official model name (auto-downloaded). Ignored if --model_path/--model_url is set.
  --model_path         Path to any local .pth/.ckpt/.pt/.safetensors/.onnx checkpoint.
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
  --cooperative        OPT-IN: dispatch every tile through the cooperative JIT/AOT engine
                       (torch checkpoints, fp32 only). Each tile runs JIT when warm and
                       shape-matched, else AOT, else eager, with sampled parity; padding,
                       tiling and OOM retry are unchanged and every decision is reported.
                       Default: eager.
  --cooperative_parity_sample N
                       With --cooperative: verify every N-th tile against the eager
                       shadow forward (1 = every tile). Default: 1
```

</details>

Results are written to the `results/` folder. Notes and troubleshooting:

- A tile that runs out of VRAM is automatically retried at a reduced size
  rather than failing the whole image - see [VERSION.md](VERSION.md) for
  details.
- A `--model_url` / `--dfl` download that fails with `HTTP 404 Not Found`
  raises `ModelURLError` with a link to the release page - the asset was
  likely renamed (hyphens vs underscores) or moved to a different tag.
- Each run logs one `[preflight]` line (workload/memory estimate for the
  batch) before inference and a final `[timing]` summary after it - both are
  informational only.
- More gotchas in [docs/FAQ.md](docs/FAQ.md).

### Replicate / cog

`cog.yaml` and `cog_predict.py` run **HG-ESR-NET** on
[Replicate](https://replicate.com) through the same universal loader (Python
3.11, spandrel, no basicsr/gfpgan). Point the `model` input at any direct
checkpoint URL - architecture and scale are auto-detected. Push your own copy
with `cog push r8.im/<your-user>/hg-esr-net`.

### Video files

`--video` runs the native video engine (cv2 decode → framewise SR on
in-memory frames → cv2 encode) instead of the image loop:

```bash
python inference_realesrgan.py -i clip.mp4 --model_path weights/model.pth -o results/ --video
python inference_realesrgan.py -i clip.mp4 --model_path weights/model.pth -o results/ --video --vfi 2           # frame-rate doubling: (N-1)*2+1 output frames
python inference_realesrgan.py -i clip.mp4 --model_path weights/model.pth -o results/ --video --vfi 2 --vfi_engine rife --vfi_model /path/rife.onnx   # neural interpolation (RIFE ONNX export; weights not shipped)
python inference_realesrgan.py -i clip.mp4 --model_path weights/model.pth -o results/ --video --check-output   # validate the output; report, never destroy
python inference_realesrgan.py -i inputs/ --model_path weights/model.pth -o results/ --resize_filter lanczos3   # section 8.1.1 reconstruction filters (jax_math registry)
```

Honest limitation: the CLI path is a constant-frame-rate baseline via cv2 -
audio, subtitles, and container metadata are dropped, and framewise
enhancement provides no temporal consistency (expect flicker on fine
detail). To preserve PTS/VFR timing, stream-copy audio, and carry rotation
instead, add `--av_transport av` (requires `pip install av`; see
[docs/VIDEO-ENGINE.md](docs/VIDEO-ENGINE.md) for the full honest-gap list,
validation checks, and benchmarks).

### Diffusion SR (--diffusion, optional)

```bash
pip install .[diffusion]    # other backends: .[tf] / .[jax] / .[all-backends]
python inference_realesrgan.py -i inputs/ --diffusion --diffusion_prompt "sharp photo" -o results/
```

Routes images through diffusers' `StableDiffusionUpscalePipeline`; weights come from
`--diffusion_model` (default `stabilityai/stable-diffusion-x4-upscaler`, ~5+ GB, downloaded
on first use). Honest limits: a 64x64 low-res contract - anything larger is resized down
to 64x64 first; minutes per image on CPU; detail is regenerated, not reconstructed (no
quality claims); alpha channels are dropped; `--fp32/--tile/--face_enhance` are ignored;
incompatible with `--video`/`--model_name`. Other backends: Keras `.h5`/SavedModel via
`--model_path` (`--scale` required, `pip install .[tf]`); Flax checkpoints need the model's
own code - the trust boundary (`pip install .[jax]`; `.[all-backends]` installs all three).

---

## 🏰 Supported architectures

| Source | Architectures |
|---|---|
| **Spandrel** (automatic, no config) | 42 out of the box, 52 with `spandrel_extra_arches` - ESRGAN/RRDBNet, SRVGGCompact, SPAN, OmniSR, SAFMN, HAT, DAT, SwinIR, Swin2SR, SRFormer, RGT, DRCT, ATD, RealCUGAN (2x/2x_fast/3x/4x), PLKSR/RealPLKSR, RestoreFormer, RetinexFormer, SCUNet, GRL, DITN, SeemoRe, MoSR, MoESR, DCTLSA, and more |
| **`archs2/` fallback** (hand-written, used only if Spandrel doesn't recognize a checkpoint) | RRDBNet, SRVGGCompact, RealCUGAN 2x/3x/4x, CARN (MIT, ECCV 2018), MSRN (MIT, ECCV 2018), EDSR and MDSR (MIT, CVPRW 2017), SRCNN, FSRCNN, ESPCN (Apache-2.0), VDSR, RDN, DDBPN (MIT), LapSRN (Apache-2.0), DRRN, ECBSR, SRFBN, RFDN, IMDN, WDSR, DRLN (MIT), MetaSR (Apache-2.0) |

`python inference_realesrgan.py --list_archs` prints the complete,
always-current list straight from the installed registries.

Architectures under restrictive/non-commercial licenses live in the separate
`spandrel_extra_arches` package - **not** a default dependency, but the
universal loader uses it automatically whenever it is installed (no flag
needed). Pass `--no_extra_arches` (or `use_extra_arches=False`) to guarantee
those architectures never load, e.g. for commercial hosting. See the
licensing note in [ATTRIBUTIONS.md](ATTRIBUTIONS.md) before using them
beyond personal or non-commercial use.

---

## 🎨 Showcase & comparison renders

Before (left) / after (right), generated with the new `--compare` flag:

<p align="center">
  <img src="assets/showcase/furry-art-compare.png" width="48%" alt="Furry art before/after (8x-BoyMeBob-Redux, 4x)">
  <img src="assets/showcase/bw-portrait-compare.png" width="48%" alt="B&W portrait before/after (RealESRGAN_x2plus, 2x)">
</p>

Left: a furry-art input with the community model
[8x-BoyMeBob-Redux](https://openmodeldb.info/models/8x-BoyMeBob-Redux) at
`--outscale 4`. Right: a B&W RGBA portrait (alpha composited over white in
the comparison) with the official `RealESRGAN_x2plus` at `--outscale 2`.
Regenerate any time with `--compare`.

Want more? **[Repo-Test.md](Repo-Test.md)** shows 6 bundled comparison
models x 7 demo inputs as side-by-side Before/After tables, and each
model's full renders live in
[Comparison/](Comparison/README.md).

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

Original project contact: `xintao.wang@outlook.com` or `xintaowang@tencent.com`.

### Core dependencies this fork is built on

| Project | Role |
|---|---|
| **[BasicSR](https://github.com/XPixelGroup/BasicSR)** (XPixelGroup) | reference architecture implementations the `archs2/` fallback is based on |
| **[Spandrel](https://github.com/chaiNNer-org/spandrel)** (chaiNNer team) | the primary architecture auto-detection and loading engine |
| **[OpenModelDB](https://openmodeldb.info)** | optional utility for browsing/downloading/converting model checkpoints |

See **[ATTRIBUTIONS.md](ATTRIBUTIONS.md)** for the complete list of
architectures, authors, papers, and license terms.

### Recommended related projects

- [GFPGAN](https://github.com/TencentARC/GFPGAN) - practical face restoration
- [BasicSR](https://github.com/XPixelGroup/BasicSR) - open-source image/video restoration toolbox
- [Spandrel](https://github.com/chaiNNer-org/spandrel) - universal PyTorch SR/restoration model loading
- [OpenModelDB](https://openmodeldb.info) - community model database
