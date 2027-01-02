<meta name="google-site-verification" content="8aqOp2TrB2EV2dHv2o4NywAKiPa4-DwUBgMTEMyxzcU" />
<p align="center">
  <img src="assets/New Project 14 [E30CFCE].png" height=120>
</p>

<div align="center">

# HG-ESR-NET

**Enjin Inferens Super-Resolusi Seni Bina Universal**

[English](README.md) | [简体中文](README_CN.md) | [Bahasa Indonesia](README_ID.md) | [Bahasa Melayu](README_MY.md) | [日本語](README_JP.md)

[![License](https://img.shields.io/github/license/Hanzet22/HG-ESR-NET.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-1.5.7-orange.svg)](VERSION.md)
[![Issues](https://img.shields.io/github/issues/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)
[![Closed Issues](https://img.shields.io/github/issues-closed/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues?q=is%3Aissue+is%3Aclosed)

</div>

**HG-ESR-NET** ialah enjin inferens super-resolusi universal yang dibina berdasarkan saluran upscaling Real-ESRGAN yang sudah terbukti. Arahkan ia pada mana-mana checkpoint `.pth` / `.safetensors` / `.onnx` / `.ckpt` dari OpenModelDB, HuggingFace, atau hasil latihan anda sendiri — ia akan kenal pasti seni bina, bina rangkaian, dan jalankan inferens. Cara yang sama untuk ESRGAN, SPAN, OmniSR, SwinIR, HAT, DAT, RealCUGAN, dan lebih 50 lagi.

## 📑 Kandungan

- [🚀 Mula pantas 30 saat](#-mula-pantas-30-saat)
- [☁️ Demo Google Colab](#-demo-google-colab)
- [✨ Apa yang HG-ESR-NET tambah](#-apa-yang-hg-esr-net-tambah)
- [🔧 Keperluan dan Pemasangan](#-keperluan-dan-pemasangan)
- [⚡ Inferens Pantas](#-inferens-pantas)
- [🏰 Seni bina yang disokong](#-seni-bina-yang-disokong)
- [🎨 Pameran & paparan perbandingan](#-pameran--paparan-perbandingan)
- [📧 Hubungi](#-hubungi)
- [🙏 Berdasarkan / Penghargaan](#-berdasarkan--penghargaan)

---

## 🚀 Mula pantas 30 saat

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

Naikkan resolusi satu folder dengan mana-mana fail model:

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/your_model.pth -o results/
```

Atau terus dari pautan kongsi (auto-download + cache):

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view" -o results/
```

Seni bina dan skala dikesan secara automatik — tiada konfigurasi, tiada kod seni bina.

---

## ☁️ Demo Google Colab

Cuba **HG-ESR-NET** dalam Google Colab tanpa perlu sediakan persekitaran Python di komputer sendiri.

<p align="center">
  <a href="https://colab.research.google.com/drive/1O6kK9pWSDGZg5NjcoeIG2PMPkQHyI9M5">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Buka Demo HG-ESR-NET dalam Google Colab">
  </a>
</p>

Notebook demo ini pandu anda melalui aliran kerja inferens dalam runtime Colab yang dihoskan. Gunakan imej input anda sendiri dan checkpoint model yang sesuai, kemudian jalankan sel-sel tersebut untuk hasilkan imej yang sudah dinaikkan resolusinya.

**Nota pantas:**
- Buka notebook guna badge di atas.
- Jalankan sel setup dan inferens mengikut turutan.
- Muat naik imej anda sendiri dan pilih/sediakan checkpoint model seperti yang diminta.
- Perkakasan runtime dan akses GPU bergantung pada sesi Google Colab anda.

---

## ✨ Apa yang HG-ESR-NET tambah

| Ciri | Apa yang anda dapat |
|---|---|
| **Pemuat model universal** | Pengesanan hibrid: [Spandrel](https://github.com/chaiNNer-org/spandrel) dahulu (42 seni bina, 52 dengan `spandrel_extra_arches`, hiperparameter diambil dari `state_dict` mentah), kemudian registri `archs2/` yang ditulis tangan (RRDBNet, SRVGGCompact, RealCUGAN 2x/3x/4x, CARN, MSRN, EDSR, MDSR, SRCNN, FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN, DDBPN, ECBSR, SRFBN, MetaSR, RFDN, IMDN, WDSR, DRLN) untuk apa yang Spandrel tak kenal |
| **Mana-mana checkpoint, terus** | `--model_path` + petunjuk `--arch` pilihan — tak perlu sunting skrip inferens secara manual untuk tambah `nn.Module` baru setiap model |
| **Model dari pautan** | `--model_url` / `--dfl` — pautan kongsi Google Drive, HuggingFace, CivitAI, GitHub/GitLab, OneDrive/SharePoint, dan MediaFire ditukar automatik ke pautan terus, disimpan dalam cache di `weights/from_url/` |
| **4 format checkpoint** | `.pth` / `.safetensors` / `.onnx` / `.ckpt` sedia guna; ONNX jalan melalui laluan ONNXRuntime yang berasingan dan jujur (`load_onnx_model()`) bukan dipaksa melalui pengesan PyTorch |
| **Pemulihan OOM automatik** | Tile yang kehabisan VRAM akan dicuba semula dengan saiz sub-tile yang lebih kecil, bukan terus crash; memori dibebaskan secara proaktif antara imej dalam batch |
| **Pengelogan berstruktur** | `--log_level` / `--verbose` — dari error sahaja hingga setiap skor pengesanan, cache hit, dan cubaan semula |
| **Python 3.10 - 3.14** | `requirements.txt` + `setup.py` dikemas kini; `basicsr` tak lagi wajib untuk inferens (extra pilihan `pip install .[train]` — lihat [Latihan](docs/Training.md)) |
| **Skrip semakan (sanity check)** | `ESR Test/test_universal_loader.py` semak persekitaran anda (torch/spandrel/CUDA), registri fallback, dan boleh buat dummy forward pass pada checkpoint sebenar sebelum anda percaya |
| **Opsyen Real-ESRGAN dikekalkan** | togol fp16/fp32, tiling, pre-padding, peningkatan muka GFPGAN — semua kekal seperti asal |

Lihat [VERSION.md](VERSION.md) untuk sejarah versi penuh.

---

## 🔧 Keperluan dan Pemasangan

- Python 3.10, 3.11, 3.12, 3.13, atau 3.14
- [PyTorch](https://pytorch.org/) >= 2.2 (binaan CUDA disyorkan untuk inferens GPU)

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

Extra untuk latihan (hanya perlu jika anda nak fine-tune, bukan untuk inferens):

```bash
pip install .[train]   # akan tarik basicsr, facexlib, gfpgan
```

Semakan sebelum guna pertama kali:

```bash
python "ESR Test/test_universal_loader.py"
# lepas lulus, arahkan pada checkpoint sebenar:
python test_universal_loader.py --model_path weights/your_model.pth
```

---

## ⚡ Inferens Pantas

### Mana-mana model (OpenModelDB / HuggingFace / milik anda)

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/your_model.pth -o results/
```

Arahkan `-i` pada mana-mana folder yang ada imej anda sendiri — folder lalai `inputs/` akan dicipta automatik bila anda letak fail di situ. Jika pengesanan auto tak jelas, paksa secara manual:

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/model.pth --arch rrdbnet --scale 4
python inference_realesrgan.py --list_archs   # senarai seni bina registri fallback
```

### Model dari pautan (auto-download)

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view?usp=sharing" -o results/
```

`--dfl` (singkatan *download from link*) ialah alias pendek untuk `--model_url`.
Pautan kongsi ditukar automatik ke pautan terus — bukan Google Drive sahaja, tapi juga:

- Halaman blob **HuggingFace** → `.../resolve/...`
- Halaman model **CivitAI** → endpoint API download (ikut `?modelVersionId=`)
- Halaman blob **GitHub / GitLab** → URL raw
- Pautan kongsi **OneDrive / SharePoint / 1drv.ms** → API shares OneDrive
- Halaman fail **MediaFire** → pautan terus `downloadNNN.mediafire.com` diekstrak automatik (fail yang dah padam atau ada captcha akan gagal dengan error yang jelas)

Pautan terus berfungsi terus. Muat turun disimpan dalam cache di bawah `weights/from_url/`, jadi jalan semula dengan URL sama akan guna semula fail, bukan download semula.

### Checkpoint rasmi Real-ESRGAN (auto-download)

```bash
python inference_realesrgan.py -n RealESRGAN_x4plus -i inputs --face_enhance
```

<details>
<summary><strong>Rujukan CLI penuh</strong> (output sebenar dalam Bahasa Inggeris)</summary>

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

</details>

Hasil ditulis ke folder `results/`. Tile yang kehabisan VRAM akan dicuba semula automatik dengan saiz yang lebih kecil, bukan gagalkan keseluruhan imej — lihat [VERSION.md](VERSION.md) untuk butiran.

### Replicate / cog

`cog.yaml` dan `cog_predict.py` jalankan **HG-ESR-NET** di [Replicate](https://replicate.com) guna pemuat universal yang sama (Python 3.11, spandrel, tanpa basicsr/gfpgan). Arahkan input `model` pada mana-mana URL checkpoint terus — seni bina dan skala dikesan automatik. Push salinan anda sendiri dengan `cog push r8.im/<your-user>/hg-esr-net`.

---

## 🏰 Seni bina yang disokong

| Sumber | Seni bina |
|---|---|
| **Spandrel** (automatik, tiada konfigurasi) | 42 sedia guna, 52 dengan `spandrel_extra_arches` — ESRGAN/RRDBNet, SRVGGCompact, SPAN, OmniSR, SAFMN, HAT, DAT, SwinIR, Swin2SR, SRFormer, RGT, DRCT, ATD, RealCUGAN (2x/2x_fast/3x/4x), PLKSR/RealPLKSR, RestoreFormer, RetinexFormer, SCUNet, GRL, DITN, SeemoRe, MoSR, MoESR, DCTLSA, dan banyak lagi |
| **Fallback `archs2/`** (ditulis tangan, digunakan hanya bila Spandrel tak kenal checkpoint) | RRDBNet, SRVGGCompact, RealCUGAN 2x/3x/4x, CARN (MIT, ECCV 2018), MSRN (MIT, ECCV 2018), EDSR dan MDSR (MIT, CVPRW 2017), SRCNN, FSRCNN, ESPCN (Apache-2.0), VDSR, RDN, DDBPN (MIT), LapSRN (Apache-2.0), DRRN, ECBSR, SRFBN, RFDN, IMDN, WDSR, DRLN (MIT), MetaSR (Apache-2.0) |

`python inference_realesrgan.py --list_archs` akan cetak senarai penuh yang sentiasa terkini, terus dari registri yang terpasang.

Seni bina di bawah lesen restriktif/bukan komersial ada dalam pakej berasingan `spandrel_extra_arches` — **bukan** dependency lalai, tapi pemuat universal akan guna ia automatik bila dipasang (tiada flag diperlukan). Guna `--no_extra_arches` (atau `use_extra_arches=False`) untuk pastikan seni bina itu tak pernah dimuat, contoh untuk hosting komersial. Lihat nota pelesenan dalam [ATTRIBUTIONS.md](ATTRIBUTIONS.md) sebelum guna melebihi kegunaan peribadi atau bukan komersial.

---

## 🎨 Pameran & paparan perbandingan

Sebelum (kiri) / selepas (kanan), dihasilkan dengan flag `--compare` yang baru:

<p align="center">
  <img src="assets/showcase/furry-art-compare.png" width="48%" alt="Seni furry sebelum/selepas (8x-BoyMeBob-Redux, 4x)">
  <img src="assets/showcase/bw-portrait-compare.png" width="48%" alt="Potret B&W sebelum/selepas (RealESRGAN_x2plus, 2x)">
</p>

Kiri: input seni furry dengan model komuniti [8x-BoyMeBob-Redux](https://openmodeldb.info/models/8x-BoyMeBob-Redux) pada `--outscale 4`. Kanan: potret RGBA B&W (alpha dikomposit atas putih dalam perbandingan) dengan `RealESRGAN_x2plus` rasmi pada `--outscale 2`. Jana semula bila-bila masa dengan `--compare`.

Nak lebih? [Repo-Test.md](Repo-Test.md) tunjuk 6 model perbandingan terbundel × 7 input demo sebagai jadual Sebelum/Selepas bersebelahan, dan paparan penuh setiap model ada dalam [Comparison/](Comparison/README.md).

---

## 📧 Hubungi

Soalan atau isu tentang **HG-ESR-NET**: `farhanzet4@gmail.com` atau `hypergarudatkj@gmail.com`.

Untuk soalan tentang projek Real-ESRGAN asal yang menjadi asas fork ini, sila lihat bahagian penghargaan di bawah.

---

## 🙏 Berdasarkan / Penghargaan

HG-ESR-NET ialah fork **Real-ESRGAN**, dengan laluan inferens/pemuatan modelnya dibina semula sekitar pengesan seni bina universal. Saluran latihan asal, makalah, dan projek upstream dikreditkan sepenuhnya di bawah. Atribusi penuh untuk setiap seni bina dan pustaka yang digunakan ada dalam [ATTRIBUTIONS.md](ATTRIBUTIONS.md) — sila baca sebelum edar semula.

### Real-ESRGAN (projek asal)

> Wang, Xintao, Liangbin Xie, Chao Dong, dan Ying Shan. "Real-ESRGAN:
> Training real-world blind super-resolution with pure synthetic data."
> ICCVW 2021.

[[Makalah](https://arxiv.org/abs/2107.10833)] &emsp; [[Repo asal](https://github.com/xinntao/Real-ESRGAN)]

[Xintao Wang](https://xinntao.github.io/), Liangbin Xie,
[Chao Dong](https://scholar.google.com.hk/citations?user=OSDCB0UAAAAJ),
[Ying Shan](https://scholar.google.com/citations?user=4oXBp9UAAAAJ&hl=en) —
Tencent ARC Lab; Institut Sains Gunaan Shenzhen, Akademi Sains China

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

Hubungi projek asal: `xintao.wang@outlook.com` atau `xintaowang@tencent.com`.

### Kebergantungan teras yang menjadi asas fork ini

| Projek | Peranan |
|---|---|
| [BasicSR](https://github.com/XPixelGroup/BasicSR) (XPixelGroup) | pelaksanaan seni bina rujukan yang menjadi asas fallback `archs2/` |
| [Spandrel](https://github.com/chaiNNer-org/spandrel) (pasukan chaiNNer) | enjin pengesanan dan pemuatan seni bina automatik yang utama |
| [OpenModelDB](https://openmodeldb.info) | utiliti pilihan untuk browse/download/convert checkpoint model |

Lihat [ATTRIBUTIONS.md](ATTRIBUTIONS.md) untuk senarai lengkap seni bina, pengarang, makalah, dan terma lesen.

### Projek berkaitan yang disyorkan

- [GFPGAN](https://github.com/TencentARC/GFPGAN) — pemulihan muka yang praktikal
- [BasicSR](https://github.com/XPixelGroup/BasicSR) — toolbox pemulihan imej/video sumber terbuka
- [Spandrel](https://github.com/chaiNNer-org/spandrel) — pemuatan model SR/pemulihan PyTorch universal
- [OpenModelDB](https://openmodeldb.info) — pangkalan data model komuniti
