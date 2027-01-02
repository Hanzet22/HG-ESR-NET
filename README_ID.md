<meta name="google-site-verification" content="8aqOp2TrB2EV2dHv2o4NywAKiPa4-DwUBgMTEMyxzcU" />
<p align="center">
  <img src="assets/New Project 14 [E30CFCE].png" height=120>
</p>

<div align="center">

# HG-ESR-NET

**Mesin Inferensi Super-Resolution dengan Dukungan Arsitektur Universal**

[English](README.md) | [简体中文](README_CN.md) | [Bahasa Indonesia](README_ID.md) | [Bahasa Melayu](README_MY.md) | [日本語](README_JP.md)

[![License](https://img.shields.io/github/license/Hanzet22/HG-ESR-NET.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](#-dependensi-dan-instalasi)
[![Version](https://img.shields.io/badge/version-1.6.5-orange.svg)](VERSION.md)
[![Version](https://img.shields.io/badge/version-1.6.5-orange.svg)](VERSION.md)
[![Open issue](https://img.shields.io/github/issues/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)
[![Closed issue](https://img.shields.io/github/issues-closed/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)

</div>

**HG-ESR-NET** adalah mesin inferensi super-resolution universal, dibangun di
atas pipeline upscaling Real-ESRGAN yang sudah terbukti. Arahkan ke checkpoint
`.pth` / `.safetensors` / `.onnx` / `.ckpt` apapun dari OpenModelDB,
HuggingFace, atau hasil training sendiri - engine ini mendeteksi arsitekturnya,
membangun network-nya, lalu menjalankan inferensi. Caranya sama persis untuk
ESRGAN, SPAN, OmniSR, SwinIR, HAT, DAT, RealCUGAN, dan 50+ arsitektur lain.

## 📑 Daftar Isi

- [🚀 Quickstart 30 detik](#-quickstart-30-detik)
- [☁️ Demo Google Colab](#-demo-google-colab)
- [✨ Yang Ditambahkan HG-ESR-NET](#-yang-ditambahkan-hg-esr-net)
- [🔧 Dependensi dan Instalasi](#-dependensi-dan-instalasi)
- [⚡ Quick Inference](#-quick-inference)
- [🏰 Arsitektur yang Didukung](#-arsitektur-yang-didukung)
- [🎨 Showcase & hasil render perbandingan](#-showcase--hasil-render-perbandingan)
- [📧 Kontak](#-kontak)
- [🙏 Berdasarkan / Kredit](#-berdasarkan--kredit)

---

## 🚀 Quickstart 30 detik

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

Upscale folder dengan file model apapun:

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/model_kamu.pth -o results/
```

Atau langsung dari share link (auto-download + cache):

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view" -o results/
```

Arsitektur dan scale terdeteksi otomatis - tanpa config, tanpa kode arch.

---

## ☁️ Demo Google Colab

Coba **HG-ESR-NET** langsung di Google Colab tanpa perlu menyiapkan environment Python lokal.

<p align="center">
  <a href="https://colab.research.google.com/gist/Hanzet22/c4af212bbde74136d554ca8917a448ba/hg-esr-net-demo.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Buka Demo HG-ESR-NET di Google Colab">
  </a>
</p>

Notebook demo memandu alur inference di runtime Colab. Gunakan gambar input milikmu sendiri dan checkpoint model yang kompatibel, lalu jalankan cell secara berurutan untuk menghasilkan gambar yang telah di-upscale.

**Catatan singkat:**
- Buka notebook melalui badge di atas.
- Jalankan cell setup dan inference secara berurutan.
- Upload gambar sendiri dan pilih atau masukkan checkpoint model sesuai petunjuk.
- Ketersediaan GPU dan hardware runtime bergantung pada sesi Google Colab yang kamu dapatkan.

---

## ✨ Yang Ditambahkan HG-ESR-NET

| Fitur | Yang kamu dapat |
|---|---|
| **Universal model loader** | Deteksi hybrid: [Spandrel](https://github.com/chaiNNer-org/spandrel) dulu (42 arsitektur, 52 dengan `spandrel_extra_arches`, hyperparameter disimpulkan langsung dari state_dict mentah), lalu fallback ke registry `archs2/` tulisan tangan (RRDBNet, SRVGGCompact, RealCUGAN 2x/3x/4x, CARN, MSRN, EDSR, MDSR, SRCNN, FSRCNN, ESPCN, VDSR, DRRN, LapSRN, RDN, DDBPN, ECBSR, SRFBN, MetaSR, RFDN, IMDN, WDSR, DRLN) untuk checkpoint yang tidak dikenali Spandrel |
| **Checkpoint apapun, langsung** | `--model_path` + hint `--arch` opsional - tidak perlu lagi mengedit script inference tiap kali mau coba model baru dari OpenModelDB |
| **Model dari link** | `--model_url` / `--dfl` - link share Google Drive, HuggingFace, CivitAI, GitHub/GitLab, OneDrive/SharePoint, dan MediaFire otomatis dikonversi jadi direct download, di-cache di `weights/from_url/` |
| **4 format checkpoint** | `.pth` / `.safetensors` / `.onnx` / `.ckpt` langsung didukung; ONNX berjalan lewat jalur ONNXRuntime terpisah yang jujur (`load_onnx_model()`), bukan dipaksa lewat detektor PyTorch |
| **Pemulihan OOM otomatis** | Tile yang kehabisan VRAM dicoba ulang otomatis dengan ukuran sub-tile lebih kecil, bukan crash; memory dibersihkan proaktif di antara gambar dalam batch |
| **Logging terstruktur** | `--log_level` / `--verbose` - dari cuma-error sampai setiap skor deteksi, cache hit, dan percobaan retry |
| **Python 3.10 - 3.14** | `requirements.txt` + `setup.py` diperbarui; `basicsr` bukan lagi dependency wajib untuk inference (extra opsional `pip install .[train]` - lihat [Training](docs/Training.md)) |
| **Script sanity check** | `ESR Test/test_universal_loader.py` memverifikasi environment (torch/spandrel/CUDA), fallback registry, dan bisa forward-pass dummy checkpoint asli sebelum kamu percaya penuh |
| **Opsi asli Real-ESRGAN dipertahankan** | Toggle fp16/fp32, tiling, pre-padding, GFPGAN face enhance - semua seperti semula |

Lihat **[VERSION.md](VERSION.md)** untuk riwayat versi lengkap.

---

## 🔧 Dependensi dan Instalasi

- Python 3.10, 3.11, 3.12, 3.13, atau 3.14
- [PyTorch >= 2.2](https://pytorch.org/) (disarankan versi CUDA untuk inferensi GPU)

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

Extras untuk training (hanya diperlukan kalau mau fine-tuning, bukan untuk inferensi):

```bash
pip install .[train]   # menarik basicsr, facexlib, gfpgan
```

Sanity check sebelum pemakaian pertama:

```bash
python "ESR Test/test_universal_loader.py"
# setelah lolos, coba arahkan ke checkpoint asli:
python test_universal_loader.py --model_path weights/model_kamu.pth
```

---

## ⚡ Quick Inference

### Model apapun (OpenModelDB / HuggingFace / hasil training sendiri)

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/model_kamu.pth -o results/
```

Arahkan `-i` ke folder sembarang berisi gambarmu sendiri - folder `inputs/`
bawaan otomatis terbentuk lagi saat kamu menambahkan file di sana. Kalau
deteksi otomatisnya ambigu, paksa manual:

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/model.pth --arch rrdbnet --scale 4
python inference_realesrgan.py --list_archs   # daftar arsitektur fallback registry
```

### Model dari link (auto-download)

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view?usp=sharing" -o results/
```

`--dfl` (singkatan *download from link*) adalah alias pendek dari
`--model_url`. Link share otomatis dikonversi jadi direct-download link -
tidak cuma Google Drive, tapi juga:

- **HuggingFace** halaman blob -> `.../resolve/...`
- **CivitAI** halaman model -> endpoint download API (menghormati `?modelVersionId=`)
- **GitHub / GitLab** halaman blob -> raw URL
- **OneDrive / SharePoint / 1drv.ms** link share -> OneDrive shares API
- **MediaFire** halaman file -> direct link `downloadNNN.mediafire.com`
  diekstrak otomatis (file terhapus/kaptcha gagal dengan pesan yang jelas)

Link langsung bisa dipakai tanpa konversi. File terdownload di-cache di
`weights/from_url/`, jadi menjalankan ulang dengan URL yang sama langsung
pakai cache tanpa download ulang.

### Checkpoint resmi Real-ESRGAN (auto-download)

```bash
python inference_realesrgan.py -n RealESRGAN_x4plus -i inputs --face_enhance
```

<details>
<summary><strong>Referensi CLI lengkap</strong></summary>

```console
Cara pakai: python inference_realesrgan.py -n NAMA_MODEL -i infile -o outfile [opsi]...
       atau: python inference_realesrgan.py --model_path PATH -i infile -o outfile [opsi]...
       atau: python inference_realesrgan.py --dfl URL -i infile -o outfile [opsi]...

  -h                   tampilkan bantuan ini
  -i --input           Gambar atau folder input. Default: inputs
  -o --output          Folder output. Default: results
  -n --model_name      Nama model resmi (auto-download). Diabaikan kalau --model_path/--model_url diset.
  --model_path         Path ke checkpoint lokal .pth/.ckpt/.pt/.safetensors apapun.
  --model_url --dfl     Download model dari link (link share Google Drive, HuggingFace, CivitAI, GitHub/GitLab, OneDrive/SharePoint, MediaFire otomatis dikonversi). Prioritas di atas --model_path/-n.
  --arch               Hint arsitektur opsional untuk fallback archs2/.
  --scale              Scale upsampling. Biasanya terdeteksi otomatis dari checkpoint.
  --list_archs         Tampilkan nama arsitektur fallback archs2/ lalu keluar.
  -s, --outscale       Scale upsampling akhir gambar. Default: 4
  --suffix             Suffix nama file gambar hasil. Default: out
  -t, --tile           Ukuran tile, 0 berarti tanpa tiling. Default: 0
  --face_enhance       Pakai GFPGAN untuk enhance wajah. Default: False
  --fp32               Pakai presisi fp32 saat inferensi. Default: fp16 (half precision).
  --ext                Ekstensi gambar. Opsi: auto | jpg | png. Default: auto
  --log_level          Level detail log: debug | info | warning | error. Default: info.
  --verbose            Shortcut untuk --log_level debug.
  --cooperative        OPT-IN: setiap tile dieksekusi lewat mesin kooperatif JIT/AOT
                       (checkpoint torch, hanya fp32). Tile jalan JIT saat artefak warm
                       dan shape cocok, selain itu AOT, selain itu eager, dengan paritas
                       bersampel; padding, tiling, dan OOM retry tak berubah, semua keputusan
                       dilaporkan. Default: eager.
  --cooperative_parity_sample N
                       Dengan --cooperative: verifikasi setiap tile ke-N terhadap eager
                       shadow forward (1 = setiap tile). Default: 1
```

</details>

Hasil disimpan ke folder `results/`. Tile yang kehabisan VRAM otomatis
dicoba ulang dengan ukuran lebih kecil, bukan menggagalkan seluruh gambar -
detail lengkap lihat [VERSION.md](VERSION.md).

### Replicate / cog

`cog.yaml` dan `cog_predict.py` menjalankan **HG-ESR-NET** di
[Replicate](https://replicate.com) lewat universal loader yang sama (Python
3.11, spandrel, tanpa basicsr/gfpgan). Arahkan input `model` ke URL checkpoint
langsung - arsitektur dan scale terdeteksi otomatis. Push salinanmu sendiri
dengan `cog push r8.im/<user-kamu>/hg-esr-net`.

---

## 🏰 Arsitektur yang Didukung

| Sumber | Arsitektur |
|---|---|
| **Spandrel** (otomatis, tanpa config) | 42 secara bawaan, 52 dengan `spandrel_extra_arches` - ESRGAN/RRDBNet, SRVGGCompact, SPAN, OmniSR, SAFMN, HAT, DAT, SwinIR, Swin2SR, SRFormer, RGT, DRCT, ATD, RealCUGAN (2x/2x_fast/3x/4x), PLKSR/RealPLKSR, RestoreFormer, RetinexFormer, SCUNet, GRL, DITN, SeemoRe, MoSR, MoESR, DCTLSA, dan lainnya |
| **Fallback `archs2/`** (tulisan tangan, dipakai hanya jika Spandrel tidak mengenali checkpoint) | RRDBNet, SRVGGCompact, RealCUGAN 2x/3x/4x, CARN (MIT, ECCV 2018), MSRN (MIT, ECCV 2018), EDSR dan MDSR (MIT, CVPRW 2017), SRCNN, FSRCNN, ESPCN (Apache-2.0), VDSR, RDN, DDBPN (MIT), LapSRN (Apache-2.0), DRRN, ECBSR, SRFBN, RFDN, IMDN, WDSR, DRLN (MIT), MetaSR (Apache-2.0) |

`python inference_realesrgan.py --list_archs` mencetak daftar lengkap
terkini langsung dari registry yang terpasang.

Arsitektur berlisensi restriktif/non-komersial ada di package terpisah
`spandrel_extra_arches` - **bukan** dependency bawaan, tapi universal loader
memakainya otomatis begitu package itu terpasang (tanpa flag). Pakai
`--no_extra_arches` (atau `use_extra_arches=False`) untuk menjamin arsitektur
itu tidak pernah aktif, misalnya untuk hosting komersial. Baca catatan
lisensi di [ATTRIBUTIONS.md](ATTRIBUTIONS.md) sebelum memakainya di luar
keperluan pribadi atau non-komersial.

---

## 🎨 Showcase & hasil render perbandingan

Sebelum (kiri) / sesudah (kanan), dibuat dengan flag `--compare`:

<p align="center">
  <img src="assets/showcase/furry-art-compare.png" width="48%" alt="Furry art sebelum/sesudah (8x-BoyMeBob-Redux, 4x)">
  <img src="assets/showcase/bw-portrait-compare.png" width="48%" alt="Potret B&W sebelum/sesudah (RealESRGAN_x2plus, 2x)">
</p>

Kiri: input furry art dengan model komunitas
[8x-BoyMeBob-Redux](https://openmodeldb.info/models/8x-BoyMeBob-Redux) pada
`--outscale 4`. Kanan: potret B&W RGBA (alpha dicomposite di atas putih pada
gambar perbandingan) dengan `RealESRGAN_x2plus` resmi pada `--outscale 2`.
Regenerasi kapan saja dengan `--compare`.

Mau lebih banyak? **[Repo-Test.md](Repo-Test.md)** menampilkan 6 model
perbandingan bawaan x 7 input demo sebagai tabel Before/After berdampingan,
dan render lengkap tiap model ada di
[Comparison/](Comparison/README.md).

---

## 📧 Kontak

Pertanyaan atau issue soal **HG-ESR-NET**: `farhanzet4@gmail.com` atau
`hypergarudatkj@gmail.com`.

Untuk pertanyaan soal proyek asli Real-ESRGAN yang jadi basis fork ini,
lihat bagian kredit di bawah.

---

## 🙏 Berdasarkan / Kredit

HG-ESR-NET adalah fork dari **Real-ESRGAN**, dengan jalur
inference/model-loading yang dibangun ulang di sekitar detektor arsitektur
universal. Pipeline training asli, paper, dan proyek upstream-nya
sepenuhnya dikreditkan di bawah ini. Atribusi lengkap untuk setiap
arsitektur dan library yang dipakai ada di [ATTRIBUTIONS.md](ATTRIBUTIONS.md)
- baca dulu sebelum mendistribusikan ulang proyek ini.

### Real-ESRGAN (proyek asli)

> Wang, Xintao, Liangbin Xie, Chao Dong, and Ying Shan. "Real-ESRGAN:
> Training real-world blind super-resolution with pure synthetic data."
> ICCVW 2021.

[[Paper](https://arxiv.org/abs/2107.10833)] &emsp; [[Repo Asli](https://github.com/xinntao/Real-ESRGAN)]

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

Kontak proyek asli: `xintao.wang@outlook.com` atau `xintaowang@tencent.com`.

### Dependency inti yang jadi dasar proyek ini

| Proyek | Peran |
|---|---|
| **[BasicSR](https://github.com/XPixelGroup/BasicSR)** (XPixelGroup) | implementasi arsitektur referensi yang jadi dasar fallback `archs2/` |
| **[Spandrel](https://github.com/chaiNNer-org/spandrel)** (tim chaiNNer) | engine deteksi dan pemuatan arsitektur otomatis utama |
| **[OpenModelDB](https://openmodeldb.info)** | utility opsional untuk browsing/download/convert file checkpoint model |

Lihat **[ATTRIBUTIONS.md](ATTRIBUTIONS.md)** untuk daftar lengkap
arsitektur, author, paper, dan ketentuan lisensi.

### Proyek terkait yang direkomendasikan

- [GFPGAN](https://github.com/TencentARC/GFPGAN) - restorasi wajah praktis
- [BasicSR](https://github.com/XPixelGroup/BasicSR) - toolbox restorasi gambar/video open-source
- [Spandrel](https://github.com/chaiNNer-org/spandrel) - pemuatan model SR/restorasi PyTorch universal
- [OpenModelDB](https://openmodeldb.info) - database model komunitas
