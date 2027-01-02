<p align="center">
  <img src="assets/New Project 14 [E30CFCE].png" height=120>
</p>

<div align="center">

# HG-ESR-NET

**Universal Architecture Super-Resolution Inference Engine**

[English](README.md) | [简体中文](README_CN.md) | [Bahasa Indonesia](README_ID.md) | [Bahasa Melayu](README_MY.md) | [日本語](README_JP.md)

[![License](https://img.shields.io/github/license/Hanzet22/HG-ESR-NET.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](#-dependencies-and-installation)
[![Version](https://img.shields.io/badge/version-1.5.7-orange.svg)](VERSION.md)
[![Open issue](https://img.shields.io/github/issues/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)
[![Closed issue](https://img.shields.io/github/issues-closed/Hanzet22/HG-ESR-NET)](https://github.com/Hanzet22/HG-ESR-NET/issues)

</div>

**HG-ESR-NET**は、Real-ESRGANの実績あるupscalingパイプラインをベースに構築された、ユニバーサルなsuper-resolution推論エンジンやで。OpenModelDBやHuggingFaceから入手できる`.pth` / `.safetensors` / `.onnx` / `.ckpt`形式のcheckpoint、あるいは自分で学習させたモデルファイルを指定するだけで、アーキテクチャを自動検出してネットワークを構築し、推論を実行するんや。ESRGAN、SPAN、OmniSR、SwinIR、HAT、DAT、RealCUGANなど、50種類以上のモデルすべてに対して、まったく同じ手順で使えるで。

## 📑 目次

- [🚀 30秒でクイックスタート](#-30秒でクイックスタート)
- [☁️ Google Colabデモ](#-google-colabデモ)
- [✨ HG-ESR-NETが追加する機能](#-hg-esr-netが追加する機能)
- [🔧 依存関係とインストール](#-依存関係とインストール)
- [⚡ クイック推論](#-クイック推論)
- [🏰 対応アーキテクチャ](#-対応アーキテクチャ)
- [🎨 ショーケースと比較レンダリング](#-ショーケースと比較レンダリング)
- [📧 連絡先](#-連絡先)
- [🙏 ベースプロジェクトとクレジット](#-ベースプロジェクトとクレジット)

---

## 🚀 30秒でクイックスタート

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

任意のモデルファイルを使ってフォルダ一括upscale:

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/your_model.pth -o results/
```

あるいは共有リンクから直接実行（自動ダウンロード＋キャッシュ）:

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view" -o results/
```

アーキテクチャとscaleは自動検出されるんで、configファイルの編集もarchコードの追加も不要やで。

---

## ☁️ Google Colabデモ

ローカルのPython環境を構築しなくても、Google Colab上で**HG-ESR-NET**を試せるで。

<p align="center">
  <a href="https://colab.research.google.com/drive/1O6kK9pWSDGZg5NjcoeIG2PMPkQHyI9M5">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="HG-ESR-NETデモをGoogle Colabで開く">
  </a>
</p>

このデモノートブックでは、ホストされたColabランタイム上で推論ワークフローを順を追って実行できるで。自分の入力画像と互換性のあるモデルcheckpointを用意して、セルを順番に実行するだけでupscale結果が生成されるんや。

**クイックノート:**
- 上記のバッジからノートブックを開く。
- setupセルとinferenceセルを順番に実行する。
- プロンプトに従って自分の画像をアップロードし、モデルcheckpointを選択・指定する。
- ランタイムのハードウェアやGPUの利用可否は、Google Colabのセッションによって異なる。

---

## ✨ HG-ESR-NETが追加する機能

| 機能 | できること |
|---|---|
| **Universal model loader** | Hybrid detectionを採用: まず[Spandrel](https://github.com/chaiNNer-org/spandrel)で検出（42のアーキテクチャに対応、`spandrel_extra_arches`導入時は52。raw `state_dict`からhyperparameterを推論）、Spandrelが認識できない場合は手書きの`archs2/`レジストリ（RRDBNet、SRVGGCompact、RealCUGAN 2x/3x/4x、CARN、MSRN、EDSR、MDSR、SRCNN、FSRCNN、ESPCN、VDSR、DRRN、LapSRN、RDN、DDBPN、ECBSR、SRFBN、MetaSR、RFDN、IMDN、WDSR、DRLN）にフォールバック |
| **Any checkpoint, directly** | `--model_path` + オプションの`--arch`ヒント。新しい`nn.Module`をinferenceスクリプトに手動追加する必要なし |
| **Model from a link** | `--model_url` / `--dfl` — Google Drive、HuggingFace、CivitAI、GitHub/GitLab、OneDrive/SharePoint、MediaFireの共有リンクを自動的にdirect download URLに変換し、`weights/from_url/`以下にキャッシュ |
| **4 checkpoint formats** | `.pth` / `.safetensors` / `.onnx` / `.ckpt`を標準対応。ONNXは無理やりPyTorch detectorに通さず、独立した正直なONNXRuntimeパス（`load_onnx_model()`）を経由して実行 |
| **Automatic OOM recovery** | VRAM不足で失敗したtileは、sub-tileサイズを縮小して自動リトライ。バッチ内の画像間で積極的にメモリを解放 |
| **Structured logging** | `--log_level` / `--verbose` — errorのみから、detection score・cache hit・リトライ試行まで全部出力できる |
| **Python 3.10 - 3.14** | `requirements.txt`と`setup.py`を更新。inferenceには`basicsr`が不要（学習時のみ`pip install .[train]`で追加 — 詳細は[Training](docs/Training.md)） |
| **Sanity check script** | `ESR Test/test_universal_loader.py`で環境（torch/spandrel/CUDA）、fallbackレジストリ、実checkpointのdummy forward passを事前検証可能 |
| **Real-ESRGAN options preserved** | fp16/fp32切り替え、tiling、pre-padding、GFPGAN face enhance — すべてそのまま使える |

詳細は**[VERSION.md](VERSION.md)**を参照してな。

---

## 🔧 依存関係とインストール

- Python 3.10、3.11、3.12、3.13、または3.14
- [PyTorch >= 2.2](https://pytorch.org/)（GPU推論にはCUDA build推奨）

```bash
git clone https://github.com/Hanzet22/HG-ESR-NET.git
cd HG-ESR-NET
pip install -r requirements.txt
```

学習用追加パッケージ（fine-tuning時のみ必要。inferenceには不要）:

```bash
pip install .[train]   # basicsr、facexlib、gfpganをインストール
```

初回使用前の動作確認:

```bash
python "ESR Test/test_universal_loader.py"
# パスしたら実際のcheckpointでテスト:
python test_universal_loader.py --model_path weights/your_model.pth
```

---

## ⚡ クイック推論

### 任意のモデル（OpenModelDB / HuggingFace / 自作）

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/your_model.pth -o results/
```

`-i`には画像を入れた任意のフォルダを指定できるで。デフォルトの`inputs/`は、ファイルを置けば自動的に認識される。自動検出が曖昧な場合は手動で強制指定できるで:

```bash
python inference_realesrgan.py -i inputs/ --model_path weights/model.pth --arch rrdbnet --scale 4
python inference_realesrgan.py --list_archs   # fallbackレジストリのarch一覧を表示
```

### リンクからモデルを取得（自動ダウンロード）

```bash
python inference_realesrgan.py -i inputs/ --dfl "https://drive.google.com/file/d/XXXXX/view?usp=sharing" -o results/
```

`--dfl`（*download from link*の短縮形）は`--model_url`のエイリアスやで。共有リンクは以下のサービスにも対応して、自動的にdirect download URLに変換するで:

- **HuggingFace** blobページ → `.../resolve/...`
- **CivitAI** modelページ → API downloadエンドポイント（`?modelVersionId=`対応）
- **GitHub / GitLab** blobページ → raw URL
- **OneDrive / SharePoint / 1drv.ms** 共有リンク → OneDrive shares API
- **MediaFire** ファイルページ → `downloadNNN.mediafire.com`のdirect linkを自動抽出（削除済みやcaptcha対象のファイルは明確なerrorで失敗）

Direct linkそのものもそのまま使えるで。ダウンロードは`weights/from_url/`にキャッシュされるので、同じURLを再実行しても再ダウンロードせずに再利用するで。

### 公式Real-ESRGAN checkpoint（自動ダウンロード）

```bash
python inference_realesrgan.py -n RealESRGAN_x4plus -i inputs --face_enhance
```

<details>
<summary><strong>完全なCLIリファレンス</strong></summary>

```console
Usage: python inference_realesrgan.py -n MODEL_NAME -i infile -o outfile [options]...
   or: python inference_realesrgan.py --model_path PATH -i infile -o outfile [options]...
   or: python inference_realesrgan.py --dfl URL -i infile -o outfile [options]...

  -h                   このヘルプを表示
  -i --input           入力画像またはフォルダ。デフォルト: inputs
  -o --output          出力フォルダ。デフォルト: results
  -n --model_name      公式モデル名（自動ダウンロード）。--model_path/--model_urlが設定されている場合は無視される
  --model_path         任意のローカル .pth/.ckpt/.pt/.safetensors checkpointへのパス
  --model_url --dfl     リンクからモデルをダウンロード（Google Drive、HuggingFace、CivitAI、GitHub/GitLab、OneDrive/SharePoint、MediaFireの共有リンクを自動変換）。--model_path/-nを上書き
  --arch               `archs2/`フォールバック用のオプションのアーキテクチャヒント
  --scale              Upsampling scale。通常はcheckpointから自動検出
  --list_archs         `archs2/`フォールバックのアーキテクチャ名を一覧表示して終了
  -s, --outscale       画像の最終upscaling scale。デフォルト: 4
  --suffix             復元後画像のsuffix。デフォルト: out
  -t, --tile           Tileサイズ。テスト時にtileを使わない場合は0。デフォルト: 0
  --face_enhance       GFPGANを使用して顔をenhanceするか。デフォルト: False
  --fp32               推論中にfp32精度を使用。デフォルト: fp16（half precision）
  --ext                画像拡張子。オプション: auto | jpg | png。デフォルト: auto
  --log_level          ログ詳細度: debug | info | warning | error。デフォルト: info
  --verbose            `--log_level debug`のショートカット
```

</details>

結果は`results/`フォルダに書き出されるで。VRAM不足で失敗したtileは、画像全体の処理を失敗させるんじゃなくて自動的に縮小サイズでリトライする — 詳細は[VERSION.md](VERSION.md)を確認してな。

### Replicate / cog

`cog.yaml`と`cog_predict.py`を使うと、[Replicate](https://replicate.com)上で**HG-ESR-NET**を同じuniversal loader経由で実行できる（Python 3.11、spandrel、basicsr/gfpganなし）。`model`入力に任意のdirect checkpoint URLを指定するだけで、アーキテクチャとscaleは自動検出されるで。自分のコピーは`cog push r8.im/<your-user>/hg-esr-net`でデプロイできるで。

---

## 🏰 対応アーキテクチャ

| ソース | アーキテクチャ |
|---|---|
| **Spandrel**（自動、config不要） | 標準で42種類、`spandrel_extra_arches`導入時は52種類 — ESRGAN/RRDBNet、SRVGGCompact、SPAN、OmniSR、SAFMN、HAT、DAT、SwinIR、Swin2SR、SRFormer、RGT、DRCT、ATD、RealCUGAN（2x/2x_fast/3x/4x）、PLKSR/RealPLKSR、RestoreFormer、RetinexFormer、SCUNet、GRL、DITN、SeemoRe、MoSR、MoESR、DCTLSAなど |
| **`archs2/`フォールバック**（手書き。Spandrelが認識しないcheckpointのみ使用） | RRDBNet、SRVGGCompact、RealCUGAN 2x/3x/4x、CARN（MIT、ECCV 2018）、MSRN（MIT、ECCV 2018）、EDSRおよびMDSR（MIT、CVPRW 2017）、SRCNN、FSRCNN、ESPCN（Apache-2.0）、VDSR、RDN、DDBPN（MIT）、LapSRN（Apache-2.0）、DRRN、ECBSR、SRFBN、RFDN、IMDN、WDSR、DRLN（MIT）、MetaSR（Apache-2.0） |

`python inference_realesrgan.py --list_archs`を実行すれば、インストール済みレジストリから常に最新の完全な一覧が表示されるで。

制限付き/非商用ライセンスのアーキテクチャは、別パッケージ`spandrel_extra_arches`に分離されている — デフォルトの依存関係には含まれへんけど、universal loaderはインストールされていれば自動的に利用する（フラグ不要）。`--no_extra_arches`（または`use_extra_arches=False`）を渡せば、これらのアーキテクチャが絶対にロードされないことを保証できるで。商用ホスティングなどで使う場合は、[ATTRIBUTIONS.md](ATTRIBUTIONS.md)のライセンス注記を必ず確認してな。個人利用・非商用以外での使用には注意が必要やで。

---

## 🎨 ショーケースと比較レンダリング

左: before / 右: after。新しい`--compare`フラグで生成:

<p align="center">
  <img src="assets/showcase/furry-art-compare.png" width="48%" alt="Furry art before/after (8x-BoyMeBob-Redux, 4x)">
  <img src="assets/showcase/bw-portrait-compare.png" width="48%" alt="B&W portrait before/after (RealESRGAN_x2plus, 2x)">
</p>

左: コミュニティモデル[8x-BoyMeBob-Redux](https://openmodeldb.info/models/8x-BoyMeBob-Redux)を`--outscale 4`で処理したfurry-art入力。右: 公式`RealESRGAN_x2plus`を`--outscale 2`で処理した白黒RGBAポートレート（比較表示では白色上にalpha合成）。`--compare`でいつでも再生成可能やで。

もっと見たい？**[Repo-Test.md](Repo-Test.md)**には、6種類のバンドル比較モデル × 7種類のデモ入力を並べたBefore/Afterテーブルを掲載してるで。各モデルのフルレンダリングは[Comparison/](Comparison/README.md)に置いてあるから、確認してな。

---

## 📧 連絡先

**HG-ESR-NET**に関する質問やissue: `farhanzet4@gmail.com` または `hypergarudatkj@gmail.com`

このforkのベースとなったオリジナルReal-ESRGANプロジェクトに関する質問は、下記のクレジットセクションを参照してな。

---

## 🙏 ベースプロジェクトとクレジット

HG-ESR-NETは**Real-ESRGAN**のforkで、inference/model-loadingパスをuniversal architecture detectorを中心に再構築したもんや。オリジナルの学習パイプライン、論文、およびupstreamプロジェクトについては以下に完全なクレジットを記載するで。使用しているすべてのアーキテクチャとライブラリの完全な帰属情報は[ATTRIBUTIONS.md](ATTRIBUTIONS.md)に記載されている — 再配布前に必ず読んでな。

### Real-ESRGAN（オリジナルプロジェクト）

> Wang, Xintao, Liangbin Xie, Chao Dong, and Ying Shan. "Real-ESRGAN:
> Training real-world blind super-resolution with pure synthetic data."
> ICCVW 2021.

[[Paper](https://arxiv.org/abs/2107.10833)] &emsp; [[Original repo](https://github.com/xinntao/Real-ESRGAN)]

[Xintao Wang](https://xinntao.github.io/), Liangbin Xie,
[Chao Dong](https://scholar.google.com.hk/citations?user=OSDCB0UAAAAJ),
[Ying Shan](https://scholar.google.com/citations?user=4oXBp9UAAAAJ&hl=en) -
Tencent ARC Lab; Shenzhen Institutes of Advanced Technology, Chinese Academy of Sciences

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

オリジナルプロジェクトの連絡先: `xintao.wang@outlook.com` または `xintaowang@tencent.com`

### このforkが依存するコアライブラリ

| プロジェクト | 役割 |
|---|---|
| **[BasicSR](https://github.com/XPixelGroup/BasicSR)** (XPixelGroup) | `archs2/`フォールバックのベースとなっているreference architecture実装 |
| **[Spandrel](https://github.com/chaiNNer-org/spandrel)** (chaiNNer team) | 主要なアーキテクチャ自動検出・ローディングエンジン |
| **[OpenModelDB](https://openmodeldb.info)** | checkpointの閲覧・ダウンロード・変換用オプションユーティリティ |

完全なアーキテクチャ、著者、論文、ライセンス条項の一覧は**[ATTRIBUTIONS.md](ATTRIBUTIONS.md)**を参照してな。

### 推奨関連プロジェクト

- [GFPGAN](https://github.com/TencentARC/GFPGAN) - 実用的なface restoration
- [BasicSR](https://github.com/XPixelGroup/BasicSR) - オープンソースの画像・動画restorationツールボックス
- [Spandrel](https://github.com/chaiNNer-org/spandrel) - ユニバーサルPyTorch SR/restorationモデルローダー
- [OpenModelDB](https://openmodeldb.info) - コミュニティモデルデータベース
