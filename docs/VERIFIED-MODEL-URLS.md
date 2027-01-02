# Verified Model URLs for `--dfl` Batch Inference

This list collects direct-download URLs that were tested for use with the repo's
`--dfl` / `--model_url` flag, e.g. the Colab batch command:

```
python inference_realesrgan.py -i <input_dir> -o <drive_dir> -t 256 -s 4 --fp32 --dfl <MODEL_URL>
```

`--dfl` downloads the checkpoint into a local cache (`weights/from_url/`) and feeds it to the
universal loader, which detects the format from the file's magic bytes (`.pth` / `.ckpt` /
`.safetensors` / `.onnx`) and the architecture via spandrel. The following host shapes are
supported directly: GitHub release assets and blob pages, HuggingFace `resolve/` and `blob/`
links, Google Drive `file/d/<ID>/view` links, MediaFire share pages (the direct
`downloadNNN.mediafire.com` link is scraped from the page), CivitAI model pages, OneDrive/
SharePoint share links, and any already-direct URL. Mega.nz and Icedrive share links are NOT
fetchable by `--dfl` (JS-only pages) - see the NMKD notes below.

## Model table

| Model | Verified URL | Format | Arch | Scale | License / Source note |
|---|---|---|---|---|---|
| 2x-Ani4VK-v2-Compact | `https://github.com/Sirosky/Upscale-Hub/releases/download/Ani4K-v2/2x_Ani4Kv2_G6i2_Compact_107500.pth` | .pth | Compact (ESRGAN) | 2x | CC-BY-NC-4.0, Sirosky/Upscale-Hub release `Ani4K-v2`. ONNX variant (`2x_Ani4Kv2_G6i2_Compact_107500_fp32.onnx`, same release) also works via the ONNXRuntime path. |
| 2x-GameUpV2-TSCUNet-Small | EXCLUDED - no image-pipeline URL | - | TSCUNet (video) | 2x | Video-only: the ONNX takes 15 input channels (5 stacked frames), the .pth cannot run in this image pipeline. Use the standalone tool instead: https://github.com/Kim2091/SCUNet |
| 4x-PBRify-UpscalerV4 | `https://github.com/Kim2091/Kim2091-Models/releases/download/4x-PBRify_UpscalerV4/4x-PBRify_UpscalerV4.pth` | .pth | DAT2 | 4x | Kim2091/Kim2091-Models release `4x-PBRify_UpscalerV4`. Asset name uses UNDERSCORES; the hyphen variant of the URL 404s. |
| 4x-UltraSharpV2 | `https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2.pth` | .pth | DAT2 | 4x | CC-BY-NC-SA-4.0, Kim2091. Kim2091's GitHub release `4x-UltraSharpV2` has NO assets (Ko-fi distribution); the weights live on HuggingFace. Safetensors twin: `https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2.safetensors` (139,792,588 bytes, sha256 `2b5db674...971a7`). ONNX also present (`4x-UltraSharpV2_fp32_op17.onnx`). |
| 1x-Archiver-AntiLines | `https://github.com/Loganavter/Archivist-Project-Denoiser/releases/download/v1.0/1x-Archivist_AntiLines.pth` | .pth | ESRGAN 48nf16nb | 1x | MIT, loganavter ("Archivist Project", OMD: "Archiver AntiLines"). |
| 1x-Archiver-Rough | `https://github.com/Loganavter/Archivist-Project-Denoiser/releases/download/v1.0/1x-Archivist_Rough.pth` | .pth | ESRGAN 48nf16nb | 1x | MIT, loganavter (same release `v1.0` as AntiLines). |
| 1x-WhereOnEarthDeintFixL | `https://www.mediafire.com/file/fu34uqhhk1xuohq/WoEiCS_Deint_Fix_1_1_0.pth/file` | .pth (via MediaFire share page) | OmniSR | 1x | MIT, pokepress ("Where On Earth - Deinterlace Fix - Large"; the Small/2x variants use different files). `--dfl` resolves this MediaFire share page to the direct `downloadNNN.mediafire.com` link automatically. |
| 2x-LiveActionV1-SPAN | `https://raw.githubusercontent.com/jcj83429/upscaling/f73a3a02874360ec6ced18f8bdd8e43b5d7bba57/2xLiveActionV1_SPAN/2xLiveActionV1_SPAN_490000.pth` | .pth | SPAN 48nf | 2x | CC-BY-NC-SA-4.0, jcj83429. URL is pinned to a commit SHA. ONNX alternative: `https://github.com/jcj83429/upscaling/raw/f73a3a02874360ec6ced18f8bdd8e43b5d7bba57/2xLiveActionV1_SPAN/2xLiveActionV1_SPAN_490000.onnx` |
| 2x-VHS2HD | `https://github.com/starinspace/StarinspaceUpscale/releases/download/Models/2xVHS2HD-RealPLKSR.pth` | .pth | RealPLKSR | 2x | CC-BY-SA-4.0, asterixcool (StarinspaceUpscale, release tag `Models`, OMD: "VHS2HD" - VHS restoration: haloing/ghosting/noise). |
| 1x-NMKD-h264Texturize | `https://huggingface.co/utnah/esrgan/resolve/main/1x_NMKD-h264Texturize_500k.pth` | .pth | ESRGAN 64nf23nb | 1x | WTFPL, NMKD. Community HF mirror (also in `Kuvshin/kuvshin8` and `art0123/Models_collection`); the `_500k` checkpoint differs slightly from OpenModelDB's documented 325k-iteration file (see NMKD note below). |
| 4x-NMKD-Superscale | `https://huggingface.co/gemasai/4x_NMKD-Superscale-SP_178000_G/resolve/main/4x_NMKD-Superscale-SP_178000_G.pth` | .pth | ESRGAN 64nf23nb | 4x | WTFPL, NMKD. Community HF mirror of the classic `4x_NMKD-Superscale-SP_178000_G` weights; size 66,958,607 bytes exactly matches OpenModelDB's 63.9 MB Icedrive file for this model (see NMKD note below). |
| 1x-SuperScale-RPLKSR-S | `https://github.com/Kim2091/Kim2091-Models/releases/download/1x-SuperScale/1x-SuperScale_RPLKSR_S.safetensors` | .safetensors | RealPLKSR (S) | 1x | CC-BY-NC-SA-4.0, Kim2091 (release tag `1x-SuperScale`). Note: `philibaltzer/SuperScale` does not exist (404) - the SuperScale models are distributed from Kim2091-Models. SPAN and `Alt_RPLKSR_S` variants are in the same release. |
| 4x-pix-span-pretrain | `https://github.com/Phhofm/models/releases/download/4xSPAN_pretrains/4xpix_span_pretrain.pth` | .pth | SPAN | 4x | CC-BY-4.0, Philip Hofmann (Phhofm/models, release tag `4xSPAN_pretrains`; pretrain checkpoint, subject: realistic + anime). |
| 4x-Nomos2-realplksr-dysample | `https://github.com/Phhofm/models/releases/download/4xNomos2_realplksr_dysample/4xNomos2_realplksr_dysample.pth` | .pth | RealPLKSR (dySample upsample) | 4x | CC-BY-4.0, Philip Hofmann (release tag `4xNomos2_realplksr_dysample`; ONNX variant `4xNomos2_realplksr_dysample_256_fp32_fullyoptimized.onnx` in the same release). |
| 4x-Nomos2-hq-mosr | `https://github.com/Phhofm/models/releases/download/4xNomos2_hq_mosr/4xNomos2_hq_mosr.pth` | .pth | MoSR | 4x | CC-BY-4.0, Philip Hofmann (release tag `4xNomos2_hq_mosr`; photography restoration, ONNX variant `4xNomos2_hq_mosr_fp32.onnx` in the same release). |

## NMKD models - manual fallback

NMKD distributes his models from his own hosting (Icedrive / Google Drive via
[nmkd.de](https://nmkd.de/?esr)), and OpenModelDB points at those Icedrive share pages. Icedrive
share links are JavaScript-only and cannot be fetched by `--dfl`, so the table above uses
HuggingFace community mirrors (existence and exact file sizes confirmed via the HF API).
If you specifically want NMKD's original files, download them manually in a browser, then run
with a local path instead of a URL:

- 1x-NMKD-h264Texturize: Icedrive link on
  https://openmodeldb.info/models/1x-NMKD-h264Texturize (OMD-documented checkpoint: 66,662,414 bytes, 325k iterations; the HF mirror above is the 500k checkpoint - same model family, slightly different weights).
- 4x-NMKD-Superscale: Icedrive link on https://openmodeldb.info/models/4x-NMKD-Superscale
  (66,958,607 bytes - byte-identical in size to the mirrored `SP_178000_G` file above).

```
python inference_realesrgan.py -i <dir> -o <drive_dir> -t 256 -s 4 --fp32 --model_path /path/to/manual_download.pth
```

## How this list was verified

Date: 2026-12-31.

- GitHub release assets and raw.githubusercontent links were checked with
  `curl -sIL <url> | grep -E "HTTP|content-length|location"` and only accepted when the
  redirect chain ended in HTTP 200. Evidence (HTTP/2 302 -> 200, content-length in bytes):
  - 1x-Archivist_AntiLines.pth -> 200, 1,360,537
  - 1x-Archivist_Rough.pth -> 200, 1,360,537
  - 1x-SuperScale_RPLKSR_S.safetensors -> 200, 9,395,932
  - 2xVHS2HD-RealPLKSR.pth -> 200, 29,580,290
  - 2xLiveActionV1_SPAN_490000.pth (raw, commit-pinned) -> 200, 8,947,821
  - 4xpix_span_pretrain.pth -> 200, 9,016,540
  - 4xNomos2_realplksr_dysample.pth -> 200, 29,715,988
  - 4xNomos2_hq_mosr.pth -> 200, 17,213,494
- The MediaFire link for `WoEiCS_Deint_Fix_1_1_0.pth` was verified the same way the loader
  consumes it: the share page returns HTTP 200 and embeds a `download2283.mediafire.com`
  direct link, which is exactly the pattern `realesrgan/model_url.py` extracts.
- HuggingFace requests from the verification sandbox were rate-limited at the edge
  (HTTP 429 from CloudFront), so HF URLs could not be HEAD-checked to 200 from there.
  They were instead verified via the HuggingFace API file listing (fetched from a different
  egress), which confirms the exact filenames and byte sizes; HF-recorded sizes/sha256 were
  cross-checked against OpenModelDB metadata (UltraSharpV2 safetensors: 139,792,588 bytes;
  NMKD Superscale mirror: 66,958,607 bytes, matching OMD's 63.9 MB entry).
- Architecture, scale, license, and author fields were taken from the OpenModelDB model
  metadata embedded in each model page (`https://openmodeldb.info/models/<slug>`), except
  UltraSharpV2's DAT2 architecture, which comes from Kim2091's HF model card.

## ONNX notes

ONNX model URLs (e.g. the `_fp32.onnx` assets in the Sirosky/Phhofm releases or
`4x-UltraSharpV2_fp32_op17.onnx`) also work through this repo's ONNXRuntime path - the loader
detects the ONNX protobuf format by magic bytes and runs the graph directly (requires
`pip install onnxruntime` / `onnxruntime-gpu`). PyTorch `.pth` / `.safetensors` files are still
preferred: spandrel detects the architecture instantly, fp16 execution is supported, and there
is no dependence on the exported opset or fixed input sizing. The known exception in this batch
is 2x-GameUpV2-TSCUNet-Small, whose video-only 15-channel input excludes it from image batches
entirely.


## Neural VFI weights (for `--vfi_engine rife|film`)

The neural frame-interpolation engines consume RIFE/FILM ONNX exports supplied by the user
(`--vfi_model PATH_OR_URL`; URLs download+cache like `--model_url`). The repo ships NO weights.
Both entries below were probed and graph-parsed on 2027-01-01:

| Engine | Verified URL | Format | Size | License | Notes |
|---|---|---|---|---|---|
| RIFE (v4.17-lite) | `https://huggingface.co/archgod94/tellcue-models/resolve/main/rife-v4.17-lite.onnx` | .onnx | 10,587,467 B | MIT (per the HF repo) | Inputs img0/img1 `[1,3,h,w]` + scalar `timestep`/`scale`; producer pytorch 2.5; sha256 `c0887c5a...41125889`. HEAD 200 + ranged GET 206 with the ONNX protobuf header verified. Runtime pads to /32 (RifeOnnxVFI). |
| FILM (film_net) | `https://storage.googleapis.com/ailia-models/film/film_net.onnx` | .onnx | 139,474,502 B | Apache-2.0 (google-research/frame-interpolation; ailia-models carries the per-model LICENSE) | Inputs `time [B,1]` + `x0/x1 [B,H,W,3]` NHWC; 27 outputs, fused result named `image`; producer tf2onnx 1.12.1. Third-party conversion hosted by ailia-models - the per-model folder carries the original repo's license. Ranged GET 206, header parsed (`tf2onnx 1.11`). Runtime pads symmetrically to max(64, ceil(side/32)*32) (FilmOnnxVFI). |

Usage notes:

- Both load through `--vfi_engine rife|film --vfi_model` (requires `--vfi FACTOR` - the engine is
  inert without it). The synthesis quality is each model's OWN and is measured, not claimed -
  see `docs/research/VFI-QUALITY-EVIDENCE.md`.
- FILM is CPU-heavy (139 MB graph, 27-output pyramid); RIFE-lite is the fast option.
- RIFE rejected candidates are not listed here because they never produced a verifiable file;
  FILM's rejected candidates (PINTO fixed-size tarball, safetensors-only, TorchScript-only
  repos) are documented in `docs/research/FILM-ADAPTER.md`.
- HF caveat from the main table applies: HEAD may 429 at the CDN edge from some networks -
  a ranged GET (206) with the ONNX protobuf header is the accepted fallback evidence.
