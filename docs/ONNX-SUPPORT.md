# ONNX model support

`.onnx` super-resolution checkpoints run through a dedicated
[ONNXRuntime](https://onnxruntime.ai) path - tiling, pre-padding, and alpha
handling are unchanged, only the forward call becomes `session.run(...)`.
See also the ONNX section of [README.md](../README.md), the ONNX entries in
[FAQ.md](FAQ.md), and tested ONNX URLs in [VERIFIED-MODEL-URLS.md](VERIFIED-MODEL-URLS.md).

## What is supported

Single-image models: 4-D `[batch, 3, height, width]` input, integer upscale
factor. The session is wrapped so `RealESRGANer` keeps its whole pipeline
(tile, tile_pad, pre_pad, alpha, finalize) while ONNXRuntime owns the device and dtype.

The upscale factor is inferred automatically:

- statically, when the graph declares integer input/output sizes;
- otherwise by a tiny probe run - zeros inputs at 64/128/256 px pushed once
  through the session (logged at info level), reading the output-size ratio.
  The common case: most PyTorch exports declare every dimension dynamic.

`--model_info` inspects any checkpoint without running inference. Real output
for a locally exported 2x test model with fully dynamic axes:

```
12:12:51 [INFO] realesrgan.universal_loader: [universal_loader] ONNX scale inferred by probe: 2 (probe 64x64 -> 128x128)
file: /tmp/onnx-doc-model/tiny_2x.onnx
backend: onnxruntime
arch: ONNX (graph+weights, not a torch state_dict)
input: input shape=['batch', 3, 'height', 'width']
scale: 2
providers: CPUExecutionProvider
```

## Installation

- CPU: `pip install onnxruntime`
- CUDA: `pip install onnxruntime-gpu`

`requirements.txt` already ships `onnxruntime-gpu` on non-macOS (`onnxruntime`
on macOS). If torch sees CUDA but the installed onnxruntime is CPU-only, the
CLI logs a warning advising `pip install onnxruntime-gpu`; inference runs on CPU.

## How format detection works

The format is detected from the file's magic bytes, not its name, so a wrongly
named file is diagnosed instead of crashing with an unreadable pickle error
("invalid load key, '\x08'" - see FAQ):

- ONNX protobuf: starts `0x08` followed by a small varint (the ir_version)
- torch zip archive: `PK\x03\x04`
- legacy torch pickle: `\x80` (the pickle protocol marker)
- safetensors: 8-byte header length, then a JSON `{`

Files downloaded via `--model_url` / `--dfl` are cached under `weights/from_url/`
with the extension appended from the same byte check; a stale entry stored with
the wrong extension is renamed on the next run (logged as a warning).

## Known limitations

- **Frame-stacked video models are rejected.** They expect a stack of frames,
  not one image - TSCUNet's input is 15 channels = 5 frames x RGB - detected
  up front (5-D input, or a multiple-of-3 channel count above 3) with an
  explanation instead of an unreadable shape error. Use a dedicated video
  tool (e.g. Kim2091's SCUNet); see the rejected-video-models entry in [FAQ.md](FAQ.md).
- **One image per `session.run`.** No batching; the tiling pipeline feeds one tile at a time anyway.
- **Precision follows the session.** `--fp16` / `--half` does not apply to
  ONNX models; the input is cast to the dtype the session declares (fp16
  exports expect fp16 input, handled internally by the adapter).
- **Fixed-size-only models defeat the probe.** If the probe cannot determine
  the factor, pass it explicitly with `--scale` (`--outscale` only controls
  the final image size, not the model's factor).

## Strict model contract

Before a session is created, the graph is inspected and models this pipeline
cannot run honestly are REJECTED with a diagnosis instead of a runtime shape
error:

- **Multi-input models** (declared inputs beyond the first are named in the error).
- **Channels-LAST (NHWC) inputs** - re-export NCHW (pytorch's default).
- **Fixed batch != 1** - re-export with a dynamic/symbolic batch axis.
- **Integer-I/O quantized exports** (int8/uint8 input) - the 0-1 vs 0-255
  sample convention cannot be verified from the graph. Quantized models whose
  I/O stays FLOAT (dynamic-quantization / QDQ exports) run fine; the conformance
  suite proves an INT8-quantized model end-to-end (`test_onnx_conformance.py`).
- **Multi-output models** load with a warning naming the ignored outputs (the
  first output is used).

## Runtime control

- `--onnx_providers "CUDAExecutionProvider,CPUExecutionProvider"` picks the
  execution providers explicitly. Unknown names are REJECTED with the list of
  providers this build actually has (ORT would otherwise silently demote them
  to CPU); CPUExecutionProvider is always appended as a last-resort fallback.
- `--onnx_threads N` sets `intra_op_num_threads` (default: ORT-managed).
- `--onnx_graph_opt {disable,basic,extended,all}` sets the graph optimization
  level (default: ORT's own) - `disable` runs the raw graph, useful when
  debugging suspected misoptimizations.
- A `gpu_id` selects the CUDA device (`provider_options.device_id`) when a CUDA
  provider is requested.
- The effective providers are logged per run, and a warning fires when torch
  sees CUDA but onnxruntime would run the model on CPU (install `onnxruntime-gpu`).

## Quick reference

```bash
python inference_realesrgan.py --model_info weights/model.onnx   # backend / input shape / scale / providers
python inference_realesrgan.py -i inputs/ --model_path weights/model.onnx -o results/   # standard inference
python inference_realesrgan.py -i inputs/ --dfl "https://github.com/Sirosky/Upscale-Hub/releases/download/Ani4K-v2/2x_Ani4Kv2_G6i2_Compact_107500_fp32.onnx" -o results/   # verified ONNX URL (see VERIFIED-MODEL-URLS.md)
python inference_realesrgan.py -i inputs/ --model_path weights/tscunet.onnx -o results/   # frame-stacked video model -> rejected up front with an explanation
```
