# Inference backends

A checkpoint handed to this repo is executed by one of several backends, chosen by
what the file **is** (its bytes or its structure), not by its name. Every backend
sits behind the same `RealESRGANer` pipeline - tiling, padding, alpha handling and
finalize stay in one place; only the forward call is swapped. Cross-references:
arch counts in [MODEL-ARCH-COVERAGE.md](MODEL-ARCH-COVERAGE.md), the ONNX
deep-dive in [ONNX-SUPPORT.md](ONNX-SUPPORT.md), precision policy in
[FAQ.md](FAQ.md). Status labels follow ROADMAP §10 discipline: *run-verified* =
proven by this repo's own suites, *landed* = merged (as of 2027-01-01).

## Backend table

| Backend | Loads | Entry point | Scale | Install | Status |
| --- | --- | --- | --- | --- | --- |
| PyTorch / spandrel | 42 archs via `spandrel_arch_names()` (grows with spandrel releases); `.pth` / `.ckpt` / `.pt` | `universal_loader.load_sr_model` | auto from state_dict | core dep (`requirements.txt`) | run-verified (`test_spandrel_archs.py`, 17-arch round-trip) |
| PyTorch / archs2 fallback | 22 hand-written archs (`realesrgan/archs2/`) | same loader; hybrid auto-detect + `--arch` force | auto per arch | core dep | run-verified; safety net, not the primary path |
| PyTorch / safetensors | same torch archs, different container | same loader; content-sniffed (8-byte header length + `{`) | auto | core dep (`safetensors`) | run-verified |
| numpy archive | `.npz` weight arrays -> torch state_dict on load | same loader; zip-entry sniffing (`.npy` entries, no `data.pkl`) distinguishes npz from torch zip | auto | core dep (`numpy`) | run-verified (`test_format_support.py`, forward parity vs .pth) |
| ONNXRuntime / ORT optimized | `.ort` (ORTM magic) alongside `.onnx` protobuf | same ONNXRuntime path; `detect_checkpoint_format` returns a distinct `ort` verdict, `InferenceSession` loads both | same as .onnx | core dep (`onnxruntime`) | run-verified (`test_format_support.py`, onnx vs ort output identical) |
| torch container aliases | `.pt.tar` / `.pth.tar` / `.bin` / `.pkl` - all torch zip or legacy pickle bytes | same loader; content-sniffed, wrong extensions tolerated | auto | core dep | run-verified (`test_format_support.py`, 7-container round-trip) |
| Known-foreign extensions | `.tflite` / `.engine` / `.plan` / `.xml` / `.pdparams` / `.gguf` | rejected up front with an actionable conversion pointer (`unsupported_extension_message`) | n/a | n/a | run-verified (`test_format_support.py`) |
| ONNXRuntime | any valid 4-D `[N,3,H,W]` SR graph, integer upscale | `universal_loader.load_onnx_model` + `ONNXSRModelAdapter` | static dims, else 64/128/256 px probe run | core dep: `onnxruntime-gpu` (non-macOS) / `onnxruntime` (macOS) | run-verified (`test_onnx_path.py`, tiled vs untiled diff 0.000); see [ONNX-SUPPORT.md](ONNX-SUPPORT.md) |
| TensorFlow / Keras | `.h5` whole-model files, SavedModel directories | `tf_backend.load_tf_sr_model` + `TFSRModelAdapter` | REQUIRED - never inferred | optional: `pip install .[tf]` (or manual `tensorflow-cpu` / `tensorflow`) | landed (`tf_backend.py`, `test_tf_backend.py`; TF-dependent checks skip without TF) |
| JAX / Flax | `.msgpack` / `.flax` parameter trees **plus the model's Python code** | `jax_backend.load_flax_sr_model` + `FlaxSRModelAdapter` | REQUIRED - a parameter tree encodes no sizes | optional: `pip install .[jax]` (or manual `pip install jax flax`) | landed (`jax_backend.py`, commit 814e70b) |
| Diffusion | `StableDiffusionUpscalePipeline` checkpoints (e.g. `stabilityai/stable-diffusion-x4-upscaler`) | CLI `--diffusion`; `diffusion.DiffusionUpsampler(...).enhance(img, outscale=4)` | fixed x4 (64x64 latents -> 512x512), then `outscale` resize | optional: `pip install .[diffusion]` | landed; CLI-wired (`inference_realesrgan.py` `--diffusion`) |
| CooperativeExecutor (ROADMAP 18) | torch models with state_dict (artifact-keyed AOT/JIT) or native eager fallback | `realesrgan/exec/` (frozen API v1) + `--exec --video` CLI | per-tile (tile flag) | core (no new deps; Rust coordinator optional via `scripts/build_coordinator.sh`) | V1.4.1–V1.5.7 |

**archs2 / ONNX-convertibility.** spandrel 42 + archs2 22 names overlap in 2
places (RealCUGAN, ESRGAN/RRDBNet) -> 62 distinct registry names and, per
[MODEL-ARCH-COVERAGE.md](MODEL-ARCH-COVERAGE.md): 49 verified SUPPORTED entries
(incl. 2 version-gated: SRFormer, AdaCode), 4 VIA-ONNX (SRGAN, waifu2x, LIIF,
LTE - no native loader, but a plain exported graph runs through the ONNXRuntime
path), 28 MISSING, +8 non-commercial archs behind optional
`spandrel_extra_arches`. Two families defeat plain ONNX export (selective-scan
SSMs / Mamba; stochastic or conditioning-heavy diffusion) - that doc's §4 says
what each needs instead.

## How a model file is routed

`RealESRGANer.__init__` (`realesrgan/utils.py`) probes in a fixed order and
returns early on the first match:

1. **TF structural check** - `tf_backend.is_tensorflow_model()`: a directory
   containing `saved_model.pb` / `keras_metadata.pb`, a `.h5`-suffixed file, or
   a file whose header is the HDF5 magic. **Structural, not content-family**: a
   SavedModel is a *directory*, which a single-file byte classifier cannot see.
   It runs BEFORE the content classifier on purpose - feeding `.h5` bytes into
   `torch.load` is exactly the unreadable "invalid load key" failure the loader
   exists to prevent (why `detect_checkpoint_format` is deliberately not
   extended is documented in `tf_backend.py`'s docstring).
2. **ONNX content check** - `universal_loader.detect_checkpoint_format()` reads
   the first 16 bytes: `0x08` + small varint = ONNX protobuf, `PK\x03\x04` =
   torch zip, `\x80` = legacy pickle, 8-byte length + `{` = safetensors. A
   wrongly named file is diagnosed instead of crashing in `torch.load`.
3. **Flax checkpoint check** - `jax_backend.is_flax_checkpoint()`: Flax
   checkpoint directory layout, then `.msgpack` / `.flax` extension, then a
   conservative complete-msgpack-parse (first <=1 MiB must parse to a
   top-level mapping). msgpack has **no magic bytes**, so unlike ONNX this is
   convention + try-parse, never certainty.
4. **Torch path** - anything remaining goes to `load_sr_model()`: spandrel
   first, archs2/ on `UnsupportedModelError` or an explicit `--arch`, combined
   error otherwise (`universal_loader.py` docstring, steps 2-4).

A pre-constructed `model=` argument is routed by *type* before any of this: a
flax.linen Module or `FlaxSRModelAdapter` goes to the JAX path
(`is_flax_backend_model`), a torch nn.Module to the explicit-arch path.

## Optional-dependency matrix

What runs with the core `requirements.txt` alone vs what needs an extra install.
`setup.py` declares `[train]` (basicsr/facexlib/gfpgan, training only),
`[extra-arches]` (spandrel_extra_arches), and one extras group per optional
inference backend - each pulls a second (or third) in-process neural runtime,
so none is a core dependency: `[tf]`, `[jax]`, `[diffusion]`, `[all-backends]`.
ONNX is *not* optional: onnxruntime ships in requirements.txt, and the backend
still raises an actionable install hint when the package is missing.

| Works with core requirements alone | Needs an extras install |
| --- | --- |
| torch/spandrel (42 archs), archs2/ (22), safetensors, ONNXRuntime path | `spandrel_extra_arches` -> `pip install .[extra-arches]` (+8 non-commercial archs) |
| SPM capability report and precision resolver (import-light by design); CLI: `--model_info`, `--list_archs` | TF/Keras -> `pip install .[tf]` (manual: `pip install tensorflow-cpu`, CPU / `tensorflow`, GPU) |
| | JAX/Flax -> `pip install .[jax]` (manual: `pip install jax flax`); Diffusion -> `pip install .[diffusion]` (manual: `pip install diffusers transformers accelerate`) |

## Honest limitations, per backend

- **PyTorch/spandrel.** The 42-arch list is a per-environment snapshot
  (spandrel >= 0.4.2 here); SRFormer/AdaCode arrive with a pip upgrade, not a
  repo change. `spandrel_extra_arches` archs stay off until you install the
  package; `--no_extra_arches` guarantees they never load.
- **ONNXRuntime.** Strict contract, up-front rejections with diagnoses
  (multi-input, NHWC, fixed batch != 1, integer-I/O quantized exports);
  frame-stacked video models rejected; one image per `session.run`; **probe
  failure -> pass `--scale` explicitly**. Precision follows the session's
  declared dtype - `--fp16` is advisory there. See [ONNX-SUPPORT.md](ONNX-SUPPORT.md).
- **TensorFlow/Keras.** Scale is **required** - a dynamic Keras graph declares
  no trustworthy size pair, and a fixed one is the author's sample spec, not a
  contract (so `--scale`, never `--outscale`); channels-LAST (NHWC) convention;
  strict graph contract (4-D float in/out, 3-channel in/out, batch 1 or
  dynamic); a SECOND in-process runtime - peak memory is roughly additive with
  torch's; `.half()` is a no-op, TF owns precision.
- **JAX/Flax.** The **trust boundary**: a Flax checkpoint stores parameter
  trees only - no executable graph. Running it needs the model's Python code,
  either a pre-built `module=` instance (the safe path) or an explicit
  `module_path=`/`class_name=` import that *executes arbitrary Python* - the
  `weights_only=False` equivalent, opt-in only; the auto-router never imports
  model code from a bare checkpoint. Scale required; jax.jit recompiles on
  every new input shape (tiling produces several); a THIRD in-process runtime,
  additive memory again.
- **Diffusion.** The pipeline's contract is a **64x64 low-res precondition** -
  any input is resized to 64x64 first (a 4096x4096 photo is compressed to 4096
  pixels before the model runs), native output 512x512; iterative sampling
  (default 20 steps) means seconds per image on GPU and **minutes per image on
  CPU**; ~2.5 GB fp16 weights, no tiling; output always uint8 BGR (16-bit
  sources do not carry through); alpha dropped, grayscale replicated; detail
  is *regenerated*, not reconstructed - no fidelity claims are made.
- **CooperativeExecutor (exec).** The exec engine's AOT path requires a torch
  state_dict (for artifact hashing) - ONNX-session models execute native eager
  with per-tile parity recorded.
- **Precision (cross-backend).** Torch-CPU fp16 -> fp32 via the SPM resolver
  (below); ONNX/TF/Flax pin `half=False` - each runtime owns precision.

## SPM: capability report and precision resolution

`realesrgan/spm.py` turns "what can this process run" and "what precision will
actually execute" into code. Three quantities stay distinguishable (ROADMAP
3.4): **requested** (the caller's flag, echoed verbatim), **effective** (what
will actually run), **accumulation** (upstream-documented tensor-core / graph
semantics, never measured claims). Real output of
`python3 -c 'from realesrgan.spm import capability_report; print(capability_report())'`
in the audit sandbox (torch 2.14.1+cpu, onnxruntime 1.32.0, jax 0.12.2):

```
precision policy (resolve_precision; requested / effective / accumulation stay distinct):
  fp16 + torch-cpu      -> effective fp32 (slow_conv2d_cpu; docs/FAQ.md)
  fp16 + torch-cuda     -> effective fp16 when CUDA is available (the .half() path)
  fp32 (any torch)      -> effective fp32 exactly, even across a device fallback
  bf16 + torch-cuda     -> bf16 when is_bf16_supported() (probed live), else fp32
  bf16 + torch-cpu      -> fp32 (no validated bf16 path in this repo)
  any + onnxruntime     -> the session's declared input dtype decides (session_input_dtype is required; the flag is advisory)
```

The `fp16 + torch-cpu -> fp32` rule encodes the repo's existing real behavior:
torch CPU conv kernels raise `slow_conv2d_cpu not implemented for 'Half'`
([FAQ.md](FAQ.md)); the resolver discloses fp32 as the only precision a
successful torch-CPU run executes rather than returning a decision that would
crash at inference - and it routes to fp32 *regardless of a passing live
probe*, because a probe is not a validated path (ROADMAP §10). On ONNXRuntime
the requested flag is advisory: the adapter feeds the dtype the session
declares, and `RealESRGANer` pins `half=False` on that path.

Exotic ROADMAP formats (FP8, MXFP*, INT2-7, NF4, POSIT, ... - 29 names in
`EXOTIC_ROADMAP_FORMATS`) are **named-but-not-executable**: outside
`DTYPE_REGISTRY`, naming them is bookkeeping, not support, emulation, or
priority (ROADMAP §10). One staleness note: the report's constraint list still
says "no JAX neural inference path exists in this repo" - that line predates
`jax_backend.py` landing; the policy block above is current.

## Quick reference

```bash
python inference_realesrgan.py --model_info weights/model.onnx        # backend / input shape / scale / providers, any format
python inference_realesrgan.py -i inputs/ --model_path weights/model.pth -o results/   # torch/spandrel or archs2
python inference_realesrgan.py -i inputs/ --model_path weights/model.h5 --scale 4 -o results/   # Keras/Flax: scale REQUIRED
python inference_realesrgan.py -i inputs/ --diffusion --diffusion_prompt "clean texture" -o results/   # diffusion SR (needs .[diffusion])
```

```python
from realesrgan.diffusion import DiffusionUpsampler          # same path the CLI --diffusion flag drives
up = DiffusionUpsampler('stabilityai/stable-diffusion-x4-upscaler')
output, img_mode = up.enhance(img, outscale=4, prompt='clean texture')   # minutes on CPU, fp16+CUDA recommended
```
