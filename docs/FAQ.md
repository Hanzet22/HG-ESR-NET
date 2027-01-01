# FAQ

1. **Q: How to select models?**<br>
A: Please refer to [docs/model_zoo.md](docs/model_zoo.md)

1. **Q: Can `face_enhance` be used for anime images/animation videos?**<br>
A: No, it can only be used for real faces. It is recommended not to use this option for anime images/animation videos to save GPU memory.

1. **Q: Error "slow_conv2d_cpu" not implemented for 'Half'**<br>
A: In order to save GPU memory consumption and speed up inference, Real-ESRGAN uses half precision (fp16) during inference by default. However, some operators for half inference are not implemented in CPU mode. You need to add **`--fp32` option** for the commands. For example, `python inference_realesrgan.py -n RealESRGAN_x4plus.pth -i inputs --fp32`.

1. **Q: Why does my .pth file fail with "invalid load key, '\x08'"?**<br>
A: That file is not a PyTorch checkpoint - it is actually ONNX bytes saved with a `.pth` name (common with URL caches and share-link downloads). Older versions crashed with that cryptic pickle error; the universal loader now detects the checkpoint format from the file's bytes, not the extension, and tells you what the file really is. Either download the `.pth` release asset of the same model, or run the file as-is through the ONNXRuntime path (see "Can I run .onnx models?" below).

1. **Q: Can I run .onnx models?**<br>
A: Yes. `.onnx` checkpoints are routed through [ONNXRuntime](https://onnxruntime.ai) automatically, with the same tiling, pre-padding, and alpha handling as the PyTorch pipeline. Install `pip install onnxruntime` (CPU) or `onnxruntime-gpu` (CUDA) - `onnxruntime-gpu` is already in `requirements.txt` on non-macOS platforms - then run as usual: `python inference_realesrgan.py -i inputs/ --model_path model.onnx -o results/`. Use `python inference_realesrgan.py --model_info model.onnx` to inspect the backend, input shape, scale, and providers. The upsampling scale is inferred from the graph, or from a small probe run when the export uses fully dynamic dimensions - pass `--scale` if the probe cannot determine it. Note on precision: the fp16 toggle does not apply to ONNX models - the input dtype follows what the session declares.

1. **Q: Why is my video model (TSCUNet/GameUpV2) rejected?**<br>
A: Those ONNX exports are frame-stacked: instead of 3 RGB channels, the input expects a stack of frames (e.g. TSCUNet takes 5 frames = 15 channels), which single-image inference cannot feed. The loader rejects them up front with an explanation instead of an unreadable ONNXRuntime shape error. Use a dedicated video tool for them (e.g. Kim2091's SCUNet for the TSCUNet/SCUNet-video releases).

1. **Q: Why does the download fail with a 404?**<br>
A: The release asset was most likely renamed (hyphens vs underscores) or moved to a different tag. The failure surfaces as a `ModelURLError` that includes a direct link to the release page - check the exact tag and asset name there, then pass the corrected URL to `--model_url` / `--dfl`.

1. **Q: How do I use neural frame interpolation (RIFE)?**<br>
A: Add `--vfi FACTOR --vfi_engine rife --vfi_model PATH_OR_URL` to a `--video` run. The model must be a RIFE ONNX export with the img0/img1/timestep input signature; weights are NOT shipped with this repo - the MIT-licensed v4.17-lite export on HuggingFace works, and a URL is downloaded and cached exactly like `--model_url`. RIFE runs behind the same contract as the default linear-blend cross-fade: t=0/t=1 return the exact source frames and detected scene cuts are replicated, not blended across. Honest note: the synthesis quality is the model's own - the blend baseline stays the default engine, and `scripts/video_benchmark.py` exists to measure the result rather than claim anything about it. (`--vfi_engine film` takes Google FILM's TF-style NHWC x0/x1/time export through the same `--vfi_model` mechanism; see [VIDEO-ENGINE.md](VIDEO-ENGINE.md).)

1. **Q: Which resize filter should I pick (`--resize_filter`)?**<br>
A: Prefer the named filters over generic labels: "bicubic" hides different coefficients per library - the repo's `bicubic` is verified against Pillow 13 (Keys a=-0.5), while PyTorch's bicubic uses a=-0.75, so the same word produces different pixels. Rough guide: `lanczos3` for general resizing, `catmullrom` when you want it sharper, `box` for an exact average at integer downscale factors, and treat `mitchell`/`bspline` as smoothing cubics that blur at identity BY DEFINITION (next question). If you would rather not pick by hand, `realesrgan/filter_resolver.py` exposes `recommend_filter()` - it selects one filter from the resize direction, purpose and optional noise level, and returns the rule that fired with its rationale so the choice is auditable (`resolve_and_resize()` runs recommendation + resize in one call). The flag itself only affects the final resize after the model (when `--outscale` differs from the model's native scale); the default stays the cv2 Lanczos4 path.

1. **Q: Why does `--resize_filter mitchell` look softer at the same size?**<br>
A: Because it is designed to. `mitchell`, `bspline` and `robidoux` are smoothing cubics of the Mitchell-Netravali family whose kernels do not vanish at |x|=1 (w(1) = B/6), so neighboring taps always contribute and an identity-scale resize is a mild blur BY DEFINITION - the registry in `realesrgan/jax_math.py` marks them non-interpolating for exactly this reason. That softening can be welcome on noisy downscales; for identity-preserving resizing use an interpolating filter instead - `catmullrom`, `keys` or `lanczos3`.

1. **Q: Can I denoise or morphologically clean an image?**<br>
A: Yes, through the `realesrgan.jax_math` library API: `morphology()` runs erode/dilate/open/close under an elliptical structuring element (odd `kernel_size`, repeatable `iterations`) for mask/shape cleanup, and `denoise(method='nlm', strength=...)` runs OpenCV's Non-Local Means. BM3D is deliberately NOT implemented - there is no license-clean BM3D dependency, and requesting `method='bm3d'` raises instead of quietly substituting NLM. `unsharp()` sharpens by amplifying high-frequency content that is already in the image; it never reconstructs detail that was lost, and at large amounts it manufactures overshoot halos (amount is clamped to [0, 10]).

1. **Q: What does `--av_transport av` change?**<br>
A: It swaps the cv2 CFR baseline for the PyAV transport (`realesrgan/video_av_transport.py`): per-frame PTS are preserved so VFR sources keep their timing, the audio track is stream-copied at packet level (re-encoded to aac with a logged warning only when the muxer does not list the codec), and the rotation plus color primaries/transfer/matrix/range metadata are carried. It does not fix everything: subtitle streams are still dropped, 10/12-bit sources are still decoded to 8-bit, and `--vfi` / `--video_mode pipelined` still run on the cv2 transport (the manifest records the transport actually used). Requires `pip install av`; `--av_transport auto` picks PyAV when it is importable.
