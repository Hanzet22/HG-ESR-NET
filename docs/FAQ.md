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
