# Supporting Precision Mechanism (SPM)
## HG-ESR-NET Processing & Hardware Compatibility Roadmap

> Roadmap established: 22 December 2026  
> Research foundation: **AI Processing 2010–2027: Semua Full Research**  
> Scope: numerical formats, quantization, accelerator architectures, hardware execution, software stacks, sparsity, pruning, distillation, MoE, memory efficiency, and emerging computing paradigms.  
> Status note: this document records the intended coverage and engineering direction. A roadmap target is not a claim that the current release already implements or has validated every listed format, device, backend, or computing paradigm. 2027 items remain roadmap/vendor claims unless independently demonstrated.

---

## 1. Vision

HG-ESR-NET is intended to run across a broad and evolving hardware ecosystem. Users must not be assumed to have Google Colab, a cloud GPU, a desktop workstation, a Mac, or a supercomputer.

The **Supporting Precision Mechanism (SPM)** is the umbrella roadmap for adapting numerical processing and execution to the hardware, runtime, model architecture, and workload actually available.

The target is comprehensive support for the technologies covered by the research foundation. Support may be provided through native execution, backend integration, adapters, emulation, conversion, or validated fallback paths, depending on what each technology and device makes possible.

**Core principle:** one HG-ESR-NET processing ecosystem, multiple execution paths, and hardware-aware numerical behavior.

## 2. Hardware-Agnostic Coverage

The roadmap targets, without treating any one vendor or device as mandatory:

- **Mobile and embedded:** ARM CPUs, mobile GPUs, NPUs, DSPs, system-on-chip accelerators, and microcontroller-class fixed-point processors.
- **Personal devices:** x86-64 and ARM desktops, laptops, workstations, integrated GPUs, discrete GPUs, and Apple Silicon.
- **Cloud and hosted runtimes:** virtualized CPUs/GPUs, Google Colab-like notebooks, cloud accelerators, and managed inference environments.
- **Datacenter accelerators:** NVIDIA GPUs, AMD Instinct GPUs, Google TPUs, Intel Gaudi and other accelerator families, AWS Trainium, Microsoft Maia, and Meta MTIA.
- **HPC and supercomputing:** multi-GPU, multi-accelerator, multi-node, and high-performance CPU systems.
- **Programmable and emerging hardware:** FPGA, RISC-V vector/matrix implementations, dedicated AI accelerators, and future accelerator designs.

The examples above define the intended ecosystem coverage; they do not imply that every device exposes the same operators, precision modes, memory capacity, or performance.

## 3. SPM Architecture

SPM is intended to operate as a hardware- and backend-aware layer rather than forcing every inference path into one numerical format.

### 3.1 Hardware Capability Discovery
- Identify available CPU, GPU, NPU, DSP, TPU, and other execution devices.
- Detect runtime, driver, compiler, kernel, and backend availability.
- Discover device memory, supported operations, native arithmetic modes, and relevant execution constraints.
- Distinguish advertised hardware capability from the capability exposed by the installed software stack.

### 3.2 Precision and Format Registry
- Maintain format metadata: bit layout, exponent bias, mantissa, signedness, finite/extended behavior, scale representation, block size, and packing rules.
- Represent vendor dialects and standards explicitly instead of treating similarly named formats as interchangeable.
- Track format support by device, backend, operator, and model architecture.

### 3.3 Model and Operator Compatibility
- Inspect checkpoint storage dtype and quantization metadata.
- Record architecture-specific numerical constraints and operator requirements.
- Resolve weight, activation, accumulation, gradient, optimizer-state, and KV-cache precision separately where relevant.
- Preserve compatibility with older model architectures and checkpoints.

### 3.4 Precision Resolver
- Select an execution precision from the intersection of model, operator, backend, and hardware capabilities.
- Support explicit user requests and automatic selection.
- Keep requested precision, effective precision, and accumulation precision distinguishable.
- Explain why a requested mode is unavailable or why a fallback was selected.

### 3.5 Fallback, Conversion, and Emulation
- Provide validated fallback paths when a native format or kernel is unavailable.
- Support conversion and dequantization where mathematically and operationally appropriate.
- Use emulation or decomposition only where practical and validated.
- Never imply that emulated support has the same speed or energy efficiency as native hardware support.

### 3.6 Numerical Validation
- Validate overflow, underflow, rounding, saturation, NaN, infinity, and scale handling.
- Test numerical drift and output consistency against suitable reference paths.
- Validate block boundaries, packing, accumulation, and mixed-precision behavior.
- Keep image-quality evaluation relevant to super-resolution workloads.

### 3.7 Backend Integration
The architecture is intended to accommodate PyTorch, JAX/XLA, CUDA, ROCm, CPU libraries, Metal/MPS, oneDNN, ONNX-related execution, and future backends through explicit adapters and capability descriptions. Actual availability depends on upstream support and compatible hardware/software versions.

## 4. Numerical Format Coverage

SPM's target registry covers the following families. Exact encoding and scaling metadata must be recorded; a short dtype label alone is insufficient.

### 4.1 Floating-Point and Related Formats
- FP128, FP64, FP32, TF32, BF16, FP16.
- FP8 E4M3 and E5M2, including OCP-compatible variants and vendor-specific dialects such as historical FNUZ variants.
- FP6 E3M2 and E2M3.
- FP4 E2M1 and other documented minifloat layouts such as E1M2.
- FP3, FP2, and other reduced-width research formats.
- DLFloat, posit, takum, unum-related approaches, Flexpoint, block floating point, and unsigned exponent-only scale formats such as E8M0/UE8M0.
- Other signed, unsigned, finite-only, or extended-domain minifloat formats covered by evolving specifications.

### 4.2 Integer and Fixed-Point Formats
- INT64, INT32, INT16, INT8, INT7, INT6, INT5, INT4, INT3, and INT2.
- UINT8, UINT4, and other unsigned activation/weight representations.
- Fixed-point Q formats and dynamic fixed-point approaches.
- Integer formats paired with block or tensor scaling, including MXINT8 and relevant vendor-defined formats.

### 4.3 Block-Scaled and Microscaling Formats
- OCP MX formats, including MXFP8, MXFP6, MXFP4, and MXINT8.
- NVIDIA NVFP4 and other vendor-specific microscaling schemes.
- Future MX revisions and compatible block-scaled formats.

**Compatibility rule:** MXFP4 and NVFP4 are distinct formats. For example, the commonly documented layouts differ in block size and scale representation. SPM must preserve the precise format identity, scale dtype, block layout, and packing metadata; it must not infer interchangeability from the shared FP4 element encoding.

### 4.4 Non-Uniform and Codebook Quantization
- NF4 and other distribution-aware quantization formats.
- Product Quantization and Additive Quantization.
- AQLM, QuIP/QuIP#, QTIP, VPTQ, and related vector/codebook quantization approaches.
- GGUF quantization families, including K-quants and mixed/block quantization variants.
- Future codebook and non-uniform representations.

## 5. Quantization and Numerical Processing Methods

The roadmap covers both the representation and the method used to produce or execute it:

- Post-training quantization (PTQ), calibration, clipping, and dynamic quantization.
- Quantization-aware training (QAT), fake quantization, and straight-through-estimator approaches.
- Weight-only, activation-only, and weight-activation quantization.
- Per-tensor, per-channel, per-token, per-group, and per-block scaling.
- Dynamic and delayed scaling, amax history, stochastic rounding, and error-feedback methods.
- Outlier-aware methods, including LLM.int8(), SmoothQuant, GPTQ, AWQ, SpQR, and Hadamard-based transformations.
- NF4/QLoRA-style low-bit fine-tuning and optimizer-state quantization.
- Mixed-precision policies that assign different formats to weights, activations, accumulators, gradients, optimizer states, and KV cache.
- Quantization and conversion validation for model checkpoints and deployment formats.

## 6. Efficiency Beyond Dtype

SPM's broader processing roadmap includes methods that affect memory, compute, communication, or model size even when they do not introduce a new dtype.

### 6.1 Sparsity
- Structured and unstructured sparsity.
- Hardware-supported patterns such as 2:4 sparsity.
- Sparse metadata, indexing overhead, and the difference between theoretical operation reduction and measured speedup.

### 6.2 Pruning
- Magnitude and structured pruning.
- Deep Compression, SparseGPT, Wanda, and related approaches.
- Channel, block, head, expert, and layer-level reduction.
- Dense reconstruction or fine-tuning paths where needed.

### 6.3 Distillation
- Teacher/student distillation and soft-target methods.
- Distillation after pruning or quantization.
- Compact task-specific models and reasoning/model-behavior distillation where applicable.

### 6.4 Mixture of Experts
- MoE model structure and active-parameter behavior.
- Expert weight precision, routing precision, shared experts, and sensitive attention paths.
- Expert placement, communication, and memory considerations.

### 6.5 Memory and Communication Efficiency
- KV-cache precision and long-context memory behavior.
- Gradient and collective-communication compression.
- Optimizer-state quantization, paging, and sharding.
- Memory-aware attention and data movement techniques, including FlashAttention-style algorithms.
- Weight loading, host/device transfers, and memory-bandwidth-aware execution.

## 7. Hardware and Processing Paradigms

The research scope is not limited to conventional GPU floating-point execution.

### 7.1 Digital Matrix and Dataflow Accelerators
- GPU Tensor Cores and equivalent matrix engines.
- TPU systolic arrays and related dataflow designs.
- Weight-stationary, output-stationary, input-stationary, and row-stationary dataflows.
- SRAM-rich and wafer-scale/dataflow architectures.

### 7.2 DSP and Edge Processing
- Fixed-point and integer DSP execution.
- Mobile NPU/GPU/DSP paths.
- Quantized inference for constrained memory, power, and thermal envelopes.

### 7.3 FPGA and Reconfigurable Processing
- FPGA-based matrix and signal-processing pipelines.
- Configurable precision and custom datapaths.
- Runtime/compiler integration where available.

### 7.4 Analog In-Memory Computing
- RRAM, PCM, flash-based, and related conductance-based compute.
- ADC/DAC overhead, device variation, drift, endurance, programming cost, and effective precision.
- Research and commercial approaches such as IBM HERMES and Mythic-style architectures.

### 7.5 SRAM Compute-in-Memory and Near-Memory Processing
- Analog and digital SRAM-CIM approaches.
- HBM-PIM and near-memory compute.
- Data movement, thermal, programmability, and software integration constraints.

### 7.6 Neuromorphic and Spiking Processing
- Event-driven and spiking neural processing.
- Architectures such as Intel Loihi and BrainScaleS.
- Workload mapping for sparse temporal or event-based tasks.

### 7.7 Photonic Computing
- Photonic matrix multiplication and optical compute approaches.
- Interferometers, modulators, detectors, laser systems, thermal control, and conversion overhead.
- Numerical precision and end-to-end system validation.

### 7.8 Emerging Number Systems
- Posit, takum, logarithmic number systems (LNS), residue number systems, stochastic computing, double-double arithmetic, and other experimental representations.
- Software emulation, conversion, and specialized hardware paths where appropriate.

These paradigms are part of the intended research and compatibility scope. Their inclusion does not imply that every paradigm is currently practical for image super-resolution or available as a general-purpose backend.

## 8. Software Stack and Interoperability

The roadmap treats software support as essential to real hardware support.

| Layer | Scope examples |
| --- | --- |
| Standards and format definitions | IEEE 754, OCP OFP8, OCP MX, IEEE P3109 project |
| Frameworks | PyTorch, JAX |
| Compiler and graph execution | XLA and vendor/backend compiler stacks |
| Matrix and kernel libraries | cuBLAS, cuDNN, ROCm libraries, oneDNN, vendor kernel libraries |
| Low-precision training and execution | Transformer Engine, DeepSpeed, FSDP and compatible tools |
| Inference runtimes | TensorRT, vLLM, SGLang, ONNX-related runtimes |
| Local and edge runtimes | llama.cpp/GGUF, MLX, mobile and embedded runtimes |
| Quantization tools | GPTQ, AWQ, bitsandbytes, Quark, and related toolchains |
| Checkpoint and interchange formats | Safetensors, GGUF, ONNX, and future formats |

SPM must distinguish storage format, in-memory representation, operator arithmetic, accumulator precision, and hardware execution mode. A checkpoint that can be parsed is not automatically a checkpoint that can run natively or efficiently.


### 8.1 JAX Math Processing Engine

JAX Math is a dedicated mathematical image-processing layer intended to complement the existing PyTorch neural inference core. It is not a replacement for PyTorch, the universal model loader, or SPM. JAX provides numerical execution and transformation capabilities; SPM remains responsible for precision policy, capability discovery, compatibility, and execution-path resolution.

The target scope includes the following algorithm families, with implementations selected and validated according to image workload, device, dtype, and backend capability.

#### 8.1.1 Interpolation and Reconstruction

- **Nearest Neighbor:** nearest-sample selection for discrete masks, labels, and pixel-art-like inputs.
- **Bilinear / Triangle:** linear reconstruction for simple and relatively inexpensive resizing.
- **Bicubic:** cubic interpolation for general image resizing.
- **Mitchell–Netravali:** tunable cubic reconstruction balancing sharpness and ringing.
- **Catmull–Rom:** interpolating cubic reconstruction with a sharper character.
- **B-Spline:** smooth cubic reconstruction; distinguish its smoothing behavior from interpolating cubic filters.
- **Hermite:** cubic interpolation family with configurable tangent behavior where applicable.
- **Robidoux and RobidouxSharp:** cubic filter variants for balanced and sharper reconstruction.
- **Lanczos2, Lanczos3, Lanczos5, and other configured Lanczos windows:** windowed-sinc reconstruction with different support widths and ringing/quality trade-offs.
- **Box / Area:** area-based resampling, especially relevant to downscaling.
- **Gaussian-based resampling and prefiltering:** smoothing and anti-alias preparation, not interchangeable with every reconstruction kernel.

Filter names must map to explicit mathematical definitions and parameters. In particular, generic labels such as “bicubic” must not hide different cubic coefficients or boundary conventions.

#### 8.1.2 Spatial Analysis and Edge Operators

- Sobel, Scharr, and Prewitt gradient operators.
- Laplacian and Laplacian-of-Gaussian operators.
- Gradient magnitude, orientation, and local edge/texture statistics.
- Edge and activity maps as inputs to adaptive processing and edge-aware blending.

These operators provide measurements or masks; they do not independently recover missing high-frequency image detail.

#### 8.1.3 Image Filtering and Morphology

- Gaussian smoothing and scale-space operations.
- Sharpening and unsharp-mask-style operations.
- Denoising methods, including candidate JAX-native implementations of suitable algorithms.
- Morphological operations: erosion, dilation, opening, and closing, where meaningful for masks or image-processing tasks.
- Edge-aware fusion and mask-guided blending.

Methods such as Non-Local Means and BM3D must be treated as distinct algorithms. A JAX implementation does not automatically make an algorithm differentiable, efficient, or suitable for every device; each implementation requires its own numerical and performance validation.

#### 8.1.4 Adaptive Processing and Kernel Selection

- Provide an algorithm registry containing each filter's definition, parameters, support radius, dtype constraints, boundary behavior, and backend availability.
- Provide a processing resolver that can select or combine methods based on scale direction, image characteristics, requested quality, and available hardware.
- Permit user-selected filters as well as automatic selection.
- Prefer continuous masks or weighted blending when combining local methods to avoid visible seams from hard per-pixel switching.
- Keep interpolation, anti-alias prefiltering, edge analysis, and neural super-resolution as distinct stages with explicit scale accounting.

#### 8.1.5 Numerical and Implementation Requirements

- Implement separable kernels where mathematically valid and beneficial, while preserving a reference path for validation.
- Define coordinate conventions, pixel-center alignment, kernel support, coefficient normalization, boundary extension, and anti-alias behavior.
- Test upscaling and downscaling separately; a reconstruction filter's behavior can differ substantially between the two.
- Validate RGB, grayscale, RGBA/alpha, channel order, value range, integer and floating-point inputs, and output dtype.
- Validate tile boundaries and global-coordinate alignment for any image-wide masks or adaptive maps.
- Keep native neural-model scale separate from requested final output scale. Any pre-resize, model scale, and post-resize stages must have an explicit combined scale relationship to prevent accidental double-scaling.
- Use DLPack or other supported interoperability paths between JAX and PyTorch when compatible. Zero-copy transfer is conditional on device, layout, dtype, and buffer ownership; it must never be assumed.
- Compare JAX outputs against established reference implementations using defined tolerances and image-quality tests before changing existing default behavior.
- Preserve the current OpenCV/PyTorch inference path as a compatibility route until the JAX path is independently validated.

JAX Math is intended to cover this full algorithmic scope over time. Individual algorithms may use native JAX kernels, compatible library implementations, backend-specific kernels, or validated fallback paths. Inclusion in this roadmap does not claim that every algorithm is already implemented or equally fast on every device.

Implementation status (Hanzet22-patch-3): the 8.1.1 interpolation/reconstruction family is implemented and validated in `realesrgan/jax_math.py` - a numpy reference core with per-filter definitions (Mitchell-Netravali B/C family incl. Catmull-Rom, B-spline, Hermite, Robidoux(-sharp); Keys cubics with explicit a; Lanczos a=2/3/5; box/triangle/gaussian/nearest), pixel-center alignment, edge-replicating boundaries, per-output-pixel weight normalization, and antialias widening on downscales. Parity evidence: PIL LANCZOS 41.2 dB / PIL BICUBIC 48.5 dB, exact identity and constant preservation for the interpolating filters, integer box downscales as exact averages; a numerically verified subset (linear/area/nearest) also runs through `jax.image.resize` (backend='jax'), while the lanczos/cubic mappings are deliberately ABSENT - jax 0.12's kernels measurably deviate from the textbook definitions (2.69 max abs on a 1-D reference), and the registry documents that deviation instead of claiming parity. The 8.1.2 gradient operators (Sobel/Scharr/Prewitt/Laplacian with magnitude + orientation maps) are cv2-backed per 8.1.5's compatible-library path, verified exact against cv2's own operators. The 8.1.3 filtering/morphology family is implemented in the same module: `morphology()` (cv2 elliptical kernels, erode/dilate/open/close), `denoise()` (cv2 NLM as the validated library path - BM3D deliberately NOT implemented and `method='bm3d'` raises rather than silently substituting), `unsharp()` (amount-clamped, amplifies existing detail only), registered as `FILTER_OPS` with per-bullet evidence; measured: NLM PSNR 17.8 -> 25.6 dB on salted fixtures, unsharp gradient monotonicity. The 8.1.4 adaptive resolver is implemented as `realesrgan/filter_resolver.py` - an AUDITABLE rule policy (R1-R10: nearest identity passthrough, exact box at integer factors <= 3x, triangle for noisy/>4x-aggressive decimation, catmullrom sharpen-down, lanczos3 catch-alls, mandatory antialias on decimation, gaussian never) with `explain()` emitting the matched-rule trail; honest scope: one filter per call, continuous-mask blending and hardware-aware selection remain future work, and the resolver is a library API (not CLI-wired). Honest gaps: 8.1.3's edge-aware fusion / mask-guided blending, measured-image-characteristics input to the resolver (only an advisory noise_level is consulted), and any JAX-ACCELERATED execution path (the jax backend is validation-grade; the perf probe measured the untuned numpy reference 15x-860x slower than cv2 and the suite documents that asymmetry without judging it). Conformance: `test_jax_math.py` + `test_jax_math_filters.py` + `test_filter_resolver.py` + `test_jax_math_perf.py`.

## 9. Historical Research Foundation: 2010–2027

The following timeline preserves the research document's historical framing. It is context for the roadmap, not a claim that every event represents the invention of the format in that year.

| Period | Research and ecosystem milestones |
| --- | --- |
| 2010–2012 | GPU FP32 deep learning, CUDA-era acceleration, AlexNet, and the use of general-purpose GPUs for neural networks. |
| 2013–2016 | Vector quantization and alternative-number-system research; cuDNN; fixed/dynamic fixed-point and stochastic-rounding work; Deep Compression and distillation; FP16 datacenter adoption; TPU v1 INT8 systolic inference; INT8 inference and DSP paths. |
| 2017–2020 | Volta Tensor Cores; mixed-precision training; BF16 on TPU; posit and Flexpoint research; Turing INT8/INT4; QAT; IEEE 754-2019; DLFloat; Ampere TF32/BF16 and 2:4 sparsity. |
| 2021–2023 | 8-bit optimizer states; analog compute-in-memory research; Hopper FP8 and Transformer Engine; LLM.int8(), GPTQ, SmoothQuant, QLoRA/NF4, AWQ, GGUF; OCP OFP8 and MX specifications; emerging accelerator ecosystems. |
| 2024–2026 | Native FP4 and microscaling ecosystems; NVFP4 and OCP MX formats; MXFP4/MXFP6; ternary/BitNet research; low-bit checkpoint distribution; vendor convergence around FP8/FP4; continued analog, photonic, and alternative-number-system research. |
| 2027 outlook | Roadmap and vendor targets such as next-generation accelerator families, MTIA deployment targets, HBM advances, and ongoing IEEE P3109 work. These remain forward-looking claims until independently verified. |

## 10. Standards, Dialects, and Evidence Discipline

- IEEE 754, OCP OFP8, OCP MX, and IEEE P3109 must be represented according to their actual scope and publication status.
- A working group or active standards project must not be described as a finalized standard.
- Vendor-specific variants must retain their own identifiers and numerical semantics.
- Peak FLOPS/TOPS must record precision, dense/sparse assumptions, and relevant measurement conditions.
- Vendor peak throughput is not equivalent to end-to-end image throughput, latency, energy, or cost.
- Roadmap announcements and vendor claims must remain labeled as such until independently demonstrated.
- Historical adoption must not be confused with invention of a numeric format.

## 11. HG-ESR-NET Integration Principles

1. **Hardware inclusivity:** do not make one accelerator vendor or hosted platform a prerequisite.
2. **Capability-driven execution:** select paths from detected hardware, software, operator, and model capabilities.
3. **Format identity:** preserve exact encoding, scale, packing, and dialect metadata.
4. **Model compatibility:** respect older architectures and checkpoint-specific constraints.
5. **Transparent precision:** report requested, effective, and accumulation precision.
6. **Validated fallback:** provide alternatives when native execution is unavailable, while disclosing conversion or emulation costs.
7. **Numerical correctness:** validate outputs and edge cases, not merely kernel launch success.
8. **Backend modularity:** keep SPM decoupled from individual inference engines and backend implementations.
9. **Future extensibility:** allow new standards, formats, accelerators, and processing paradigms to be integrated without redesigning the whole system.
10. **Workload relevance:** evaluate every path against image super-resolution quality, memory use, latency, throughput, and device constraints.

## 12. Validation Targets

Validation should cover, where relevant:

- Format encode/decode and round-trip behavior.
- Scale metadata, block ordering, packing, and checkpoint parsing.
- Operator-level support and numerical equivalence.
- Accumulation behavior and mixed-precision correctness.
- Overflow, underflow, NaN/Inf, saturation, and rounding edge cases.
- Image quality and consistency against a suitable reference precision.
- Memory footprint, peak memory, latency, throughput, and energy where measurable.
- CPU-only, mobile/edge, consumer GPU, datacenter accelerator, and multi-device execution paths.
- Graceful fallback when a device, driver, compiler, or kernel is missing.

## 13. Long-Term Outcome

SPM aims to make HG-ESR-NET adaptable to the full range of processing technologies in its research scope—from established FP32/FP16/INT8 paths to BF16, FP8, INT4, FP4 microscaling, codebook quantization, ternary methods, and emerging compute paradigms.

The roadmap is deliberately broader than today's hardware inventory. The implementation must remain evidence-driven: native support, backend-mediated support, conversion, emulation, and experimental integration are distinct capabilities and must be reported honestly.

**The Clarity Is The Road. The hardware changes; HG-ESR-NET adapts.**

---

## 14. Research Reference Index

The research foundation points to these primary source families. Exact versions and current status should be checked before implementation decisions:

- AlexNet and early GPU deep-learning research; cuDNN publications and documentation.
- TPU v1 architecture paper and Google TPU/BF16 documentation.
- NVIDIA Pascal, Volta, Turing, Ampere, Hopper, Blackwell, Tensor Core, and Transformer Engine documentation.
- Micikevicius et al., *Mixed Precision Training* and *FP8 Formats for Deep Learning*.
- OCP OFP8 specification and OCP Microscaling Formats (MX) specification.
- AMD Instinct/CDNA architecture documents and ROCm/Quark documentation.
- Dettmers et al., LLM.int8(), QLoRA, and 8-bit optimizer research.
- Frantar et al., GPTQ and SparseGPT; SmoothQuant; AWQ; SpQR; QuIP#; AQLM; QTIP; VPTQ.
- GGUF/GGML and llama.cpp documentation.
- BitNet b1.58 and related ternary-model research.
- IEEE 754 and IEEE P3109 project documentation.
- Posit arithmetic, takum arithmetic, DLFloat, Flexpoint, and LNS research.
- AWS Trainium, Microsoft Maia, Meta MTIA, Huawei Ascend, Intel Gaudi, Google TPU, and other vendor documentation.
- IBM HERMES, analog in-memory computing, SRAM-CIM, HBM-PIM, Loihi, BrainScaleS, and photonic-computing research.

> This roadmap consolidates the subject areas of **AI Processing 2010–2027: Semua Full Research** into an HG-ESR-NET engineering direction. It does not replace source-level verification, hardware-specific benchmarking, or implementation testing.


---

## 15. Native Video Processing and Reconstruction Roadmap

> Research foundation: video and temporal reconstruction research spanning 2010–2026, with 2027 directions treated as forecasts rather than established capabilities. This section expands HG-ESR-NET beyond image-only super-resolution. The inclusion of a method is a roadmap target, not a claim that the current release implements or validates it.

### 15.1 Scope and Terminology

HG-ESR-NET's video roadmap separates three related but technically different tasks. They may share media I/O, memory management, model adapters, and validation infrastructure, but they must not be collapsed into one model or one ambiguous “video upscaler” operation.

1. **Frame Interpolation (VFI):** synthesize one or more intermediate frames between observed frames to increase temporal sampling or create slow motion. It changes temporal resolution; it does not inherently increase spatial resolution.
2. **Framewise Image Super-Resolution (ImageSR on video):** apply an image super-resolution model to decoded video frames. This can increase spatial resolution, but independent per-frame inference does not by itself guarantee temporal consistency and can produce flicker or unstable detail.
3. **Space-Time Video Reconstruction (STVSR):** jointly reconstruct spatial and temporal information, such as increasing both frame rate and image resolution while using information across neighboring frames. Continuous space-time methods may represent frames at arbitrary timestamps or scales.

These tasks have different objectives, inputs, losses, failure modes, and evaluation metrics. A shared orchestration layer may coordinate them, but each requires a distinct engine contract.

### 15.2 Target Engine Architecture

The intended architecture is modular:

| Component | Responsibility | Boundary |
| --- | --- | --- |
| Direct Video Processing Engine (DVPE) | Native video decode-to-process-to-encode orchestration, stream scheduling, timestamp-aware frame delivery, and media metadata coordination. | Does not prescribe one neural architecture. |
| Frame Interpolation Engine (VFI) | Temporal frame synthesis between source frames. | Does not claim spatial upscaling unless explicitly composed with an SR stage. |
| Image Super-Resolution Engine (ImageSR) | Spatial enhancement of decoded frames, using existing image models and future video-aware adapters. | Per-frame execution may be used, but temporal consistency must be evaluated separately. |
| Space-Time Reconstruction Engine (STRE) | Joint spatial-temporal reconstruction using temporal context or continuous representations. | Must expose temporal window, scale, timestamp, and memory requirements. |
| Universal Memory & Recovery System (UMRS) | Bounded buffers, memory budgeting, backpressure, adaptive scheduling, device-aware allocation, and recoverable execution. | Shared infrastructure, not a neural model. |
| Media I/O and Mux Layer | Decode, encode, mux, and preserve supported streams and metadata. | Must validate timestamp and stream preservation rather than assuming raw frame pipes preserve them. |

A high-level processing path is:

```text
Input container
    │
    ▼
Demux + Decode (timestamp-aware)
    │
    ▼
DVPE: bounded frame/window scheduler
    │
    ├── VFI Engine ───────────────┐
    │                             │
    ├── ImageSR Engine ───────────┤
    │                             ├── Optional composed pipeline
    └── STRE Engine ──────────────┘
                                  │
                                  ▼
                         UMRS output scheduling
                                  │
                                  ▼
                     Encode + mux + stream validation
                                  │
                                  ▼
                           Output container
```

The orchestration layer must support independent operation and explicit composition. For example, interpolation followed by spatial SR is a possible pipeline, but its ordering, scale, temporal sampling, memory cost, and quality trade-offs must be user-visible and benchmarked. Joint STVSR is not equivalent to simply chaining two independent models.

### 15.3 Direct Video Processing and Memory Design

The video path must not depend on exporting every decoded frame as an individual PNG/JPEG file and then reloading those files as its processing interface. That file-per-frame intermediate workflow adds filesystem I/O, storage overhead, cleanup complexity, and avoidable memory pressure.

The target is direct streaming with bounded in-memory buffers:

- Decode frames incrementally and associate each frame with its presentation timestamp (PTS), duration where available, time base, and stream identity.
- Maintain only the temporal window required by the active engine, plus bounded prefetch and output queues.
- Permit framewise ImageSR inference on in-memory frames. “Framewise” describes the model's processing unit; it does not require writing each frame to a separate image file.
- Permit multi-frame windows for VFI and STRE, with explicit window size, overlap, padding, and boundary policy.
- Apply backpressure when downstream inference or encoding is slower than decoding.
- Release buffers as soon as no engine or output stage needs them.
- Avoid unbounded queues and whole-video tensor materialization.
- Make buffer sizes adaptive to frame dimensions, bit depth, channel count, batch/window size, model activation memory, device memory, and available host memory.
- Use tiling or patch-based execution only where the model supports it and where seams, overlap, and global context are validated.
- Keep temporary spill-to-disk, if ever supported, an explicit bounded fallback rather than the default frame transport mechanism.

**Timestamp and container correctness:** raw RGB/YUV frame pipes alone do not preserve all container timing and stream metadata. DVPE must retain a timestamp/time-base side channel or use a deeper media API integration. Variable frame rate (VFR), duplicate or irregular timestamps, audio, subtitles, rotation/display metadata, color primaries, transfer characteristics, matrix coefficients, pixel format, bit depth, and relevant side data must be handled explicitly. The mux stage must not invent constant frame timing when the source is variable-frame-rate.

### 15.4 Frame Interpolation Engine

#### 15.4.1 Functional Requirements

- Accept two or more timestamped source frames and synthesize intermediate temporal samples.
- Support configurable interpolation factor or target frame rate, subject to source timing and model limits.
- Handle motion boundaries, occlusion, disocclusion, motion blur, scene cuts, repeated frames, and fast motion.
- Expose interpolation count, timestamp policy, scene-cut behavior, and model choice.
- Provide a deterministic or reproducible mode where supported by the backend.
- Avoid assuming optical flow is mandatory for every architecture. Some methods estimate motion explicitly; others learn space-time features or use different representations.
- Detect or handle scene cuts so interpolation does not blend unrelated scenes.
- Preserve original frames when the selected mode requires it and define how synthesized timestamps are placed between source timestamps.

#### 15.4.2 Research Families and Milestones

| Period | Representative methods / direction | Engineering relevance |
| --- | --- | --- |
| 2010–2015 | Motion-compensated interpolation, phase-based methods, and early learned motion/reconstruction approaches. | Establishes motion estimation, warping, and temporal reconstruction foundations. |
| 2017 | Deep Voxel Flow; Adaptive Separable Convolution (SepConv). | Learned voxel/motion representation and adaptive convolutional reconstruction. |
| 2018 | Super SloMo; PhaseNet. | Multi-frame interpolation and phase-based learning directions. |
| 2019 | DAIN; AdaCoF. | Depth-aware flow projection and adaptive convolution kernels. |
| 2020 | FLAVR; 3D space-time convolution methods. | Learns temporal features from multiple frames; demonstrates that VFI need not always take optical flow as an explicit input. |
| 2021–2022 | EDSC, UPR-Net, VFIT, FILM. | Improved motion handling, feature interaction, and large-motion interpolation. |
| 2023–2024 | AMT, GIMM, MSEConv, VFIMamba. | Attention, generalizable motion representations, and state-space sequence modeling. Some methods still combine learned temporal modeling with flow/refinement components. |
| 2025–2026 | EDEN and LDF-VFI research directions. | Generative/transformer and learned feature-decomposition directions; require careful fidelity and compute evaluation. |
| 2027 outlook | More efficient generative interpolation, state-space and hybrid architectures, and improved high-resolution motion handling. | Forecast only; evaluate when papers, code, weights, and reproducible results become available. |

#### 15.4.3 Candidate Technology Families

- Optical-flow estimation, warping, and flow refinement.
- Adaptive separable convolution and learned dynamic kernels.
- Deformable convolution and offset-based sampling.
- 3D space-time convolution and multi-frame feature aggregation.
- Transformer-based temporal feature interaction.
- State-space sequence models and hybrid flow/state-space systems.
- Diffusion or other generative interpolation, with explicit controls for hallucination, temporal stability, and fidelity.

No single family should be assumed universally best. Model selection must account for motion magnitude, scene complexity, resolution, frame interval, memory, latency, and quality.

### 15.5 Framewise Image Super-Resolution on Video

#### 15.5.1 Functional Requirements

- Reuse compatible image SR architectures and checkpoints through the existing model-loading and adapter ecosystem.
- Process decoded frames directly from DVPE buffers; do not require per-frame PNG/JPEG export and reload.
- Support single-frame inference and bounded batching where memory and model semantics permit.
- Make scale factor, color handling, padding, tiling, alpha behavior, and output pixel format explicit.
- Keep image SR's spatial scale separate from any interpolation or temporal reconstruction factor.
- Offer optional temporal stabilization or video-aware refinement as a separate, measurable stage rather than silently altering the image SR model.
- Preserve a baseline mode that applies the same image model independently to each frame, so improvements from temporal methods can be measured against it.

#### 15.5.2 Research and Architecture Lineage

| Period | Representative methods / direction | Engineering relevance |
| --- | --- | --- |
| 2010–2013 | Sparse-representation and example-based single-image SR. | Early learned or sparse priors for spatial reconstruction. |
| 2014 | SRCNN. | Early end-to-end convolutional image SR. |
| 2016 | FSRCNN and ESPCN. | Efficient feature-space and sub-pixel upscaling. |
| 2017 | EDSR and related residual SR networks. | Stronger deep residual image reconstruction. |
| 2018 | RCAN and ESRGAN. | Channel attention and perceptual/adversarial reconstruction. |
| 2021 | Real-ESRGAN and SwinIR. | Practical real-world degradation modeling and Transformer-based image restoration/SR. |
| 2022 | HAT. | Hybrid attention for image restoration. |
| 2024 | MambaIR. | State-space approaches for image restoration. |
| 2025–2026 | Continued generative restoration, image/video consistency, and temporal stabilization research. | Candidate adapters and refinements; distinguish image-only evidence from video evaluation. |
| 2027 outlook | More efficient restoration backbones and temporal-consistency adapters. | Forecast, not a guaranteed architecture or capability. |

#### 15.5.3 Temporal Consistency Is a Separate Requirement

Independent framewise SR can produce detail that changes from frame to frame, even when the source scene changes only slightly. This may appear as flicker, texture boiling, edge instability, or inconsistent fine detail.

The roadmap therefore distinguishes:

- **Spatial fidelity:** whether the reconstructed frame matches the true high-resolution content.
- **Temporal consistency:** whether reconstructed details remain coherent over time.
- **Perceptual quality:** whether the result looks plausible to human observers.
- **Temporal stability:** whether the output changes smoothly.

These are related but not interchangeable. A method can be temporally stable and still be consistently wrong or hallucinate detail. Temporal stabilization must not be treated as proof of fidelity.

Research anchors include:
- *Is There Tradeoff between Spatial and Temporal in Video Super-Resolution?* (2020): https://arxiv.org/abs/2003.06141
- *Temporal Kernel Consistency for Blind Video Super-Resolution* (2021): https://arxiv.org/abs/2108.08305
- *StableVSR* (2023): https://arxiv.org/abs/2311.15908
- *Stably Wrong* (2026): https://arxiv.org/abs/2612.08166

### 15.6 Space-Time Video Reconstruction Engine (STRE)

#### 15.6.1 Functional Requirements

- Reconstruct spatial and temporal detail jointly from one or more low-resolution or temporally sparse observations.
- Support temporal context windows and define how boundaries, missing frames, and irregular timestamps are handled.
- Expose spatial scale, temporal scale, timestamp queries, and model-specific limits.
- Support fixed-grid video output and, where the architecture permits, continuous-time or arbitrary-timestamp reconstruction.
- Track whether the method is supervised, self-supervised, event-guided, implicit, generative, or hybrid.
- Distinguish true joint reconstruction from a pipeline that simply applies VFI and image SR sequentially.
- Provide explicit memory estimates and window/patch controls for high-resolution inputs.

#### 15.6.2 Research Families and Milestones

| Period | Representative methods / direction | Engineering relevance |
| --- | --- | --- |
| 2010–2012 | Early joint space-time super-resolution and single-video reconstruction research. | Establishes the joint spatial/temporal reconstruction problem. |
| 2020 | STARnet; Zooming Slow-Mo. | Joint spatiotemporal reconstruction and coupled spatial/temporal scaling directions. |
| 2021 | TMNet and related temporal multi-frame SR. | Multi-frame temporal information for spatial reconstruction. |
| 2022 | VideoINR; RSTT. | Implicit continuous space-time representations and recurrent/spatiotemporal Transformer approaches. |
| 2023 | MoTIF. | Motion-aware temporal implicit representations. |
| 2024 | SAFA and related attention-based space-time reconstruction. | Feature alignment and temporal/spatial fusion. |
| 2025 | BF-STVSR; EvEnhancer. | B-spline/Fourier representations and event-guided video enhancement directions. |
| 2026 | V3 / Video Fourier Fields; GS-STVSR. | Fourier-field and Gaussian-splatting-related space-time reconstruction research. |
| 2027 outlook | More efficient implicit representations, neural operators, event-guided methods, and hybrid 3D/4D representations. | Forecast only; require reproducible evidence and suitable deployment paths. |

#### 15.6.3 Candidate Technology Families

- Recurrent and multi-frame video SR networks.
- Spatiotemporal Transformers and temporal attention.
- Implicit neural representations (INR) for continuous space-time queries.
- Fourier features and Video Fourier Fields.
- B-spline and other continuous basis-function representations.
- Event-guided reconstruction where event-camera data is actually available.
- Gaussian Splatting-based video/space-time representations.
- Hybrid convolution, attention, state-space, and implicit-representation systems.

These approaches have different input assumptions and compute profiles. For example, event-guided methods require compatible event data; Gaussian Splatting methods may have representation and memory costs unlike conventional raster video SR. They must be optional architecture adapters, not universal prerequisites.

### 15.7 Shared Execution, Memory, and Recovery Requirements

UMRS must provide common resource management without erasing the different temporal needs of each engine.

- **Bounded temporal buffers:** configure frame count, bytes, and maximum look-ahead per engine.
- **Adaptive buffer scheduler:** schedule decode, inference, reconstruction, and encode stages according to measured throughput and memory pressure.
- **Backpressure:** stop or slow upstream stages before queues become unbounded.
- **OOM handling:** catch recoverable allocation failures where the backend exposes them; reduce batch/window size, retry with smaller tiles or chunks where semantically valid, release safe caches, and report when a retry changes execution behavior.
- **Recovery boundaries:** checkpoint completed output segments or safe processing boundaries where possible; do not silently corrupt or duplicate frames after recovery.
- **Device-aware placement:** allow CPU, GPU, NPU, or accelerator paths according to operator support and transfer costs.
- **Memory accounting:** track decoded frames, model weights, activations, temporal features, staging buffers, and encoder queues separately.
- **Concurrency controls:** avoid oversubscribing device memory through simultaneous engines or multiple large windows.
- **Graceful fallback:** allow lower batch size, smaller temporal window, tile-based inference, or a compatible backend when quality semantics remain valid. If a fallback changes quality or temporal context, disclose it.
- **Cancellation and cleanup:** release buffers and temporary resources reliably after cancellation or failure.

OOM recovery is not permission to discard arbitrary context. Any reduction in temporal window, overlap, precision, or scale must be recorded because it may change output quality.

### 15.8 Media Fidelity and Output Validation

The media pipeline must validate more than whether an output file was produced.

- Preserve or intentionally transform frame timestamps, time base, frame rate mode, and duration.
- Validate VFR behavior and avoid silently forcing constant frame rate.
- Preserve audio and subtitle streams when requested and supported.
- Preserve or correctly convert color range, matrix, primaries, transfer characteristics, bit depth, chroma subsampling, rotation, and pixel format.
- Check audio/video synchronization and output duration.
- Detect missing, duplicated, reordered, or incorrectly timestamped frames.
- Verify scene-cut handling and interpolation boundaries.
- Validate output container and codec compatibility.
- Report unsupported streams or metadata rather than silently dropping them.

### 15.9 Evaluation and Benchmark Plan

Use task-appropriate datasets and metrics. No single score can establish perceptual quality, temporal consistency, and source fidelity simultaneously.

| Track | Candidate datasets / test sources | Metrics and checks |
| --- | --- | --- |
| Frame interpolation | Vimeo-90K, UCF101, Middlebury, SNU-FILM, Adobe240 / GoPro high-frame-rate sequences. | PSNR, SSIM, LPIPS, interpolation error, motion-boundary and occlusion cases, runtime, memory. |
| Image SR | Set5, Set14, BSD100, Urban100, RealSR, and representative compressed real-world video clips. | PSNR, SSIM, LPIPS, DISTS, VMAF where appropriate, per-frame quality, flicker and detail stability. |
| Space-time reconstruction | Vid4, Vimeo-90K, GoPro/Adobe240-derived sequences, and benchmarks specifically designed for continuous STVSR. | Spatial and temporal reconstruction metrics, PSNR/SSIM/LPIPS, temporal warping error, tLPIPS where applicable, timestamp correctness, memory and runtime. |
| End-to-end video | Diverse codecs, bitrates, resolutions, frame-rate modes, bit depths, color spaces, motion levels, and scene cuts. | VMAF where suitable, A/V sync, frame count, PTS continuity, output duration, dropped/duplicated frames, peak memory, throughput and latency. |

Benchmark protocol requirements:
- Record source resolution, codec, bitrate, frame rate mode, bit depth, color format, and degradation assumptions.
- Compare against a clearly defined baseline, including framewise ImageSR when evaluating temporal methods.
- Report model/checkpoint version, code revision, backend, device, precision, tile/window size, and all preprocessing/postprocessing.
- Separate synthetic degradation benchmarks from real compressed footage.
- Do not compare scores across incompatible datasets or degradation protocols as if they were directly equivalent.
- Measure peak memory and end-to-end throughput, not just neural-network kernel time.
- Include visual inspection of motion boundaries, fine textures, repeated patterns, scene cuts, and fast motion.

### 15.10 Research Reference Index

The following papers and project pages are starting points for implementation research. Availability of source code, checkpoints, licenses, and reproducibility must be checked independently before integration.

**Frame interpolation**
- Deep Voxel Flow: https://arxiv.org/abs/1702.02463
- Adaptive Separable Convolution: https://arxiv.org/abs/1708.01692
- PhaseNet: https://arxiv.org/abs/1804.00884
- AdaCoF: https://arxiv.org/abs/1907.10244
- FLAVR: https://arxiv.org/abs/2012.08512
- VFIT: https://arxiv.org/abs/2111.13817
- AMT: https://arxiv.org/abs/2304.09790
- VFIMamba: https://arxiv.org/abs/2407.02315
- EDEN: https://arxiv.org/abs/2503.15831
- LDF-VFI: https://arxiv.org/abs/2601.14959

**Image super-resolution and restoration**
- SRCNN: https://arxiv.org/abs/1501.00092
- FSRCNN: https://arxiv.org/abs/1608.00367
- EDSR: https://arxiv.org/abs/1707.02921
- ESRGAN: https://arxiv.org/abs/1809.00219
- Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN
- SwinIR: https://arxiv.org/abs/2108.10257
- HAT: https://arxiv.org/abs/2205.04437
- MambaIR: https://arxiv.org/abs/2402.15648

**Space-time reconstruction**
- STARnet: https://github.com/alterzero/STARnet
- Zooming Slow-Mo: https://github.com/Mukosame/Zooming-Slow-Mo-CVPR-2020
- TMNet: https://github.com/cs-gangxu/tmnet
- VideoINR (CVPR 2022): https://openaccess.thecvf.com/content/CVPR2022/html/Chen_VideoINR_Learning_Video_Implicit_Neural_Representation_for_Continuous_Space-Time_Super-Resolution_CVPR_2022_paper.html
- VideoINR implementation: https://github.com/Picsart-AI-Research/VideoINR-Continuous-Space-Time-Super-Resolution
- MoTIF: https://github.com/sichun233746/MoTIF
- SAFA: https://github.com/megvii-research/WACV2024-SAFA
- BF-STVSR: https://openaccess.thecvf.com/content/CVPR2025/papers/Kim_BF-STVSR_B-Splines_and_Fourier---Best_Friends_for_High_Fidelity_Spatial-Temporal_Video_CVPR_2025_paper.pdf
- EvEnhancer: https://arxiv.org/abs/2505.04657
- V3 / Video Fourier Fields: https://arxiv.org/abs/2509.26325
- GS-STVSR: https://arxiv.org/abs/2604.18047

**Temporal consistency and fidelity**
- Spatial/temporal trade-off in video SR: https://arxiv.org/abs/2003.06141
- Temporal Kernel Consistency for Blind Video SR: https://arxiv.org/abs/2108.08305
- StableVSR: https://arxiv.org/abs/2311.15908
- Stably Wrong: https://arxiv.org/abs/2612.08166

### 15.11 Implementation Phases and Acceptance Gates

| Phase | Target | Acceptance gate |
| --- | --- | --- |
| V0 — Media foundation | DVPE streaming decode/encode, timestamp side channel, bounded queues, media metadata inventory, and baseline validation. | No per-frame image-file dependency; correct frame ordering/timing; A/V and metadata behavior tested. |
| V1 — ImageSR integration | Run existing compatible image SR models directly on decoded in-memory frames. | Spatial scale and color behavior correct; bounded memory; baseline quality reproducible; no unbounded frame accumulation. |
| V2 — UMRS hardening | Adaptive buffer scheduling, backpressure, memory accounting, OOM recovery, cancellation, and cleanup. | Stress tests across long clips and constrained memory; recovery does not silently reorder, lose, or duplicate frames. |
| V3 — VFI engine | Add one validated interpolation baseline, then compare additional architecture families. | Correct timestamp generation, scene-cut handling, interpolation quality, memory and throughput measurements. |
| V4 — Temporal ImageSR | Evaluate temporal stabilization and video-aware SR adapters against independent framewise ImageSR. | Demonstrated temporal improvement without unacceptable spatial fidelity loss or hidden hallucination. |
| V5 — STRE research prototype | Integrate a suitable joint or continuous space-time reconstruction architecture. | Correct input assumptions, reproducible benchmark, documented memory/compute envelope, and comparison with chained VFI + ImageSR. |
| V6 — Hardware/backend expansion | Add device-specific kernels and adapters through SPM and existing backend strategy. | Capability detection, numerical validation, fallback transparency, and end-to-end measurements on each supported target. |

Phases may overlap in research, but production integration must respect the acceptance gates. A paper, checkpoint, successful import, or single benchmark run is not sufficient evidence of production readiness.

Implementation status (Hanzet22-patch-3): V3 has the `InterpolationEngine` contract, the deterministic `LinearBlendVFI` baseline with scene-cut handling, and the FIRST neural adapter - `RifeOnnxVFI` (15.4.2's RIFE family) loads a user-supplied RIFE ONNX export (img0/img1/timestep signature, e.g. the MIT-licensed v4.17-lite on HuggingFace; weights are NOT shipped) behind the contract with /32 padding, BGR-RGB conversion, and signature validation; CLI via `--vfi_engine rife --vfi_model PATH_OR_URL`. Its synthesis quality is the model's own and is NOT claimed here - measuring it is the 15.9 benchmark's job. The SECOND neural adapter - `FilmOnnxVFI` (15.4.3's FILM family) - loads the Apache-2.0 ailia-models ONNX conversion (time/x0/x1 NHWC inputs, 27 outputs with the fused result named 'image'), pads symmetrically to max(64, ceil(side/32)*32) per the probe-derived crash boundary, and shares the CLI through --vfi_engine {linear-blend,rife,film} --vfi_model PATH_OR_URL; `--vfi_engine film` covered by its own 14-check suite (docs/research/FILM-ADAPTER.md records the research evidence and rejected candidates). AMT adapters remain future work. The A/B evidence (15.9): docs/research/VFI-QUALITY-EVIDENCE.md measures blend-vs-RIFE on synthetic scenes with a segmented MSD diagnostic - engines agree on contract and MAD-proxy for simple motion, differ in per-pair synthesis structure, and NEITHER number ranks correctness (no GT at t=0.5); the measurement upgrade path is the V4 research note's input-anchored TWE + scene-cut-aware aggregation.

Implementation status (Hanzet22-patch-3): V0/V1 and the V2 pipelined engine are implemented and tested. `realesrgan/video_engine.py` ships the cv2-scoped sequential decode → framewise ImageSR → encode stream on in-memory frames (bounded in-flight window ≤ 2 frames, no per-frame image files, fps preserved, written-vs-read frame-count validation, completed/partial/failed statuses with clean writer release on interruption) as the frozen correctness reference (§16.3), plus `process_video_pipelined()` — the same three stages on dedicated threads wired with the UMRS primitives of §15.7 (`realesrgan/video_umrs.py`): bounded channels with frame-count AND byte budgets and backpressure, an adaptive in-flight window re-sized once after warm-up from measured decode/infer throughput, per-pool memory accounting, OOM shrink-and-retry with adjustments recorded (§16.4, never silent), and cooperative cancellation — with decode == infer == write reconciliation so recovery cannot silently reorder, lose, or duplicate frames (the V2 gate), and a pixel-parity test against the sequential reference. The §15.3 timestamp/time-base side channel IS implemented — via the optional PyAV transport `realesrgan/video_av_transport.py` (per-frame PTS carried through decode → inference → encode on a 1/90000 time base, VFR delta patterns preserved, audio stream-copied packet-level, rotation and color primaries/transfer/matrix/range carried), verified end-to-end for CFR+audio, VFR, and interrupt-to-partial cases — and wired into the CLI via `--av_transport {cv2,av,auto}` (default `cv2`; `av` preserves PTS/VFR/audio at the cost of subtitles and >8-bit decode; `--vfi` and `--video_mode pipelined` still run on the cv2 transport with honest warnings, and manifest records name the transport plus `vfr_preserved`/`audio_copied`). V3 has the `InterpolationEngine` contract, the deterministic `LinearBlendVFI` baseline with scene-cut handling and linearly interpolated synthesized timestamps; the neural adapters the roadmap names (RIFE, FILM, AMT, §15.4.2/§15.4.3) are future work behind the same interface, so interpolation quality remains unproven. §15.8 exists as an importable validator layer (`realesrgan/video_validation.py`, `validate_video()`: opens / frame count / timestamps / duration / dimensions / pixel format / scene integrity / A-V sync) wired into the CLI through `--check-output` (§15.8: report, do not destroy), and §15.9 as a scoped benchmark harness (`scripts/video_benchmark.py`: PSNR, single-scale global-average SSIM, and the temporal_stability/motion_intensity MAD pair — explicitly no LPIPS/DISTS/VMAF and no ground-truth-referenced scores beyond PSNR/SSIM). Explicitly NOT satisfied yet: subtitle streams, frame-level side data beyond the display matrix, chapters/attachments, and >8-bit sources (decoded to 8-bit) even on the PyAV path; neural-VFI interpolation quality; temporal-consistency work (V4+); STRE (V5). The module docstrings carry the full honest-gap lists; do not cite this stack as "supports video" beyond those bounds (§15.12 rule 12).

### 15.12 Integration Rules and Non-Goals

1. Keep the existing image SR path working as a compatibility baseline while the native video pipeline matures.
2. Do not treat the legacy Real-ESRGAN video route as the architectural limit for HG-ESR-NET.
3. Do not require individual PNG/JPEG files as the transport layer between decode and inference.
4. Do not confuse in-memory framewise inference with file-per-frame processing.
5. Do not claim that frame interpolation increases spatial resolution.
6. Do not claim that independent ImageSR automatically provides temporal consistency.
7. Do not call a sequential VFI + ImageSR chain joint space-time reconstruction.
8. Do not claim that temporal smoothness proves reconstructed detail is correct.
9. Do not assume every VFI model requires optical flow or that every STVSR method supports arbitrary timestamps.
10. Keep model architecture, checkpoint license, code license, dataset license, and dependency license review as separate integration requirements.
11. Keep 2027 directions labeled as forecasts until implementation evidence exists.
12. Report supported combinations of model, backend, precision, device, input format, and media feature rather than using an unqualified “supports video” label.

**Video roadmap principle:** process the video as a timestamped stream, keep memory bounded, and choose the reconstruction engine according to whether the goal is temporal interpolation, spatial enhancement, or joint space-time reconstruction.


---

## 16. Image Inference Reliability and Execution Lifecycle

> Scope: operational reliability for the existing image super-resolution path. This section complements SPM (Sections 1–14), JAX Math (Section 8.1), and the native video pipeline (Section 15). It does not replace those architectures or claim that every safeguard is already implemented.

### 16.1 Resource Preflight and Workload Estimation

Before inference, the runtime should estimate whether the requested workload is reasonable for the available host and accelerator resources.

- Inspect input dimensions, channel count, bit depth, dtype, pixel count, file size, and image mode before allocating large tensors.
- Estimate working memory using model weights, input tensors, activations, tile dimensions, overlap/padding, output scale, batch size, and backend-specific overhead.
- Distinguish host RAM, accelerator memory, allocator-reserved memory, and memory used outside the framework allocator.
- Apply configurable image-size and pixel-count safeguards. Thresholds must be configurable and reported; do not silently resize or discard an input to pass preflight.
- Recommend or select a smaller tile/batch configuration only when the model's semantics permit it. Report the selected configuration and any quality-affecting change.
- Warn when an image is unusually large or when a full-frame path is likely to exceed the estimated budget.
- Keep preflight estimates separate from measured peak usage. Estimates are advisory until calibrated against real workloads and devices.

### 16.2 Stage-Level Memory and Performance Telemetry

The runtime should make resource behavior observable instead of treating inference as one opaque operation.

- Profile host RSS and peak RSS across model loading, preprocessing, inference, postprocessing, and output writing.
- Where supported, record accelerator memory allocated, reserved, peak allocated, peak reserved, allocation retries, and OOM counters.
- Track tile count, tile dimensions, overlap, batch size, model load time, per-stage duration, throughput, and total wall-clock time.
- Record device, backend, driver/runtime versions, precision, model architecture, checkpoint identity, and effective execution settings alongside benchmark results.
- Provide optional detailed allocator snapshots or traces for debugging. Profiling overhead and framework visibility limits must be documented.
- Do not equate framework-reported allocated memory with total device memory. External libraries, drivers, and other processes may allocate memory outside the framework allocator.
- Make telemetry optional and bounded so diagnostic history does not itself become a memory-growth problem.

### 16.3 Bounded Tile Execution and Buffer Lifecycle

Large-image processing must avoid unnecessary accumulation of completed tile tensors or full intermediate copies.

- Stream completed tile results into the output assembly/writer path where the selected algorithm allows it, rather than retaining every tile result in an unbounded list.
- Keep only the input regions, overlap context, active tile outputs, and assembly buffers required for the current processing window.
- Define explicit ownership and lifetime rules for input tensors, intermediate tensors, tile buffers, output buffers, and device-transfer staging memory.
- Release references to temporary tensors, arrays, decoded images, and buffers as soon as their last consumer has completed.
- Reuse buffers only when shape, dtype, device, layout, and synchronization requirements are compatible.
- Keep tile traversal deterministic and preserve global-coordinate alignment, overlap handling, padding, and edge behavior.
- Avoid claiming that deleting a Python reference immediately returns all reserved accelerator memory to the operating system; report allocator behavior accurately.
- Preserve a non-streaming reference path where useful for correctness comparisons.

### 16.4 Failure Classification and Recovery

The runtime must distinguish failures that look similar to the user interface but have different causes.

- Separate framework OOM exceptions, host-memory exhaustion, operating-system process termination, user cancellation, keyboard interruption, device/driver failures, invalid checkpoints, and ordinary input/output errors.
- Treat shell exit status 137 or an external Killed message as evidence of process termination, not as proof that Python caught a recoverable OOM exception.
- Distinguish a user-requested interrupt (for example, Ctrl+C) from an allocation failure or an externally terminated process.
- On recoverable OOM, retry only at safe boundaries and only with a documented adjustment such as smaller tiles or batches, reduced concurrency, or a compatible fallback.
- Record every retry and the configuration change that triggered it. Never silently lower precision, alter scale, reduce temporal context, or change model behavior.
- If the process is terminated externally and cannot run cleanup code, rely on durable progress records and output validation during the next run rather than claiming graceful recovery.
- Ensure cancellation and ordinary exceptions release resources through structured cleanup/finalization paths.

### 16.5 Transactional Output and Result Integrity

A completed inference must produce verifiable output, not merely a file with the expected name.

- Write each output to a temporary file in the destination filesystem, flush and close it, validate that it can be reopened and decoded, then replace the final destination using an atomic rename/replace operation where the filesystem supports the required semantics.
- Never expose a partially written final file as a completed result.
- Maintain a per-input processing record with source identity, output path, status, dimensions, scale, model/checkpoint identity, and failure reason.
- Reconcile discovered inputs, successfully processed inputs, skipped inputs, failed inputs, and validated outputs. Do not infer full completion from the number of files that happen to exist.
- Validate output readability, dimensions, channels, expected format, and non-zero file size; use checksums when reproducible artifact verification is needed.
- Mark interrupted runs and partial result sets explicitly. Resume only from validated outputs and safe processing boundaries.
- Prevent accidental overwrites unless the user selected an overwrite policy. Keep temporary artifacts distinguishable from completed outputs and clean them only when it is safe.
- Report both successful output count and unresolved input count so a partially completed batch cannot be mistaken for a complete run.

Implementation status (Hanzet22-patch-3): `--run_manifest` in `inference_realesrgan.py` writes the per-input processing record (status, classified reason, output path and dimensions, per-image seconds, EXIF flag) plus run-level reconciliation counts, atomically via `io_safe.write_json_atomic`. Failures are classified per §16.4 (`CUDA OOM` vs `runtime error` vs `not readable as an image` vs save-validation failure). The Colab batch runner (`scripts/colab_batch_runner.py`) maintains the batch-granularity records.

### 16.6 Inference Mode and Execution Semantics

- Use the framework's inference/evaluation execution mode where appropriate, while explicitly setting the model to evaluation mode when required.
- Keep inference-only execution separate from training or fine-tuning paths.
- Benchmark inference-mode changes against the existing reference path; do not assume a context manager automatically configures model evaluation behavior.
- Preserve deterministic or reproducible execution options where the backend supports them, and document operations that remain nondeterministic.
- Keep model loading, architecture inspection, preprocessing, inference, postprocessing, and saving as separately observable stages.

### 16.7 Image Inference Acceptance Gates

| Gate | Required evidence |
| --- | --- |
| Input preflight | Dimensions, channels, dtype, pixel count, and workload estimate are recorded before large allocations. |
| Memory profile | Host and accelerator usage are measured by stage; known telemetry blind spots are documented. |
| Bounded execution | Tile/batch buffers remain bounded on large inputs; no unbounded accumulation of completed tile tensors. |
| Failure classification | OOM, external termination, cancellation, interrupt, and I/O failure produce distinct statuses. |
| Recovery | A retry records its changed configuration and does not silently alter output scale or precision. |
| Output transaction | Final files are published only after temporary-write completion and integrity validation. |
| Batch accounting | Every discovered input is reconciled as completed, skipped, failed, or unresolved. |
| Regression | Results are compared against a reference path for dimensions, image quality, and expected processing semantics. |

---

## 17. Reproducible Google Colab Full Demo

> Target: a public, reproducible demonstration of the image inference workflow. This is a notebook and onboarding target, not a claim that a fully tested notebook already exists.

### 17.1 Notebook Deliverable

- Target path: notebooks/HG-ESR-NET-Full-Demo.ipynb.
- Provide a matching README entry and an Open in Colab badge only after the notebook has been committed and smoke-tested.
- Keep notebook cells ordered, restartable where practical, and explicit about which cells download models, install dependencies, upload inputs, run inference, and export results.
- Show the repository revision and dependency/runtime versions used by the run.
- Include a clean-runtime smoke test and a small sample workload before presenting the notebook as a verified public demo.

### 17.2 Runtime Setup and Dependency Boundaries

The discussed baseline setup includes cloning Hanzet22/HG-ESR-NET and installing the dependencies required by the selected image path:

- Spandrel for supported architecture discovery and model loading.
- Safetensors for .safetensors checkpoints.
- ONNX for ONNX model inspection or paths that explicitly enable ONNX execution.
- OpenModelDB for model discovery/metadata workflows where available.
- OpenCV headless, Pillow, tqdm, and PyYAML for image handling, progress, and configuration.

Dependency installation must be version-aware and tested against the selected Colab runtime. Do not install optional heavyweight components by default when the demo path does not use them.

- ONNX Runtime GPU is an optional backend path and must be installed and validated separately; installing the ONNX Python package alone does not provide GPU inference.
- GFPGAN is optional and must not be implied to be active in the default super-resolution workflow.
- The notebook must print a clear dependency/backend capability report and explain unavailable optional features instead of silently pretending they are enabled.

### 17.3 Checkpoint Selection and Inspection

The demo should support the checkpoint sources that are actually implemented and validated:

- Built-in or repository-provided model/checkpoint choices.
- A user-provided direct URL, with download and validation steps.
- A user-uploaded checkpoint file.
- The existing --dfl download workflow where supported by the selected command and model source.

Before inference, inspect and display the detected architecture, checkpoint format, native model scale, supported input/output constraints, and selected backend. Use the existing Spandrel universal loader and archs2/ fallback only for architectures those paths actually recognize.

Checkpoint parsing is not proof of successful inference. Validate architecture compatibility, tensor shapes, required operators, checkpoint integrity, and licensing/source metadata. Do not label ONNX or .ckpt as supported merely because the notebook installs an associated package; those formats require a working, tested adapter/runtime path.

Implementation status (Hanzet22-patch-3): the ONNX adapter/runtime path demanded above is now implemented. `RealESRGANer` routes .onnx files - detected by content magic bytes, never by file extension - to an ONNXRuntime adapter that reuses the existing padding, tiling, OOM-retry, and alpha pipeline; `load_sr_model` refuses ONNX bytes with an actionable message instead of a pickle error ("invalid load key, '\x08'"); frame-stacked video ONNX inputs (e.g. TSCUNet's 15-channel = 5-frame models) are rejected with an explicit explanation; and `--model_url` cache entries written with a wrong extension are renamed to the content-derived one on reuse. Verified by `test_onnx_path.py` (synthetic export) and an end-to-end CLI run of a real 2x image ONNX export (`--dfl` -> download -> ONNXRuntime -> output). The runtime is hardened (17.3 strict-model-contract discipline): multi-input, NHWC, fixed-batch != 1, and integer-I/O quantized exports are rejected with real diagnoses before any session is created; multi-output models load with a warning; execution providers, intra-op threads, and the graph-optimization level are user-controllable (`--onnx_providers/--onnx_threads/--onnx_graph_opt`) with unknown providers rejected by name instead of silently demoted; and a conformance suite (`test_onnx_conformance.py`) proves an INT8-quantized model runs end-to-end and that an official .onnx export matches its own .pth checkpoint at PSNR 96.8 dB / SSIM 1.0000.

### 17.4 User-Configurable Inference Workflow

Expose the following controls with safe defaults and explanatory labels:

- Input upload and an isolated upload/staging directory.
- Model/checkpoint selection and architecture inspection.
- Requested output scale, kept distinct from the model's native scale.
- Tile size and any supported overlap/padding controls.
- Precision selection, including FP32 when supported by the model/backend.
- Output format and destination.
- Optional advanced backend selection only when its runtime is detected and validated.

The notebook should show the effective configuration before starting inference. It must not silently replace the requested model, precision, scale, or backend.

### 17.5 Results, Preview, and Export

- Run inference through the repository's supported entry point rather than maintaining a separate, divergent implementation inside the notebook.
- Show progress, per-input status, and useful error messages.
- Preview original and processed outputs with dimensions and selected model metadata.
- Validate outputs before listing them as completed.
- Package validated results into a downloadable ZIP, using a clear run-specific filename.
- Include the processing manifest and a concise run summary in the export where practical.
- Explain how to retrieve individual outputs as well as the complete archive.

### 17.6 Clean Workspace and Data Handling

- Keep user uploads isolated from tracked repository samples and source files.
- If a clean input directory is required, clear only the dedicated temporary upload/staging directory created by the notebook; never delete repository content or user data without an explicit action.
- Explain that hosted notebook storage may be temporary and that users should download or deliberately persist results before the runtime ends.
- Do not embed credentials, private tokens, or personal data in notebook cells or committed configuration.
- Keep model downloads, user uploads, generated results, and temporary caches in clearly separated paths.

### 17.7 Demo Troubleshooting and Verification

Include troubleshooting for:

- Missing packages or incompatible runtime versions.
- Unsupported architecture or checkpoint format.
- Invalid/corrupted checkpoint downloads.
- Release-asset 404s: a wrong tag or asset name (hyphens vs underscores differ per release) surfaces as a clear ModelURLError with the release page link, not a raw urllib traceback.
- GPU unavailable or optional backend not installed.
- CUDA/accelerator OOM and tile-size adjustment.
- Host RAM exhaustion or runtime disconnection.
- Empty input directory, unsupported image mode, and failed output validation.
- Partial batches and ZIP export failures.

The notebook is considered ready for public promotion only after a clean-runtime test verifies dependency installation, checkpoint loading, architecture/scale inspection, one complete inference, output integrity, preview, ZIP creation, and download. A badge or README link is not evidence that those steps passed.

### 17.8 Colab Demo Acceptance Gates

| Gate | Required evidence |
| --- | --- |
| Reproducible setup | Fresh runtime installs the documented dependencies and reports versions. |
| Model inspection | A supported checkpoint is identified with correct architecture and native scale. |
| Inference | At least one documented sample completes through the repository's supported path. |
| Configuration | Tile, precision, output scale, and backend choices match the displayed effective configuration. |
| Output validation | Generated images reopen successfully and match expected dimensions and format. |
| Export | ZIP contains validated outputs and the run summary/manifest. |
| Failure handling | A documented unsupported or resource-constrained case returns a clear explanation. |
| Public launch | Notebook, README link, and Colab badge point to the committed and tested notebook. |

### 17.9 Research and Documentation References

- JAX image operations and resize methods: https://docs.jax.dev/en/latest/jax.image.html
- JAX resize semantics, antialiasing, and cubic/Lanczos/area methods: https://docs.jax.dev/en/latest/_autosummary/jax.image.resize.html
- JAX DLPack interoperability and copy/layout behavior: https://docs.jax.dev/en/latest/_autosummary/jax.dlpack.from_dlpack.html
- PyTorch CUDA memory management and allocator statistics: https://docs.pytorch.org/docs/stable/notes/cuda.html
- PyTorch CUDA memory snapshots and profiler visibility limits: https://docs.pytorch.org/docs/stable/torch_cuda_memory.html
- PyTorch inference mode and evaluation-mode distinction: https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html
- Python file replacement API: https://docs.python.org/3/library/os.html#os.replace

These references document specific APIs and constraints. They do not establish that HG-ESR-NET has already integrated or validated the corresponding implementation.

---

## 18. Cooperative Real-Time Hybrid JIT/AOT Execution and Rust Coordination Core

> Status: architectural roadmap target. This section defines the intended design and validation work; it does not claim that cooperative JIT/AOT execution, graph partitioning, or the Rust coordinator is already implemented. The approximate language split is a planning target, not a measured performance optimum.

### 18.1 Vision and Core Principle

HG-ESR-NET targets a cooperative execution system in which **JIT and AOT are both available during the same runtime and can participate in the same inference workload**. They are not mutually exclusive model-format routes, and the system must not assign a checkpoint format to one compilation path by default.

The intended design combines two complementary forms of parallelism:

1. **Graph partitioning:** divide a normalized computation graph into compatible regions or segments. A region may use a reusable AOT artifact, a JIT-compiled specialization, or a validated native/backend fallback.
2. **Parallel workload partitioning:** divide eligible graph regions or operators into independent tasks, tiles, chunks, or work units that can execute concurrently when dependencies, backend capabilities, and resource limits permit.

The runtime coordinator combines both forms of partitioning. A single inference graph may therefore contain AOT-executed regions and JIT-compiled regions, while independent tasks within eligible regions are scheduled in parallel. Dependencies must be preserved; concurrency is permitted only where the graph and tensor dataflow allow it.

**Cooperative does not mean blindly duplicating the same inference twice.** The default target is complementary execution of distinct graph regions or independent work units. Duplicate execution of identical work may be retained as an optional diagnostic or comparison mode, not as the default production path.

### 18.2 Format-Neutral Model and Graph Front End

- Keep checkpoint parsing and architecture discovery separate from execution-path selection.
- Accept the model representations and checkpoint formats supported by validated loader/backend adapters, including applicable paths for .pth, .safetensors, .ckpt, and .onnx.
- Normalize supported models into an inspectable graph or intermediate representation (IR), while preserving model weights, operator semantics, tensor metadata, and backend-specific constraints.
- Treat a file extension as storage/interchange metadata, not as proof that a model is compilable or executable by a particular engine.
- Do not impose rules such as ".pth/.safetensors = JIT" or ".onnx = AOT". Either execution path may be available only when the corresponding graph, compiler, runtime, and hardware capabilities are validated.
- Preserve a native framework/backend path for unsupported graph regions and provide explicit per-region fallback rather than requiring every operator to be compiled by one engine.

### 18.3 Cooperative Execution Architecture

The target pipeline is:

1. **Universal Model Loader:** inspect checkpoint, architecture, weights, operators, and model metadata.
2. **Graph Normalizer and Capability Analyzer:** build or obtain the supported graph representation; identify operator support, tensor shapes/ranks, precision requirements, layouts, side effects, and backend constraints.
3. **Graph Partitioner:** identify compilable regions and boundaries. Preserve producer-consumer edges and define the tensors passed between regions.
4. **JIT Compilation Path:** compile or specialize eligible regions at runtime when required by dynamic behavior, unseen shapes, or unavailable compatible artifacts. Cache successful specializations using a complete compatibility key.
5. **AOT Artifact Path:** load and execute compatible precompiled regions. Support parameterized/dynamic-shape artifacts where the compiler and backend can validate shape constraints at invocation time.
6. **Rust Runtime Coordinator:** coordinate graph partitions, task queues, dependency events, scheduling, resource budgets, buffer lifetimes, artifact metadata, and telemetry.
7. **Unified Inference Runtime:** join completed region outputs according to graph dependencies and expose one consistent inference contract to the rest of HG-ESR-NET.

JIT compilation may proceed asynchronously while independent AOT-ready work executes, provided compilation does not contend unsafely for device resources or block a required dependency. A dependent task must wait for its producer outputs and required compilation artifact to become ready.

### 18.4 Two-Level Partitioning and Scheduling

#### 18.4.1 Graph-Level Partitioning

- Group supported operators into regions where compiler/backend boundaries are compatible.
- Keep unsupported operators or operations with incompatible semantics on a validated native path.
- Consider shape dynamism, tensor rank, data-dependent control flow, operator support, precision, memory layout, and backend transfer costs.
- Minimize unnecessary graph fragmentation: tiny regions can increase dispatch, synchronization, and tensor-transfer overhead.
- Record every partition boundary and its input/output tensor contract.
- Permit mixed execution within one model graph without silently changing output semantics.

#### 18.4.2 Workload-Level Partitioning

- Split eligible regions into independent tasks, tiles, chunks, or other bounded work units.
- Preserve all read/write dependencies and prevent overlapping writes unless the operation explicitly defines a safe reduction or merge.
- Schedule independent tasks concurrently across supported CPU/GPU/backend resources.
- Use task granularity appropriate to the operation; avoid excessively small tasks whose scheduling and FFI overhead exceeds useful work.
- Apply load balancing when task durations or input regions vary.
- Use bounded queues and backpressure so parallelism cannot create unbounded host or accelerator memory growth.

#### 18.4.3 Event and Dependency Model

- Represent producer-consumer relationships as a dependency DAG.
- Use completion events or equivalent synchronization primitives to release downstream work only when its required inputs are ready.
- Support asynchronous task completion and backend stream/event synchronization where available.
- Avoid global barriers when only a subset of downstream work depends on a completed producer.
- Keep synchronization metadata explicit and measurable; do not assume that independent host tasks are automatically independent GPU tasks.

### 18.5 JIT and AOT Cooperation Policy

- **AOT-first where compatible:** reuse a validated artifact when its graph, weights, compiler/runtime, backend, precision, shape constraints, and target device match.
- **JIT where specialization is needed:** compile eligible regions when no compatible artifact exists or runtime behavior requires specialization.
- **Dynamic-shape AOT where possible:** investigate parameterized artifacts for cases where tensor rank and graph constraints are known while dimension sizes vary.
- **JIT fallback where required:** use runtime compilation for regions that cannot be safely generalized or compiled ahead of time.
- **Asynchronous artifact preparation:** where practical, compile or warm up future specializations while independent inference work proceeds.
- **Per-region fallback:** if compilation fails or an artifact is incompatible, route only the affected region to a validated alternative path when graph semantics allow it.
- **No silent substitution:** report the actual path used for each region and the reason for fallback or recompilation.

The design must distinguish **compilation timing** from **task-dispatch timing**. AOT compilation means producing an executable artifact before the relevant runtime invocation; JIT compilation occurs on demand at runtime. Some runtimes also use "JIT/AOT launch" to describe when tasks are placed into worker queues. Those are related scheduling concepts, but they are not interchangeable definitions of JIT/AOT compilation. HG-ESR-NET must document which meaning applies to each subsystem.

### 18.6 Real-Time Coordinator and Runtime Adaptation

The coordinator should make decisions using current, observable conditions rather than a fixed file-extension rule:

- Current input dimensions, tensor shapes/ranks, batch/workload size, and task estimates.
- Graph-region compatibility and availability of compiled artifacts.
- Device and backend capability, compiler/runtime versions, and supported operators.
- Host RAM, accelerator memory, memory bandwidth, queue depth, and active work.
- Compilation cost, dispatch overhead, transfer cost, synchronization cost, and measured task latency.
- Precision policy and numerical compatibility requirements.
- Cancellation, failure, retry, and resource-pressure state.

The coordinator may adapt scheduling and choose among compatible paths at runtime. It must not switch a region to a semantically incompatible artifact or change precision, scale, or output behavior without an explicit policy and validation.

"Real-time" here means that both execution paths participate in runtime coordination and that scheduling responds to live workload/resource state. It does not promise zero compilation latency, hard real-time deadlines, or uninterrupted execution on every device. Compilation, cache misses, transfers, and synchronization remain measurable costs.

### 18.7 Rust Coordination Core and Language Boundary

**Planning target: approximately 20% Rust and 80% Python by project code composition.** This is an architectural allocation target, not a measured optimum or a claim that Rust should own 20% of inference compute.

Rust is intended to provide the coordination and systems layer:

- Graph/task scheduling data structures and work queues.
- Dependency DAG bookkeeping, event state, and synchronization coordination.
- Graph-region dispatch and task lifecycle management.
- Resource budgeting, backpressure, and buffer-lifetime metadata.
- Compilation-artifact registry and compatibility-key management.
- Runtime telemetry aggregation and structured execution status.
- Coarse-grained interfaces between the coordinator and Python/backend runtimes.

Python remains the primary model and framework integration layer:

- Universal model loading, Spandrel and architecture adapters.
- PyTorch, JAX, ONNX, and other framework/backend integration.
- Graph capture/export and compiler API integration where exposed by those frameworks.
- Model-specific preprocessing, inference semantics, postprocessing, and user-facing APIs.
- Backend-specific tensor execution and GPU kernel invocation.

Rust must not reimplement framework model loading or GPU tensor kernels merely to meet a percentage target. Keep FFI boundaries coarse-grained: dispatch regions or batches of tasks rather than crossing the language boundary for every small tensor operation. Avoid unnecessary tensor copies, host/device round trips, and ownership ambiguity. Use explicit buffer handles, lifetimes, cancellation semantics, and error propagation.

The final language ratio may change if profiling, maintainability, portability, or backend API constraints justify it. Any deviation should be evidence-based and documented.

### 18.8 Compilation Artifact Registry and Cache Safety

Each reusable artifact should record enough metadata to prevent unsafe reuse:

- Normalized graph/region identity and graph version.
- Model architecture identity and relevant weight/checkpoint hash.
- Operator set, compiler pipeline, compiler version, and compiler options.
- Runtime/backend version, device architecture, and relevant driver/runtime compatibility.
- Input/output dtype, accumulation precision, layout, alignment, and quantization metadata.
- Static or dynamic shape constraints, rank constraints, and specialization guards.
- Required libraries, kernel capabilities, and ABI/interface version.
- Artifact integrity hash and creation/validation status.

Cache lookup must validate the full compatibility key. Invalidate or quarantine artifacts when relevant graph, weights, compiler, runtime, backend, device target, precision, or ABI metadata changes. Do not treat a filename or model name as a sufficient cache key.

### 18.9 Memory, Concurrency, and Failure Safety

- Estimate memory before admitting concurrent tasks; include inputs, outputs, intermediate tensors, compiler workspaces, and cached artifacts.
- Enforce bounded in-flight tasks, bounded queues, and backpressure.
- Reuse buffers only when dependency/lifetime analysis proves that their previous contents are no longer needed.
- Track host and device allocations separately and avoid unnecessary tensor materialization.
- Coordinate concurrent backend streams with explicit events or supported synchronization APIs.
- Ensure JIT compilation does not consume resources required by latency-critical inference without an explicit resource policy.
- Support cancellation and cleanup without leaving stale task state or invalid buffer references.
- Classify compilation failure, artifact mismatch, backend failure, OOM, cancellation, and synchronization timeout distinctly.
- Retry only with a recorded, validated change in execution policy; never silently change requested scale, precision, or model.
- Keep partial results isolated until all required graph dependencies and output-integrity checks succeed.

### 18.10 Observability and Benchmark Requirements

Record per-run and, where practical, per-region metrics:

- Selected execution path and reason: JIT, AOT, native fallback, or mixed.
- Graph partition count, task count, task granularity, and dependency/event count.
- Compilation time, cache hit/miss, artifact load time, warm-up time, and recompilation count.
- Queue wait, dispatch, synchronization, transfer, and execution time.
- Peak host RAM and accelerator memory, in-flight task count, and buffer reuse.
- Per-region latency, end-to-end latency, throughput, and failure/recovery status.
- Output dimensions, selected precision, numerical drift, and image-quality metrics.

Benchmark at least these execution configurations where supported:

1. Native/uncompiled baseline.
2. JIT-only.
3. AOT-only.
4. Cooperative graph partitioning with JIT and AOT regions.
5. Cooperative graph partitioning plus parallel workload partitioning.
6. Cooperative mode with asynchronous compilation/artifact preparation.
7. Controlled fallback and resource-pressure scenarios.

Use representative image sizes, model architectures, dynamic/static shape patterns, tile sizes, precision modes, and CPU/GPU/backend targets. Separate cold-start from warm-cache measurements. Report compilation overhead and end-to-end latency, not only kernel time. Compare output correctness and image quality as well as speed and memory. No speedup or memory reduction should be claimed until measured against the same workload and hardware.

### 18.11 Acceptance Gates and Implementation Phases

| Phase | Deliverable | Acceptance evidence |
| --- | --- | --- |
| 1. Execution contract | Unified graph/region/task metadata and backend-neutral execution contract | Documented tensor semantics, dependency rules, error model, and reference tests |
| 2. Graph analysis | Graph normalization, capability analysis, and region partitioning | Supported/unsupported regions correctly identified; boundaries preserve outputs |
| 3. Separate execution paths | Independently validated JIT and AOT region execution | Correctness, cache behavior, shape constraints, and reproducible measurements |
| 4. Rust coordinator prototype | Coarse-grained Rust/Python interface, queues, events, and bounded resource accounting | No unnecessary tensor copies; lifecycle and cancellation tests pass |
| 5. Cooperative graph execution | JIT and AOT regions participate in one inference graph | Dependency correctness, mixed-path output parity, and explicit fallback evidence |
| 6. Parallel workload execution | Independent tasks run concurrently within eligible regions | Correct synchronization, bounded memory, and measured scaling |
| 7. Real-time adaptation | Runtime policy responds to shape, cache, device, and resource state | Reproducible policy decisions, telemetry, and safe fallback under changing workloads |
| 8. Production qualification | Hardware/backend matrix and regression suite | Cold/warm benchmarks, quality parity, memory limits, failure recovery, and documented limitations |
| 9. Multi-device orchestration | One graph's regions scheduled across eligible devices (CPU and accelerators) with device-neutral handoff | Measured cross-device dispatch, parity vs single-device, explicit unsupported-device fallback, and per-tile device telemetry |
| 10. Stable public execution API | Versioned public API surface for the execution engine with documented compatibility guarantees | Frozen public symbol set with tests, documented usage, deprecation policy, and release-hardening evidence |

A phase is not complete because the code compiles or a single benchmark is faster. Each gate requires correctness, compatibility, resource-safety, and reproducible evidence.

Implementation status (Hanzet22-patch-3): the execution engine is implemented and tested per the V1.4.1-V1.5.7 arc (see VERSION.md) — 10 phases with the Rust coordinator, SPM-driven precision, benchmark harness, qualification script, and the frozen public API.

### 18.12 Non-Goals and Design Guardrails

- Do not bind JIT/AOT selection to checkpoint extension.
- Do not require every operator to be compiled by the same engine.
- Do not assume all graph partitions can execute concurrently.
- Do not run duplicate full-model inference by default merely to keep both paths busy.
- Do not move GPU kernels or framework internals into Rust without a measured reason and a maintainable backend interface.
- Do not assume dynamic-shape AOT is universally possible; it depends on compiler constraints and operator support.
- Do not claim hard real-time guarantees or zero-latency compilation.
- Do not claim performance gains before end-to-end benchmarks.
- Do not mark any target as implemented until its acceptance gate has passed.

### 18.13 Research and Technical References

- MPK, *A Compiler and Runtime for Mega-Kernelizing Tensor Programs*, USENIX OSDI 2026: https://www.usenix.org/conference/osdi26/presentation/cheng
  - Relevant design concepts: task-level dependency graphs, event-driven scheduling, parallel task execution, and hybrid JIT/AOT task launch. Its task-launch terminology must not be conflated with compilation timing.
- DLCB, *Ahead-of-Time Compilation for Dynamic Deep Learning*, arXiv:2610.10547 (2026): https://arxiv.org/abs/2610.10547
  - Relevant design concepts: static AOT, parameterized dynamic-shape AOT, JIT fallback for unknown-rank cases, graph-region compilation, and specialization caching.
- PyTorch, Dynamic Shapes: https://docs.pytorch.org/docs/stable/torch.compiler_dynamic_shapes.html
  - Relevant constraints: symbolic dimensions, shape specialization, dynamic-shape annotations, and recompilation behavior.
- Nimble, *Lightweight and Parallel GPU Task Scheduling for Deep Learning*, NeurIPS 2020: https://proceedings.neurips.cc/paper/2020/hash/5f0ad4db43d8723d18169b2e4817a160-Abstract.html
  - Relevant design concepts: concurrent GPU task scheduling and explicit cross-stream synchronization.

These references provide design patterns and implementation constraints, not proof that HG-ESR-NET has implemented the same systems or will achieve the same results.
