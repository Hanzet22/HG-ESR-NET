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
