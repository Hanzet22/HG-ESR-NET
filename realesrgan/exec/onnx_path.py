"""AOT execution path backed by ONNX Runtime (ROADMAP 18.5, Phase 3).

The measured findings B2/B4 drive this module: the ONNX artifact is the
fastest warm path (1.44x) with a cheap cold start, but only when exported
with dynamic spatial axes - a static-shape export rejects the real pipeline's
edge tiles (148 vs 138). Every invocation returns the actual path used and a
classified error kind on failure; numerical drift against the native path is
measured, never hidden (18.10).
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from collections import OrderedDict
from pathlib import Path

from .artifacts import ArtifactKey, ArtifactRecord, sha256_of_file
from .contracts import ExecutionDecision, ExecutionErrorKind, ExecutionPath

ONNX_OPSET = 17
DEFAULT_DRIFT_TOLERANCE = 0.05
MAX_CACHED_SESSIONS = 4

_session_cache = OrderedDict()
_session_stats = {'hits': 0, 'misses': 0, 'evictions': 0}
_invoke_stats = {'zero_copy_runs': 0, 'bound_after_copy_runs': 0, 'copied_runs': 0}


def weights_hash(model):
    """Deterministic hash of a module's weights (part of the 18.8 key)."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode('utf-8'))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def export_dynamic_onnx(model, example_input, out_path):
    """Export with symbolic height/width axes (finding B4).

    Runs under ``torch.no_grad()``: an export is pure inference tracing, but
    with grad mode left on the tracer retains every block's activations in
    the autograd graph and a deep generator (23-block 8x RRDBNet measured at
    over 4 GB peak vs about 1.2 GB with the guard) can exhaust a bounded
    memory cgroup and get OOM-killed mid-export.

    Returns a small metadata dict describing the artifact. Raises on export
    failure - a failed export produces no artifact and no registry entry.
    """
    with torch.no_grad():
        torch.onnx.export(
            model,
            example_input,
            str(out_path),
            opset_version=ONNX_OPSET,
            input_names=['input'],
            output_names=['output'],
            dynamo=False,
            dynamic_axes={
                'input': {
                    2: 'height',
                    3: 'width'
                },
                'output': {
                    2: 'height',
                    3: 'width'
                }
            })
    return {'artifact_path': str(out_path), 'opset': ONNX_OPSET, 'dynamic_axes': True}


def export_static_onnx(model, example_input, out_path):
    """Export a fully static-shape artifact pinned to the example's shape (18.5).

    The parameterized counterpart of ``export_dynamic_onnx``: no symbolic
    axes, the graph's input is exactly ``example_input``'s shape. Measured on
    the reference harness (torch 2.16 cpu + ORT 1.32, RRDBNet f32b4, ABAB
    interleaved) static and dynamic invoke latency are equal within noise -
    on CPUExecutionProvider a static graph buys nothing - so static artifacts
    exist for the shape-constraint contract (18.5: the backend validates
    shape constraints at invocation time) and for backends where pinning
    does help; they are opt-in, never a silent default.

    Returns a small metadata dict describing the artifact. Raises on export
    failure - a failed export produces no artifact and no registry entry.
    """
    shape = list(example_input.shape)
    with torch.no_grad():
        torch.onnx.export(
            model,
            example_input,
            str(out_path),
            opset_version=ONNX_OPSET,
            input_names=['input'],
            output_names=['output'],
            dynamo=False)
    return {'artifact_path': str(out_path), 'opset': ONNX_OPSET, 'dynamic_axes': False, 'shape': shape}


def shape_constraint_reason(session, input_tensor):
    """Check one input against the session's declared shape constraints (18.5).

    The invocation-time half of the dynamic-shape AOT contract: the artifact
    declares which axes are free (symbolic) and which are pinned (static
    integers); this validates rank and every pinned axis before the feed so
    a violation is reported with a precise reason instead of a raw ORT
    error. Returns ``None`` when the input satisfies the constraints, else a
    human-readable reason string. A session whose input metadata exposes no
    usable shape (custom backends, test doubles) skips the pre-check and is
    judged by the backend itself - the check never blocks an input it cannot
    understand.
    """
    try:
        declared = list(session.get_inputs()[0].shape)
    except (AttributeError, IndexError, TypeError):
        return None
    actual = list(input_tensor.shape)
    if len(declared) != len(actual):
        return f'rank mismatch: artifact input rank {len(declared)} vs feed rank {len(actual)}'
    for axis, (d, a) in enumerate(zip(declared, actual)):
        if isinstance(d, int) and d > 0 and d != a:
            return f'static dim mismatch on axis {axis}: artifact requires {d}, feed is {a}'
    return None


def open_session(onnx_path, intra_op_threads=None):
    """Open or reuse a validated ORT session for one artifact (18.6, V1.5.5).

    Sessions are cached per (artifact path, stat stamp, intra_op_threads) in
    a bounded LRU (``MAX_CACHED_SESSIONS``) with hit/miss/eviction counters:
    once artifact re-export left the warm path (V1.5.4), opening a fresh ORT
    session per executor instantiation became the remaining warm cost. The
    stat stamp in the key means a re-exported artifact at the same path is
    never served from a stale session, and ORT sessions are documented
    thread-safe for concurrent ``run`` calls so executor workers may share
    one. Evictions are recorded, never silent.
    """
    import onnxruntime as ort

    resolved = Path(onnx_path).resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns, stat.st_size, None if intra_op_threads is None else int(intra_op_threads))
    cached = _session_cache.get(key)
    if cached is not None:
        _session_cache.move_to_end(key)
        _session_stats['hits'] += 1
        return cached
    options = ort.SessionOptions()
    if intra_op_threads is not None:
        if int(intra_op_threads) < 1:
            raise ValueError(f'intra_op_threads must be >= 1, got {intra_op_threads!r}')
        options.intra_op_num_threads = int(intra_op_threads)
    providers = [provider for provider in ort.get_available_providers() if provider != 'TensorrtExecutionProvider']
    session = ort.InferenceSession(str(resolved), sess_options=options, providers=providers)
    _session_cache[key] = session
    _session_stats['misses'] += 1
    while len(_session_cache) > MAX_CACHED_SESSIONS:
        _session_cache.popitem(last=False)
        _session_stats['evictions'] += 1
    return session


def session_cache_stats():
    """Hit/miss/eviction counters of the bounded ORT session cache (18.10)."""
    return dict(_session_stats)


def reset_session_cache():
    """Drop every cached session and zero the counters (tests, policy resets)."""
    _session_cache.clear()
    _session_stats.update(hits=0, misses=0, evictions=0)


def _invoke_zero_copy(session, input_name, input_tensor):
    """Bind one fp32 CPU tensor straight into the session and run it (B10, V1.5.6).

    The input is bound at the tensor's own data pointer and the output is
    read back as a zero-copy view of the ORT-allocated buffer (measured:
    ``OrtValue.numpy()`` shares memory with the underlying PyCapsule-owned
    buffer, and the view stays valid after the binding is collected). A
    strided tile crop is made contiguous first and that materialized copy is
    counted separately - honesty applies to copies too. Returns ``None``
    when the tensor is ineligible (non-CPU or non-fp32), leaving the choice
    of the recorded fallback to ``invoke``.
    """
    tensor = input_tensor.detach()
    if tensor.device.type != 'cpu' or tensor.dtype is not torch.float32:
        return None
    contiguous = tensor.is_contiguous()
    if not contiguous:
        tensor = tensor.contiguous()
    binding = session.io_binding()
    binding.bind_input(input_name, 'cpu', 0, np.float32, list(tensor.shape), tensor.data_ptr())
    output_name = session.get_outputs()[0].name
    binding.bind_output(output_name, 'cpu')
    session.run_with_iobinding(binding)
    output = torch.from_numpy(binding.get_outputs()[0].numpy()).float()
    if contiguous:
        _invoke_stats['zero_copy_runs'] += 1
    else:
        _invoke_stats['bound_after_copy_runs'] += 1
    return output


def invoke(session, input_tensor, zero_copy=True):
    """Run one input through an ORT session, returning a torch tensor.

    Default is the IOBinding feed (finding B10's zero-copy target): a
    contiguous fp32 CPU tensor is bound at its own data pointer - no numpy
    conversion, no hidden internal copy - and the output comes back as a
    measured zero-copy view of the ORT-allocated buffer. Inputs that need a
    cast (fp16 session input, non-fp32 tensor, non-CPU tensor) fall back to
    the copied numpy feed, and every run is counted in ``invoke_stats`` so
    which feed actually happened is never guessed. The output is returned
    as a float32 torch tensor so stitching and drift math stay in fp32
    accumulation regardless of the artifact's storage precision.
    """
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    input_type = getattr(input_meta, 'type', None) or 'tensor(float)'
    binder = getattr(session, 'io_binding', None)
    if zero_copy and binder is not None and input_type != 'tensor(float16)':
        bound = _invoke_zero_copy(session, input_name, input_tensor)
        if bound is not None:
            return bound
    _invoke_stats['copied_runs'] += 1
    feed = input_tensor.detach().cpu().numpy()
    if input_type == 'tensor(float16)':
        feed = feed.astype(np.float16)
    results = session.run(None, {input_name: feed})
    return torch.from_numpy(np.asarray(results[0])).float()


def invoke_stats():
    """Zero-copy / copy feed counters of the IOBinding invoke path (18.10)."""
    return dict(_invoke_stats)


def reset_invoke_stats():
    """Zero the invoke feed counters (tests, policy resets)."""
    _invoke_stats.update(zero_copy_runs=0, bound_after_copy_runs=0, copied_runs=0)


def max_abs_drift(native_output, aot_output):
    """Measured numerical drift between the native and AOT outputs (18.10)."""
    a = np.asarray(native_output, dtype=np.float64)
    b = np.asarray(aot_output, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f'shape mismatch in drift check: {a.shape} vs {b.shape}')
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def prepare_aot_region(model,
                       example_input,
                       graph_id,
                       arch_name,
                       registry,
                       cache_dir,
                       dtype_key='fp32',
                       device_class='cpu',
                       intra_op_threads=None,
                       compiler_version='onnxruntime',
                       shape_signature=''):
    """Export, register, and open the AOT artifact for one region (18.5 AOT-first).

    Cold path: export with dynamic axes (or a static export pinned to the
    example's shape when ``shape_signature`` is given), register with the
    full compatibility key, record the decision reason. Warm path: full-key
    lookup with integrity verification, then open the cached artifact. Both
    paths return an `ExecutionDecision` reporting what actually happened.
    """
    shape_mode = 'static' if shape_signature else 'dynamic'
    key = ArtifactKey(
        graph_id=graph_id,
        arch_name=arch_name,
        weights_hash=weights_hash(model),
        compiler='onnx',
        compiler_version=compiler_version,
        dtype_key=dtype_key,
        shape_mode=shape_mode,
        device_class=device_class,
        shape_signature=shape_signature)
    cached = registry.lookup(key)
    if cached is not None:
        session = open_session(cached.artifact_path, intra_op_threads=intra_op_threads)
        decision = ExecutionDecision(
            region_id=graph_id, path=ExecutionPath.AOT, reason='compatible artifact found in registry (warm cache hit)')
        return session, cached, decision

    cache_dir_path = Path(cache_dir)
    cache_dir_path.mkdir(parents=True, exist_ok=True)
    if shape_mode == 'static':
        artifact_path = cache_dir_path / f'{graph_id}_{key.weights_hash[:16]}_{shape_signature}.static.onnx'
        metadata = export_static_onnx(model, example_input, artifact_path)
    else:
        artifact_path = cache_dir_path / f'{graph_id}_{key.weights_hash[:16]}.onnx'
        metadata = export_dynamic_onnx(model, example_input, artifact_path)
    conversion_note = ''
    if dtype_key == 'fp16':
        from .precision import convert_aot_fp16

        fp16_path = cache_dir_path / f'{graph_id}_{key.weights_hash[:16]}.fp16.onnx'
        ok, approach, detail = convert_aot_fp16(artifact_path, fp16_path)
        if not ok:
            decision = ExecutionDecision(
                region_id=graph_id,
                path=ExecutionPath.FALLBACK,
                reason=f'fp16 conversion failed ({detail}); no artifact registered for fp16')
            return None, None, decision
        artifact_path = fp16_path
        metadata = dict(metadata, artifact_path=str(fp16_path), fp16_converter=approach)
        conversion_note = f'; fp16 graph converted via {approach} (converted execution, fp32 accumulation)'
    elif dtype_key == 'int8':
        from .precision import convert_aot_int8

        int8_path = cache_dir_path / f'{graph_id}_{key.weights_hash[:16]}.int8.onnx'
        ok, approach, detail = convert_aot_int8(artifact_path, int8_path)
        if not ok:
            decision = ExecutionDecision(
                region_id=graph_id,
                path=ExecutionPath.FALLBACK,
                reason=f'int8 quantization failed ({detail}); no artifact registered for int8')
            return None, None, decision
        artifact_path = int8_path
        metadata = dict(metadata, artifact_path=str(int8_path), int8_converter=approach)
        conversion_note = f'; int8 graph quantized via {approach} (quantized execution, fp32 accumulation)'
    record = ArtifactRecord(
        key=key, artifact_path=metadata['artifact_path'], integrity_hash=sha256_of_file(artifact_path))
    issues = registry.register(record)
    if issues:
        raise ValueError(f'artifact registration rejected: {issues}')
    session = open_session(artifact_path, intra_op_threads=intra_op_threads)
    if shape_mode == 'static':
        cold_reason = (f'no compatible artifact; exported with static shape {shape_signature} and '
                       'registered (cold)')
    else:
        cold_reason = 'no compatible artifact; exported with dynamic axes and registered (cold)'
    decision = ExecutionDecision(region_id=graph_id, path=ExecutionPath.AOT, reason=cold_reason + conversion_note)
    return session, record, decision


def execute_aot_region(session, input_tensor, native_output=None, drift_tolerance=DEFAULT_DRIFT_TOLERANCE):
    """Execute one region through the AOT session with classified failure (18.9).

    Returns (output, error_kind_or_None, drift_or_None). Backend failures are
    reported as BACKEND_FAILURE, never swallowed; drift beyond tolerance is
    ARTIFACT_MISMATCH - the caller decides the fallback policy (18.5).
    """
    constraint = shape_constraint_reason(session, input_tensor)
    if constraint is not None:
        return None, ExecutionErrorKind.BACKEND_FAILURE, f'shape constraint violation: {constraint}'
    try:
        output = invoke(session, input_tensor)
    except Exception as error:
        return None, ExecutionErrorKind.BACKEND_FAILURE, str(error)[:200]
    drift = None
    if native_output is not None:
        drift = max_abs_drift(native_output, output)
        if drift > drift_tolerance:
            return output, ExecutionErrorKind.ARTIFACT_MISMATCH, drift
    return output, None, drift
