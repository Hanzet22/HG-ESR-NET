"""
SPM (Supporting Precision Mechanism) first-slice validation test.

Covers realesrgan/spm.py - the capability/precision layer built on ROADMAP
3.1 (capability discovery), 3.2 (format registry), 3.4 (precision resolver),
and 10 (evidence discipline: registered-but-not-executable stays labeled, no
claims beyond evidence).

What it checks:

  1. Registry sanity     - DTYPE_REGISTRY holds the five runtime labels with
                           the required metadata fields; fp32/fp16 present;
                           the exotic roadmap formats (FP4/MXFP/NF4/INT2...)
                           are absent from the registry yet present in
                           EXOTIC_ROADMAP_FORMATS, and the two sets are
                           disjoint.
  2. Capability truth    - discover_capabilities() runs and reports only live
                           truth: torch version string matches the imported
                           torch, cuda_available is a bool equal to
                           torch.cuda.is_available(), cv2 version matches,
                           onnxruntime providers match, jax version matches,
                           registry executable flags are consistent with the
                           per-backend booleans, constraints are non-empty.
  3. Precision policy    - resolve_precision() encodes the repo's real
                           behavior as disclosed decisions:
                           torch-cpu fp16 -> fp32 with the slow_conv2d_cpu
                           reason; torch-cuda fp16 -> fp16 (policy-only test,
                           torch.cuda.is_available monkeypatched to True - no
                           GPU needed); fp32 exact; bf16 falls back to fp32
                           on CPU; onnxruntime follows the session's declared
                           input dtype (flag advisory); unknown requests,
                           backends, and dtypes raise ValueError listing the
                           valid values; onnxruntime without a session dtype
                           is refused, never guessed.
  4. Capability report   - capability_report() contains the backend versions
                           and at least one constraint line, plus the
                           excluded-formats disclosure.

Usage
-----
    python test_spm.py
"""

import sys

import numpy as np

_OK = 0


def ok(msg):
    """Record one passing check in the repo's plain-script style."""
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


def check_registry():
    print('=== 1. DTYPE_REGISTRY sanity ===')
    from realesrgan.spm import DTYPE_REGISTRY, EXOTIC_ROADMAP_FORMATS

    for label in ('fp32', 'fp16'):
        assert label in DTYPE_REGISTRY, f'{label} missing from DTYPE_REGISTRY'
    ok('fp32 and fp16 present in the registry')

    required = {'label', 'torch_dtype', 'onnx_type', 'numpy_dtype', 'category', 'notes'}
    for label, entry in DTYPE_REGISTRY.items():
        assert required <= set(entry), f'{label}: missing keys {required - set(entry)}'
        assert entry['label'] == label, f'{label}: label field mismatch'
        assert entry['category'] in ('float', 'int'), f'{label}: bad category {entry["category"]}'
        assert entry['notes'], f'{label}: empty notes (every entry must cite its evidence)'
        nd = entry['numpy_dtype']
        # np.float32 is a scalar type, not an np.dtype instance - validate that
        # numpy can build the dtype from it (None is the honest bf16 case)
        assert nd is None or np.dtype(nd) == nd, f'{label}: numpy_dtype not a valid numpy dtype/None'
        td = entry['torch_dtype']
        assert td is None or isinstance(td, str), f'{label}: torch_dtype not a name str/None'
    ok(f'{len(DTYPE_REGISTRY)} registry entries complete '
       f'(label/torch_dtype/onnx_type/numpy_dtype/category/notes, category float|int)')

    assert DTYPE_REGISTRY['bf16']['numpy_dtype'] is None, 'numpy has no bfloat16 - must be None'
    assert DTYPE_REGISTRY['int8-quantized-onnx']['category'] == 'int'
    assert DTYPE_REGISTRY['fp16-onnx-io']['torch_dtype'] is None
    ok('honest entries verified: bf16 has no numpy dtype, int8 is category int, '
       'fp16-onnx-io has no torch path')

    # The exotic roadmap formats: NOT executable, NOT registered, but named.
    exotics = ('FP4-E2M1', 'MXFP4', 'NVFP4', 'NF4', 'INT2', 'FP8-E4M3', 'MXINT8')
    for name in exotics:
        assert name not in DTYPE_REGISTRY, f'{name} must not be a registry label'
        assert name in EXOTIC_ROADMAP_FORMATS, f'{name} missing from EXOTIC_ROADMAP_FORMATS'
    ok(f'exotic formats absent from the registry but present in EXOTIC_ROADMAP_FORMATS '
       f'(spot-checked {", ".join(exotics)}; {len(EXOTIC_ROADMAP_FORMATS)} total)')

    assert not (set(DTYPE_REGISTRY) & set(EXOTIC_ROADMAP_FORMATS)), \
        'registry labels and excluded formats must be disjoint'
    ok('registry and EXOTIC_ROADMAP_FORMATS are disjoint')


def check_discover_capabilities():
    print('=== 2. discover_capabilities reports live truth ===')
    import torch
    import onnxruntime as ort
    import cv2
    from realesrgan.spm import EXOTIC_ROADMAP_FORMATS, discover_capabilities

    caps = discover_capabilities()

    # torch truth: version string and cuda bool must match the imported module
    assert caps['torch'] is not None, 'torch is importable in this test env - must be reported'
    assert caps['torch']['version'] == torch.__version__, \
        f'reported {caps["torch"]["version"]}, actual {torch.__version__}'
    ok(f'torch version reported truthfully: {caps["torch"]["version"]}')

    cuda_field = caps['torch']['cuda_available']
    assert isinstance(cuda_field, bool), f'cuda_available must be a bool, got {type(cuda_field)}'
    assert cuda_field == torch.cuda.is_available(), \
        f'cuda_available {cuda_field} != torch.cuda.is_available() {torch.cuda.is_available()}'
    if not cuda_field:
        assert caps['torch']['cuda_device_names'] == [], 'no device names without CUDA'
    ok(f'cuda_available is a bool matching torch.cuda.is_available() ({cuda_field}); '
       f'device names: {caps["torch"]["cuda_device_names"] or "none"}')

    # onnxruntime truth
    assert caps['onnxruntime'] is not None, 'onnxruntime is importable - must be reported'
    assert caps['onnxruntime']['version'] == ort.__version__
    assert caps['onnxruntime']['providers'] == list(ort.get_available_providers())
    ok(f'onnxruntime {caps["onnxruntime"]["version"]} with providers '
       f'{caps["onnxruntime"]["providers"]}')

    # cv2 truth
    assert caps['cv2'] == cv2.__version__, f'cv2 reported {caps["cv2"]}, actual {cv2.__version__}'
    ok(f'cv2 version reported truthfully: {caps["cv2"]}')

    # jax truth: version matches or is None with no claim
    try:
        import jax
        assert caps['jax'] == jax.__version__, f'jax reported {caps["jax"]}'
        jax_desc = caps['jax']
    except ImportError:
        assert caps['jax'] is None, 'jax not importable here - must report None, not a guess'
        jax_desc = 'None (honest absence)'
    ok(f'jax reported as: {jax_desc}')

    # probes recorded, never guessed
    for probe in ('cpu_bf16_probe', 'cpu_fp16_conv_probe'):
        assert probe in caps['torch'] and isinstance(caps['torch'][probe]['ok'], bool), \
            f'{probe} must be a live-probe record with a bool ok'
    ok(f'live probes recorded: cpu bf16 ok={caps["torch"]["cpu_bf16_probe"]["ok"]}, '
       f'cpu fp16 conv ok={caps["torch"]["cpu_fp16_conv_probe"]["ok"]}')

    # registry executable map consistent with the per-backend booleans
    cuda_ok = caps['torch']['cuda_available']
    for label, entry in caps['registry'].items():
        assert entry['label'] == label and isinstance(entry['executable'], bool)
        assert entry['executable'] == any(entry['backends'].values()), \
            f'{label}: executable flag inconsistent with its backends map'
    assert caps['registry']['fp16']['backends']['torch-cpu'] is False, \
        'torch-cpu must never be reported as a float16-capable backend'
    assert caps['registry']['fp16']['executable'] == (cuda_ok
                                                      or caps['onnxruntime'] is not None)
    ok('registry executable map consistent; fp16 capable only via torch-cuda/onnxruntime')

    assert isinstance(caps['constraints'], list) and caps['constraints'], \
        'constraints list must be non-empty'
    assert any('slow_conv2d_cpu' in c for c in caps['constraints']), \
        'the slow_conv2d_cpu constraint must be present when torch is importable'
    assert caps['excluded_formats'] == EXOTIC_ROADMAP_FORMATS
    ok(f'{len(caps["constraints"])} constraints recorded (incl. slow_conv2d_cpu); '
       f'{len(caps["excluded_formats"])} excluded formats carried through')


def check_resolve_precision():
    print('=== 3. resolve_precision policy ===')
    import torch
    from realesrgan.spm import PrecisionDecision, resolve_precision

    # --- a. torch-cpu fp16 -> fp32 with the slow_conv2d_cpu reason ---
    d = resolve_precision('fp16', 'torch-cpu')
    assert isinstance(d, PrecisionDecision)
    assert d.requested == 'fp16' and d.effective == 'fp32'
    assert d.fallback_reason is not None and 'slow_conv2d_cpu' in d.fallback_reason, \
        f'fallback_reason must cite slow_conv2d_cpu, got: {d.fallback_reason}'
    assert d.accumulation == 'fp32'
    ok('torch-cpu fp16 -> effective fp32, reason cites slow_conv2d_cpu, '
       'requested preserved in the decision')

    # --- b. torch-cuda fp16 -> fp16 (policy only; monkeypatched CUDA) ---
    real_is_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        d = resolve_precision('fp16', 'torch-cuda')
        assert d.effective == 'fp16' and d.fallback_reason is None, \
            f'monkeypatched CUDA fp16: {d.effective} / {d.fallback_reason}'
        assert d.accumulation == 'fp32' and any('cuDNN' in n or 'cuBLAS' in n for n in d.notes), \
            'fp16 CUDA accumulation must be disclosed as fp32 with its provenance note'
        ok('torch-cuda fp16 (monkeypatched is_available) -> effective fp16, exact, '
           'accumulation fp32 disclosed')
    finally:
        torch.cuda.is_available = real_is_available

    # --- c. torch-cuda fp16 WITHOUT the patch: depends on real hardware ---
    if not torch.cuda.is_available():
        d = resolve_precision('fp16', 'torch-cuda')
        assert d.effective == 'fp32' and d.fallback_reason is not None
        assert 'CUDA is not available' in d.fallback_reason
        assert any('silently selects CPU' in n for n in d.notes), \
            'the runtime\'s silent CPU selection must be disclosed in notes'
        ok('torch-cuda fp16 on this GPU-less process -> fp32 fallback, silent-CPU-selection '
           'disclosed')
    else:
        d = resolve_precision('fp16', 'torch-cuda')
        assert d.effective == 'fp16' and d.fallback_reason is None
        ok('torch-cuda fp16 on real CUDA hardware -> effective fp16')

    # --- d. fp32 exact everywhere it is exact ---
    d = resolve_precision('fp32', 'torch-cpu')
    assert d.effective == 'fp32' and d.fallback_reason is None and d.accumulation == 'fp32'
    ok('torch-cpu fp32 -> exact')
    real_is_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        d = resolve_precision('fp32', 'torch-cuda')
        assert d.effective == 'fp32' and d.fallback_reason is None
        ok('torch-cuda fp32 (monkeypatched) -> exact')
    finally:
        torch.cuda.is_available = real_is_available
    d = resolve_precision('fp32', 'onnxruntime', session_input_dtype='tensor(float)')
    assert d.effective == 'fp32' and d.fallback_reason is None
    ok('onnxruntime fp32 with a float32-declared session -> exact')

    # --- e. bf16 on cpu -> fp32 fallback (no validated bf16 path) ---
    d = resolve_precision('bf16', 'torch-cpu')
    assert d.requested == 'bf16' and d.effective == 'fp32'
    assert d.fallback_reason is not None and 'validated' in d.fallback_reason
    ok('torch-cpu bf16 -> effective fp32 fallback (no validated bf16 path claimed)')

    # --- f. bf16 on torch-cuda: probed live, never guessed ---
    real_is_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        from realesrgan.spm import _torch_cuda_bf16_supported
        d = resolve_precision('bf16', 'torch-cuda')
        if _torch_cuda_bf16_supported(torch):
            assert d.effective == 'bf16' and d.fallback_reason is None
        else:
            assert d.effective == 'fp32' and d.fallback_reason is not None
            assert 'bf16 CUDA support not confirmed' in d.fallback_reason
        assert d.requested == 'bf16'
        ok(f'torch-cuda bf16 (monkeypatched) -> effective {d.effective}, matching the live '
           f'is_bf16_supported() probe on this build')
    finally:
        torch.cuda.is_available = real_is_available

    # --- g. onnxruntime follows the session's declared dtype, not the flag ---
    d = resolve_precision('fp16', 'onnxruntime', session_input_dtype='tensor(float16)')
    assert d.effective == 'fp16' and d.fallback_reason is None
    assert d.accumulation is None, 'ORT fp16 accumulation is not introspectable - must be None'
    assert any('do not' in n.lower() for n in d.notes)
    ok('onnxruntime fp16 + float16 session -> effective fp16 exact; accumulation None '
       '(not introspectable, disclosed)')

    d = resolve_precision('fp16', 'onnxruntime', session_input_dtype='tensor(float)')
    assert d.effective == 'fp32' and d.fallback_reason is not None
    assert 'advisory' in d.fallback_reason
    ok('onnxruntime fp16 + float32 session -> effective fp32 with the advisory-flag reason '
       '(the flag does NOT win on this backend)')

    d = resolve_precision('fp32', 'onnxruntime', session_input_dtype=np.float16)
    assert d.effective == 'fp16' and d.fallback_reason is not None
    assert 'fp16 ONNX export' in d.fallback_reason
    ok('onnxruntime fp32 + np.float16 session (numpy dtype accepted) -> effective fp16, '
       'fp16-graph reason disclosed')

    # --- h. onnxruntime without a session dtype: refused, never guessed ---
    try:
        resolve_precision('fp16', 'onnxruntime')
        sys.exit('FAIL - missing session_input_dtype accepted on the onnxruntime backend')
    except ValueError as e:
        assert 'session' in str(e) and 'declared' in str(e)
    ok('onnxruntime without session_input_dtype refused with a real diagnosis')

    # --- i. unknown values -> ValueError listing the valid values ---
    for bad_request in ('fp8', 'int8-quantized-onnx', 'fp16-onnx-io', 'FP4'):
        try:
            resolve_precision(bad_request, 'torch-cpu')
            sys.exit(f'FAIL - requested={bad_request!r} accepted')
        except ValueError as e:
            for valid in ('fp32', 'fp16', 'bf16'):
                assert valid in str(e), f'error for {bad_request!r} must list {valid}: {e}'
    ok('unknown requested values (incl. registry labels misused as requests) -> ValueError '
       'listing fp32/fp16/bf16')

    try:
        resolve_precision('fp32', 'torch-tpu')
        sys.exit('FAIL - unknown backend accepted')
    except ValueError as e:
        assert all(b in str(e) for b in ('torch-cpu', 'torch-cuda', 'onnxruntime'))
    ok('unknown backend -> ValueError listing all valid backends')

    try:
        resolve_precision('fp32', 'torch-cpu', model_dtype='fp8')
        sys.exit('FAIL - unknown model_dtype accepted')
    except ValueError as e:
        assert 'float32' in str(e)
    ok('unknown model_dtype -> ValueError listing valid dtypes')

    try:
        resolve_precision('fp16', 'onnxruntime', session_input_dtype='tensor(double)')
        sys.exit('FAIL - tensor(double) session dtype accepted')
    except ValueError as e:
        assert 'double' in str(e)
    ok('tensor(double) session dtype refused (no double-precision label registered - '
       'no silent relabeling)')

    # --- j. model_dtype and decision identity disclosures ---
    d = resolve_precision('fp32', 'torch-cpu', model_dtype='float16')
    assert d.effective == 'fp32' and d.fallback_reason is None
    assert any('fp16 weights' in n for n in d.notes), \
        'fp16 checkpoint storage must be disclosed in notes'
    ok('model_dtype=float16 recorded in notes (storage bounds recoverable precision), '
       'fp32 request still exact')


def check_capability_report():
    print('=== 4. capability_report ===')
    from realesrgan.spm import capability_report, discover_capabilities

    report = capability_report()
    caps = discover_capabilities()

    lines = report.splitlines()
    assert len(lines) >= 10, f'report too short to be a real report ({len(lines)} lines)'
    assert caps['torch']['version'] in report, 'torch version missing from the report'
    ok(f'report contains the torch version ({caps["torch"]["version"]})')

    if caps['onnxruntime']:
        assert caps['onnxruntime']['version'] in report, 'onnxruntime version missing'
        ok(f'report contains the onnxruntime version ({caps["onnxruntime"]["version"]})')
    else:
        assert 'onnxruntime NOT importable' in report
        ok('report honestly says onnxruntime is not importable')
    assert caps['cv2'] in report, 'cv2 version missing from the report'

    constraint_lines = [ln for ln in lines if ln.strip().startswith('- ')]
    assert constraint_lines, 'no constraint bullet lines in the report'
    assert 'constraints:' in report
    assert 'slow_conv2d_cpu' in report, 'the slow_conv2d_cpu constraint must surface in the report'
    assert any(ln in report for ln in caps['constraints']), \
        'at least one discover_capabilities constraint line must appear verbatim'
    ok(f'{len(constraint_lines)} constraint lines present (incl. slow_conv2d_cpu)')

    assert 'registered-but-not-executable' in report, \
        'the excluded-formats disclosure must be in the report'
    assert 'FP4-E2M1' in report, 'an example excluded format must be named in the report'
    ok('excluded-formats disclosure present with a named example')

    assert 'requested' in report and 'effective' in report, \
        'the report must surface the requested/effective/accumulation distinction'
    ok('precision policy section present (requested / effective / accumulation distinct)')


def main():
    check_registry()
    check_discover_capabilities()
    check_resolve_precision()
    check_capability_report()
    print(f'\nALL SPM CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    main()
