#!/usr/bin/env python3
"""One-shot regression runner for every suite in the ESR Test folder.

Executes each suite as a subprocess (sequential, never parallel - the suites
share the /tmp model caches and the CPU) and prints an accountable summary:

    SUITE                          RESULT      SECONDS
    test_telemetry                 PASS           1.4s
    ...

The SUITES manifest below is the single source of truth: ordered list of
(name, command args, needs_network, needs_ffmpeg, timeout_seconds). Suites
marked [net] fetch real weights/checkpoints (Ani4K parity, RIFE/FILM VFI
weights, the benchmark's RIFE A/B) and are INCLUDED in the default run;
--no-network swaps the network-dependent invocations for their SKIP-safe
variants (--skip-download for the conformance suite; the VFI/benchmark
suites self-SKIP their downloads offline) and labels them '(offline mode)'
in the summary. Suites marked [ffmpeg] shell out to /usr/bin/ffmpeg; the
four transport/validation ones additionally import PyAV.

Exit code: 1 iff any suite FAILs, 130 on Ctrl+C, 0 otherwise.

Usage
-----
    python3 scripts/run_all_checks.py                 # everything
    python3 scripts/run_all_checks.py --list          # print the manifest
    python3 scripts/run_all_checks.py --only video_vfi,onnx
    python3 scripts/run_all_checks.py --skip stress,perf
    python3 scripts/run_all_checks.py --no-network    # offline-safe run
    python3 scripts/run_all_checks.py --fail-fast
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TAIL_LINES = 3  # streamed per suite on completion
FAIL_TAIL_LINES = 15  # recorded + printed for a failing suite

# Ordered manifest: (name, args, needs_network, needs_ffmpeg, timeout_seconds).
# args are relative to ROOT. Fast pure-unit suites first, model/video suites
# next, the network-dependent downloads and the long stress/integration runs
# last. The transport/validation suites marked [ffmpeg] also import PyAV.
SUITES = [
    ('test_telemetry', ('ESR Test/test_telemetry.py', ), False, False, 300),
    ('test_video_umrs', ('ESR Test/test_video_umrs.py', ), False, False, 300),
    ('test_video_metrics', ('ESR Test/test_video_metrics.py', ), False, False, 300),
    ('test_jax_math', ('ESR Test/test_jax_math.py', ), False, False, 300),
    ('test_jax_math_filters', ('ESR Test/test_jax_math_filters.py', ), False, False, 300),
    ('test_filter_resolver', ('ESR Test/test_filter_resolver.py', ), False, False, 300),
    ('test_image_modes', ('ESR Test/test_image_modes.py', ), False, False, 300),
    ('test_io_safe', ('ESR Test/test_io_safe.py', ), False, False, 300),
    ('test_video_vfi', ('ESR Test/test_video_vfi.py', ), False, False, 300),
    ('test_video_vfi_edges', ('ESR Test/test_video_vfi_edges.py', ), False, False, 300),
    ('test_universal_loader', ('ESR Test/test_universal_loader.py', ), False, False, 300),
    ('test_format_support', ('ESR Test/test_format_support.py', ), False, False, 300),
    ('test_run_manifest', ('ESR Test/test_run_manifest.py', ), False, False, 300),
    ('test_onnx_path', ('ESR Test/test_onnx_path.py', ), False, False, 300),
    ('test_onnx_fp16', ('ESR Test/test_onnx_fp16.py', ), False, False, 300),
    ('test_onnx_conformance', ('ESR Test/test_onnx_conformance.py', ), True, False, 300),  # Ani4K .pth/.onnx parity
    ('test_spandrel_archs', ('ESR Test/test_spandrel_archs.py', ), False, False, 300),
    ('test_jax_math_perf', ('ESR Test/test_jax_math_perf.py', ), False, False, 600),  # 1080p benchmark tables
    ('test_video_engine', ('ESR Test/test_video_engine.py', ), False, True, 300),
    ('test_video_engine_v2', ('ESR Test/test_video_engine_v2.py', ), False, False,
     600),  # pipelined + re-runs sequential
    ('test_video_av_transport', ('ESR Test/test_video_av_transport.py', ), False, True, 300),  # + PyAV
    ('test_video_cli', ('ESR Test/test_video_cli.py', ), False, False, 300),
    ('test_video_cli_av', ('ESR Test/test_video_cli_av.py', ), False, False, 300),  # + PyAV
    ('test_video_validation', ('ESR Test/test_video_validation.py', ), False, True, 300),  # + PyAV
    ('test_video_vfi_rife', ('ESR Test/test_video_vfi_rife.py', ), True, False,
     300),  # RIFE weights, self-SKIPs offline
    ('test_video_vfi_film', ('ESR Test/test_video_vfi_film.py', ), True, False,
     300),  # FILM weights, self-SKIPs offline
    ('test_video_benchmark_vfi', ('ESR Test/test_video_benchmark_vfi.py', ), True, False, 600),  # RIFE A/B selftest
    ('test_video_stress', ('ESR Test/test_video_stress.py', ), False, False, 600),
    # exec engine cycle (ROADMAP 18 - contracts / policy / devices / dispatch / JIT / AOT / precision)
    ('test_exec_api', ('ESR Test/test_exec_api.py', ), False, False, 300),
    ('test_exec_contracts', ('ESR Test/test_exec_contracts.py', ), False, False, 300),
    ('test_exec_policy', ('ESR Test/test_exec_policy.py', ), False, False, 300),
    ('test_exec_analysis', ('ESR Test/test_exec_analysis.py', ), False, False, 300),
    ('test_exec_devices', ('ESR Test/test_exec_devices.py', ), False, False, 300),
    ('test_exec_dispatch', ('ESR Test/test_exec_dispatch.py', ), False, False, 300),
    ('test_exec_jit_path', ('ESR Test/test_exec_jit_path.py', ), False, False, 300),
    ('test_exec_onnx_path', ('ESR Test/test_exec_onnx_path.py', ), False, False, 300),
    ('test_exec_boundary', ('ESR Test/test_exec_boundary.py', ), False, False, 300),
    ('test_exec_iobinding_tile', ('ESR Test/test_exec_iobinding_tile.py', ), False, False, 300),
    ('test_exec_maturation', ('ESR Test/test_exec_maturation.py', ), False, False, 300),
    ('test_exec_coordinator', ('ESR Test/test_exec_coordinator.py', ), False, False, 600),  # Phase 4 coordinator loops
    ('test_exec_precision', ('ESR Test/test_exec_precision.py', ), False, False,
     600),  # SPM-driven precision, fp16 AOT probes
    ('test_exec_verification', ('ESR Test/test_exec_verification.py', ), False, False,
     600),  # sampled parity + integrity memo
    # deliverable gates (BOTTLENECK-ANALYSIS doc gate, Colab notebook gate)
    ('test_bottleneck_analysis', ('ESR Test/test_bottleneck_analysis.py', ), False, False, 300),
    ('test_colab_notebook', ('ESR Test/test_colab_notebook.py', ), False, False, 300),
    # multi-backend cycle (SPM / TF / Flax / Diffusion / coverage / cross-framework)
    ('test_spm_capability', ('ESR Test/test_spm_capability.py', ), False, False, 300),
    ('test_spm_formats', ('ESR Test/test_spm_formats.py', ), False, False, 300),
    ('test_spm_methods', ('ESR Test/test_spm_methods.py', ), False, False, 300),
    ('test_spm_resolver', ('ESR Test/test_spm_resolver.py', ), False, False, 300),
    ('test_spm_validation', ('ESR Test/test_spm_validation.py', ), False, False, 300),
    ('test_cli_precision', ('ESR Test/test_cli_precision.py', ), False, False, 300),
    ('test_spm_efficiency', ('ESR Test/test_spm_efficiency.py', ), False, False, 300),
    ('test_spm_hardware', ('ESR Test/test_spm_hardware.py', ), False, False, 300),
    ('test_spm_cli', ('ESR Test/test_spm_cli.py', ), False, False, 300),
    ('test_tf_backend', ('ESR Test/test_tf_backend.py', ), False, False, 300),
    ('test_flax_backend', ('ESR Test/test_flax_backend.py', ), False, False, 300),
    ('test_diffusion', ('ESR Test/test_diffusion.py', ), False, False, 300),
    ('test_diffusion_cli', ('ESR Test/test_diffusion_cli.py', ), False, False, 300),
    ('test_cross_framework', ('ESR Test/test_cross_framework.py', ), False, False, 600),
    ('test_transformer_archs', ('ESR Test/test_transformer_archs.py', ), True, False, 600),  # 600-frame long clip
    ('test_video_integration', ('ESR Test/test_video_integration.py', ), False, True, 600),  # + PyAV
]

# Extra args appended to a suite's command in --no-network mode.
OFFLINE_EXTRA_ARGS = {
    'test_onnx_conformance': ('--skip-download', ),
}


def _printable_tail(output, n_lines):
    """The last n_lines non-empty lines of captured output."""
    lines = [ln for ln in (output or '').splitlines() if ln.strip()]
    return lines[-n_lines:]


def run_suite(name, cmd_args, timeout):
    """Run one suite; return (returncode, combined output, interrupt_kind).

    interrupt_kind is None for a normal exit, 'timeout' when the global
    per-suite timeout fired, 'interrupted' when Ctrl+C stopped the suite.
    """
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    proc = subprocess.Popen(
        [sys.executable] + cmd_args,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors='replace',
        env=env)
    try:
        output, _ = proc.communicate(timeout=timeout)
        return proc.returncode, output or '', None
    except subprocess.TimeoutExpired:
        proc.kill()
        output, _ = proc.communicate()
        return proc.returncode, (output or '') + f'\n[suite exceeded its {timeout}s global timeout]', 'timeout'
    except KeyboardInterrupt:
        proc.kill()
        output, _ = proc.communicate()
        return proc.returncode, output or '', 'interrupted'


def select_suites(only, skip):
    """Substring filter over the manifest names (--only wins over --skip)."""
    only_parts = [s.strip().lower() for s in (only or '').split(',') if s.strip()]
    skip_parts = [s.strip().lower() for s in (skip or '').split(',') if s.strip()]
    selected = []
    for suite in SUITES:
        if only_parts and not any(p in suite[0].lower() for p in only_parts):
            continue
        if skip_parts and any(p in suite[0].lower() for p in skip_parts):
            continue
        selected.append(suite)
    return selected


def print_manifest(selected, no_network):
    print(f'{"SUITE":<28} {"MARKERS":<14} {"TIMEOUT":>8}  COMMAND')
    for name, cmd_args, needs_network, needs_ffmpeg, timeout in selected:
        markers = []
        if needs_network:
            markers.append('[net]')
        if needs_ffmpeg:
            markers.append('[ffmpeg]')
        cmd = ' '.join(list(cmd_args) + list(OFFLINE_EXTRA_ARGS.get(name, ()) if no_network and needs_network else ()))
        suffix = '   (offline mode)' if no_network and needs_network else ''
        print(f'{name:<28} {" ".join(markers) or "-":<14} {timeout:>7}s  python3 {cmd}{suffix}')
    print(f'\n{len(selected)} suite(s) listed.')


def print_summary(results, wall_seconds, interrupted):
    """results: list of (name, offline_label, result, seconds, fail_tail)."""
    print('\n' + '=' * 72)
    print(f'{"SUITE":<44}{"RESULT":>8}{"SECONDS":>12}')
    print('-' * 72)
    for name, offline_label, result, seconds, _fail_tail in results:
        print(f'{name + offline_label:<44}{result:>8}{seconds:>11.1f}s')
    print('-' * 72)
    counts = {key: sum(1 for r in results if r[2] == key) for key in ('PASS', 'FAIL', 'SKIP', 'INTR')}
    minutes, seconds = divmod(wall_seconds, 60)
    print(f'TOTALS: {len(results)} suite(s)  '
          f'{counts["PASS"]} PASS  {counts["FAIL"]} FAIL  {counts["SKIP"]} SKIP  {counts["INTR"]} INTR'
          f'   |   wall {int(minutes):02d}:{int(seconds):02d} ({wall_seconds:.1f}s)')
    for name, _offline_label, result, _seconds, fail_tail in results:
        if result == 'FAIL':
            print(f'\nFAILURE TAIL - {name}:')
            for line in fail_tail:
                print(f'    {line}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--list', action='store_true', help='print the manifest and exit')
    parser.add_argument('--only', default='', help='comma-separated substrings: run only matching suites')
    parser.add_argument('--skip', default='', help='comma-separated substrings: skip matching suites')
    parser.add_argument(
        '--no-network', action='store_true', help='run network suites in their SKIP-safe/offline invocation')
    parser.add_argument('--fail-fast', action='store_true', help='stop at the first FAIL')
    args = parser.parse_args()

    selected = select_suites(args.only, args.skip)
    if args.list:
        print_manifest(selected, args.no_network)
        return 0
    if not selected:
        print('No suite matches the --only/--skip filters.')
        return 1

    print(f'run_all_checks: {len(selected)} suite(s), sequential, cwd={ROOT}'
          f'{" [offline mode]" if args.no_network else ""}')
    t0 = time.monotonic()
    results = []
    interrupted = False
    for index, (name, cmd_args, needs_network, _needs_ffmpeg, timeout) in enumerate(selected, 1):
        offline = args.no_network and needs_network
        run_args = list(cmd_args) + list(OFFLINE_EXTRA_ARGS.get(name, ()) if offline else ())
        label = ' (offline mode)' if offline else ''
        print(f'\n[{index}/{len(selected)}] RUN {name}{label}  (timeout {timeout}s)', flush=True)
        suite_t0 = time.monotonic()
        returncode, output, kind = run_suite(name, run_args, timeout)
        seconds = time.monotonic() - suite_t0

        if kind == 'interrupted':
            results.append((name, label, 'INTR', seconds, _printable_tail(output, FAIL_TAIL_LINES)))
            print('  INTERRUPTED (Ctrl+C) - stopping, remaining suites skipped', flush=True)
            interrupted = True
            break
        if kind == 'timeout' or returncode != 0:
            results.append((name, label, 'FAIL', seconds, _printable_tail(output, FAIL_TAIL_LINES)))
            for line in _printable_tail(output, TAIL_LINES):
                print(f'    {line}', flush=True)
            if args.fail_fast:
                print('  --fail-fast: stopping, remaining suites skipped', flush=True)
                break
        else:
            results.append((name, label, 'PASS', seconds, []))
            for line in _printable_tail(output, TAIL_LINES):
                print(f'    {line}', flush=True)

    if interrupted:
        for name, cmd_args, needs_network, _needs_ffmpeg, _timeout in selected[len(results):]:
            results.append((name, '', 'SKIP', 0.0, []))

    wall = time.monotonic() - t0
    print_summary(results, wall, interrupted)
    any_fail = any(result == 'FAIL' for _n, _l, result, _s, _t in results)
    if interrupted:
        print('EXIT: 130 (interrupted)')
        return 130
    if any_fail:
        print('EXIT: 1 (failures above)')
        return 1
    print('EXIT: 0 (all executed suites passed)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
