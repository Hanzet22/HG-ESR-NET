"""
--run_manifest end-to-end and failure-classification test.

Verifies the ROADMAP 16.5 'per-input processing record' / 16.4 'failure
classification' additions to the CLI:

  1. End-to-end manifest   - the real inference_realesrgan.py CLI runs a tiny
                             local ONNX model over 3 inputs (2 valid PNGs +
                             1 undecodable file) and writes a JSON run
                             manifest whose run-level counts and per-input
                             records reconcile exactly (completed / skipped /
                             failed / unresolved), with output geometry,
                             positive per-image seconds, backend metadata and
                             no temp-file leftovers
  2. Failure classification- classify_runtime_error() maps torch's OOM
                             exception class and 'out of memory' messages to
                             'CUDA OOM', and everything else to
                             'runtime error: <first line>'

Usage
-----
    python test_run_manifest.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import json
import numpy as np
import subprocess
import tempfile
import torch


def _tiny_sr_torch():
    """A deterministic 2x SR model: nearest-2x then identity conv."""
    return torch.nn.Sequential(
        torch.nn.Upsample(scale_factor=2, mode='nearest'), torch.nn.Conv2d(3, 3, 3, padding=1, bias=False))


def _export_tiny_onnx(path):
    """Export the tiny reference model to ONNX with dynamic spatial dims."""
    try:
        torch.onnx.export(
            _tiny_sr_torch().eval(),
            torch.rand(1, 3, 16, 16),
            path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {
                    0: 'batch',
                    2: 'height',
                    3: 'width'
                },
                'output': {
                    0: 'batch',
                    2: 'height',
                    3: 'width'
                }
            },
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        # older torch builds without the dynamo kwarg
        torch.onnx.export(
            _tiny_sr_torch().eval(),
            torch.rand(1, 3, 16, 16),
            path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {
                    0: 'batch',
                    2: 'height',
                    3: 'width'
                },
                'output': {
                    0: 'batch',
                    2: 'height',
                    3: 'width'
                }
            },
            opset_version=17,
        )


def _run_cli(args):
    """Run the real CLI as a subprocess; raise with its stderr on failure."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result = subprocess.run(
        [sys.executable, os.path.join(root, 'inference_realesrgan.py')] + args,
        cwd=root,
        capture_output=True,
        text=True)
    if result.returncode != 0:
        sys.exit(f'FAIL - CLI exited {result.returncode}:\n{result.stderr[-3000:]}')
    return result


def check_cli_end_to_end():
    print('=== 1. --run_manifest written by a real CLI run (2 completed / 1 skipped) ===')
    import cv2

    record_keys = {'input', 'status', 'reason', 'output', 'width', 'height', 'channels', 'seconds', 'exif_rotated'}
    with tempfile.TemporaryDirectory() as tmp:
        indir, outdir = os.path.join(tmp, 'in'), os.path.join(tmp, 'out')
        os.makedirs(indir)
        # one good grayscale png, one good RGB png, one undecodable file
        cv2.imwrite(os.path.join(indir, 'good_gray.png'), np.full((8, 6), 128, np.uint8))
        rng = np.random.default_rng(0)
        cv2.imwrite(os.path.join(indir, 'good_rgb.png'), rng.integers(0, 256, (8, 6, 3), dtype=np.uint8))
        with open(os.path.join(indir, 'broken.png'), 'wb') as f:
            f.write(b'not an image')

        onnx_path = os.path.join(tmp, 'tiny.onnx')
        _export_tiny_onnx(onnx_path)
        manifest_path = os.path.join(tmp, 'manifest.json')
        _run_cli([
            '-i', indir, '-o', outdir, '--model_path', onnx_path, '-t', '16', '-s', '2', '--fp32', '--suffix', 'out',
            '--run_manifest', manifest_path
        ])

        assert os.path.isfile(manifest_path), 'manifest was not written'
        with open(manifest_path, encoding='utf-8') as f:
            manifest = json.load(f)
        print('  OK   manifest loads as JSON')

        # run-level reconciliation: every discovered input accounted for
        assert manifest['inputs_discovered'] == 3, manifest['inputs_discovered']
        assert manifest['completed'] == 2, manifest['completed']
        assert manifest['skipped'] == 1, manifest['skipped']
        assert manifest['failed'] == 0, manifest['failed']
        assert manifest['unresolved'] == manifest['skipped'] + manifest['failed'] == 1
        assert len(manifest['records']) == 3
        assert manifest['backend'] == 'onnxruntime', manifest['backend']
        assert manifest['arch'] == 'ONNX', manifest['arch']
        assert manifest['scale'] == 2 and manifest['outscale'] == 2
        assert manifest['precision'] == 'fp32'
        assert manifest['model_source'] == onnx_path
        assert manifest['version'] and manifest['started'] and manifest['finished']
        print('  OK   run-level counts reconcile (3 discovered = 2 completed + 1 unresolved)')

        # per-input records
        by_name = {os.path.basename(r['input']): r for r in manifest['records']}
        skipped = by_name['broken.png']
        assert skipped['status'] == 'skipped' and 'readable' in skipped['reason'], skipped
        assert skipped['output'] is None and skipped['seconds'] is None, skipped
        print(f'  OK   broken.png skipped with reason: {skipped["reason"]!r}')

        for name, in_w, in_h in (('good_gray.png', 6, 8), ('good_rgb.png', 6, 8)):
            rec = by_name[name]
            assert set(rec.keys()) == record_keys, set(rec.keys()) ^ record_keys
            assert rec['status'] == 'completed' and rec['reason'] is None, rec
            assert rec['output'] and os.path.isfile(rec['output']), rec['output']
            assert rec['width'] == in_w * 2 and rec['height'] == in_h * 2, rec
            assert rec['channels'] in (1, 3), rec
            assert rec['seconds'] is not None and rec['seconds'] > 0, rec
            assert rec['exif_rotated'] is False, rec
            print(f'  OK   {name}: output {rec["width"]}x{rec["height"]}x{rec["channels"]} '
                  f'in {rec["seconds"]:.3f}s -> {os.path.basename(rec["output"])}')

        # atomic-style publication: no temp/part artifacts left behind
        leftovers = (
            glob.glob(os.path.join(tmp, '**', '*json-part*'), recursive=True) +
            glob.glob(os.path.join(tmp, '**', '*.part-*'), recursive=True))
        assert not leftovers, f'temp artifacts left behind: {leftovers}'
        print('  OK   no .tmp / .part / .json-part leftovers in the manifest or output dirs')


def check_classify_runtime_error():
    print('=== 2. classify_runtime_error() failure classification (ROADMAP 16.4) ===')
    from inference_realesrgan import classify_runtime_error

    reason = classify_runtime_error(RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB'))
    assert reason == 'CUDA OOM', reason
    print(f'  OK   "CUDA out of memory. Tried to allocate ..." -> {reason!r}')

    reason = classify_runtime_error(torch.cuda.OutOfMemoryError('CUDA out of memory. Tried to allocate 2.00 GiB'))
    assert reason == 'CUDA OOM', reason
    print(f'  OK   torch.cuda.OutOfMemoryError instance -> {reason!r}')

    reason = classify_runtime_error(RuntimeError('Mat1 and Mat2 shapes cannot be multiplied\nfull traceback here'))
    assert reason == 'runtime error: Mat1 and Mat2 shapes cannot be multiplied', reason
    print(f'  OK   generic RuntimeError -> {reason!r} (first line only)')


def main():
    check_classify_runtime_error()
    check_cli_end_to_end()
    print('\nALL RUN-MANIFEST CHECKS PASSED')


if __name__ == '__main__':
    main()
