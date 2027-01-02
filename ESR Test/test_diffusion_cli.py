"""
CLI wiring checks for the --diffusion backend (no diffusers weights, no
network).

inference_realesrgan.py routes an image run through the optional
realesrgan.diffusion.DiffusionUpsampler when --diffusion is passed, while
everything else (read -> EXIF -> save -> manifest) stays the shared image
loop. These checks verify exactly that WIRING - not the diffusion model
itself (test_diffusion.py owns the adapter contract; the real x4-upscale
checkpoint is ~5+ GB and is never downloaded here):

  1. --help             - the five flags exist and point at each other
  2. Happy path         - main() driven IN-PROCESS with sys.argv set and
                          realesrgan.diffusion.DiffusionUpsampler patched to
                          a duck-typed fake (mirrors test_diffusion.py's
                          fake seam): the fake receives the constructor
                          kwargs (default --diffusion_model, prompt, steps,
                          guidance), one enhance() call with outscale and
                          prompt, an output file appears, and the run
                          manifest records backend 'diffusion' plus the
                          diffusion params at run level
  3. --diffusion+--video    - parser.error (SystemExit 2), message names both
  4. --diffusion+--model_name - parser.error, message points at --diffusion_model
  5. Ignore note        - --fp32/--tile under --diffusion complete the run and
                          log the 'ignored' note
  6. No-flag regression - the REAL CLI as a subprocess with a tiny local ONNX
                          model (export pattern from test_run_manifest.py)
                          still produces the 2x PNG and a manifest WITHOUT
                          backend 'diffusion' - no flag leakage

Usage
-----
    python test_diffusion_cli.py
"""

import contextlib
import io
import json
import logging
import numpy as np
import os
import subprocess
import sys
import tempfile
import unittest.mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import inference_realesrgan  # noqa: E402
from realesrgan import diffusion as diffusion_module  # noqa: E402

DEFAULT_DIFFUSION_MODEL = 'stabilityai/stable-diffusion-x4-upscaler'

_OK = 0


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


class _Collect(logging.Handler):
    """Collect log records so assertions can run against the messages."""

    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class _FakeDiffusionUpsampler():
    """Duck-typed DiffusionUpsampler (the CLI-facing seam of the fake used by
    test_diffusion.py): records the constructor kwargs main() forwards and
    echoes the input back as uint8 BGR resized by outscale, so routing, the
    save path and the manifest are observable with no diffusers stack, no
    weights and no network."""

    instances = []

    def __init__(self, pipeline_id_or_path, prompt='', num_inference_steps=20, guidance_scale=None, **extra):
        self.pipeline_id_or_path = str(pipeline_id_or_path)
        self.prompt = '' if prompt is None else str(prompt)
        self.num_inference_steps = int(num_inference_steps)
        self.guidance_scale = None if guidance_scale is None else float(guidance_scale)
        self.pipeline_type = 'StableDiffusionUpscalePipeline'
        self.device = 'cpu'
        self.torch_dtype = 'float32(auto-cpu)'
        self.calls = []
        _FakeDiffusionUpsampler.instances.append(self)

    def enhance(self, img, outscale=None, prompt=None):
        import cv2

        self.calls.append({'shape': tuple(img.shape), 'outscale': outscale, 'prompt': prompt})
        out = img
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        elif out.ndim == 3 and out.shape[2] == 4:
            out = out[:, :, :3]
        if outscale is not None:
            out = cv2.resize(
                out, (int(out.shape[1] * outscale), int(out.shape[0] * outscale)), interpolation=cv2.INTER_NEAREST)
        return np.ascontiguousarray(out.astype(np.uint8)), 'RGB'


def _drive_main(argv):
    """Drive inference_realesrgan.main() in-process with sys.argv set.

    Returns the collected 'realesrgan.cli' log messages. parser.error tests
    use _expect_parser_error instead (SystemExit must propagate there)."""
    collector = _Collect()
    cli_logger = logging.getLogger('realesrgan.cli')
    old_argv = sys.argv
    sys.argv = ['inference_realesrgan.py'] + argv
    cli_logger.addHandler(collector)
    try:
        inference_realesrgan.main()
    finally:
        sys.argv = old_argv
        cli_logger.removeHandler(collector)
    return collector.messages


def _expect_parser_error(argv, needle):
    """Run main() and require a parser.error SystemExit(2) mentioning needle."""
    old_argv = sys.argv
    sys.argv = ['inference_realesrgan.py'] + argv
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            inference_realesrgan.main()
    except SystemExit as exit_exc:
        text = err.getvalue()
        assert exit_exc.code == 2, f'expected parser.error exit code 2, got {exit_exc.code}'
        assert needle in text, f'message missing {needle!r}: ...{text[-400:]}'
        ok(f'{argv} -> parser.error: ...{text.strip().splitlines()[-1][:96]}')
    else:
        sys.exit(f'FAIL - no parser.error raised for {argv}')
    finally:
        sys.argv = old_argv


def check_help():
    print('=== 1. --help exposes the diffusion flags ===')
    result = subprocess.run([sys.executable, os.path.join(ROOT, 'inference_realesrgan.py'), '--help'],
                            cwd=ROOT,
                            capture_output=True,
                            text=True)
    assert result.returncode == 0, result.stderr[-500:]
    for flag in ('--diffusion', '--diffusion_model', '--diffusion_prompt', '--diffusion_steps', '--diffusion_guidance'):
        assert flag in result.stdout, f'{flag} missing from --help'
    assert 'diffusers' in result.stdout, '--diffusion help does not name the diffusers stack'
    ok('all five flags listed in --help, and the --diffusion help names the '
       'diffusers install hint')


def check_happy_path():
    print('=== 2. --diffusion happy path (fake DiffusionUpsampler, in-process) ===')
    with tempfile.TemporaryDirectory() as tmp:
        indir, outdir = os.path.join(tmp, 'in'), os.path.join(tmp, 'out')
        os.makedirs(indir)
        img_path = os.path.join(indir, 'tiny.png')
        import cv2

        b, g, r = 200, 100, 50
        img = np.empty((16, 16, 3), dtype=np.uint8)
        img[:, :] = (b, g, r)
        cv2.imwrite(img_path, img)
        manifest_path = os.path.join(tmp, 'manifest.json')

        argv = [
            '-i', indir, '-o', outdir, '--diffusion', '--diffusion_prompt', 'a test prompt', '--diffusion_steps', '3',
            '--diffusion_guidance', '7.5', '--suffix', 'out', '--run_manifest', manifest_path
        ]
        _FakeDiffusionUpsampler.instances = []
        with unittest.mock.patch.object(diffusion_module, 'DiffusionUpsampler', _FakeDiffusionUpsampler):
            _drive_main(argv)

        assert len(_FakeDiffusionUpsampler.instances) == 1, _FakeDiffusionUpsampler.instances
        fake = _FakeDiffusionUpsampler.instances[0]
        assert fake.pipeline_id_or_path == DEFAULT_DIFFUSION_MODEL, fake.pipeline_id_or_path
        ok(f'DiffusionUpsampler built once with the default --diffusion_model: '
           f'{fake.pipeline_id_or_path}')
        assert fake.prompt == 'a test prompt' and fake.num_inference_steps == 3
        assert fake.guidance_scale == 7.5, fake.guidance_scale
        ok('--diffusion_prompt/--diffusion_steps/--diffusion_guidance forwarded to the constructor')

        assert len(fake.calls) == 1, fake.calls
        assert fake.calls[0]['outscale'] == 4 and fake.calls[0]['prompt'] == 'a test prompt'
        ok('enhance() called once with outscale=4 and the prompt')

        save_path = os.path.join(outdir, 'tiny_out.png')
        assert os.path.isfile(save_path), f'{save_path} not written'
        out_img = cv2.imread(save_path)
        assert out_img is not None and out_img.shape == (64, 64, 3), out_img.shape
        assert out_img[0, 0].tolist() == [b, g, r], out_img[0, 0]
        ok(f'fake output saved: {out_img.shape[1]}x{out_img.shape[0]} uint8 BGR (color echo intact)')

        with open(manifest_path, encoding='utf-8') as f:
            manifest = json.load(f)
        assert manifest['backend'] == 'diffusion', manifest['backend']
        assert manifest['model_source'] == DEFAULT_DIFFUSION_MODEL, manifest['model_source']
        assert manifest['diffusion'] == {
            'model': DEFAULT_DIFFUSION_MODEL,
            'prompt': 'a test prompt',
            'num_inference_steps': 3,
            'guidance_scale': 7.5
        }, manifest.get('diffusion')
        ok("manifest: backend 'diffusion', model_source + run-level diffusion params recorded")
        completed = [rec for rec in manifest['records'] if rec['status'] == 'completed']
        assert len(completed) == 1 and completed[0]['output'] == save_path, manifest['records']
        assert completed[0]['width'] == 64 and completed[0]['height'] == 64, completed[0]
        ok('per-image record reconciles (status completed, output path, 64x64)')


def check_parser_errors():
    print('=== 3/4. mutually exclusive combos parser.error ===')
    with tempfile.TemporaryDirectory() as tmp:
        _expect_parser_error(['-i', tmp, '--diffusion', '--video'], '--diffusion and --video are mutually exclusive')
        _expect_parser_error(['-i', tmp, '--diffusion', '-n', 'RealESRGAN_x4plus'], 'names a torch checkpoint')


def check_ignore_note():
    print('=== 5. torch-path flags logged as ignored under --diffusion ===')
    with tempfile.TemporaryDirectory() as tmp:
        indir, outdir = os.path.join(tmp, 'in'), os.path.join(tmp, 'out')
        os.makedirs(indir)
        import cv2

        cv2.imwrite(os.path.join(indir, 'tiny.png'), np.full((8, 8, 3), 90, np.uint8))
        _FakeDiffusionUpsampler.instances = []
        with unittest.mock.patch.object(diffusion_module, 'DiffusionUpsampler', _FakeDiffusionUpsampler):
            messages = _drive_main(
                ['-i', indir, '-o', outdir, '--diffusion', '--fp32', '--tile', '16', '--face_enhance'])
        assert _FakeDiffusionUpsampler.instances, 'diffusion backend was not constructed'
        note = [m for m in messages if '--diffusion ignores' in m]
        assert note, f'ignore note not logged: {messages}'
        assert '--fp32' in note[0] and '--tile' in note[0] and '--face_enhance' in note[0], note[0]
        ok(f'note logged: {note[0][:110]}...')
        assert os.path.isfile(os.path.join(outdir, 'tiny_out.png')), 'run did not complete'
        ok('the run still completes - the flags are ignored, not fatal')


def check_no_flag_regression():
    print('=== 6. no-flag image path unchanged (real CLI subprocess, tiny ONNX) ===')
    import cv2
    import torch

    upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')
    conv = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, :, 1, 1] = torch.eye(3)

    with tempfile.TemporaryDirectory() as tmp:
        indir, outdir = os.path.join(tmp, 'in'), os.path.join(tmp, 'out')
        os.makedirs(indir)
        img_path = os.path.join(indir, 'tiny.png')
        img = np.empty((16, 16, 3), dtype=np.uint8)
        img[:, :] = (200, 100, 50)
        cv2.imwrite(img_path, img)
        onnx_path = os.path.join(tmp, 'tiny.onnx')
        try:
            torch.onnx.export(
                torch.nn.Sequential(upsample, conv).eval(),
                torch.rand(1, 3, 16, 16),
                onnx_path,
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
            torch.onnx.export(
                torch.nn.Sequential(upsample, conv).eval(),
                torch.rand(1, 3, 16, 16),
                onnx_path,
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
        manifest_path = os.path.join(tmp, 'manifest.json')
        result = subprocess.run([
            sys.executable,
            os.path.join(ROOT, 'inference_realesrgan.py'), '-i', indir, '-o', outdir, '--model_path', onnx_path, '-s',
            '2', '--fp32', '--suffix', 'out', '--run_manifest', manifest_path
        ],
                                cwd=ROOT,
                                capture_output=True,
                                text=True)
        assert result.returncode == 0, f'CLI exited {result.returncode}:\n{result.stderr[-2000:]}'
        out_img = cv2.imread(os.path.join(outdir, 'tiny_out.png'))
        assert out_img is not None and out_img.shape == (32, 32, 3), out_img
        ok('real CLI without --diffusion still runs the image path (32x32 output from the 2x model)')
        with open(manifest_path, encoding='utf-8') as f:
            manifest = json.load(f)
        assert manifest['backend'] == 'onnxruntime', manifest['backend']
        assert 'diffusion' not in manifest, manifest.get('diffusion')
        ok(f"manifest backend is '{manifest['backend']}' and no diffusion params leak in")


def main():
    check_help()
    check_happy_path()
    check_parser_errors()
    check_ignore_note()
    check_no_flag_regression()
    print(f'\nALL --diffusion CLI WIRING CHECKS PASSED ({_OK} checks - no diffusers weights, no network)')


if __name__ == '__main__':
    main()
