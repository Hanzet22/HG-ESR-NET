"""V1.6.5 video-stack model classification tests (log-driven, V1.6.5 follow-up).

Real 21-model batch logs showed frame-stacked video ONNX exports (TSCUNet's
15-channel input, 5-D frame sequences) failing as plain FAILED runs. This
suite pins the machine-readable classification contract:

  1. Loader      - the four video rejections raise OnnxRejectionError with
                   classification='video_stack' (a ValueError subclass, so
                   every existing except ValueError caller keeps working),
                   while non-video rejections (fixed batch, etc.) stay
                   plain ValueErrors without a classification.
  2. CLI         - running inference_realesrgan.py against a real 15-channel
                   ONNX exits with EXIT_VIDEO_STACK (3) and prints the
                   MODEL_CLASSIFICATION=video_stack marker on stdout, so a
                   batch runner can auto-skip the model.

Usage
-----
    python -m pytest "ESR Test/test_video_stack_classification.py" -q -o addopts=
"""

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pytest
import torch

from realesrgan.universal_loader import VIDEO_STACK_MODEL, OnnxRejectionError, load_onnx_model

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _FrameStack15(torch.nn.Module):
    """TSCUNet-like export: 15-channel single-image input (5 stacked frames x RGB)."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(15, 3, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


class _FrameSequence5D(torch.nn.Module):
    """5-D frame-sequence export: [batch, frames, channels, H, W] input."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)

    def forward(self, x):
        b, f, c, h, w = x.shape
        flat = x.reshape(b * f, c, h, w)
        out = self.conv(flat)
        return out.reshape(b, f, c, h, w).mean(dim=1)


class _PlainImage(torch.nn.Module):
    """Ordinary 3-channel image model - must keep loading."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


def _export(module_class, sample, path):
    torch.manual_seed(11)
    model = module_class().eval()
    with torch.no_grad():
        torch.onnx.export(model, sample, str(path), input_names=['input'], output_names=['output'], opset_version=17)
    return str(path)


@pytest.fixture(scope='module')
def video_stack_4d(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('videostack')
    return _export(_FrameStack15, torch.zeros(1, 15, 64, 64), tmp / 'frame_stack_15ch.onnx')


@pytest.fixture(scope='module')
def video_seq_5d(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('videostack')
    return _export(_FrameSequence5D, torch.zeros(1, 5, 3, 64, 64), tmp / 'frame_seq_5d.onnx')


@pytest.fixture(scope='module')
def plain_image(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('videostack')
    return _export(_PlainImage, torch.zeros(1, 3, 64, 64), tmp / 'plain.onnx')


def test_rejection_error_is_a_valueerror_subclass():
    err = OnnxRejectionError('boom', classification=VIDEO_STACK_MODEL)
    assert isinstance(err, ValueError)
    assert err.classification == 'video_stack'


def test_default_classification_is_none():
    err = OnnxRejectionError('boom')
    assert isinstance(err, ValueError)
    assert err.classification is None


def test_frame_stack_15ch_is_classified_video_stack(video_stack_4d):
    with pytest.raises(OnnxRejectionError) as exc:
        load_onnx_model(video_stack_4d)
    assert exc.value.classification == VIDEO_STACK_MODEL
    assert '15 channels' in str(exc.value)
    assert 'video' in str(exc.value).lower()


def test_frame_stack_15ch_is_catchable_as_valueerror(video_stack_4d):
    caught = None
    try:
        load_onnx_model(video_stack_4d)
    except ValueError as err:
        caught = err
    assert caught is not None
    assert getattr(caught, 'classification', None) == VIDEO_STACK_MODEL


def test_5d_frame_sequence_is_classified_video_stack(video_seq_5d):
    with pytest.raises(OnnxRejectionError) as exc:
        load_onnx_model(video_seq_5d)
    assert exc.value.classification == VIDEO_STACK_MODEL
    assert '5-D frame sequence' in str(exc.value)


def test_plain_3ch_model_still_loads(plain_image):
    session, meta = load_onnx_model(plain_image)
    assert session is not None
    assert meta['input_shape'][1] == 3


def test_non_video_rejection_keeps_plain_valueerror(tmp_path):

    class _FixedBatch(torch.nn.Module):
        """Export with a pinned batch axis - rejected, but not a video model."""

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, x):
            return self.conv(x)

    path = _export(_FixedBatch, torch.zeros(4, 3, 64, 64), tmp_path / 'batch4.onnx')
    with pytest.raises(ValueError) as exc:
        load_onnx_model(path)
    assert not isinstance(exc.value, OnnxRejectionError)
    assert getattr(exc.value, 'classification', None) is None


def _run_cli(video_stack_4d, tmp_path):
    input_dir = tmp_path / 'inputs'
    input_dir.mkdir(exist_ok=True)
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    img[:, :, 2] = 255
    cv2.imwrite(str(input_dir / 'tiny.png'), img)
    out_dir = tmp_path / 'results'
    cmd = [
        sys.executable,
        os.path.join(ROOT_DIR, 'inference_realesrgan.py'),
        '-i',
        str(input_dir),
        '-o',
        str(out_dir),
        '-t',
        '64',
        '-s',
        '4',
        '--fp32',
        '--model_path',
        video_stack_4d,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT_DIR, timeout=300)


def test_cli_exits_with_video_stack_code_and_marker(video_stack_4d, tmp_path):
    from inference_realesrgan import EXIT_VIDEO_STACK

    proc = _run_cli(video_stack_4d, tmp_path)
    combined = proc.stdout + proc.stderr
    assert proc.returncode == EXIT_VIDEO_STACK, f'rc={proc.returncode}\n{combined[-2000:]}'
    assert 'MODEL_CLASSIFICATION=video_stack' in proc.stdout
    assert 'frame-stacked video ONNX model' in combined


def test_cli_exit_code_is_stable_constant():
    from inference_realesrgan import EXIT_VIDEO_STACK

    assert EXIT_VIDEO_STACK == 3
