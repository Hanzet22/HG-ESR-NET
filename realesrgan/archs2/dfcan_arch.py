"""
DFCAN (Deep Fourier Channel Attention Network) - microscopy SR, self-contained.

Transcribed from the official implementation:
https://github.com/qc17-THU/DL-SR (src/models/DFCAN16.py + src/models/common.py)
- Qiao, Chang, Chen, Diqiong, Qu, Zhe-Chun, Pang, Tianyu, Lin, Hai, Dai, Ji,
  Wan, Pengxu, et al. "Evaluation and development of deep neural networks for
  image super-resolution in optical microscopy" (Nature Methods 2021).
  (The DL-SR repo is the official TensorFlow/Keras implementation of
  DFCAN / DFGAN.)

LICENSE (verified verbatim from the official LICENSE, December 2026): MIT
- "Copyright (c) 2021 Chang Qiao".

This is the microscopy / scientific SR family (Addendum #36): DFCAN is a
SRFBN-class feedback-free network whose novelty is the Fourier Channel
Attention (FCA) layer - a global FFT magnitude spectrum (gamma=0.8 power
of |FFT| + 1e-8), fftshifted and bilinearly resized to size_psc=128,
globally averaged, squeezed through 1x1 convs (reduction 16) with a
sigmoid gate. Structure: 3x3 head conv (64, gelu) -> 4 ResidualGroups of
4 FCABs (3x3 conv + gelu x2, then FCA, global skip) -> 3x3 conv to
64*scale^2 -> gelu -> pixel shuffle -> 3x3 conv (1 channel, grayscale) ->
sigmoid.

Official semantics kept (NHWC Keras -> NCHW PyTorch):
- gelu is the exact tanh-free erf formula of common.py
  (x * 0.5 * (1 + erf(x / sqrt(2)))), implemented explicitly.
- fft2d: full complex FFT of the real input, |.|+1e-8 raised to gamma=0.8
  (documented constant), then fftshift2d's four-quadrant swap
  (fs11/fs12/fs21/fs22 concatenation) and bilinear resize to
  (size_psc, size_psc) - tf.image.resize_images(..., 0) is bilinear.
- the official model is grayscale (1 channel) and expects even H/W
  (the fftshift split assumes it); detect() therefore rejects 3-channel
  first convs. Odd dynamic sizes still run (the swap floors its halves).
- scale is fixed by the released DFCAN2/4/8 builds (pixel-shuffle factor).

Deviation (documented): the released checkpoints are Keras .h5 files, not
PyTorch state_dicts - no strict-key community checkpoint exists, so
detect() matches the DFCAN layer layout (grayscale head conv, 1-channel
output head, 4 groups x 4 FCA blocks) at moderate confidence only, and the
port is verified functionally (FFT helper cross-checked against a numpy
float64 reference, quadrant-swap semantics, structure and [0, 1] contract
tests) instead of checkpoint round-trip.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


def gelu_erf(x):
    """Official common.py gelu: x * cdf, cdf = 0.5*(1 + erf(x/sqrt(2)))."""
    cdf = 0.5 * (1.0 + torch.erf(x / torch.sqrt(torch.tensor(2.0))))
    return x * cdf


def fft2d_gamma(x, gamma=0.8):
    """Official common.py fft2d: NHWC real input -> |FFT|^gamma per channel.
    PyTorch version keeps channels-first layout."""
    fft = torch.fft.fft2(x)
    absfft = torch.pow(torch.abs(fft) + 1e-8, gamma)
    return absfft.real


def fftshift2d_resize(x, size_psc=128):
    """Official common.py fftshift2d: quadrant swap + bilinear resize."""
    bs, ch, h, w = x.shape
    fs11 = x[:, :, -h // 2:h, -w // 2:w]
    fs12 = x[:, :, -h // 2:h, 0:w // 2]
    fs21 = x[:, :, 0:h // 2, -w // 2:w]
    fs22 = x[:, :, 0:h // 2, 0:w // 2]
    top = torch.cat([fs11, fs21], dim=2)
    bottom = torch.cat([fs12, fs22], dim=2)
    out = torch.cat([top, bottom], dim=3)
    # tf.image.resize_images(..., 0) == bilinear
    return F.interpolate(out, size=(size_psc, size_psc), mode='bilinear',
                         align_corners=False)


class FCALayer(nn.Module):
    def __init__(self, channel, reduction=16, size_psc=128):
        super(FCALayer, self).__init__()
        self.size_psc = size_psc
        self.conv = nn.Conv2d(channel, channel, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.gap_conv1 = nn.Conv2d(channel, channel // reduction, kernel_size=1)
        self.gap_conv2 = nn.Conv2d(channel // reduction, channel, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        absfft = fft2d_gamma(x, gamma=0.8)
        absfft = fftshift2d_resize(absfft, self.size_psc)
        absfft = self.relu(self.conv(absfft))
        w = absfft.mean(dim=(2, 3), keepdim=True)          # global_average_pooling2d
        w = F.relu(self.gap_conv1(w))
        w = self.sigmoid(self.gap_conv2(w))
        return x * w


class FCAB(nn.Module):
    def __init__(self, channel, size_psc=128):
        super(FCAB, self).__init__()
        self.conv1 = nn.Conv2d(channel, channel, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channel, channel, kernel_size=3, padding=1)
        self.fca = FCALayer(channel, reduction=16, size_psc=size_psc)

    def forward(self, x):
        conv = gelu_erf(self.conv1(x))
        conv = gelu_erf(self.conv2(conv))
        att = self.fca(conv)
        return att + x


class ResidualGroup(nn.Module):
    def __init__(self, channel, size_psc=128, n_rcab=4):
        super(ResidualGroup, self).__init__()
        self.blocks = nn.ModuleList([FCAB(channel, size_psc) for _ in range(n_rcab)])

    def forward(self, x):
        conv = x
        for block in self.blocks:
            conv = block(conv)
        return conv + x


class DFCAN(nn.Module):
    """Grayscale microscopy SR ([0, 1] in/out), scale fixed by the build."""

    def __init__(self, scale=2, size_psc=128, channel=64):
        super(DFCAN, self).__init__()
        self.scale = scale
        self.head = nn.Conv2d(1, channel, kernel_size=3, padding=1)
        self.groups = nn.ModuleList([ResidualGroup(channel, size_psc) for _ in range(4)])
        self.upscale_conv = nn.Conv2d(channel, channel * (scale ** 2),
                                      kernel_size=3, padding=1)
        self.tail = nn.Conv2d(channel, 1, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        conv = gelu_erf(self.head(x))
        for group in self.groups:
            conv = group(conv)
        conv = gelu_erf(self.upscale_conv(conv))
        up = F.pixel_shuffle(conv, self.scale)
        return self.sigmoid(self.tail(up))


class DFCANArch(BaseSRArch):
    ARCH_NAME = 'dfcan'
    FAMILY = 'microscopy / scientific SR'

    @classmethod
    def detect(cls, state_dict: dict) -> float:
        keys = state_dict.keys()
        # head conv must be grayscale-in, 64-out 3x3; tail is 1-channel
        if 'head.weight' not in keys:
            return 0.0
        w = state_dict['head.weight']
        if w.ndim != 4 or w.shape[1] != 1 or w.shape[0] != 64:
            return 0.0
        if 'tail.weight' not in keys or state_dict['tail.weight'].shape[0] != 1:
            return 0.0
        # exactly 4 residual groups of 4 FCABs with FCA squeeze convs
        if 'groups.0.blocks.0.fca.gap_conv1.weight' not in keys:
            return 0.0
        if 'groups.3.blocks.3.fca.gap_conv2.weight' not in keys:
            return 0.0
        return 0.85

    @classmethod
    def build(cls, state_dict: dict, **overrides):
        state_dict = cls.strip_prefix(state_dict)
        w = state_dict['upscale_conv.weight']
        scale = int((w.shape[0] // w.shape[1]) ** 0.5) if w.ndim == 4 else 2
        channel = w.shape[1]
        model = DFCAN(scale=scale, channel=channel, **overrides)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model


ARCH2_REGISTRY.register(DFCANArch)
