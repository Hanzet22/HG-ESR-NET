"""
LapSRN (Laplacian Pyramid Super-Resolution Network), self-contained.

Transcribed from the Apache-2.0 implementation:
https://github.com/Lornatang/LapSRN-PyTorch (lapsrn.py), a faithful copy of
the original MIT implementation https://github.com/twtygqyy/pytorch-LapSRN
- Lai, Wei-Sheng, Jia-Bin Huang, Narendra Ahuja, and Ming-Hsuan Yang.
  "Deep Laplacian Pyramid Networks for Fast and Accurate Super-Resolution."
  CVPR 2017.

Module attribute names are kept identical to the reference implementation
(conv1 / laplacian_pyramid_conv1..9) so checkpoints trained with that
codebase load with strict key matching.

Covers checkpoints whose keys look like:
  conv1.0.weight,
  laplacian_pyramid_conv1.{0..9}.cl.0.weight,
  laplacian_pyramid_conv1.10.weight (ConvTranspose2d upsample),
  laplacian_pyramid_conv2.weight, laplacian_pyramid_conv3.weight,
  laplacian_pyramid_conv4..9 (same pattern, higher pyramid levels)

Inference caveats:
- The reference implementation is grayscale (num_in_ch=1, num_out_ch=1);
  channel counts are inferred from tensor shapes, so RGB variants from
  compatible trainers also load.
- The official forward returns one output per pyramid level; this
  transcription returns only the highest-resolution output so the module
  matches the super-resolution convention used by the rest of archs2.
- Pyramid levels are optional in checkpoints: an x2 model stops after
  laplacian_pyramid_conv3, an x4 model after conv6, and an x8 model uses
  all nine levels. The scale follows from the number of levels present.
"""

import torch
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class ConvLayer(nn.Module):

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.cl = nn.Sequential(
            nn.Conv2d(channels, channels, (3, 3), (1, 1), (1, 1)),
            nn.LeakyReLU(0.2, True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cl(x)
        return out


def _pyramid_level(channels: int) -> nn.Sequential:
    blocks = []
    for _ in range(10):
        blocks.append(ConvLayer(channels))
    blocks.append(nn.ConvTranspose2d(channels, channels, (4, 4), (2, 2), (1, 1)))
    blocks.append(nn.LeakyReLU(0.2, True))
    return nn.Sequential(*blocks)


class LapSRN(nn.Module):

    def __init__(self, num_in_ch=1, num_feat=64, num_out_ch=1, num_levels=3):
        super().__init__()
        self.num_levels = num_levels
        self.conv1 = nn.Sequential(
            nn.Conv2d(num_in_ch, num_feat, (3, 3), (1, 1), (1, 1)),
            nn.LeakyReLU(0.2, True),
        )

        self.laplacian_pyramid_conv1 = _pyramid_level(num_feat)
        self.laplacian_pyramid_conv2 = nn.ConvTranspose2d(num_in_ch, num_out_ch, (4, 4), (2, 2), (1, 1))
        self.laplacian_pyramid_conv3 = nn.Conv2d(num_feat, num_out_ch, (3, 3), (1, 1), (1, 1))

        if num_levels >= 2:
            self.laplacian_pyramid_conv4 = _pyramid_level(num_feat)
            self.laplacian_pyramid_conv5 = nn.ConvTranspose2d(num_out_ch, num_out_ch, (4, 4), (2, 2), (1, 1))
            self.laplacian_pyramid_conv6 = nn.Conv2d(num_feat, num_out_ch, (3, 3), (1, 1), (1, 1))

        if num_levels >= 3:
            self.laplacian_pyramid_conv7 = _pyramid_level(num_feat)
            self.laplacian_pyramid_conv8 = nn.ConvTranspose2d(num_out_ch, num_out_ch, (4, 4), (2, 2), (1, 1))
            self.laplacian_pyramid_conv9 = nn.Conv2d(num_feat, num_out_ch, (3, 3), (1, 1), (1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        lr = x

        lpc1 = self.laplacian_pyramid_conv1(out)
        lpc2 = self.laplacian_pyramid_conv2(lr)
        lpc3 = self.laplacian_pyramid_conv3(lpc1)
        out1 = lpc2 + lpc3
        sr = out1

        if self.num_levels >= 2:
            lpc4 = self.laplacian_pyramid_conv4(lpc1)
            lpc5 = self.laplacian_pyramid_conv5(out1)
            lpc6 = self.laplacian_pyramid_conv6(lpc4)
            out2 = lpc5 + lpc6
            sr = out2

        if self.num_levels >= 3:
            lpc7 = self.laplacian_pyramid_conv7(lpc4)
            lpc8 = self.laplacian_pyramid_conv8(out2)
            lpc9 = self.laplacian_pyramid_conv9(lpc7)
            out3 = lpc8 + lpc9
            sr = out3

        return sr


class LapSRNArch(BaseSRArch):
    ARCH_NAME = 'lapsrn'
    FAMILY = 'lapsrn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'conv1.0.weight',
            'laplacian_pyramid_conv1.0.cl.0.weight',
            'laplacian_pyramid_conv1.10.weight',
            'laplacian_pyramid_conv2.weight',
            'laplacian_pyramid_conv3.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if any(k.split('.')[0] != 'conv1' and not k.startswith('laplacian_pyramid_conv') for k in keys):
            return 0.0
        if state_dict['conv1.0.weight'].shape[2] != 3:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        num_levels = 1
        if 'laplacian_pyramid_conv4.0.cl.0.weight' in state_dict:
            num_levels = 2
        if 'laplacian_pyramid_conv7.0.cl.0.weight' in state_dict:
            num_levels = 3

        cfg = dict(
            num_in_ch=state_dict['conv1.0.weight'].shape[1],
            num_feat=state_dict['conv1.0.weight'].shape[0],
            num_out_ch=state_dict['laplacian_pyramid_conv3.weight'].shape[0],
            num_levels=num_levels,
        )
        cfg.update(overrides)

        model = LapSRN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(LapSRNArch)
