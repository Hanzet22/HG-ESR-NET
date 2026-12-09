"""
ESPCN (Efficient Sub-Pixel Convolutional Network), self-contained.

Transcribed from the Apache-2.0 implementation:
https://github.com/Lornatang/ESPCN-PyTorch (model.py)
- Shi, Wenzhe, Jose Caballero, Ferenc Huszar, et al. "Real-Time Single Image
  and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional
  Neural Network." CVPR 2016.

Module attribute names are kept identical to the reference implementation
(feature_maps / sub_pixel) so checkpoints trained with that codebase load
with strict key matching.

Covers checkpoints whose keys look like:
  feature_maps.0.weight (5x5), feature_maps.2.weight (3x3),
  sub_pixel.0.weight (3x3, out = num_out_ch * scale^2)

The output channel count is assumed equal to the input channel count (the
standard releases); the scale factor is then sqrt(sub_pixel_out / num_in_ch).
The reference forward clamps the result to [0, 1] (kept for fidelity).
"""

import torch
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class ESPCN(nn.Module):

    def __init__(self, num_in_ch=1, num_feat=64, num_out_ch=1, scale=4):
        super().__init__()
        hidden_channels = num_feat // 2
        sub_pixel_out = int(num_out_ch * (scale**2))

        self.feature_maps = nn.Sequential(
            nn.Conv2d(num_in_ch, num_feat, (5, 5), (1, 1), (2, 2)),
            nn.Tanh(),
            nn.Conv2d(num_feat, hidden_channels, (3, 3), (1, 1), (1, 1)),
            nn.Tanh(),
        )
        self.sub_pixel = nn.Sequential(
            nn.Conv2d(hidden_channels, sub_pixel_out, (3, 3), (1, 1), (1, 1)),
            nn.PixelShuffle(scale),
        )

    def forward(self, x):
        x = self.feature_maps(x)
        x = self.sub_pixel(x)
        x = torch.clamp_(x, 0.0, 1.0)
        return x


class ESPCNArch(BaseSRArch):
    ARCH_NAME = 'espcn'
    FAMILY = 'espcn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'feature_maps.0.weight',
            'feature_maps.2.weight',
            'sub_pixel.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if state_dict['feature_maps.0.weight'].shape[2] != 5:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        num_in_ch = state_dict['feature_maps.0.weight'].shape[1]
        num_feat = state_dict['feature_maps.0.weight'].shape[0]
        sub_pixel_out = state_dict['sub_pixel.0.weight'].shape[0]

        scale = overrides.pop('scale', None)
        if scale is None:
            ratio = sub_pixel_out // max(num_in_ch, 1)
            scale = int(round(ratio**0.5))
            if scale * scale * num_in_ch != sub_pixel_out or scale < 1:
                scale = 4

        cfg = dict(
            num_in_ch=num_in_ch,
            num_feat=num_feat,
            num_out_ch=num_in_ch,
            scale=scale,
        )
        cfg.update(overrides)

        model = ESPCN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(ESPCNArch)
