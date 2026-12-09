"""
FSRCNN (Fast Super-Resolution Convolutional Neural Network), self-contained.

Transcribed from the Apache-2.0 implementation:
https://github.com/Lornatang/FSRCNN-PyTorch (model.py)
- Dong, Chao, Chen Change Loy, and Xiaoou Tang. "Accelerating the
  Super-Resolution Convolutional Neural Network." ECCV 2016.

Module attribute names are kept identical to the reference implementation
(feature_extraction / shrink / map / expand / deconv) so checkpoints trained
with that codebase load with strict key matching.

Covers checkpoints whose keys look like:
  feature_extraction.0.weight (5x5), shrink.0.weight (1x1),
  map.{0,2,...}.weight (3x3), expand.0.weight (1x1), deconv.weight (9x9)

The deconvolution stride (the scale factor) is not recoverable from the
state_dict shapes, so it defaults to 4 (the most common release) and can be
overridden with `scale`.
"""

from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class FSRCNN(nn.Module):

    def __init__(self, num_in_ch=1, num_feat=56, num_mid=12, num_map=4, num_out_ch=1, scale=4):
        super().__init__()
        self.feature_extraction = nn.Sequential(
            nn.Conv2d(num_in_ch, num_feat, (5, 5), (1, 1), (2, 2)),
            nn.PReLU(num_feat),
        )
        self.shrink = nn.Sequential(
            nn.Conv2d(num_feat, num_mid, (1, 1), (1, 1), (0, 0)),
            nn.PReLU(num_mid),
        )
        self.map = nn.Sequential()
        for _ in range(num_map):
            self.map.append(nn.Conv2d(num_mid, num_mid, (3, 3), (1, 1), (1, 1)))
            self.map.append(nn.PReLU(num_mid))
        self.expand = nn.Sequential(
            nn.Conv2d(num_mid, num_feat, (1, 1), (1, 1), (0, 0)),
            nn.PReLU(num_feat),
        )
        self.deconv = nn.ConvTranspose2d(num_feat, num_out_ch, (9, 9), (scale, scale), (4, 4), (scale - 1, scale - 1))

    def forward(self, x):
        out = self.feature_extraction(x)
        out = self.shrink(out)
        out = self.map(out)
        out = self.expand(out)
        out = self.deconv(out)
        return out


class FSRCNNArch(BaseSRArch):
    ARCH_NAME = 'fsrcnn'
    FAMILY = 'fsrcnn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'feature_extraction.0.weight',
            'shrink.0.weight',
            'map.0.weight',
            'expand.0.weight',
            'deconv.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if state_dict['feature_extraction.0.weight'].shape[2] != 5:
            return 0.0
        if state_dict['deconv.weight'].shape[2] != 9:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        map_conv_indices = sorted({
            int(k.split('.')[1])
            for k, v in state_dict.items()
            if k.startswith('map.') and k.split('.')[1].isdigit() and k.split('.')[2] == 'weight' and v.dim() == 4
        })
        num_map = len(map_conv_indices) if map_conv_indices else 4

        scale = overrides.pop('scale', None) or 4
        cfg = dict(
            num_in_ch=state_dict['feature_extraction.0.weight'].shape[1],
            num_feat=state_dict['feature_extraction.0.weight'].shape[0],
            num_mid=state_dict['shrink.0.weight'].shape[0],
            num_map=num_map,
            num_out_ch=state_dict['deconv.weight'].shape[1],
            scale=scale,
        )
        cfg.update(overrides)

        model = FSRCNN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(FSRCNNArch)
