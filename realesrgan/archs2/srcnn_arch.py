"""
SRCNN (Super-Resolution Convolutional Neural Network), self-contained.

Transcribed from the Apache-2.0 implementation:
https://github.com/Lornatang/SRCNN-PyTorch (model.py)
- Dong, Chao, Chen Change Loy, Kaiming He, and Xiaoou Tang. "Image
  Super-Resolution Using Deep Convolutional Networks." IEEE TPAMI 2016.

Module attribute names are kept identical to the reference implementation
(features / map / reconstruction) so checkpoints trained with that codebase
load with strict key matching.

Covers checkpoints whose keys look like:
  features.0.weight (9x9), map.0.weight (5x5), reconstruction.weight (5x5)

Channel counts are inferred from the checkpoint. The reference implementation
is grayscale (Y channel): num_in_ch/num_out_ch follow the checkpoint itself.
Note: SRCNN has no built-in upsampling - the engine's outscale resize handles
the magnification.
"""

from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class SRCNN(nn.Module):

    def __init__(self, num_in_ch=1, num_feat=64, num_mid=32, num_out_ch=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(num_in_ch, num_feat, (9, 9), (1, 1), (4, 4)),
            nn.ReLU(True),
        )
        self.map = nn.Sequential(
            nn.Conv2d(num_feat, num_mid, (5, 5), (1, 1), (2, 2)),
            nn.ReLU(True),
        )
        self.reconstruction = nn.Conv2d(num_mid, num_out_ch, (5, 5), (1, 1), (2, 2))

    def forward(self, x):
        out = self.features(x)
        out = self.map(out)
        out = self.reconstruction(out)
        return out


class SRCNNArch(BaseSRArch):
    ARCH_NAME = 'srcnn'
    FAMILY = 'srcnn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'features.0.weight',
            'map.0.weight',
            'reconstruction.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if state_dict['features.0.weight'].shape[2] != 9:
            return 0.0
        if state_dict['map.0.weight'].shape[2] != 5 or state_dict['reconstruction.weight'].shape[2] != 5:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        cfg = dict(
            num_in_ch=state_dict['features.0.weight'].shape[1],
            num_feat=state_dict['features.0.weight'].shape[0],
            num_mid=state_dict['map.0.weight'].shape[0],
            num_out_ch=state_dict['reconstruction.weight'].shape[0],
        )
        cfg.update(overrides)

        model = SRCNN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(SRCNNArch)
