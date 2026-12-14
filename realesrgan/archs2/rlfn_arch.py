"""
RLFN (Residual Local Feature Network), self-contained.

Transcribed from the official Apache-2.0 implementation:
https://github.com/bytedance/RLFN (model/rlfn.py, model/rlfn_s.py,
model/rlfn_ntire.py, model/block.py)
- Liu, Jie; Tang, Jie; Wu, Gangshan. "Residual Local Feature Network for
  Efficient Super-Resolution." ECCV 2022 Workshops (AIM), arXiv:2205.05674.
- Apache License 2.0, "Copyright 2022 ByteDance" (file headers) - verified
  directly against the LICENSE file in the official repository
  (December 2026).

Module attribute names are kept identical to the official implementation
(conv_1 / block_1..N / conv_2 / upsampler, with RLFB sub-modules
c1_r / c2_r / c3_r / c5 / esa.{conv1,conv_f,conv2,conv3,conv4} and the
shared act = LeakyReLU(0.05, inplace)) so checkpoints trained with that
codebase load with strict key matching.

Covers all three variants the authors released:

- RLFN (rlfn.py): 6 RLFB blocks, feature_channels=52, uniform mid=in.
- RLFN_S (rlfn_s.py): same skeleton, feature_channels=48.
- RLFN_Prune / RLFN_ntire (rlfn_ntire.py, NTIRE 2022 Efficient SR
  challenge winner): 4 RLFB blocks with a separate mid_channels=48 inside
  the residual convs, feature_channels=46.

All sizes are inferred from the checkpoint (feature/mid/esa channels from
block conv shapes, block count from key indices, scale from the upsampler
assuming out_nc == in_nc like the released x4 checkpoints), so every
variant loads with strict key matching through one build() path.

Inference caveats:
- The official ESA deliberately drops conv_max / conv3_ (unlike the RFDN
  ESA) and its declared self.relu module is never called in forward - a
  parameter-less dead module kept here for fidelity (it contributes no
  state_dict keys).
- The prefix layout (conv_1 / block_i / conv_2) does not collide with the
  RFDN registry entry (fea_conv / B_i / LR_conv); detect() additionally
  rejects RFDB-style c4_r keys so the two families can never cross-load.
- forward expects input in [0, 1]; output stays in the model's native
  range like the rest of archs2.
"""

import torch
from math import isqrt
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


def _conv_layer(in_channels, out_channels, kernel_size, bias=True):
    """Official block.conv_layer: adaptive (kernel_size - 1) // 2 padding."""
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=((kernel_size - 1) // 2), bias=bias)


class _ESA(nn.Module):
    """Official block.ESA (RLFN flavour: no conv_max / conv3_, dead relu)."""

    def __init__(self, esa_channels, n_feats):
        super().__init__()
        f = esa_channels
        self.conv1 = _conv_layer(n_feats, f, 1)
        self.conv_f = _conv_layer(f, f, 1)
        self.conv2 = nn.Conv2d(f, f, 3, stride=2, padding=0)
        self.conv3 = _conv_layer(f, f, 3)
        self.conv4 = _conv_layer(f, n_feats, 1)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)  # declared but never called (official)

    def forward(self, x):
        c1_ = self.conv1(x)
        c1 = self.conv2(c1_)
        v_max = nn.functional.max_pool2d(c1, kernel_size=7, stride=3)
        c3 = self.conv3(v_max)
        c3 = nn.functional.interpolate(
            c3, (x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        cf = self.conv_f(c1_)
        c4 = self.conv4(c3 + cf)
        m = self.sigmoid(c4)
        return x * m


class _RLFB(nn.Module):
    """Official block.RLFB (Residual Local Feature Block)."""

    def __init__(self, in_channels, mid_channels=None, esa_channels=16):
        super().__init__()
        if mid_channels is None:
            mid_channels = in_channels

        self.c1_r = _conv_layer(in_channels, mid_channels, 3)
        self.c2_r = _conv_layer(mid_channels, mid_channels, 3)
        self.c3_r = _conv_layer(mid_channels, in_channels, 3)
        self.c5 = _conv_layer(in_channels, in_channels, 1)
        self.esa = _ESA(esa_channels, in_channels)
        self.act = nn.LeakyReLU(negative_slope=0.05, inplace=True)

    def forward(self, x):
        out = self.c1_r(x)
        out = self.act(out)
        out = self.c2_r(out)
        out = self.act(out)
        out = self.c3_r(out)
        out = self.act(out)
        out = out + x
        out = self.esa(self.c5(out))
        return out


class RLFN(nn.Module):
    """RLFN body shared by the RLFN / RLFN_S / RLFN_Prune (NTIRE) releases.

    `num_blocks` is 6 for the paper models and 4 for the NTIRE winner;
    `mid_channels` differs from `feature_channels` only in the pruned
    NTIRE variant (the official default mid_channels=None maps to
    feature_channels).
    """

    def __init__(self, in_channels=3, out_channels=3, feature_channels=52,
                 num_blocks=6, mid_channels=None, esa_channels=16, upscale=4):
        super().__init__()
        if mid_channels is None:
            mid_channels = feature_channels

        self.conv_1 = _conv_layer(in_channels, feature_channels, 3)
        for i in range(1, num_blocks + 1):
            setattr(self, f'block_{i}',
                    _RLFB(feature_channels, mid_channels, esa_channels))
        self.num_blocks = num_blocks

        self.conv_2 = _conv_layer(feature_channels, feature_channels, 3)
        self.upsampler = nn.Sequential(
            _conv_layer(feature_channels, out_channels * (upscale ** 2), 3),
            nn.PixelShuffle(upscale),
        )

    def forward(self, x):
        out_feature = self.conv_1(x)

        out = out_feature
        for i in range(1, self.num_blocks + 1):
            out = getattr(self, f'block_{i}')(out)

        out_low_resolution = self.conv_2(out) + out_feature
        return self.upsampler(out_low_resolution)


class RLFNArch(BaseSRArch):
    ARCH_NAME = 'rlfn'
    FAMILY = 'efficient-rlfn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'conv_1.weight',
            'block_1.c1_r.weight',
            'block_1.c5.weight',
            'block_1.esa.conv1.weight',
            'conv_2.weight',
            'upsampler.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        # every top-level prefix must belong to the official RLFN layout
        prefixes = {k.split('.')[0] for k in keys}
        if any(p not in ('conv_1', 'conv_2', 'upsampler')
               and not (p.startswith('block_') and p[6:].isdigit())
               for p in prefixes):
            return 0.0
        # RFDB-style blocks (RFDN family) carry c4_r / distilled c*_d keys;
        # those belong to rfdn_arch, never to an RLFN checkpoint.
        if any('.c4_r.' in k or '.c1_d.' in k for k in keys):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        conv1_w = state_dict['conv_1.weight']
        c1r_w = state_dict['block_1.c1_r.weight']

        num_blocks = max(
            int(k.split('.')[0].split('_')[1])
            for k in state_dict if k.startswith('block_')
        )

        up_out = state_dict['upsampler.0.weight'].shape[0]
        # released checkpoints use out_nc == in_nc; scale^2 = up_out / out_nc
        out_channels = conv1_w.shape[1]
        upscale = isqrt(up_out // out_channels)

        cfg = dict(
            in_channels=conv1_w.shape[1],
            out_channels=out_channels,
            feature_channels=conv1_w.shape[0],
            num_blocks=num_blocks,
            mid_channels=c1r_w.shape[0],
            esa_channels=state_dict['block_1.esa.conv1.weight'].shape[0],
            upscale=upscale,
        )
        cfg.update(overrides)

        model = RLFN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(RLFNArch)
