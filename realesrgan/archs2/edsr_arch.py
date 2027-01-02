"""
EDSR (Enhanced Deep Residual Network), self-contained.

Transcribed from the official sanghyun-son/EDSR-PyTorch implementation (MIT):
https://github.com/sanghyun-son/EDSR-PyTorch (src/model/edsr.py + src/model/common.py)
- Bee Lim, Sanghyun Son, Heewon Kim, Seungjun Nah, Kyoung Mu Lee.
  "Enhanced Deep Residual Networks for Single Image Super-Resolution." CVPRW 2017.

Module attribute names are kept identical to the official implementation so
the official EDSR/EDSR-baseline releases (edsr_x2/x3/x4, edsr_baseline_x2/x3/x4)
and community checkpoints trained with the same codebase load with strict key
matching.

Covers checkpoints whose keys look like:
  sub_mean.weight, add_mean.weight, head.0.weight,
  body.{i}.body.0.weight (i < num_block), body.{num_block}.weight,
  tail.0.{2k}.weight (upsampler stages), tail.1.weight

num_feat, num_block, and the scale factor are all inferred from the
checkpoint itself.
"""

import math
import re
import torch
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class MeanShift(nn.Conv2d):

    def __init__(self, rgb_range=255.0, rgb_mean=(0.4488, 0.4371, 0.4040), rgb_std=(1.0, 1.0, 1.0), sign=-1):
        super().__init__(3, 3, kernel_size=1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)
        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean) / std
        for p in self.parameters():
            p.requires_grad = False


def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=(kernel_size // 2), bias=bias)


class ResBlock(nn.Module):

    def __init__(self, conv, n_feats, kernel_size, bias=True, act=nn.ReLU(True), res_scale=1):
        super().__init__()
        m = []
        for i in range(2):
            m.append(conv(n_feats, n_feats, kernel_size, bias=bias))
            if i == 0:
                m.append(act)

        self.body = nn.Sequential(*m)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x).mul(self.res_scale)
        res += x

        return res


class Upsampler(nn.Sequential):

    def __init__(self, conv, scale, n_feats, bias=True):
        m = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log(scale, 2))):
                m.append(conv(n_feats, 4 * n_feats, 3, bias))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(conv(n_feats, 9 * n_feats, 3, bias))
            m.append(nn.PixelShuffle(3))
        else:
            raise NotImplementedError(f'EDSR/MDSR upsampler only supports scale 2/3/4/8, got {scale}')

        super().__init__(*m)


class EDSR(nn.Module):

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, scale=2, res_scale=1.0, rgb_range=255.0):
        super().__init__()

        self.scale = scale
        self.sub_mean = MeanShift(rgb_range)
        self.add_mean = MeanShift(rgb_range, sign=1)

        self.head = nn.Sequential(default_conv(num_in_ch, num_feat, 3))

        m_body = [ResBlock(default_conv, num_feat, 3, act=nn.ReLU(True), res_scale=res_scale) for _ in range(num_block)]
        m_body.append(default_conv(num_feat, num_feat, 3))

        self.body = nn.Sequential(*m_body)

        self.tail = nn.Sequential(*[Upsampler(default_conv, scale, num_feat), default_conv(num_feat, num_out_ch, 3)])

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.head(x)

        res = self.body(x)
        res += x

        x = self.tail(res)
        x = self.add_mean(x)

        return x


class EDSRArch(BaseSRArch):
    ARCH_NAME = 'edsr'
    FAMILY = 'edsr'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'sub_mean.weight',
            'add_mean.weight',
            'head.0.weight',
            'body.0.body.0.weight',
            'tail.0.0.weight',
            'tail.1.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if any(k.startswith(('pre_process.', 'upsample.')) for k in keys):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        head_w = state_dict['head.0.weight']
        num_in_ch = head_w.shape[1]
        num_feat = head_w.shape[0]
        num_out_ch = state_dict['tail.1.weight'].shape[0]

        block_indices = {
            int(m.group(1))
            for m in (re.match(r'^body\.(\d+)\.body\.0\.weight$', k) for k in state_dict) if m
        }
        num_block = max(block_indices) + 1 if block_indices else 16

        scale = overrides.pop('scale', None)
        if scale is None:
            up_out_ch = state_dict['tail.0.0.weight'].shape[0]
            if up_out_ch == 9 * num_feat:
                scale = 3
            else:
                stage_indices = {
                    int(m.group(1))
                    for m in (re.match(r'^tail\.0\.(\d+)\.weight$', k) for k in state_dict) if m
                }
                scale = 2**(max(stage_indices) // 2 + 1)

        cfg = dict(num_in_ch=num_in_ch, num_out_ch=num_out_ch, num_feat=num_feat, num_block=num_block, scale=scale)
        cfg.update(overrides)

        model = EDSR(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(EDSRArch)
