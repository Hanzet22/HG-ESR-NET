"""
CARN (Cascading Residual Network), self-contained.

Transcribed from the official nmhkahn/CARN-pytorch implementation (MIT):
https://github.com/nmhkahn/CARN-pytorch (carn/model/carn.py + carn/model/ops.py)
- Ahn, Namhyuk, Byungkon Kang, and Kyung-Ah Sohn. "Fast, Accurate, and
  Lightweight Super-Resolution with Cascading Residual Network." ECCV 2018.

Module attribute names are kept identical to the official implementation so
official/community CARN checkpoints (carn.pth, carn_m.pth, per-scale x2/x3/x4
re-uploads) load with strict key matching.

Covers checkpoints whose keys look like:
  entry.weight, b1.b1.body.0.weight, c1.body.0.weight,
  upsample.up.body.0.weight (single-scale) or upsample.up2/up3/up4 (multi-scale),
  exit.weight, sub_mean.shifter.weight, add_mean.shifter.weight
"""

import math
import torch
from torch import nn as nn
from torch.nn import functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class MeanShift(nn.Module):

    def __init__(self, mean_rgb=(0.4488, 0.4371, 0.4040), sub=True):
        super().__init__()
        sign = -1 if sub else 1
        r = mean_rgb[0] * sign
        g = mean_rgb[1] * sign
        b = mean_rgb[2] * sign
        self.shifter = nn.Conv2d(3, 3, 1, 1, 0)
        self.shifter.weight.data = torch.eye(3).view(3, 3, 1, 1)
        self.shifter.bias.data = torch.Tensor([r, g, b])
        for param in self.shifter.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.shifter(x)


class BasicBlock(nn.Module):

    def __init__(self, in_channels, out_channels, ksize=3, stride=1, pad=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, ksize, stride, pad),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.body(x)


class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels, group=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, groups=group),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, groups=group),
        )

    def forward(self, x):
        out = self.body(x)
        out = F.relu(out + x)
        return out


class _UpsampleBlock(nn.Module):

    def __init__(self, n_channels, scale, group=1):
        super().__init__()
        modules = []
        if scale == 2 or scale == 4 or scale == 8:
            for _ in range(int(math.log(scale, 2))):
                modules += [nn.Conv2d(n_channels, 4 * n_channels, 3, 1, 1, groups=group), nn.ReLU(inplace=True)]
                modules += [nn.PixelShuffle(2)]
        elif scale == 3:
            modules += [nn.Conv2d(n_channels, 9 * n_channels, 3, 1, 1, groups=group), nn.ReLU(inplace=True)]
            modules += [nn.PixelShuffle(3)]
        self.body = nn.Sequential(*modules)

    def forward(self, x):
        return self.body(x)


class UpsampleBlock(nn.Module):

    def __init__(self, n_channels, scale, multi_scale, group=1):
        super().__init__()
        if multi_scale:
            self.up2 = _UpsampleBlock(n_channels, scale=2, group=group)
            self.up3 = _UpsampleBlock(n_channels, scale=3, group=group)
            self.up4 = _UpsampleBlock(n_channels, scale=4, group=group)
        else:
            self.up = _UpsampleBlock(n_channels, scale=scale, group=group)
        self.multi_scale = multi_scale

    def forward(self, x, scale):
        if self.multi_scale:
            if scale == 2:
                return self.up2(x)
            elif scale == 3:
                return self.up3(x)
            return self.up4(x)
        return self.up(x)


class CARNBlock(nn.Module):

    def __init__(self, num_feat=64, group=1):
        super().__init__()
        self.b1 = ResidualBlock(num_feat, num_feat, group=group)
        self.b2 = ResidualBlock(num_feat, num_feat, group=group)
        self.b3 = ResidualBlock(num_feat, num_feat, group=group)
        self.c1 = BasicBlock(num_feat * 2, num_feat, 1, 1, 0)
        self.c2 = BasicBlock(num_feat * 3, num_feat, 1, 1, 0)
        self.c3 = BasicBlock(num_feat * 4, num_feat, 1, 1, 0)

    def forward(self, x):
        c0 = o0 = x

        b1 = self.b1(o0)
        c1 = torch.cat([c0, b1], dim=1)
        o1 = self.c1(c1)

        b2 = self.b2(o1)
        c2 = torch.cat([c1, b2], dim=1)
        o2 = self.c2(c2)

        b3 = self.b3(o2)
        c3 = torch.cat([c2, b3], dim=1)
        o3 = self.c3(c3)

        return o3


class CARN(nn.Module):

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, scale=4, multi_scale=False, group=1):
        super().__init__()
        self.scale = scale
        self.multi_scale = multi_scale

        self.sub_mean = MeanShift(sub=True)
        self.add_mean = MeanShift(sub=False)

        self.entry = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.b1 = CARNBlock(num_feat, group=group)
        self.b2 = CARNBlock(num_feat, group=group)
        self.b3 = CARNBlock(num_feat, group=group)
        self.c1 = BasicBlock(num_feat * 2, num_feat, 1, 1, 0)
        self.c2 = BasicBlock(num_feat * 3, num_feat, 1, 1, 0)
        self.c3 = BasicBlock(num_feat * 4, num_feat, 1, 1, 0)
        self.upsample = UpsampleBlock(num_feat, scale=scale, multi_scale=multi_scale, group=group)
        self.exit = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

    def forward(self, x, scale=None):
        x = self.sub_mean(x)
        x = self.entry(x)
        c0 = o0 = x

        b1 = self.b1(o0)
        c1 = torch.cat([c0, b1], dim=1)
        o1 = self.c1(c1)

        b2 = self.b2(o1)
        c2 = torch.cat([c1, b2], dim=1)
        o2 = self.c2(c2)

        b3 = self.b3(o2)
        c3 = torch.cat([c2, b3], dim=1)
        o3 = self.c3(c3)

        out = self.upsample(o3, scale if scale is not None else self.scale)
        out = self.exit(out)
        out = self.add_mean(out)
        return out


class CARNArch(BaseSRArch):
    ARCH_NAME = 'carn'
    FAMILY = 'carn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'entry.weight',
            'exit.weight',
            'sub_mean.shifter.weight',
            'add_mean.shifter.weight',
            'b1.b1.body.0.weight',
            'c1.body.0.weight',
            'upsample.',
        )
        if not all(any(k.startswith(req) for k in keys) for req in required):
            return 0.0
        has_up = any(k.startswith('upsample.up.body.') for k in keys)
        has_multi = any(k.startswith('upsample.up2.') for k in keys)
        if not (has_up or has_multi):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        entry_w = state_dict['entry.weight']
        num_in_ch = entry_w.shape[1]
        num_feat = entry_w.shape[0]
        num_out_ch = state_dict['exit.weight'].shape[0]

        res_w = state_dict['b1.b1.body.0.weight']
        group = overrides.pop('group', num_feat // res_w.shape[1] if res_w.shape[1] != num_feat else 1)

        keys = state_dict.keys()
        multi_scale = overrides.pop('multi_scale', any(k.startswith('upsample.up2.') for k in keys))
        scale = overrides.pop('scale', None)
        if scale is None and not multi_scale:
            stages = 0
            is_scale3 = False
            for k in keys:
                if k.startswith('upsample.up.body.') and k.endswith('.weight') and state_dict[k].dim() == 4:
                    out_ch = state_dict[k].shape[0]
                    if out_ch == 9 * num_feat:
                        is_scale3 = True
                    elif out_ch == 4 * num_feat:
                        stages += 1
            scale = 3 if is_scale3 else (2**stages if stages else 4)

        cfg = dict(
            num_in_ch=num_in_ch,
            num_out_ch=num_out_ch,
            num_feat=num_feat,
            scale=scale or 4,
            multi_scale=multi_scale,
            group=group)
        cfg.update(overrides)

        model = CARN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(CARNArch)
