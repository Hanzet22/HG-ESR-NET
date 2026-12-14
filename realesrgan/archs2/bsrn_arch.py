"""
BSRN (Blueprint Separable Residual Network), self-contained.

Transcribed from the official MIT implementation:
https://github.com/xiaom233/BSRN (basicsr/archs/BSRN_arch.py,
basicsr/archs/rfdnfinalB5_arch.py, basicsr/archs/Blocks.py,
basicsr/archs/Upsamplers.py)
- Li, Hoven et al. "Blueprint Separable Residual Network for Efficient
  Image Super-Resolution." ECCV 2022 Workshops (AIM), arXiv:2205.05996.
- MIT License, "Copyright (c) 2022 Hoven Li" - verified directly against
  the LICENSE file in the official repository (December 2026).

Module attribute names are kept identical to the official implementation
(fea_conv / B1..Bn / c1 / GELU / c2 / upsampler.upsampleOneStep, with ESDB
sub-branches c1_d/c1_r/c2_d/c2_r/c3_d/c3_r/c4/c5/esa/cca and the BSRN-S
RFDB variant adding cw/conv_out) so checkpoints trained with that codebase
load with strict key matching.

Covers the two variants the authors actually released:

- BSRN x2/x3/x4 (BSRN_arch.py): Blueprint separable convs with a 1x1
  Conv2d pointwise (4D pw weights), ESDB distillation blocks, ESA with
  Conv2d attention heads, 1x1 Conv2d trunk fusion (c1).
- BSRN-S (rfdnfinalB5_arch.py + Blocks.py, "BSRN-S_C48B5"): same skeleton
  but the pointwise is nn.Linear (2D pw weights, permute-based forward),
  blocks are RFDB with a per-channel learnable gain (cw) and a Linear
  conv_out, and the ESA heads are Linear.

Both funnel the input through `torch.cat([input]*4, dim=1)` (a 12-channel
replication) before fea_conv, and end in the shared PixelShuffleDirect
upsampler (one 3x3 conv to scale^2*out_nc channels + nn.PixelShuffle).

Inference caveats:
- The official code also supports conv='BSConvS' / 'DepthWiseConv' and
  pixelshuffleblock/nearestconv/pa upsamplers, but no checkpoint with
  those variants was ever released by the authors. detect() only claims
  the released BSConvU + pixelshuffledirect layout; BSConvS checkpoints
  (pw1/pw2 keys) are deliberately not claimed.
- The scale is recovered from the upsample conv output channels assuming
  the usual out_nc == in_nc convention (ups_out / scale^2 == in_nc).
- forward expects input in [0, 1]; output stays in the model's native
  range like the rest of archs2.
"""

import torch
from math import isqrt
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class _BSConvU(nn.Module):
    """Blueprint separable conv, Conv2d-1x1 pointwise flavour (BSRN x2/x3/x4)."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True):
        super().__init__()
        # pointwise (official BSConvU: bias=False on the 1x1)
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), bias=False)
        # depthwise
        self.dw = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=out_channels,
            bias=bias,
        )

    def forward(self, fea):
        return self.dw(self.pw(fea))


class _BSConvULinear(nn.Module):
    """Blocks.BSConvU flavour: nn.Linear pointwise, permute-based (BSRN-S)."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True):
        super().__init__()
        self.pw = nn.Linear(in_channels, out_channels)
        self.dw = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=out_channels,
            bias=bias,
        )

    def forward(self, fea):
        fea = fea.permute(0, 2, 3, 1)
        fea = self.pw(fea)
        return self.dw(fea.permute(0, 3, 1, 2))


def _stdv_channels(f):
    f_mean = _mean_channels(f)
    f_variance = (f - f_mean).pow(2).sum(3, keepdim=True).sum(2, keepdim=True) / (f.size(2) * f.size(3))
    return f_variance.pow(0.5)


def _mean_channels(f):
    spatial_sum = f.sum(3, keepdim=True).sum(2, keepdim=True)
    return spatial_sum / (f.size(2) * f.size(3))


class _CCALayer(nn.Module):
    """Compact channel attention (contrast + avg pool gate)."""

    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        y = _stdv_channels(x) + self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


class _ESAConv(nn.Module):
    """Enhanced Spatial Attention, Conv2d heads (BSRN x2/x3/x4)."""

    def __init__(self, num_feat, conv):
        super().__init__()
        f = num_feat // 4
        self.conv1 = nn.Conv2d(num_feat, f, 1)
        self.conv_f = nn.Conv2d(f, f, 1)
        self.maxPooling = nn.MaxPool2d(kernel_size=7, stride=3)
        self.conv_max = conv(f, f, kernel_size=3)
        self.conv2 = conv(f, f, kernel_size=3, stride=2, padding=0)
        self.conv3 = conv(f, f, kernel_size=3)
        self.conv3_ = conv(f, f, kernel_size=3)
        self.conv4 = nn.Conv2d(f, num_feat, 1)
        self.sigmoid = nn.Sigmoid()
        self.GELU = nn.GELU()

    def forward(self, input):
        c1_ = self.conv1(input)
        c1 = self.conv2(c1_)
        v_max = self.maxPooling(c1)
        v_range = self.GELU(self.conv_max(v_max))
        c3 = self.GELU(self.conv3(v_range))
        c3 = self.conv3_(c3)
        c3 = nn.functional.interpolate(c3, (input.size(2), input.size(3)), mode='bilinear', align_corners=False)
        cf = self.conv_f(c1_)
        c4 = self.conv4(c3 + cf)
        m = self.sigmoid(c4)
        return input * m


class _ESALinear(nn.Module):
    """Enhanced Spatial Attention, nn.Linear heads with permutes (BSRN-S)."""

    def __init__(self, num_feat, conv):
        super().__init__()
        f = num_feat // 4
        self.conv1 = nn.Linear(num_feat, f)
        self.conv_f = nn.Linear(f, f)
        self.maxPooling = nn.MaxPool2d(kernel_size=7, stride=3)
        self.conv_max = conv(f, f, kernel_size=3)
        self.conv2 = nn.Conv2d(f, f, 3, 2, 0)
        self.conv3 = conv(f, f, kernel_size=3)
        self.conv3_ = conv(f, f, kernel_size=3)
        self.conv4 = nn.Linear(f, num_feat)
        self.sigmoid = nn.Sigmoid()
        self.GELU = nn.GELU()

    def forward(self, input):
        x = input.permute(0, 2, 3, 1)
        c1_ = self.conv1(x)
        c1 = self.conv2(c1_.permute(0, 3, 1, 2))
        v_max = self.maxPooling(c1)
        v_range = self.GELU(self.conv_max(v_max))
        c3 = self.GELU(self.conv3(v_range))
        c3 = self.conv3_(c3)
        c3 = nn.functional.interpolate(c3, (input.size(2), input.size(3)), mode='bilinear', align_corners=False)
        cf = self.conv_f(c1_)
        c4 = self.conv4(c3.permute(0, 2, 3, 1) + cf)
        m = self.sigmoid(c4.permute(0, 3, 1, 2))
        return input * m


class _ESDB(nn.Module):
    """Efficient Split-Block Distillation block of BSRN (x2/x3/x4)."""

    def __init__(self, in_channels, out_channels, conv):
        super().__init__()
        self.dc = self.distilled_channels = in_channels // 2
        self.rc = self.remaining_channels = in_channels
        self.c1_d = nn.Conv2d(in_channels, self.dc, 1)
        self.c1_r = conv(in_channels, self.rc, kernel_size=3)
        self.c2_d = nn.Conv2d(self.remaining_channels, self.dc, 1)
        self.c2_r = conv(self.remaining_channels, self.rc, kernel_size=3)
        self.c3_d = nn.Conv2d(self.remaining_channels, self.dc, 1)
        self.c3_r = conv(self.remaining_channels, self.rc, kernel_size=3)
        self.c4 = conv(self.remaining_channels, self.dc, kernel_size=3)
        self.act = nn.GELU()
        self.c5 = nn.Conv2d(self.dc * 4, in_channels, 1)
        self.esa = _ESAConv(in_channels, conv)
        self.cca = _CCALayer(in_channels)

    def forward(self, input):
        distilled_c1 = self.act(self.c1_d(input))
        r_c1 = self.c1_r(input)
        r_c1 = self.act(r_c1 + input)

        distilled_c2 = self.act(self.c2_d(r_c1))
        r_c2 = self.c2_r(r_c1)
        r_c2 = self.act(r_c2 + r_c1)

        distilled_c3 = self.act(self.c3_d(r_c2))
        r_c3 = self.c3_r(r_c2)
        r_c3 = self.act(r_c3 + r_c2)

        r_c4 = self.act(self.c4(r_c3))

        out = torch.cat([distilled_c1, distilled_c2, distilled_c3, r_c4], dim=1)
        out = self.c5(out)
        out_fused = self.esa(out)
        out_fused = self.cca(out_fused)
        return out_fused + input


class _RFDB(nn.Module):
    """Residual Feature Distillation block of BSRN-S (Linear distillation + cw gain)."""

    def __init__(self, in_channels, out_channels, conv):
        super().__init__()
        self.dc = self.distilled_channels = in_channels // 2
        self.rc = self.remaining_channels = in_channels
        self.c1_d = nn.Linear(in_channels, self.dc)
        self.c1_r = conv(in_channels, self.rc, kernel_size=3)
        self.c2_d = nn.Linear(self.remaining_channels, self.dc)
        self.c2_r = conv(self.remaining_channels, self.rc, kernel_size=3)
        self.c3_d = nn.Linear(self.remaining_channels, self.dc)
        self.c3_r = conv(self.remaining_channels, self.rc, kernel_size=3)
        self.c4 = conv(self.remaining_channels, self.dc, kernel_size=3)
        self.act = nn.GELU()
        self.c5 = nn.Linear(self.dc * 4, in_channels)
        self.esa = _ESALinear(in_channels, conv)
        self.cw = nn.Parameter(torch.normal(mean=1.0, std=0.2, size=(1, in_channels)))
        self.conv_out = nn.Linear(in_channels, out_channels)

    def forward(self, input):
        distilled_c1 = self.act(self.c1_d(input.permute(0, 2, 3, 1)))
        r_c1 = self.c1_r(input)
        r_c1 = self.act(r_c1 + input)

        distilled_c2 = self.act(self.c2_d(r_c1.permute(0, 2, 3, 1)))
        r_c2 = self.c2_r(r_c1)
        r_c2 = self.act(r_c2 + r_c1)

        distilled_c3 = self.act(self.c3_d(r_c2.permute(0, 2, 3, 1)))
        r_c3 = self.c3_r(r_c2)
        r_c3 = self.act(r_c3 + r_c2)

        r_c4 = self.act(self.c4(r_c3))

        out = torch.cat([distilled_c1, distilled_c2, distilled_c3, r_c4.permute(0, 2, 3, 1)], dim=3)
        out = self.c5(out).permute(0, 3, 1, 2)
        out_fused = self.esa(out)
        out_fused = out_fused.permute(0, 2, 3, 1) * self.cw
        out_fused = self.conv_out(out_fused)
        return out_fused.permute(0, 3, 1, 2) + input


class _PixelShuffleDirect(nn.Module):
    """Upsamplers.PixelShuffleDirect: one 3x3 conv + PixelShuffle."""

    def __init__(self, scale, num_feat, num_out_ch):
        super().__init__()
        self.upsampleOneStep = nn.Sequential(
            nn.Conv2d(num_feat, (scale**2) * num_out_ch, 3, 1, 1),
            nn.PixelShuffle(scale),
        )

    def forward(self, x):
        return self.upsampleOneStep(x)


class BSRN(nn.Module):
    """BSRN / BSRN-S body shared by both released variants.

    `linear_pw=True` selects the BSRN-S (RFDNFINALB5) flavour: nn.Linear
    pointwise convs, RFDB blocks with the cw gain, Linear ESA heads and
    Linear trunk fusion (c1). The default matches BSRN x2/x3/x4.
    """

    def __init__(self, num_in_ch=3, num_feat=64, num_block=8, num_out_ch=3, upscale=4, linear_pw=False):
        super().__init__()
        conv = _BSConvULinear if linear_pw else _BSConvU
        block = _RFDB if linear_pw else _ESDB
        self.linear_pw = linear_pw

        self.fea_conv = conv(num_in_ch * 4, num_feat, kernel_size=3)
        for i in range(1, num_block + 1):
            setattr(self, f'B{i}', block(in_channels=num_feat, out_channels=num_feat, conv=conv))
        self.num_block = num_block

        if linear_pw:
            self.c1 = nn.Linear(num_feat * num_block, num_feat)
        else:
            self.c1 = nn.Conv2d(num_feat * num_block, num_feat, 1)
        self.GELU = nn.GELU()
        self.c2 = conv(num_feat, num_feat, kernel_size=3)

        self.upsampler = _PixelShuffleDirect(scale=upscale, num_feat=num_feat, num_out_ch=num_out_ch)

    def forward(self, input):
        input = torch.cat([input, input, input, input], dim=1)
        out_fea = self.fea_conv(input)
        out_blocks = []
        block_in = out_fea
        for i in range(1, self.num_block + 1):
            block_in = getattr(self, f'B{i}')(block_in)
            out_blocks.append(block_in)
        trunk = torch.cat(out_blocks, dim=1)
        if self.linear_pw:
            out_b = self.c1(trunk.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        else:
            out_b = self.c1(trunk)
        out_b = self.GELU(out_b)
        out_lr = self.c2(out_b) + out_fea
        return self.upsampler(out_lr)


class BSRNArch(BaseSRArch):
    ARCH_NAME = 'bsrn'
    FAMILY = 'efficient-bsconv'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'fea_conv.pw.weight',
            'fea_conv.dw.weight',
            'B1.c1_r.dw.weight',
            'B1.esa.conv_max.dw.weight',
            'c1.weight',
            'c2.dw.weight',
            'upsampler.upsampleOneStep.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        # BSConvS variants (pw1/pw2 pointwise) were never released as
        # checkpoints; leave them unclaimed so they fail with a clear
        # "unknown arch" instead of a strict-load error here.
        if any('.pw1.' in k or '.pw2.' in k for k in keys):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        pw = state_dict['fea_conv.pw.weight']
        linear_pw = pw.dim() == 2
        num_feat = pw.shape[0]
        num_in_ch = pw.shape[1] // 4
        num_block = len({k.split('.')[0] for k in state_dict if k.startswith('B') and k.split('.')[0][1:].isdigit()})

        up_out = state_dict['upsampler.upsampleOneStep.0.weight'].shape[0]
        # released checkpoints use out_nc == in_nc; scale^2 = up_out / out_nc
        num_out_ch = num_in_ch
        upscale = isqrt(up_out // num_out_ch)

        cfg = dict(
            num_in_ch=num_in_ch,
            num_feat=num_feat,
            num_block=num_block,
            num_out_ch=num_out_ch,
            upscale=upscale,
            linear_pw=linear_pw,
        )
        cfg.update(overrides)

        model = BSRN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(BSRNArch)
