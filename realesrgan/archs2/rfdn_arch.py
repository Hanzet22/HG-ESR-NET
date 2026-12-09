"""
RFDN (Residual Feature Distillation Network), self-contained.

Transcribed from the official MIT implementation:
https://github.com/njulj/RFDN (RFDN.py + block.py)
- Liu, Jie, Jie Tang, and Gangshan Wu. "Residual Feature Distillation
  Network for Lightweight Image Super-Resolution." ECCV 2020 Workshops.

Module attribute names are kept identical to the official implementation
(fea_conv / B1..B4 / c / LR_conv / upsampler with RFDB sub-branches
c1_d/c1_r/c2_d/c2_r/c3_d/c3_r/c4/c5/esa) so checkpoints trained with that
codebase load with strict key matching.

Covers checkpoints whose keys look like:
  fea_conv.weight,
  B{i}.c1_d.weight, B{i}.c1_r.weight, B{i}.c2_d.weight, B{i}.c2_r.weight,
  B{i}.c3_d.weight, B{i}.c3_r.weight, B{i}.c4.weight, B{i}.c5.weight,
  B{i}.esa.{conv1,conv_f,conv_max,conv2,conv3,conv3_,conv4}.weight,
  c.0.weight, LR_conv.weight, upsampler.0.weight

Inference caveats:
- The official model hardcodes four RFDB blocks; this transcription infers
  the block count from the B{i} attribute indices and keeps the official
  attribute naming for any count.
- The upsampling scale is recovered from the PixelShuffle conv assuming the
  usual out_nc == in_nc convention of the released checkpoints; an override
  (out_nc) is available for unusual color layouts.
"""

import torch
from math import isqrt
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class ESA(nn.Module):

    def __init__(self, n_feats):
        super().__init__()
        f = n_feats // 4
        self.conv1 = nn.Conv2d(n_feats, f, kernel_size=1)
        self.conv_f = nn.Conv2d(f, f, kernel_size=1)
        self.conv_max = nn.Conv2d(f, f, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(f, f, kernel_size=3, stride=2, padding=0)
        self.conv3 = nn.Conv2d(f, f, kernel_size=3, padding=1)
        self.conv3_ = nn.Conv2d(f, f, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(f, n_feats, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        c1_ = (self.conv1(x))
        c1 = self.conv2(c1_)
        v_max = nn.functional.max_pool2d(c1, kernel_size=7, stride=3)
        v_range = self.relu(self.conv_max(v_max))
        c3 = self.relu(self.conv3(v_range))
        c3 = self.conv3_(c3)
        c3 = nn.functional.interpolate(c3, (x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        cf = self.conv_f(c1_)
        c4 = self.conv4(c3 + cf)
        m = self.sigmoid(c4)

        return x * m


class RFDB(nn.Module):

    def __init__(self, in_channels, distillation_rate=0.25):
        super().__init__()
        self.dc = self.distilled_channels = in_channels // 2
        self.rc = self.remaining_channels = in_channels
        self.c1_d = nn.Conv2d(in_channels, self.dc, 1)
        self.c1_r = nn.Conv2d(in_channels, self.rc, 3, padding=1)
        self.c2_d = nn.Conv2d(self.remaining_channels, self.dc, 1)
        self.c2_r = nn.Conv2d(self.remaining_channels, self.rc, 3, padding=1)
        self.c3_d = nn.Conv2d(self.remaining_channels, self.dc, 1)
        self.c3_r = nn.Conv2d(self.remaining_channels, self.rc, 3, padding=1)
        self.c4 = nn.Conv2d(self.remaining_channels, self.dc, 3, padding=1)
        self.act = nn.LeakyReLU(0.05, inplace=True)
        self.c5 = nn.Conv2d(self.dc * 4, in_channels, 1)
        self.esa = ESA(in_channels)

    def forward(self, input):
        distilled_c1 = self.act(self.c1_d(input))
        r_c1 = (self.c1_r(input))
        r_c1 = self.act(r_c1 + input)

        distilled_c2 = self.act(self.c2_d(r_c1))
        r_c2 = (self.c2_r(r_c1))
        r_c2 = self.act(r_c2 + r_c1)

        distilled_c3 = self.act(self.c3_d(r_c2))
        r_c3 = (self.c3_r(r_c2))
        r_c3 = self.act(r_c3 + r_c2)

        r_c4 = self.act(self.c4(r_c3))

        out = torch.cat([distilled_c1, distilled_c2, distilled_c3, r_c4], dim=1)
        out_fused = self.esa(self.c5(out))

        return out_fused


class RFDN(nn.Module):

    def __init__(self, in_nc=3, nf=50, num_modules=4, out_nc=3, upscale=4):
        super().__init__()

        self.fea_conv = nn.Conv2d(in_nc, nf, 3, padding=1)

        for i in range(num_modules):
            setattr(self, f'B{i + 1}', RFDB(in_channels=nf))
        self.num_modules = num_modules
        self.c = nn.Sequential(nn.Conv2d(nf * num_modules, nf, kernel_size=1), nn.LeakyReLU(0.05, inplace=True))

        self.LR_conv = nn.Conv2d(nf, nf, 3, padding=1)

        up_conv = nn.Conv2d(nf, out_nc * (upscale**2), 3, padding=1)
        self.upsampler = nn.Sequential(up_conv, nn.PixelShuffle(upscale_factor=upscale))
        self.scale_idx = 0

    def forward(self, input):
        out_fea = self.fea_conv(input)

        out_blocks = []
        block_in = out_fea
        for i in range(1, self.num_modules + 1):
            block_in = getattr(self, f'B{i}')(block_in)
            out_blocks.append(block_in)

        out_b_cat = self.c(torch.cat(out_blocks, dim=1))
        out_lr = self.LR_conv(out_b_cat) + out_fea

        output = self.upsampler(out_lr)

        return output

    def set_scale(self, scale_idx):
        self.scale_idx = scale_idx


class RFDNArch(BaseSRArch):
    ARCH_NAME = 'rfdn'
    FAMILY = 'rfdn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'fea_conv.weight',
            'B1.c1_d.weight',
            'B1.c1_r.weight',
            'B1.esa.conv1.weight',
            'c.0.weight',
            'LR_conv.weight',
            'upsampler.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        num_modules = len({k.split('.')[0] for k in state_dict if k.startswith('B') and k.split('.')[0][1:].isdigit()})

        ups_out = state_dict['upsampler.0.weight'].shape[0]
        in_nc = state_dict['fea_conv.weight'].shape[1]

        cfg = dict(
            in_nc=in_nc,
            nf=state_dict['fea_conv.weight'].shape[0],
            num_modules=num_modules,
            out_nc=in_nc,
            upscale=isqrt(ups_out // in_nc),
        )
        cfg.update(overrides)

        model = RFDN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(RFDNArch)
