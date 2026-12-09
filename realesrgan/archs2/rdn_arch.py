"""
RDN (Residual Dense Network), self-contained.

Transcribed from the official sanghyun-son/EDSR-PyTorch implementation (MIT):
https://github.com/sanghyun-son/EDSR-PyTorch (src/model/rdn.py)
- Zhang, Yulun, Yapeng Tian, Yu Kong, Bineng Zhong, and Yun Fu.
  "Residual Dense Network for Image Super-Resolution." CVPR 2018.

Module attribute names are kept identical to the official implementation
(SFENet1 / SFENet2 / RDBs / GFF / UPNet) so checkpoints trained with that
codebase load with strict key matching.

Covers checkpoints whose keys look like:
  SFENet1.weight, SFENet2.weight,
  RDBs.{i}.convs.{j}.conv.0.weight, RDBs.{i}.LFF.weight,
  GFF.0.weight, GFF.1.weight,
  UPNet.0.weight, UPNet.2.weight (x2/x3) or UPNet.4.weight (x4)

Inference caveats:
- The official presets are RDNconfig A (D=20, C=6, G=32) and RDNconfig B
  (D=16, C=8, G=64); all of those values are inferred from tensor shapes,
  so any compatible configuration loads without a config file.
- The scale is inferred from the UPNet layout: x4 models upsample twice
  with PixelShuffle(2) and carry a UPNet.4 conv; x2/x3 models are told
  apart by the G * scale * scale channel count of the first UPNet conv.
"""

import torch
from math import isqrt
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class RDB_Conv(nn.Module):

    def __init__(self, in_channels, grow_rate, kernel_size=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, grow_rate, kernel_size, padding=(kernel_size - 1) // 2, stride=1),
            nn.ReLU(),
        )

    def forward(self, x):
        out = self.conv(x)
        return torch.cat((x, out), 1)


class RDB(nn.Module):

    def __init__(self, grow_rate0, grow_rate, num_conv_layers, kernel_size=3):
        super().__init__()
        convs = []
        for c in range(num_conv_layers):
            convs.append(RDB_Conv(grow_rate0 + c * grow_rate, grow_rate))
        self.convs = nn.Sequential(*convs)
        self.LFF = nn.Conv2d(grow_rate0 + num_conv_layers * grow_rate, grow_rate0, 1, padding=0, stride=1)

    def forward(self, x):
        return self.LFF(self.convs(x)) + x


class RDN(nn.Module):

    def __init__(self,
                 num_in_ch=3,
                 num_feat=64,
                 num_block=20,
                 num_grow_ch=32,
                 num_conv_layers=6,
                 num_out_ch=3,
                 scale=4):
        super().__init__()
        kernel_size = 3

        self.SFENet1 = nn.Conv2d(num_in_ch, num_feat, kernel_size, padding=(kernel_size - 1) // 2, stride=1)
        self.SFENet2 = nn.Conv2d(num_feat, num_feat, kernel_size, padding=(kernel_size - 1) // 2, stride=1)

        self.RDBs = nn.ModuleList()
        for _ in range(num_block):
            self.RDBs.append(RDB(grow_rate0=num_feat, grow_rate=num_grow_ch, num_conv_layers=num_conv_layers))

        self.GFF = nn.Sequential(
            nn.Conv2d(num_block * num_feat, num_feat, 1, padding=0, stride=1),
            nn.Conv2d(num_feat, num_feat, kernel_size, padding=(kernel_size - 1) // 2, stride=1),
        )

        if scale == 2 or scale == 3:
            self.UPNet = nn.Sequential(
                nn.Conv2d(num_feat, num_grow_ch * scale * scale, kernel_size, padding=(kernel_size - 1) // 2, stride=1),
                nn.PixelShuffle(scale),
                nn.Conv2d(num_grow_ch, num_out_ch, kernel_size, padding=(kernel_size - 1) // 2, stride=1),
            )
        elif scale == 4:
            self.UPNet = nn.Sequential(
                nn.Conv2d(num_feat, num_grow_ch * 4, kernel_size, padding=(kernel_size - 1) // 2, stride=1),
                nn.PixelShuffle(2),
                nn.Conv2d(num_grow_ch, num_grow_ch * 4, kernel_size, padding=(kernel_size - 1) // 2, stride=1),
                nn.PixelShuffle(2),
                nn.Conv2d(num_grow_ch, num_out_ch, kernel_size, padding=(kernel_size - 1) // 2, stride=1),
            )
        else:
            raise ValueError('scale must be 2 or 3 or 4.')

    def forward(self, x):
        f__1 = self.SFENet1(x)
        x = self.SFENet2(f__1)

        rdb_outs = []
        for i in range(len(self.RDBs)):
            x = self.RDBs[i](x)
            rdb_outs.append(x)

        x = self.GFF(torch.cat(rdb_outs, 1))
        x += f__1

        return self.UPNet(x)


class RDNArch(BaseSRArch):
    ARCH_NAME = 'rdn'
    FAMILY = 'rdn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'SFENet1.weight',
            'SFENet2.weight',
            'RDBs.0.convs.0.conv.0.weight',
            'RDBs.0.LFF.weight',
            'GFF.0.weight',
            'GFF.1.weight',
            'UPNet.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        num_block = len({k.split('.')[1] for k in state_dict if k.startswith('RDBs.') and k.split('.')[1].isdigit()})
        num_conv_layers = len({k.split('.')[3] for k in state_dict if k.startswith('RDBs.0.convs.')})

        num_feat = state_dict['SFENet1.weight'].shape[0]
        num_grow_ch = state_dict['RDBs.0.convs.0.conv.0.weight'].shape[0]

        if 'UPNet.4.weight' in state_dict:
            scale = 4
        else:
            scale = isqrt(state_dict['UPNet.0.weight'].shape[0] // num_grow_ch)

        cfg = dict(
            num_in_ch=state_dict['SFENet1.weight'].shape[1],
            num_feat=num_feat,
            num_block=num_block,
            num_grow_ch=num_grow_ch,
            num_conv_layers=num_conv_layers,
            num_out_ch=state_dict[f'UPNet.{4 if scale == 4 else 2}.weight'].shape[0],
            scale=scale,
        )
        cfg.update(overrides)

        model = RDN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(RDNArch)
