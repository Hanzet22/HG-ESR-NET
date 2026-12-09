"""
DDBPN (Deep Back-Projection Network), self-contained.

Transcribed from the official sanghyun-son/EDSR-PyTorch implementation (MIT):
https://github.com/sanghyun-son/EDSR-PyTorch (src/model/ddbpn.py + common.py)
- Haris, Muhammad, Gregory Shakhnarovich, and Norikazu Otani.
  "Deep Back-Projection Networks for Super-Resolution." CVPR 2018.

Module attribute names are kept identical to the official implementation
(sub_mean / initial / upmodules / downmodules / reconstruction / add_mean)
so checkpoints trained with that codebase load with strict key matching.

Covers checkpoints whose keys look like:
  sub_mean.weight, add_mean.weight,
  initial.0.weight, initial.2.weight,
  upmodules.{i}.bottleneck.0.weight (only where the official depth places a
  bottleneck), upmodules.{i}.conv_1.0.weight, upmodules.{i}.conv_2.0.weight,
  upmodules.{i}.conv_3.0.weight,
  downmodules.{i}.... (same DenseProjection layout),
  reconstruction.0.weight

Inference caveats:
- The number of projection units (official depth=6) and the feature count
  (official nr=32) are inferred from the ModuleList indices and shapes.
- The scale is recovered from the projection kernel size (6 -> x2,
  8 -> x4, 12 -> x8) as fixed by the official projection_conv table.
- The official model hardcodes the DIV2K RGB mean (0.4488, 0.4371, 0.4040)
  inside sub_mean/add_mean; checkpoints trained with a different mean need
  a manual rebuild.
"""

import torch
from torch import nn as nn

from .base import BaseSRArch
from .edsr_arch import MeanShift
from .registry import ARCH2_REGISTRY


def _projection_conv(in_channels, out_channels, scale, up=True):
    kernel_size, stride, padding = {
        2: (6, 2, 2),
        4: (8, 4, 2),
        8: (12, 8, 2),
    }[scale]
    if up:
        conv_f = nn.ConvTranspose2d
    else:
        conv_f = nn.Conv2d

    return conv_f(in_channels, out_channels, kernel_size, stride=stride, padding=padding)


class DenseProjection(nn.Module):

    def __init__(self, in_channels, nr, scale, up=True, bottleneck=True):
        super().__init__()
        if bottleneck:
            self.bottleneck = nn.Sequential(nn.Conv2d(in_channels, nr, 1), nn.PReLU(nr))
            inter_channels = nr
        else:
            self.bottleneck = None
            inter_channels = in_channels

        self.conv_1 = nn.Sequential(_projection_conv(inter_channels, nr, scale, up), nn.PReLU(nr))
        self.conv_2 = nn.Sequential(_projection_conv(nr, inter_channels, scale, not up), nn.PReLU(inter_channels))
        self.conv_3 = nn.Sequential(_projection_conv(inter_channels, nr, scale, up), nn.PReLU(nr))

    def forward(self, x):
        if self.bottleneck is not None:
            x = self.bottleneck(x)

        a_0 = self.conv_1(x)
        b_0 = self.conv_2(a_0)
        e = b_0.sub(x)
        a_1 = self.conv_3(e)

        out = a_0.add(a_1)

        return out


class DDBPN(nn.Module):

    def __init__(self, num_in_ch=3, num_feat=128, nr=32, depth=6, scale=4):
        super().__init__()
        n0 = num_feat
        self.depth = depth

        self.sub_mean = MeanShift()
        initial = [
            nn.Conv2d(num_in_ch, n0, 3, padding=1),
            nn.PReLU(n0),
            nn.Conv2d(n0, nr, 1),
            nn.PReLU(nr),
        ]
        self.initial = nn.Sequential(*initial)

        self.upmodules = nn.ModuleList()
        self.downmodules = nn.ModuleList()
        channels = nr
        for i in range(self.depth):
            self.upmodules.append(DenseProjection(channels, nr, scale, True, i > 1))
            if i != 0:
                channels += nr

        channels = nr
        for i in range(self.depth - 1):
            self.downmodules.append(DenseProjection(channels, nr, scale, False, i != 0))
            channels += nr

        reconstruction = [nn.Conv2d(self.depth * nr, num_in_ch, 3, padding=1)]
        self.reconstruction = nn.Sequential(*reconstruction)

        self.add_mean = MeanShift(sign=1)

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.initial(x)

        h_list = []
        l_list = []
        for i in range(self.depth - 1):
            if i == 0:
                lr = x
            else:
                lr = torch.cat(l_list, dim=1)
            h_list.append(self.upmodules[i](lr))
            l_list.append(self.downmodules[i](torch.cat(h_list, dim=1)))

        h_list.append(self.upmodules[-1](torch.cat(l_list, dim=1)))
        out = self.reconstruction(torch.cat(h_list, dim=1))
        out = self.add_mean(out)

        return out


class DDBPNArch(BaseSRArch):
    ARCH_NAME = 'ddbpn'
    FAMILY = 'ddbpn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'sub_mean.weight',
            'add_mean.weight',
            'initial.0.weight',
            'initial.2.weight',
            'upmodules.0.conv_1.0.weight',
            'downmodules.0.conv_1.0.weight',
            'reconstruction.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if 'body.0.0.weight' in keys:
            return 0.0
        if state_dict['initial.2.weight'].shape[2] != 1:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        kernel_to_scale = {6: 2, 8: 4, 12: 8}
        scale = kernel_to_scale[state_dict['upmodules.0.conv_1.0.weight'].shape[2]]

        depth = len({k.split('.')[1] for k in state_dict if k.startswith('upmodules.') and k.split('.')[1].isdigit()})

        cfg = dict(
            num_in_ch=state_dict['initial.0.weight'].shape[1],
            num_feat=state_dict['initial.0.weight'].shape[0],
            nr=state_dict['initial.2.weight'].shape[0],
            depth=depth,
            scale=scale,
        )
        cfg.update(overrides)

        model = DDBPN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(DDBPNArch)
