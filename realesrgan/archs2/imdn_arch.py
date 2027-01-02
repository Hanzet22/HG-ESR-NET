"""
IMDN (Information Multi-Distillation Network), self-contained.

Transcribed from the official author's MIT implementation:
https://github.com/ofsoundof/IMDN (models/IMDN.py + models/basicblock.py)
- Hui, Zheng, Xinbo Gao, Yunchu Yang, and Xiumei Wang. "Lightweight Image
  Super-Resolution with Information Multi-distillation Network." ACM MM 2019.

Module attribute names are kept identical to the official implementation
(model.0 head conv, model.1.sub.{i} IMDBlocks, model.2.0 PixelShuffle conv)
so checkpoints trained with that codebase load with strict key matching.

Covers checkpoints whose keys look like:
  model.0.weight,
  model.1.sub.{i}.conv1.0.weight, model.1.sub.{i}.conv2.0.weight,
  model.1.sub.{i}.conv3.0.weight, model.1.sub.{i}.conv4.weight,
  model.1.sub.{i}.conv1x1.weight,
  model.1.sub.{nb}.weight (final body conv),
  model.2.0.weight (PixelShuffle upsampling conv)

Two upsampler variants exist in the wild and both load (V1.6.4 log-driven
fix): the Sequential variant above (keys model.2.0.weight, PixelShuffle
inside the module) and the KAIR release variant (keys model.2.weight, a bare
upsampling conv whose spatial upsample happens in forward via pixel_shuffle -
e.g. KAIR's imdn_x4.pth). detect() and build() branch on whichever key is
present.

Inference caveats:
- The activation inside each IMDBlock ('L' LeakyReLU by default, 'R' ReLU in
  some AIM19 entries) is parameterless and therefore not recoverable from a
  checkpoint; it defaults to 'L' and can be overridden.
- The scale is recovered from the PixelShuffle conv assuming the usual
  out_nc == in_nc convention of the released checkpoints.
"""

import torch
from math import isqrt
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


def _conv(in_channels=64,
          out_channels=64,
          kernel_size=3,
          stride=1,
          padding=1,
          bias=True,
          mode='CBR',
          negative_slope=0.2):
    layers = []
    for t in mode:
        if t == 'C':
            layers.append(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    bias=bias))
        elif t == 'R':
            layers.append(nn.ReLU(inplace=True))
        elif t == 'L':
            layers.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
        elif t in ('2', '3', '4'):
            layers.append(nn.PixelShuffle(upscale_factor=int(t)))
        else:
            raise NotImplementedError(f'Undefined conv mode element: {t}')
    if len(layers) == 1:
        return layers[0]
    return nn.Sequential(*layers)


class IMDBlock(nn.Module):

    def __init__(self,
                 in_channels=64,
                 out_channels=64,
                 kernel_size=3,
                 stride=1,
                 padding=1,
                 bias=True,
                 mode='CL',
                 d_rate=0.25,
                 negative_slope=0.05):
        super().__init__()
        self.d_nc = int(in_channels * d_rate)
        self.r_nc = int(in_channels - self.d_nc)

        self.conv1 = _conv(in_channels, in_channels, kernel_size, stride, padding, bias, mode, negative_slope)
        self.conv2 = _conv(self.r_nc, in_channels, kernel_size, stride, padding, bias, mode, negative_slope)
        self.conv3 = _conv(self.r_nc, in_channels, kernel_size, stride, padding, bias, mode, negative_slope)
        self.conv4 = _conv(self.r_nc, self.d_nc, kernel_size, stride, padding, bias, mode[0], negative_slope)
        self.conv1x1 = _conv(
            self.d_nc * 4,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias,
            mode=mode[0],
            negative_slope=negative_slope)

    def forward(self, x):
        d1, r1 = torch.split(self.conv1(x), (self.d_nc, self.r_nc), dim=1)
        d2, r2 = torch.split(self.conv2(r1), (self.d_nc, self.r_nc), dim=1)
        d3, r3 = torch.split(self.conv3(r2), (self.d_nc, self.r_nc), dim=1)
        d4 = self.conv4(r3)
        res = self.conv1x1(torch.cat((d1, d2, d3, d4), dim=1))
        return x + res


class ShortcutBlock(nn.Module):

    def __init__(self, submodule):
        super().__init__()
        self.sub = submodule

    def forward(self, x):
        output = x + self.sub(x)
        return output


class IMDN(nn.Module):

    def __init__(self,
                 in_nc=3,
                 out_nc=3,
                 nc=64,
                 nb=6,
                 upscale=4,
                 act_mode='L',
                 negative_slope=0.05,
                 upsampler='shuffled'):
        super().__init__()
        if 'R' in act_mode:
            act = 'R'
        else:
            act = 'L'

        self.upscale = upscale
        self.upsampler = upsampler

        m_head = _conv(in_nc, nc, mode='C')
        m_body = [IMDBlock(nc, nc, mode='C' + act, negative_slope=negative_slope) for _ in range(nb)]
        m_body.append(_conv(nc, nc, mode='C'))

        if upsampler == 'shuffled':
            m_uper = _conv(nc, out_nc * (upscale**2), mode='C' + str(upscale), negative_slope=negative_slope)
        elif upsampler == 'plain':
            m_uper = _conv(nc, out_nc * (upscale**2), mode='C', negative_slope=negative_slope)
        else:
            raise NotImplementedError(f'IMDN upsampler must be shuffled or plain, got {upsampler!r}')

        self.model = nn.Sequential(m_head, ShortcutBlock(nn.Sequential(*m_body)), m_uper)

    def forward(self, x):
        x = self.model(x)
        if self.upsampler == 'plain':
            x = nn.functional.pixel_shuffle(x, self.upscale)
        return x


class IMDNArch(BaseSRArch):
    ARCH_NAME = 'imdn'
    FAMILY = 'imdn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'model.0.weight',
            'model.1.sub.0.conv1.0.weight',
            'model.1.sub.0.conv4.weight',
            'model.1.sub.0.conv1x1.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if 'model.2.0.weight' not in keys and 'model.2.weight' not in keys:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        sub_indices = {
            int(k.split('.')[3])
            for k in state_dict if k.startswith('model.1.sub.') and k.split('.')[3].isdigit()
        }
        nb = max(sub_indices)

        upsampler = 'shuffled' if 'model.2.0.weight' in state_dict else 'plain'
        ups_out = state_dict['model.2.0.weight' if upsampler == 'shuffled' else 'model.2.weight'].shape[0]
        in_nc = state_dict['model.0.weight'].shape[1]

        cfg = dict(
            in_nc=in_nc,
            out_nc=in_nc,
            nc=state_dict['model.0.weight'].shape[0],
            nb=nb,
            upscale=isqrt(ups_out // in_nc),
            act_mode='L',
            upsampler=upsampler,
        )
        cfg.update(overrides)

        model = IMDN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(IMDNArch)
