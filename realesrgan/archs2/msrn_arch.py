"""
MSRN (Multi-scale Residual Network), self-contained.

Transcribed from the official MIVRC/MSRN-PyTorch implementation (MIT):
https://github.com/MIVRC/MSRN-PyTorch (MSRN/Test/code/model/msrn.py + common.py)
- Li, Juncheng et al. "Multi-scale Residual Network for Image Super-Resolution."
  ECCV 2018.

Module attribute names are kept identical to the official implementation
(head/body.N.conv_3_1/.../tail, sub_mean/add_mean) so official/community MSRN
checkpoints (MSRN_x2/x3/x4 DIV2K releases) load with strict key matching.

Covers checkpoints whose keys look like:
  head.0.weight, body.0.conv_3_1.weight, body.0.confusion.weight,
  tail.0.weight, tail.2.0.weight, sub_mean.weight, add_mean.weight
"""

import math
import re
import torch
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class MeanShift(nn.Conv2d):

    def __init__(self, rgb_range=1, rgb_mean=(0.4488, 0.4371, 0.4040), rgb_std=(1.0, 1.0, 1.0), sign=-1):
        super().__init__(3, 3, kernel_size=1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1)
        self.weight.data.div_(std.view(3, 1, 1, 1))
        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean)
        self.bias.data.div_(std)
        self.requires_grad = False


class Upsampler(nn.Sequential):

    def __init__(self, conv, scale, n_feats, bn=False, act=False, bias=True):
        m = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log(scale, 2))):
                m.append(conv(n_feats, 4 * n_feats, 3, bias))
                m.append(nn.PixelShuffle(2))
                if bn:
                    m.append(nn.BatchNorm2d(n_feats))
                if act:
                    m.append(act())
        elif scale == 3:
            m.append(conv(n_feats, 9 * n_feats, 3, bias))
            m.append(nn.PixelShuffle(3))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if act:
                m.append(act())
        else:
            raise NotImplementedError
        super().__init__(*m)


def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=(kernel_size // 2), bias=bias)


class MSRB(nn.Module):

    def __init__(self, n_feats=64):
        super().__init__()

        kernel_size_1 = 3
        kernel_size_2 = 5

        self.conv_3_1 = default_conv(n_feats, n_feats, kernel_size_1)
        self.conv_3_2 = default_conv(n_feats * 2, n_feats * 2, kernel_size_1)
        self.conv_5_1 = default_conv(n_feats, n_feats, kernel_size_2)
        self.conv_5_2 = default_conv(n_feats * 2, n_feats * 2, kernel_size_2)
        self.confusion = nn.Conv2d(n_feats * 4, n_feats, 1, padding=0, stride=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        input_1 = x
        output_3_1 = self.relu(self.conv_3_1(input_1))
        output_5_1 = self.relu(self.conv_5_1(input_1))
        input_2 = torch.cat([output_3_1, output_5_1], 1)
        output_3_2 = self.relu(self.conv_3_2(input_2))
        output_5_2 = self.relu(self.conv_5_2(input_2))
        input_3 = torch.cat([output_3_2, output_5_2], 1)
        output = self.confusion(input_3)
        output += x
        return output


class MSRN(nn.Module):

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_blocks=8, scale=4):
        super().__init__()

        kernel_size = 3
        self.n_blocks = num_blocks
        self.scale = scale

        rgb_mean = (0.4488, 0.4371, 0.4040)
        rgb_std = (1.0, 1.0, 1.0)
        self.sub_mean = MeanShift(1, rgb_mean, rgb_std)

        modules_head = [default_conv(num_in_ch, num_feat, kernel_size)]

        modules_body = nn.ModuleList()
        for _ in range(num_blocks):
            modules_body.append(MSRB(n_feats=num_feat))

        modules_tail = [
            nn.Conv2d(num_feat * (self.n_blocks + 1), num_feat, 1, padding=0, stride=1),
            default_conv(num_feat, num_feat, kernel_size),
            Upsampler(default_conv, scale, num_feat, act=False),
            default_conv(num_feat, num_out_ch, kernel_size)
        ]

        self.add_mean = MeanShift(1, rgb_mean, rgb_std, 1)

        self.head = nn.Sequential(*modules_head)
        self.body = nn.Sequential(*modules_body)
        self.tail = nn.Sequential(*modules_tail)

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.head(x)
        res = x

        MSRB_out = []
        for i in range(self.n_blocks):
            x = self.body[i](x)
            MSRB_out.append(x)
        MSRB_out.append(res)

        res = torch.cat(MSRB_out, 1)
        x = self.tail(res)
        x = self.add_mean(x)
        return x


class MSRNetArch(BaseSRArch):
    ARCH_NAME = 'msrn'
    FAMILY = 'msrn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'head.0.weight',
            'tail.0.weight',
            'tail.2.0.weight',
            'sub_mean.weight',
            'add_mean.weight',
            'body.0.conv_3_1.weight',
            'body.0.conv_5_1.weight',
            'body.0.confusion.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        head_w = state_dict['head.0.weight']
        num_in_ch = head_w.shape[1]
        num_feat = head_w.shape[0]

        block_indices = {
            int(m.group(1))
            for m in (re.match(r'^body\.(\d+)\.conv_3_1\.weight$', k) for k in state_dict) if m
        }
        num_blocks = max(block_indices) + 1 if block_indices else 8

        scale = overrides.pop('scale', None)
        if scale is None:
            stages = 0
            is_scale3 = False
            for k in state_dict:
                if k.startswith('tail.2.') and k.endswith('.weight') and state_dict[k].dim() == 4:
                    out_ch = state_dict[k].shape[0]
                    if out_ch == 9 * num_feat:
                        is_scale3 = True
                    elif out_ch == 4 * num_feat:
                        stages += 1
            scale = 3 if is_scale3 else (2**stages if stages else 4)

        cfg = dict(
            num_in_ch=num_in_ch,
            num_out_ch=state_dict['tail.3.weight'].shape[0],
            num_feat=num_feat,
            num_blocks=num_blocks,
            scale=scale)
        cfg.update(overrides)

        model = MSRN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(MSRNetArch)
