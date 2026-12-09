"""
MDSR (Multi-scale Deep Super-Resolution), self-contained.

Transcribed from the official sanghyun-son/EDSR-PyTorch implementation (MIT):
https://github.com/sanghyun-son/EDSR-PyTorch (src/model/mdsr.py + src/model/common.py)
- Bee Lim, Sanghyun Son, Heewon Kim, Seungjun Nah, Kyoung Mu Lee.
  "Enhanced Deep Residual Networks for Single Image Super-Resolution." CVPRW 2017.

Module attribute names are kept identical to the official implementation so
the official MDSR releases (mdsr_baseline, mdsr) and community checkpoints
trained with the same codebase load with strict key matching.

One MDSR checkpoint carries the scales it was trained for (standard releases:
x2/x3/x4). Each scale gets its own pre-process stage and upsampler, selected
at run time via `set_scale(index)`; index 0 (the first trained scale) is the
default. The scale list is inferred from the checkpoint itself.

Covers checkpoints whose keys look like:
  sub_mean.weight, add_mean.weight, head.0.weight,
  pre_process.{s}.{0,1}.body.{0,2}.weight (kernel-5 residual stages),
  body.{i}.body.0.weight (i < num_block), body.{num_block}.weight,
  upsample.{s}.{2k}.weight, tail.0.weight
"""

import re
from torch import nn as nn

from .base import BaseSRArch
from .edsr_arch import MeanShift, ResBlock, Upsampler, default_conv
from .registry import ARCH2_REGISTRY


class MDSR(nn.Module):

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=16, scales=(2, 3, 4), scale_idx=0):
        super().__init__()
        self.scale_idx = scale_idx

        self.sub_mean = MeanShift()
        self.add_mean = MeanShift(sign=1)

        self.head = nn.Sequential(default_conv(num_in_ch, num_feat, 3))

        self.pre_process = nn.ModuleList([
            nn.Sequential(
                ResBlock(default_conv, num_feat, 5, act=nn.ReLU(True)),
                ResBlock(default_conv, num_feat, 5, act=nn.ReLU(True)),
            ) for _ in scales
        ])

        m_body = [ResBlock(default_conv, num_feat, 3, act=nn.ReLU(True)) for _ in range(num_block)]
        m_body.append(default_conv(num_feat, num_feat, 3))

        self.body = nn.Sequential(*m_body)

        self.upsample = nn.ModuleList([Upsampler(default_conv, s, num_feat) for s in scales])

        self.tail = nn.Sequential(default_conv(num_feat, num_out_ch, 3))

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.head(x)
        x = self.pre_process[self.scale_idx](x)

        res = self.body(x)
        res += x

        x = self.upsample[self.scale_idx](res)
        x = self.tail(x)
        x = self.add_mean(x)

        return x

    def set_scale(self, scale_idx):
        self.scale_idx = scale_idx


class MDSRArch(BaseSRArch):
    ARCH_NAME = 'mdsr'
    FAMILY = 'edsr'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'sub_mean.weight',
            'add_mean.weight',
            'head.0.weight',
            'pre_process.0.0.body.0.weight',
            'body.0.body.0.weight',
            'upsample.0.0.weight',
            'tail.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if any(k.startswith('tail.1.') for k in keys):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        head_w = state_dict['head.0.weight']
        num_in_ch = head_w.shape[1]
        num_feat = head_w.shape[0]
        num_out_ch = state_dict['tail.0.weight'].shape[0]

        block_indices = {
            int(m.group(1))
            for m in (re.match(r'^body\.(\d+)\.body\.0\.weight$', k) for k in state_dict) if m
        }
        num_block = max(block_indices) + 1 if block_indices else 16

        stage_indices = sorted(
            {int(m.group(1))
             for m in (re.match(r'^pre_process\.(\d+)\.', k) for k in state_dict) if m})

        scales = []
        for i in stage_indices:
            if f'upsample.{i}.2.weight' in state_dict:
                scales.append(4)
            elif state_dict[f'upsample.{i}.0.weight'].shape[0] == 9 * num_feat:
                scales.append(3)
            else:
                scales.append(2)

        scale_idx = overrides.pop('scale_idx', 0)

        cfg = dict(
            num_in_ch=num_in_ch,
            num_out_ch=num_out_ch,
            num_feat=num_feat,
            num_block=num_block,
            scales=scales or (2, 3, 4),
            scale_idx=scale_idx)
        cfg.update(overrides)

        model = MDSR(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(MDSRArch)
