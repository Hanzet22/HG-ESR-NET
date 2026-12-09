"""
WDSR (Wide Activation for Efficient Super-Resolution), self-contained.

Transcribed from the MIT implementation:
https://github.com/ychfan/wdsr (models/wdsr.py; image_mean default from
datasets/_isr.py)
- Yu, Jiahui, Yuhang He, and Oscal T.-C. Chen. "Wide Activation for Efficient
  and Accurate Image Super-Resolution." ECCV 2018.

Module attribute names are kept identical to the reference implementation
(body / skip / shuf with weight-normalized convolutions) so checkpoints
trained with that codebase load with strict key matching.

Covers checkpoints whose keys look like:
  body.0.{weight_g,weight_v,bias},
  body.{i}.body.0.{weight_g,weight_v,bias}, body.{i}.body.2.{weight_g,weight_v,bias},
  body.{n+1}.{weight_g,weight_v,bias} (final body conv),
  skip.0.{weight_g,weight_v,bias}
  (the shuf PixelShuffle is parameter-free)

Inference caveats:
- Every convolution is wrapped in torch.nn.utils.weight_norm at build time
  so the weight_g / weight_v decomposition of the checkpoint loads strictly.
- The global image mean follows the official default (0.5, matching the
  [0, 1] input range used by that codebase); it can be overridden.
- The scale is recovered from the PixelShuffle layout assuming the usual
  num_outputs == scale**2 * num_channels convention.
"""

import torch
from math import isqrt
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class Block(nn.Module):

    def __init__(self,
                 num_residual_units,
                 kernel_size,
                 width_multiplier=1,
                 weight_norm=torch.nn.utils.weight_norm,
                 res_scale=1):
        super().__init__()
        body = []
        conv = weight_norm(
            nn.Conv2d(
                num_residual_units, int(num_residual_units * width_multiplier), kernel_size, padding=kernel_size // 2))
        body.append(conv)
        body.append(nn.ReLU(True))
        conv = weight_norm(
            nn.Conv2d(
                int(num_residual_units * width_multiplier), num_residual_units, kernel_size, padding=kernel_size // 2))
        body.append(conv)

        self.body = nn.Sequential(*body)

    def forward(self, x):
        x = self.body(x) + x
        return x


class WDSR(nn.Module):

    def __init__(self,
                 num_inputs=3,
                 num_outputs=48,
                 num_blocks=16,
                 num_residual_units=32,
                 width_multiplier=4,
                 scale=4,
                 image_mean=0.5):
        super().__init__()
        kernel_size = 3
        skip_kernel_size = 5
        weight_norm = torch.nn.utils.weight_norm

        self.image_mean = image_mean

        body = []
        conv = weight_norm(nn.Conv2d(num_inputs, num_residual_units, kernel_size, padding=kernel_size // 2))
        body.append(conv)
        for _ in range(num_blocks):
            body.append(
                Block(
                    num_residual_units,
                    kernel_size,
                    width_multiplier,
                    weight_norm=weight_norm,
                    res_scale=1 / isqrt(num_blocks)))
        conv = weight_norm(nn.Conv2d(num_residual_units, num_outputs, kernel_size, padding=kernel_size // 2))
        body.append(conv)
        self.body = nn.Sequential(*body)

        skip = []
        if num_inputs != num_outputs:
            conv = weight_norm(nn.Conv2d(num_inputs, num_outputs, skip_kernel_size, padding=skip_kernel_size // 2))
            skip.append(conv)
        self.skip = nn.Sequential(*skip)

        shuf = []
        if scale > 1:
            shuf.append(nn.PixelShuffle(scale))
        self.shuf = nn.Sequential(*shuf)

    def forward(self, x):
        x -= self.image_mean
        x = self.body(x) + self.skip(x)
        x = self.shuf(x)
        x += self.image_mean
        return x


class WDSRArch(BaseSRArch):
    ARCH_NAME = 'wdsr'
    FAMILY = 'wdsr'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'body.0.weight_g',
            'body.0.weight_v',
            'body.1.body.0.weight_g',
            'body.1.body.2.weight_g',
            'skip.0.weight_g',
        )
        if not all(req in keys for req in required):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        body_indices = {int(k.split('.')[1]) for k in state_dict if k.startswith('body.') and k.split('.')[1].isdigit()}
        num_blocks = max(body_indices) - 1

        num_inputs = state_dict['body.0.weight_v'].shape[1]
        num_outputs = state_dict[f'body.{max(body_indices)}.weight_v'].shape[0]

        cfg = dict(
            num_inputs=num_inputs,
            num_outputs=num_outputs,
            num_blocks=num_blocks,
            num_residual_units=state_dict['body.0.weight_v'].shape[0],
            width_multiplier=state_dict['body.1.body.0.weight_v'].shape[0] // state_dict['body.0.weight_v'].shape[0],
            scale=isqrt(num_outputs // num_inputs),
            image_mean=0.5,
        )
        cfg.update(overrides)

        model = WDSR(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(WDSRArch)
