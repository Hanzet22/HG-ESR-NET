"""
DRRN (Deeply-Recursive Convolutional Network), self-contained.

Transcribed from the MIT-licensed implementation:
https://github.com/jt827859032/DRRN-pytorch (drrn.py)
- Tai, Ying, Jian Yang, and Xiaoming Liu. "Image Super-Resolution via Deep
  Recursive Residual Network." CVPR 2017.

Module attribute names are kept identical to the official implementation
(input / conv1 / conv2 / output) so checkpoints trained with that codebase
load with strict key matching.

Covers checkpoints whose keys look like:
  input.weight, conv1.weight, conv2.weight, output.weight
  (all convolutions are bias-free)

Inference caveats:
- The reference implementation operates on grayscale (num_in_ch=1,
  num_out_ch=1); channel counts are inferred from tensor shapes, so RGB
  checkpoints from compatible trainers also load.
- The recursion depth is not recoverable from the state_dict, so it
  defaults to the official value (25) and can be overridden manually.
- Like VDSR, DRRN uses global residual learning and is scale-agnostic.
"""

import torch
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class DRRN(nn.Module):

    def __init__(self, num_in_ch=1, num_feat=128, num_out_ch=1, recursion=25):
        super().__init__()
        self.input = nn.Conv2d(num_in_ch, num_feat, 3, padding=1, bias=False)
        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, padding=1, bias=False)
        self.output = nn.Conv2d(num_feat, num_out_ch, 3, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.recursion = recursion

    def forward(self, x):
        residual = x
        inputs = self.input(self.relu(x))
        out = inputs
        for _ in range(self.recursion):
            out = self.conv2(self.relu(self.conv1(self.relu(out))))
            out = torch.add(out, inputs)
        out = self.output(self.relu(out))
        out = torch.add(out, residual)
        return out


class DRRNArch(BaseSRArch):
    ARCH_NAME = 'drrn'
    FAMILY = 'drrn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'input.weight',
            'conv1.weight',
            'conv2.weight',
            'output.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if any(key in keys for key in ('input.bias', 'conv1.bias', 'conv2.bias', 'output.bias')):
            return 0.0
        if any(k.split('.')[0] not in ('input', 'conv1', 'conv2', 'output') for k in keys):
            return 0.0
        if state_dict['input.weight'].shape[2] != 3:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        cfg = dict(
            num_in_ch=state_dict['input.weight'].shape[1],
            num_feat=state_dict['input.weight'].shape[0],
            num_out_ch=state_dict['output.weight'].shape[0],
            recursion=25,
        )
        cfg.update(overrides)

        model = DRRN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(DRRNArch)
