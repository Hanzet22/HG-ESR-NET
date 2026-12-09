"""
VDSR (Very Deep Super-Resolution), self-contained.

Transcribed from the official sanghyun-son/EDSR-PyTorch implementation (MIT):
https://github.com/sanghyun-son/EDSR-PyTorch (src/model/vdsr.py + src/model/common.py)
- Kim, Jiwon, Jungwon Lee, and Kyoung Mu Lee. "Accurate Image Super-Resolution
  Using Very Deep Convolutional Networks." CVPR 2016.

Module attribute names are kept identical to the official implementation
(sub_mean / add_mean / body) so checkpoints trained with that codebase load
with strict key matching.

Covers checkpoints whose keys look like:
  sub_mean.weight, add_mean.weight,
  body.{i}.0.weight (conv of each BasicBlock; the last block has no activation)

VDSR is scale-agnostic (global residual learning): the same checkpoint works
for any magnification.
"""

from torch import nn as nn

from .base import BaseSRArch
from .edsr_arch import MeanShift, default_conv
from .registry import ARCH2_REGISTRY


def _basic_block(in_channels, out_channels, act):
    m = [default_conv(in_channels, out_channels, 3, bias=True)]
    if act is not None:
        m.append(act)
    return nn.Sequential(*m)


class VDSR(nn.Module):

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=20):
        super().__init__()
        self.sub_mean = MeanShift()
        self.add_mean = MeanShift(sign=1)

        m_body = [_basic_block(num_in_ch, num_feat, nn.ReLU(True))]
        for _ in range(num_block - 2):
            m_body.append(_basic_block(num_feat, num_feat, nn.ReLU(True)))
        m_body.append(_basic_block(num_feat, num_out_ch, None))

        self.body = nn.Sequential(*m_body)

    def forward(self, x):
        x = self.sub_mean(x)
        res = self.body(x)
        res += x
        x = self.add_mean(res)
        return x


class VDSRArch(BaseSRArch):
    ARCH_NAME = 'vdsr'
    FAMILY = 'vdsr'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'sub_mean.weight',
            'add_mean.weight',
            'body.0.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if any(k.startswith(('head.', 'tail.', 'pre_process.', 'upsample.')) for k in keys):
            return 0.0
        if 'body.0.body.0.weight' in keys:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        block_indices = {
            int(k.split('.')[1])
            for k in state_dict
            if k.startswith('body.') and k.split('.')[1].isdigit() and k.split('.')[2] == '0' and k.endswith('.weight')
        }
        num_block = max(block_indices) + 1 if block_indices else 20

        last_conv_out = state_dict[f'body.{num_block - 1}.0.weight'].shape[0]

        cfg = dict(
            num_in_ch=state_dict['body.0.0.weight'].shape[1],
            num_out_ch=last_conv_out,
            num_feat=state_dict['body.0.0.weight'].shape[0],
            num_block=num_block,
        )
        cfg.update(overrides)

        model = VDSR(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(VDSRArch)
