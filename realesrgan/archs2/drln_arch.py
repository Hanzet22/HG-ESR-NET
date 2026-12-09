"""
DRLN (Deep Residual Learning Network for Super-Resolution), self-contained.

Transcribed from the official MIT implementation:
https://github.com/saeed-anwar/DRLN (TestCode/code/model/drln.py + ops.py)
- Anwar, Saeed, and Nick Barnes. "Densely Residual Laplacian Super-Resolution
  for Half a Million Views." IEEE Transactions on Pattern Analysis and
  Machine Intelligence / "DRLN: Densely Residual Learning for Image
  Super-Resolution." 2019.

Module attribute names are kept identical to the official implementation
(sub_mean.shifter / head / b1..b20 with r1,r2,r3,g,ca / c1..c20 /
upsample.up / tail) so checkpoints trained with that codebase load with
strict key matching.

Covers checkpoints whose keys look like:
  sub_mean.shifter.weight, add_mean.shifter.weight,
  head.weight,
  b{i}.r1.body.0.weight, b{i}.r2.body.0.weight, b{i}.r3.body.0.weight,
  b{i}.g.body.0.weight,
  b{i}.ca.{c1,c2,c3}.body.0.weight, b{i}.ca.c4.body.0.weight,
  c{i}.body.0.weight,
  upsample.up.body.0.weight, upsample.up.body.2.weight (x4/x8),
  tail.weight

Inference caveats:
- The official model fixes twenty cascading blocks (b1..b20, c1..c20) and a
  64-channel width; both are re-verified against the checkpoint shapes.
- The scale is recovered from the upsampler layout exactly like CARN
  (9 * chs -> x3, one 4 * chs stage per x2 doubling).
- The dilation-based channel attention convolutions (c1/c2/c3 with dilation
  3/5/7) are local to this transcription because the shared CARN helpers
  have no dilation parameter.
"""

import torch
from torch import nn as nn

from .base import BaseSRArch
from .carn_arch import MeanShift, ResidualBlock, UpsampleBlock
from .registry import ARCH2_REGISTRY


class DilatedBasicBlock(nn.Module):

    def __init__(self, in_channels, out_channels, ksize=3, stride=1, pad=1, dilation=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, ksize, stride, pad, dilation),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.body(x)


class BasicBlockSig(nn.Module):

    def __init__(self, in_channels, out_channels, ksize=3, stride=1, pad=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, ksize, stride, pad),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.body(x)


class CALayer(nn.Module):

    def __init__(self, channel, reduction=16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.c1 = DilatedBasicBlock(channel, channel // reduction, 3, 1, 3, 3)
        self.c2 = DilatedBasicBlock(channel, channel // reduction, 3, 1, 5, 5)
        self.c3 = DilatedBasicBlock(channel, channel // reduction, 3, 1, 7, 7)
        self.c4 = BasicBlockSig((channel // reduction) * 3, channel, 3, 1, 1)

    def forward(self, x):
        y = self.avg_pool(x)
        c1 = self.c1(y)
        c2 = self.c2(y)
        c3 = self.c3(y)
        c_out = torch.cat([c1, c2, c3], dim=1)
        y = self.c4(c_out)
        return x * y


class DRLNBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.r1 = ResidualBlock(in_channels, out_channels)
        self.r2 = ResidualBlock(in_channels * 2, out_channels * 2)
        self.r3 = ResidualBlock(in_channels * 4, out_channels * 4)
        self.g = DilatedBasicBlock(in_channels * 8, out_channels, 1, 1, 0)
        self.ca = CALayer(in_channels)

    def forward(self, x):
        c0 = x

        r1 = self.r1(c0)
        c1 = torch.cat([c0, r1], dim=1)

        r2 = self.r2(c1)
        c2 = torch.cat([c1, r2], dim=1)

        r3 = self.r3(c2)
        c3 = torch.cat([c2, r3], dim=1)

        g = self.g(c3)
        out = self.ca(g)
        return out


class DRLN(nn.Module):

    def __init__(self, num_in_ch=3, num_feat=64, num_out_ch=3, scale=4):
        super().__init__()

        self.scale = scale
        chs = num_feat

        self.sub_mean = MeanShift(sub=True)
        self.add_mean = MeanShift(sub=False)

        self.head = nn.Conv2d(num_in_ch, chs, 3, 1, 1)

        for i in range(1, 21):
            setattr(self, f'b{i}', DRLNBlock(chs, chs))

        mults = [2, 3, 4] * 5 + [5, 2, 3, 4, 5]
        for i, mult in enumerate(mults, start=1):
            setattr(self, f'c{i}', DilatedBasicBlock(chs * mult, chs, 3, 1, 1))

        self.upsample = UpsampleBlock(chs, self.scale, multi_scale=False)
        self.tail = nn.Conv2d(chs, num_out_ch, 3, 1, 1)

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.head(x)
        c0 = o0 = x

        b1 = self.b1(o0)
        c1 = torch.cat([c0, b1], dim=1)
        o1 = self.c1(c1)

        b2 = self.b2(o1)
        c2 = torch.cat([c1, b2], dim=1)
        o2 = self.c2(c2)

        b3 = self.b3(o2)
        c3 = torch.cat([c2, b3], dim=1)
        o3 = self.c3(c3)
        a1 = o3 + c0

        b4 = self.b4(a1)
        c4 = torch.cat([o3, b4], dim=1)

        b5 = self.b5(a1)
        c5 = torch.cat([c4, b5], dim=1)
        o5 = self.c5(c5)

        b6 = self.b6(o5)
        c6 = torch.cat([c5, b6], dim=1)
        o6 = self.c6(c6)
        a2 = o6 + a1

        b7 = self.b7(a2)
        c7 = torch.cat([o6, b7], dim=1)
        o7 = self.c7(c7)

        b8 = self.b8(o7)
        c8 = torch.cat([c7, b8], dim=1)
        o8 = self.c8(c8)

        b9 = self.b9(o8)
        c9 = torch.cat([c8, b9], dim=1)
        o9 = self.c9(c9)
        a3 = o9 + a2

        b10 = self.b10(a3)
        c10 = torch.cat([o9, b10], dim=1)
        o10 = self.c10(c10)

        b11 = self.b11(o10)
        c11 = torch.cat([c10, b11], dim=1)
        o11 = self.c11(c11)

        b12 = self.b12(o11)
        c12 = torch.cat([c11, b12], dim=1)
        o12 = self.c12(c12)
        a4 = o12 + a3

        b13 = self.b13(a4)
        c13 = torch.cat([o12, b13], dim=1)
        o13 = self.c13(c13)

        b14 = self.b14(o13)
        c14 = torch.cat([c13, b14], dim=1)
        o14 = self.c14(c14)

        b15 = self.b15(o14)
        c15 = torch.cat([c14, b15], dim=1)
        o15 = self.c15(c15)

        b16 = self.b16(o15)
        c16 = torch.cat([c15, b16], dim=1)
        o16 = self.c16(c16)
        a5 = o16 + a4

        b17 = self.b17(a5)
        c17 = torch.cat([o16, b17], dim=1)
        o17 = self.c17(c17)

        b18 = self.b18(o17)
        c18 = torch.cat([c17, b18], dim=1)
        o18 = self.c18(c18)

        b19 = self.b19(o18)
        c19 = torch.cat([c18, b19], dim=1)
        o19 = self.c19(c19)

        b20 = self.b20(o19)
        c20 = torch.cat([c19, b20], dim=1)
        o20 = self.c20(c20)
        a6 = o20 + a5

        b_out = a6 + x
        out = self.upsample(b_out, scale=self.scale)

        out = self.tail(out)
        f_out = self.add_mean(out)

        return f_out


class DRLNArch(BaseSRArch):
    ARCH_NAME = 'drln'
    FAMILY = 'drln'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'sub_mean.shifter.weight',
            'add_mean.shifter.weight',
            'head.weight',
            'tail.weight',
            'b1.r1.body.0.weight',
            'b1.ca.c1.body.0.weight',
            'b1.ca.c4.body.0.weight',
            'c1.body.0.weight',
            'upsample.up.body.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        num_feat = state_dict['head.weight'].shape[0]

        stages = 0
        is_scale3 = False
        for k in state_dict:
            if k.startswith('upsample.up.body.') and k.endswith('.weight') and state_dict[k].dim() == 4:
                out_ch = state_dict[k].shape[0]
                if out_ch == 9 * num_feat:
                    is_scale3 = True
                elif out_ch == 4 * num_feat:
                    stages += 1
        scale = 3 if is_scale3 else (2**stages if stages else 4)

        cfg = dict(
            num_in_ch=state_dict['head.weight'].shape[1],
            num_feat=num_feat,
            num_out_ch=state_dict['tail.weight'].shape[0],
            scale=scale,
        )
        cfg.update(overrides)

        model = DRLN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(DRLNArch)
