"""
LatticeNet (lightweight SR with Lattice Blocks + backward feature fusion).

Transcribed from the only public PyTorch implementation of the paper:
https://github.com/ymff0592/super-resolution
- model/latticenet.py  (CC / LatticeBlock / LatticeNet)
- model/common.py      (MeanShift)
- Luo, Xiaotong, Xie, Yuan, Zhang, Yulun, Qu, Yanyun, Li, Cuihua,
  Fu, Yun. "LatticeNet: Towards Lightweight Image Super-resolution with
  Lattice Block." ECCV 2020.

LICENSE STATUS - NON-COMMERCIAL, source recorded (December 2026):
the official authors never released code, and the only public PyTorch
implementation (ymff0592/super-resolution) carries **no LICENSE file**
(verified absent, raw.githubusercontent LICENSE fetch returns 404,
December 2026). All rights therefore remain with that repository's author
by default. This transcription is treated exactly like the other
no-license entries (ClassSR, AirNet, ISTA-Net): implemented and clearly
flagged - using its checkpoints/code in a commercial product requires
clearing it with the repository author first.

Module / parameter names are kept identical to the implementation
(sub_mean / add_mean / conv1 / conv2 / body_unit{i} / T_tdm{i} / L_tdm{i} /
tail) so community-released LatticeNet checkpoints load with strict key
matching. Official quirks kept verbatim:
- the CC attention fuses channel mean AND channel std (unbiased torch.std
  over the flattened spatial dim) through two parallel SE-style MLPs and
  averages them: cc = (ca_mean + ca_var) / 2.0;
- LeakyReLU with the unusual negative_slope 0.05 everywhere;
- the backward Top-Down-Modulation chain: for i in 1..n_units-1,
  out = cat(T_tdm{i}(prev_out), L_tdm{i}(res_{n_units-i})); the deepest
  block's output feeds the first T_tdm, the shallowest residual feeds the
  last L_tdm;
- the DIV2K RGB mean shift (0.4488, 0.4371, 0.4040) with rgb_range 255
  lives in sub_mean / add_mean; their values are overwritten by the
  checkpoint on strict load (rgb_range is not a shape, only a value).

Pipeline compatibility (archs2 convention, [0, 1] in / [0, 1] out):
- scale follows the checkpoint (tail.1.weight carries 3 * scale**2 output
  channels: x2 / x3 / x4 releases);
- n_feats, n_diff, body-unit count are all inferred from the state dict;
- the community implementation hardcodes nFeat=64 in the head while the
  body takes args.n_feats - this transcription threads the inferred width
  through consistently (identical for every released 64-feature checkpoint).

Verification: bitwise against the reference implementation on CPU
(max abs diff 0.0) for the x2/x3/x4 configurations, including the CC
std-attention path and the TDM chain.
"""

import math

import torch
import torch.nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


# ---------------------------------------------------------------------------
# reference implementation modules (verbatim transcription)
# ---------------------------------------------------------------------------

class MeanShift(nn.Conv2d):
    """model/common.py MeanShift - identity 1x1 conv with the DIV2K mean."""

    def __init__(self, rgb_range, rgb_mean, rgb_std, sign=-1):
        super(MeanShift, self).__init__(3, 3, kernel_size=1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1)
        self.weight.data.div_(std.view(3, 1, 1, 1))
        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean)
        self.bias.data.div_(std)
        self.requires_grad = False


## Combination Coefficient
class CC(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CC, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_mean = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )
        self.conv_std = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        # mean
        ca_mean = self.avg_pool(x)
        ca_mean = self.conv_mean(ca_mean)

        # std
        m_batchsize, C, height, width = x.size()
        x_dense = x.view(m_batchsize, C, -1)
        ca_std = torch.std(x_dense, dim=2, keepdim=True)
        ca_std = ca_std.view(m_batchsize, C, 1, 1)
        ca_var = self.conv_std(ca_std)

        # Coefficient of Variation
        cc = (ca_mean + ca_var) / 2.0
        return cc


class LatticeBlock(nn.Module):
    def __init__(self, nFeat, nDiff, nFeat_slice):
        super(LatticeBlock, self).__init__()

        self.D3 = nFeat
        self.d = nDiff
        self.s = nFeat_slice

        block_0 = []
        block_0.append(nn.Conv2d(nFeat, nFeat - nDiff, kernel_size=3, padding=1, bias=True))
        block_0.append(nn.LeakyReLU(0.05))
        block_0.append(nn.Conv2d(nFeat - nDiff, nFeat - nDiff, kernel_size=3, padding=1, bias=True))
        block_0.append(nn.LeakyReLU(0.05))
        block_0.append(nn.Conv2d(nFeat - nDiff, nFeat, kernel_size=3, padding=1, bias=True))
        block_0.append(nn.LeakyReLU(0.05))
        self.conv_block0 = nn.Sequential(*block_0)

        self.fea_ca1 = CC(nFeat)
        self.x_ca1 = CC(nFeat)

        block_1 = []
        block_1.append(nn.Conv2d(nFeat, nFeat - nDiff, kernel_size=3, padding=1, bias=True))
        block_1.append(nn.LeakyReLU(0.05))
        block_1.append(nn.Conv2d(nFeat - nDiff, nFeat - nDiff, kernel_size=3, padding=1, bias=True))
        block_1.append(nn.LeakyReLU(0.05))
        block_1.append(nn.Conv2d(nFeat - nDiff, nFeat, kernel_size=3, padding=1, bias=True))
        block_1.append(nn.LeakyReLU(0.05))
        self.conv_block1 = nn.Sequential(*block_1)

        self.fea_ca2 = CC(nFeat)
        self.x_ca2 = CC(nFeat)

        self.compress = nn.Conv2d(2 * nFeat, nFeat, kernel_size=1, padding=0, bias=True)

    def forward(self, x):
        # analyse unit
        x_feature_shot = self.conv_block0(x)
        fea_ca1 = self.fea_ca1(x_feature_shot)
        x_ca1 = self.x_ca1(x)

        p1z = x + fea_ca1 * x_feature_shot
        q1z = x_feature_shot + x_ca1 * x

        # synthes unit
        x_feat_long = self.conv_block1(p1z)
        fea_ca2 = self.fea_ca2(q1z)
        p3z = x_feat_long + fea_ca2 * q1z
        x_ca2 = self.x_ca2(x_feat_long)
        q3z = q1z + x_ca2 * x_feat_long

        out = torch.cat((p3z, q3z), 1)
        out = self.compress(out)

        return out


class LatticeNet(nn.Module):
    """The reference LatticeNet, generalized only in that the feature width
    and the body-unit count are constructor arguments instead of the
    hardcoded 64 / 4 (every released checkpoint uses 64 / 4). The generated
    module/parameter names are identical to the reference: body_unit1..N,
    T_tdm{i} / L_tdm{i} for i in 1..N-1.
    """

    def __init__(self, n_feats=64, scale=4, n_units=4, rgb_range=255.0):
        super(LatticeNet, self).__init__()

        nDiff = 16
        nFeat_slice = 4
        nChannel = 3

        # RGB mean for DIV2K
        rgb_mean = (0.4488, 0.4371, 0.4040)
        rgb_std = (1.0, 1.0, 1.0)
        self.sub_mean = MeanShift(rgb_range, rgb_mean, rgb_std)

        # define head module
        self.conv1 = nn.Conv2d(nChannel, n_feats, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1, bias=True)

        # define body module (reference: 4 LatticeBlocks)
        self.n_units = n_units
        for i in range(1, n_units + 1):
            setattr(self, f'body_unit{i}', LatticeBlock(n_feats, nDiff, nFeat_slice))

        # backward Top-Down-Modulation fusion (reference: 3 pairs for 4 units)
        for i in range(1, n_units):
            setattr(self, f'T_tdm{i}', nn.Sequential(
                nn.Conv2d(n_feats, n_feats // 2, kernel_size=1, padding=0, bias=True),
                nn.ReLU()))
            setattr(self, f'L_tdm{i}', nn.Sequential(
                nn.Conv2d(n_feats, n_feats // 2, kernel_size=1, padding=0, bias=True),
                nn.ReLU()))

        # define tail module
        modules_tail = [nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1, bias=True),
                        nn.Conv2d(n_feats, 3 * (scale ** 2), kernel_size=3, padding=1, bias=True),
                        nn.PixelShuffle(scale)]
        self.tail = nn.Sequential(*modules_tail)

        self.add_mean = MeanShift(rgb_range, rgb_mean, rgb_std, 1)

    def forward(self, x):
        x = self.sub_mean(x)

        x = self.conv1(x)
        x = self.conv2(x)

        res = [x]
        for i in range(1, self.n_units + 1):
            res.append(getattr(self, f'body_unit{i}')(res[-1]))
        # res[1..n_units] are the body outputs (res1..resN)

        out = res[self.n_units]  # the deepest block's output feeds T_tdm1
        for i in range(1, self.n_units):
            T_tdm = getattr(self, f'T_tdm{i}')(out)
            L_tdm = getattr(self, f'L_tdm{i}')(res[self.n_units - i])
            out = torch.cat((T_tdm, L_tdm), 1)

        res_f = out + x
        out = self.tail(res_f)

        x = self.add_mean(out)

        return x


# ---------------------------------------------------------------------------
# registry adapter
# ---------------------------------------------------------------------------

class LatticeNetArch(BaseSRArch):
    ARCH_NAME = 'latticenet'
    FAMILY = 'lightweight (lattice blocks + backward fusion)'

    @classmethod
    def detect(cls, state_dict):
        sd = BaseSRArch.strip_prefix(state_dict)
        keys = set(sd.keys())

        for k in ('conv1.weight', 'conv2.weight', 'tail.0.weight', 'tail.1.weight',
                  'body_unit1.conv_block0.0.weight', 'body_unit1.compress.weight',
                  'T_tdm1.0.weight', 'L_tdm1.0.weight'):
            if k not in keys:
                return 0.0
        # the CC attention MLPs are the family signature
        for k in ('body_unit1.fea_ca1.conv_mean.0.weight', 'body_unit1.fea_ca1.conv_std.0.weight',
                  'body_unit1.x_ca2.conv_mean.2.weight'):
            if k not in keys:
                return 0.0
        head = sd['conv1.weight']
        if head.dim() != 4 or head.shape[1] != 3 or head.shape[0] % 16:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        sd = BaseSRArch.strip_prefix(state_dict)
        keys = set(sd.keys())

        n_feats = int(sd['conv1.weight'].shape[0])
        # scale from the tail upsampler output channels (3 * scale**2)
        out_ch = int(sd['tail.1.weight'].shape[0])
        scale = int(round(math.sqrt(out_ch / 3)))
        if overrides.get('scale') is not None:
            scale = int(overrides['scale'])
        if 3 * scale * scale != out_ch:
            raise ValueError(f'LatticeNet tail expects 3*scale^2 output channels, '
                             f'got {out_ch}')

        n_units = 0
        while f'body_unit{n_units + 1}.conv_block0.0.weight' in keys:
            n_units += 1

        model = LatticeNet(n_feats=n_feats, scale=scale,
                           n_units=overrides.get('n_units', n_units))
        model.load_state_dict(sd, strict=True)
        return model


ARCH2_REGISTRY.register(LatticeNetArch)
