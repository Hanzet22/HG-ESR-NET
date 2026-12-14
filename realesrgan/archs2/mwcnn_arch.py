"""
MWCNN (Multi-level Wavelet-CNN), self-contained.

Transcribed from the author's official PyTorch implementation:
https://github.com/lpj0/MWCNN_PyTorch (model/mw.py - the network class is
confusingly named "BSR" there - plus model/common.py DWT/IWT/BBlock and
default_conv). Official MATLAB/MatConvNet code:
https://github.com/lpj0/MWCNN (Demo_SISR.m defines the SR evaluation flow).
- Liu, Pengju; Zhang, Hongzhi; Zhang, Kai; Lin, Liang; Zuo, Wangmeng.
  "Multi-Level Wavelet-CNN for Image Restoration." CVPR Workshops 2018.

LICENSE - NON-COMMERCIAL: neither official repository carries a LICENSE
file or a license statement in its README (verified December 2026 - no
LICENSE/COPYING in lpj0/MWCNN nor in lpj0/MWCNN_PyTorch). Under default
copyright rules the code is (c) Pengju Liu, all rights reserved. This
transcription ships per the fork owner's explicit decision and is recorded
as NON-COMMERCIAL in ATTRIBUTIONS.md ("Model-type licensing research"):
treat MWCNN arch code and checkpoints as research-only / non-commercial
unless cleared with the author (contact per the official README:
lpj008@126.com).

Module attribute names are kept identical to the official implementation
(head / d_l1 / d_l2 / pro_l3 / i_l2 / i_l1 / tail, every conv wrapped in a
BBlock whose conv+ReLU live under .body) so checkpoints trained with that
codebase load with strict key matching. Key layout (F160 official config):

  head.0.body.0.{weight,bias}          1 conv  (4 -> 160 channels)
  d_l1.{0..2}.body.0.{weight,bias}     3 convs  (160 -> 160)
  d_l2.{0..3}.body.0.{weight,bias}     4 convs  (640 <-> 640, 640 = 4*160)
  pro_l3.{0..7}.body.0.{weight,bias}   8 convs  (2560 -> 640 -> 2560)
  i_l2.{0..3}.body.0.{weight,bias}     4 convs  (640 <-> 640)
  i_l1.{0..2}.body.0.{weight,bias}     3 convs  (160 -> 160)
  tail.0.{weight,bias}                 1 conv   (160 -> 4)
24 convolutions total - the depth stated in the paper.

Semantics (from the official MATLAB Demo_SISR.m, models "MWCNN_Haart_SRx"):
- Pre-upsample family (VDSR-style): the network restores an already
  bicubic-upscaled image at target resolution; scale-agnostic through the
  global residual add at the end of forward. Official SR models operate on
  the grayscale Y channel (4 DWT subbands); community RGB variants have a
  12-channel head.
- forward expects [0, 1] input and returns [0, 1]-ranged output like the
  rest of archs2 (the official demo feeds im2single data and the network
  applies no internal normalization).
- The Haar DWT/IWT pair needs even H and W (strideless slicing, output
  2x larger after IWT); odd sizes raise in forward.

All sizes are inferred from the checkpoint (n_feats from head, DWT channel
counts from head/tail, block counts from the key indices), so the official
F160 models and community MWCNN_M (F64) / RGB variants load with strict
key matching. BatchNorm is auto-enabled when a checkpoint carries
running_mean/var keys (official released configs use bn=False).

Deviations from the official code (documented):
- iwt_init hardcodes torch.zeros(...).cuda(); this transcription allocates
  on the input tensor's device instead (same documented fix as
  srfbn_arch.py). Everything else about the op order is byte-identical.
- The torch.meshgrid matrix_init() helper at the top of the official
  mw.py is dead code (syntax-broken, never called by forward) and is not
  transcribed.
"""

import torch
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


def default_conv(in_channels, out_channels, kernel_size, bias=True):
    """Official common.default_conv: Conv2d with (kernel_size // 2) padding."""
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size // 2), bias=bias)


class DWT(nn.Module):
    """2D Haar discrete wavelet transform (official common.dwt_init).

    Channel order: LL, HL, LH, HH. H and W must be even.
    """

    def __init__(self):
        super().__init__()
        self.requires_grad = False  # signal to freeze the params (official)

    def forward(self, x):
        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]
        x_LL = x1 + x2 + x3 + x4
        x_HL = -x1 - x2 + x3 + x4
        x_LH = -x1 + x2 - x3 + x4
        x_HH = x1 - x2 - x3 + x4
        return torch.cat((x_LL, x_HL, x_LH, x_HH), 1)


class IWT(nn.Module):
    """Inverse 2D Haar wavelet transform (official common.iwt_init).

    Deviation (documented): the official iwt_init allocates the output
    buffer with .cuda(); here it is allocated on the input tensor's device.
    """

    def __init__(self):
        super().__init__()
        self.requires_grad = False  # signal to freeze the params (official)

    def forward(self, x):
        r = 2
        in_batch, in_channel, in_height, in_width = x.size()
        out_batch = in_batch
        out_channel = int(in_channel / (r ** 2))
        out_height = r * in_height
        out_width = r * in_width
        x1 = x[:, 0:out_channel, :, :] / 2
        x2 = x[:, out_channel:out_channel * 2, :, :] / 2
        x3 = x[:, out_channel * 2:out_channel * 3, :, :] / 2
        x4 = x[:, out_channel * 3:out_channel * 4, :, :] / 2

        h = torch.zeros(
            [out_batch, out_channel, out_height, out_width]
        ).float().to(x.device)  # official: .cuda()

        h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
        h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
        h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
        h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4
        return h


class BBlock(nn.Module):
    """Official common.BBlock with bn=False released configuration.

    body = [conv, (BatchNorm2d), act]; forward multiplies by res_scale
    (no internal residual add despite the name).
    """

    def __init__(self, in_channels, out_channels, kernel_size=3,
                 bias=True, bn=False, act=nn.ReLU(True), res_scale=1):
        super().__init__()
        m = []
        m.append(default_conv(in_channels, out_channels, kernel_size, bias=bias))
        if bn:
            m.append(nn.BatchNorm2d(out_channels))
        m.append(act)

        self.body = nn.Sequential(*m)
        self.res_scale = res_scale

    def forward(self, x):
        x = self.body(x).mul(self.res_scale)
        return x


class MWCNN(nn.Module):
    """MWCNN U-Net (official class name in MWCNN_PyTorch is "BSR").

    Contracting subnetwork: head -> DWT -> d_l1 -> DWT -> d_l2 -> DWT;
    bottleneck pro_l3 at the 3rd wavelet level; expanding subnetwork:
    IWT -> i_l2 -> IWT -> i_l1 -> IWT(tail) with skip adds at every level.

    Args mirror the official F160 configuration: in_dwt/out_dwt are the
    DWT channel counts (4 = grayscale Y input, 12 = RGB), n_feats = 160.
    """

    def __init__(self, in_dwt=4, n_feats=160, out_dwt=4,
                 n_d1=3, n_d2=4, n_pro=8, n_i2=4, n_i1=3, bn=False):
        super().__init__()
        act = nn.ReLU(True)

        self.DWT = DWT()
        self.IWT = IWT()

        self.scale_idx = 0  # official API (unused by this scale-agnostic net)

        m_head = [BBlock(in_dwt, n_feats, 3, act=act, bn=bn)]
        d_l1 = [BBlock(n_feats, n_feats, 3, act=act, bn=bn)
                for _ in range(n_d1)]

        d_l2 = [BBlock(n_feats * 4, n_feats * 4, 3, act=act, bn=bn)
                for _ in range(n_d2)]

        pro_l3 = [BBlock(n_feats * 16, n_feats * 4, 3, act=act, bn=bn)]
        for _ in range(n_pro - 2):
            pro_l3.append(BBlock(n_feats * 4, n_feats * 4, 3, act=act, bn=bn))
        pro_l3.append(BBlock(n_feats * 4, n_feats * 16, 3, act=act, bn=bn))

        i_l2 = [BBlock(n_feats * 4, n_feats * 4, 3, act=act, bn=bn)
                for _ in range(n_i2)]
        i_l1 = [BBlock(n_feats, n_feats, 3, act=act, bn=bn)
                for _ in range(n_i1)]

        m_tail = [default_conv(n_feats, out_dwt, 3)]

        self.head = nn.Sequential(*m_head)
        self.d_l2 = nn.Sequential(*d_l2)
        self.d_l1 = nn.Sequential(*d_l1)
        self.pro_l3 = nn.Sequential(*pro_l3)
        self.i_l2 = nn.Sequential(*i_l2)
        self.i_l1 = nn.Sequential(*i_l1)
        self.tail = nn.Sequential(*m_tail)

    def forward(self, x):
        if x.shape[2] % 2 or x.shape[3] % 2:
            raise RuntimeError(
                'MWCNN requires even H and W (Haar DWT/IWT); got '
                f'{tuple(x.shape)} - pre-upsample the input to the target '
                'resolution first (official VDSR-style SR protocol)')

        x1 = self.d_l1(self.head(self.DWT(x)))
        x2 = self.d_l2(self.DWT(x1))
        x_ = self.IWT(self.pro_l3(self.DWT(x2))) + x2
        x_ = self.IWT(self.i_l2(x_)) + x1

        x = self.IWT(self.tail(self.i_l1(x_))) + x
        return x

    def set_scale(self, scale_idx):
        self.scale_idx = scale_idx


class MWCNNArch(BaseSRArch):
    ARCH_NAME = 'mwcnn'
    FAMILY = 'wavelet'

    _PREFIXES = ('head', 'd_l1', 'd_l2', 'pro_l3', 'i_l2', 'i_l1', 'tail')
    _PARAM_ENDINGS = (
        'weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked',
    )

    @classmethod
    def detect(cls, state_dict):
        keys = list(state_dict.keys())
        if not keys:
            return 0.0
        prefixes = {k.split('.')[0] for k in keys}
        if prefixes != set(cls._PREFIXES):
            return 0.0
        if 'head.0.body.0.weight' not in state_dict:
            return 0.0
        if 'tail.0.weight' not in state_dict:
            return 0.0
        # Every parameter must be a BBlock conv/BN (depth 4: top.i.body.j.X)
        # or the tail conv (depth 2: tail.0.X).
        for k in keys:
            parts = k.split('.')
            if parts[0] == 'tail':
                if len(parts) != 3 or not k.endswith(cls._PARAM_ENDINGS):
                    return 0.0
            else:
                if len(parts) != 5 or parts[2] != 'body' or \
                        not k.endswith(cls._PARAM_ENDINGS):
                    return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        head_w = state_dict['head.0.body.0.weight']

        cfg = dict(
            in_dwt=head_w.shape[1],
            n_feats=head_w.shape[0],
            out_dwt=state_dict['tail.0.weight'].shape[0],
            bn=any(k.endswith(('running_mean', 'running_var'))
                   for k in state_dict),
        )
        for name, attr in (('d_l1', 'n_d1'), ('d_l2', 'n_d2'),
                           ('pro_l3', 'n_pro'), ('i_l2', 'n_i2'),
                           ('i_l1', 'n_i1')):
            indices = {
                int(k.split('.')[1])
                for k in state_dict
                if k.startswith(name + '.') and k.split('.')[2] == 'body'
                and k.endswith('weight')
            }
            cfg[attr] = max(indices) + 1 if indices else None
        cfg = {k: v for k, v in cfg.items() if v is not None}
        cfg.update(overrides)

        model = MWCNN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(MWCNNArch)
