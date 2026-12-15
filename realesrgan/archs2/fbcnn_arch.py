"""
FBCNN (Flexible Blind JPEG Artifacts Removal), self-contained.

Transcribed from the Apache-2.0 official implementation:
https://github.com/jiaxi-jiang/FBCNN (models/network_fbcnn.py)
- Jiang, Jiaxi, Zhang, Kai, Timofte, Radu. "Towards Flexible Blind JPEG
  Artifacts Removal (FBCNN)." ICCV 2021.

License: Apache-2.0 (the LICENSE file of jiaxi-jiang/FBCNN).

Module / parameter names are kept identical to the official code
(FBCNN -> m_head / m_down{1,2,3} / m_body_encoder / m_body_decoder /
m_up{3,2,1} (ModuleLists of [upsample, QFAttention...]) / m_tail / qf_pred /
qf_embed / to_gamma_{3,2,1} / to_beta_{3,2,1}) so the released checkpoints
(fbcnn_gray.pth, fbcnn_color.pth, fbcnn_color_real.pth, ...) load with
strict key matching.

Official semantics kept:
- inputs in [0, 1]; forward = U-Net encoder/decoder with QF-modulated
  QFAttention blocks (gamma/beta conditioned on the predicted quality
  factor embedding); output clamped to [0, 1] by the caller in the official
  test scripts (tensor2img) - kept unclamped in forward_official, the
  pipeline forward clamps.
- forward returns (image, qf): the predicted quality factor (Sigmoid head,
  in (0, 1)) - kept exactly.
- qf_input: optional externally supplied quality factor tensor (N,1) that
  overrides the predicted one (the official flexibility feature).
- scale = 1 (enhancement at native resolution; this is a restoration arch,
  not an upscaler).

Verification: bitwise-identical image and quality-factor outputs to the
official code on CPU (official instantiation vs registry build, fixed
seed), including the qf_input override path.
"""

import numpy as np
import torch
import torch.nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


def sequential(*args):
    if len(args) == 1:
        if isinstance(args[0], dict):
            raise NotImplementedError('sequential does not support OrderedDict input.')
        return args[0]  # No sequential is needed.
    modules = []
    for module in args:
        if isinstance(module, nn.Sequential):
            for submodule in module.children():
                modules.append(submodule)
        elif isinstance(module, nn.Module):
            modules.append(module)
    return nn.Sequential(*modules)


def conv(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1, bias=True, mode='CBR',
         negative_slope=0.2):
    L = []
    for t in mode:
        if t == 'C':
            L.append(nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                               kernel_size=kernel_size, stride=stride, padding=padding, bias=bias))
        elif t == 'T':
            L.append(nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels,
                                        kernel_size=kernel_size, stride=stride, padding=padding, bias=bias))
        elif t == 'R':
            L.append(nn.ReLU(inplace=True))
        elif t == 'r':
            L.append(nn.ReLU(inplace=False))
        elif t == 'L':
            L.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
        elif t == 'l':
            L.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=False))
        elif t == '2':
            L.append(nn.PixelShuffle(upscale_factor=2))
        elif t == 'U':
            L.append(nn.Upsample(scale_factor=2, mode='nearest'))
        elif t == 'M':
            L.append(nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=0))
        elif t == 'A':
            L.append(nn.AvgPool2d(kernel_size=kernel_size, stride=stride, padding=0))
        else:
            raise NotImplementedError('Undefined type: {}'.format(t))
    return sequential(*L)


class ResBlock(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1, bias=True, mode='CRC',
                 negative_slope=0.2):
        super(ResBlock, self).__init__()

        assert in_channels == out_channels, 'Only support in_channels==out_channels.'
        if mode[0] in ['R', 'L']:
            mode = mode[0].lower() + mode[1:]

        self.res = conv(in_channels, out_channels, kernel_size, stride, padding, bias, mode, negative_slope)

    def forward(self, x):
        res = self.res(x)
        return x + res


def upsample_convtranspose(in_channels=64, out_channels=3, kernel_size=2, stride=2, padding=0, bias=True, mode='2R',
                           negative_slope=0.2):
    assert len(mode) < 4 and mode[0] in ['2', '3', '4'], 'mode examples: 2, 2R, 2BR, 3, ..., 4BR.'
    kernel_size = int(mode[0])
    stride = int(mode[0])
    mode = mode.replace(mode[0], 'T')
    up1 = conv(in_channels, out_channels, kernel_size, stride, padding, bias, mode, negative_slope)
    return up1


def downsample_strideconv(in_channels=64, out_channels=64, kernel_size=2, stride=2, padding=0, bias=True, mode='2R',
                          negative_slope=0.2):
    assert len(mode) < 4 and mode[0] in ['2', '3', '4'], 'mode examples: 2, 2R, 2BR, 3, ..., 4BR.'
    kernel_size = int(mode[0])
    stride = int(mode[0])
    mode = mode.replace(mode[0], 'C')
    down1 = conv(in_channels, out_channels, kernel_size, stride, padding, bias, mode, negative_slope)
    return down1


class QFAttention(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1, bias=True, mode='CRC',
                 negative_slope=0.2):
        super(QFAttention, self).__init__()

        assert in_channels == out_channels, 'Only support in_channels==out_channels.'
        if mode[0] in ['R', 'L']:
            mode = mode[0].lower() + mode[1:]

        self.res = conv(in_channels, out_channels, kernel_size, stride, padding, bias, mode, negative_slope)

    def forward(self, x, gamma, beta):
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        res = (gamma) * self.res(x) + beta
        return x + res


class FBCNN(nn.Module):
    def __init__(self, in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode='R', downsample_mode='strideconv',
                 upsample_mode='convtranspose'):
        super(FBCNN, self).__init__()

        self.m_head = conv(in_nc, nc[0], bias=True, mode='C')
        self.nb = nb
        self.nc = nc
        # downsample
        if downsample_mode == 'avgpool':
            raise NotImplementedError('downsample mode [avgpool] is not wired in this transcription '
                                      '(no released checkpoint uses it)')
        elif downsample_mode == 'maxpool':
            raise NotImplementedError('downsample mode [maxpool] is not wired in this transcription '
                                      '(no released checkpoint uses it)')
        elif downsample_mode == 'strideconv':
            downsample_block = downsample_strideconv
        else:
            raise NotImplementedError('downsample mode [{:s}] is not found'.format(downsample_mode))

        self.m_down1 = sequential(
            *[ResBlock(nc[0], nc[0], bias=True, mode='C' + act_mode + 'C') for _ in range(nb)],
            downsample_block(nc[0], nc[1], bias=True, mode='2'))
        self.m_down2 = sequential(
            *[ResBlock(nc[1], nc[1], bias=True, mode='C' + act_mode + 'C') for _ in range(nb)],
            downsample_block(nc[1], nc[2], bias=True, mode='2'))
        self.m_down3 = sequential(
            *[ResBlock(nc[2], nc[2], bias=True, mode='C' + act_mode + 'C') for _ in range(nb)],
            downsample_block(nc[2], nc[3], bias=True, mode='2'))

        self.m_body_encoder = sequential(
            *[ResBlock(nc[3], nc[3], bias=True, mode='C' + act_mode + 'C') for _ in range(nb)])

        self.m_body_decoder = sequential(
            *[ResBlock(nc[3], nc[3], bias=True, mode='C' + act_mode + 'C') for _ in range(nb)])

        # upsample
        if upsample_mode == 'convtranspose':
            upsample_block = upsample_convtranspose
        elif upsample_mode in ('upconv', 'pixelshuffle'):
            raise NotImplementedError('upsample mode [{:s}] is not wired in this transcription '
                                      '(no released checkpoint uses it)'.format(upsample_mode))
        else:
            raise NotImplementedError('upsample mode [{:s}] is not found'.format(upsample_mode))

        self.m_up3 = nn.ModuleList([upsample_block(nc[3], nc[2], bias=True, mode='2'),
                                    *[QFAttention(nc[2], nc[2], bias=True, mode='C' + act_mode + 'C')
                                      for _ in range(nb)]])

        self.m_up2 = nn.ModuleList([upsample_block(nc[2], nc[1], bias=True, mode='2'),
                                    *[QFAttention(nc[1], nc[1], bias=True, mode='C' + act_mode + 'C')
                                      for _ in range(nb)]])

        self.m_up1 = nn.ModuleList([upsample_block(nc[1], nc[0], bias=True, mode='2'),
                                    *[QFAttention(nc[0], nc[0], bias=True, mode='C' + act_mode + 'C')
                                      for _ in range(nb)]])

        self.m_tail = conv(nc[0], out_nc, bias=True, mode='C')

        self.qf_pred = sequential(*[ResBlock(nc[3], nc[3], bias=True, mode='C' + act_mode + 'C') for _ in range(nb)],
                                  torch.nn.AdaptiveAvgPool2d((1, 1)),
                                  torch.nn.Flatten(),
                                  torch.nn.Linear(512, 512),
                                  nn.ReLU(),
                                  torch.nn.Linear(512, 512),
                                  nn.ReLU(),
                                  torch.nn.Linear(512, 1),
                                  nn.Sigmoid()
                                  )

        self.qf_embed = sequential(torch.nn.Linear(1, 512),
                                   nn.ReLU(),
                                   torch.nn.Linear(512, 512),
                                   nn.ReLU(),
                                   torch.nn.Linear(512, 512),
                                   nn.ReLU()
                                   )

        self.to_gamma_3 = sequential(torch.nn.Linear(512, nc[2]), nn.Sigmoid())
        self.to_beta_3 = sequential(torch.nn.Linear(512, nc[2]), nn.Tanh())
        self.to_gamma_2 = sequential(torch.nn.Linear(512, nc[1]), nn.Sigmoid())
        self.to_beta_2 = sequential(torch.nn.Linear(512, nc[1]), nn.Tanh())
        self.to_gamma_1 = sequential(torch.nn.Linear(512, nc[0]), nn.Sigmoid())
        self.to_beta_1 = sequential(torch.nn.Linear(512, nc[0]), nn.Tanh())

    def forward(self, x, qf_input=None):
        """Pipeline forward (archs2 convention): [0, 1] in / [0, 1] out.

        Returns the restored image; the predicted quality factor is kept in
        self.qf (the official forward returns (x, qf) - use forward_official
        for that exact signature).
        """
        x, qf = self.forward_official(x, qf_input=qf_input)
        self.qf = qf  # official (image, quality-factor) pair, exposed separately
        return x.clamp(0., 1.)

    def forward_official(self, x, qf_input=None):
        """The untouched official forward: returns (x, qf)."""

        h, w = x.size()[-2:]
        paddingBottom = int(np.ceil(h / 8) * 8 - h)
        paddingRight = int(np.ceil(w / 8) * 8 - w)
        x = nn.ReplicationPad2d((0, paddingRight, 0, paddingBottom))(x)

        x1 = self.m_head(x)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body_encoder(x4)
        qf = self.qf_pred(x)
        x = self.m_body_decoder(x)
        qf_embedding = self.qf_embed(qf_input) if qf_input is not None else self.qf_embed(qf)
        gamma_3 = self.to_gamma_3(qf_embedding)
        beta_3 = self.to_beta_3(qf_embedding)

        gamma_2 = self.to_gamma_2(qf_embedding)
        beta_2 = self.to_beta_2(qf_embedding)

        gamma_1 = self.to_gamma_1(qf_embedding)
        beta_1 = self.to_beta_1(qf_embedding)

        x = x + x4
        x = self.m_up3[0](x)
        for i in range(self.nb):
            x = self.m_up3[i + 1](x, gamma_3, beta_3)

        x = x + x3

        x = self.m_up2[0](x)
        for i in range(self.nb):
            x = self.m_up2[i + 1](x, gamma_2, beta_2)
        x = x + x2

        x = self.m_up1[0](x)
        for i in range(self.nb):
            x = self.m_up1[i + 1](x, gamma_1, beta_1)

        x = x + x1
        x = self.m_tail(x)
        x = x[..., :h, :w]

        return x, qf


class FBCNNArch(BaseSRArch):
    ARCH_NAME = 'fbcnn'
    FAMILY = 'compressed-domain restoration (blind JPEG artifacts removal)'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'm_head.weight',
            'm_down1.4.weight',
            'm_up3.0.weight',
            'm_up3.1.res.0.weight',
            'm_tail.weight',
            'qf_pred.6.weight',
            'qf_pred.8.weight',
            'qf_pred.10.weight',
            'qf_embed.0.weight',
            'to_gamma_1.0.weight',
            'to_beta_1.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        # qf head must end in a single channel (the predicted quality factor)
        if state_dict['qf_pred.10.weight'].shape[0] != 1:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        sd = state_dict

        nc = [
            sd['m_head.weight'].shape[0],
            sd['m_down1.4.weight'].shape[0],
            sd['m_down2.4.weight'].shape[0],
            sd['m_down3.4.weight'].shape[0],
        ]
        nb = len({int(k.split('.')[1]) for k in sd.keys()
                  if k.startswith('m_body_encoder.') and k.split('.')[1].isdigit() and '.res.' in k})

        cfg = dict(in_nc=sd['m_head.weight'].shape[1],
                   out_nc=sd['m_tail.weight'].shape[0],
                   nc=nc, nb=nb)
        cfg.update(overrides)

        model = FBCNN(**cfg)
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model


ARCH2_REGISTRY.register(FBCNNArch)
