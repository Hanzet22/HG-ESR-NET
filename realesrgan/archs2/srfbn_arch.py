"""
SRFBN (Feedback Network for Image Super-Resolution), self-contained.

Transcribed from the official MIT implementation:
https://github.com/Paper99/SRFBN_CVPR19 (models/srfbn_arch.py + models/blocks.py)
- Li, Yawei, Zhenyang Zhang, Lucas Timofte, Luc Van Gool, et al.
  "Feedback Network for Image Super-Resolution." CVPR 2019.

Module attribute names are kept identical to the official implementation
(sub_mean / conv_in / feat_in / block.{compress_in,upBlocks,downBlocks,
uptranBlocks,downtranBlocks,compress_out} / out / conv_out / add_mean) so
checkpoints trained with that codebase load with strict key matching.

Covers checkpoints whose keys look like:
  sub_mean.weight, add_mean.weight,
  conv_in.0.weight, conv_in.1.weight, feat_in.0.weight, feat_in.1.weight,
  block.compress_in.0.weight,
  block.upBlocks.{i}.0.weight (ConvTranspose2d), block.upBlocks.{i}.1.weight,
  block.downBlocks.{i}.0.weight, block.downBlocks.{i}.1.weight,
  block.uptranBlocks.{i}.0.weight, block.downtranBlocks.{i}.0.weight,
  block.compress_out.0.weight,
  out.0.weight, out.1.weight, conv_out.0.weight

Inference caveats:
- The official FeedbackBlock.forward hardcodes .cuda(); this transcription
  allocates on the input tensor's device instead (numerically identical).
- The official forward returns one output per feedback step; this
  transcription returns only the final (highest-quality) step so the module
  matches the super-resolution convention used by the rest of archs2.
- The number of feedback steps is not recoverable from a state_dict; it
  defaults to the official value (4) and can be overridden.
- The scale follows from the projection kernel size (6 -> x2, 7 -> x3,
  8 -> x4, 12 -> x8) as fixed by the official tables.
"""

import torch
from torch import nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


def _activation(act_type='relu', inplace=True, slope=0.2, n_prelu=1):
    act_type = act_type.lower()
    layer = None
    if act_type == 'relu':
        layer = nn.ReLU(inplace)
    elif act_type == 'lrelu':
        layer = nn.LeakyReLU(slope, inplace)
    elif act_type == 'prelu':
        layer = nn.PReLU(num_parameters=n_prelu, init=slope)
    else:
        raise NotImplementedError('[ERROR] Activation layer [%s] is not implemented!' % act_type)
    return layer


def _get_valid_padding(kernel_size, dilation):
    kernel_size = kernel_size + (kernel_size - 1) * (dilation - 1)
    padding = (kernel_size - 1) // 2
    return padding


def _sequential(*args):
    modules = [m for m in args if isinstance(m, nn.Module)]
    return nn.Sequential(*modules)


def _conv_block(in_channels,
                out_channels,
                kernel_size,
                stride=1,
                dilation=1,
                bias=True,
                valid_padding=True,
                padding=0,
                act_type='relu',
                norm_type='bn',
                pad_type='zero',
                mode='CNA'):
    if valid_padding:
        padding = _get_valid_padding(kernel_size, dilation)

    conv = nn.Conv2d(
        in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    if mode == 'CNA':
        act = _activation(act_type) if act_type else None
        return _sequential(conv, act)
    elif mode == 'NAC':
        act = _activation(act_type, inplace=False) if act_type else None
        return _sequential(act, conv)
    return None


def _deconv_block(in_channels,
                  out_channels,
                  kernel_size,
                  stride=1,
                  padding=0,
                  bias=True,
                  act_type='relu',
                  norm_type='bn',
                  mode='CNA'):
    deconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    if mode == 'CNA':
        act = _activation(act_type) if act_type else None
        return _sequential(deconv, act)
    return None


class MeanShift(nn.Conv2d):

    def __init__(self, rgb_mean, rgb_std, sign=-1):
        super().__init__(3, 3, kernel_size=1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1)
        self.weight.data.div_(std.view(3, 1, 1, 1))
        self.bias.data = sign * 255. * torch.Tensor(rgb_mean)
        self.bias.data.div_(std)
        for p in self.parameters():
            p.requires_grad = False


_PROJECTION_TABLE = {
    2: (2, 2, 6),
    3: (3, 2, 7),
    4: (4, 2, 8),
    8: (8, 2, 12),
}


class FeedbackBlock(nn.Module):

    def __init__(self, num_features, num_groups, upscale_factor, act_type, norm_type):
        super().__init__()
        stride, padding, kernel_size = _PROJECTION_TABLE[upscale_factor]

        self.num_groups = num_groups

        self.compress_in = _conv_block(
            2 * num_features, num_features, kernel_size=1, act_type=act_type, norm_type=norm_type)

        self.upBlocks = nn.ModuleList()
        self.downBlocks = nn.ModuleList()
        self.uptranBlocks = nn.ModuleList()
        self.downtranBlocks = nn.ModuleList()

        for idx in range(self.num_groups):
            self.upBlocks.append(
                _deconv_block(
                    num_features,
                    num_features,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    act_type=act_type,
                    norm_type=norm_type))
            self.downBlocks.append(
                _conv_block(
                    num_features,
                    num_features,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    act_type=act_type,
                    norm_type=norm_type,
                    valid_padding=False))
            if idx > 0:
                self.uptranBlocks.append(
                    _conv_block(
                        num_features * (idx + 1),
                        num_features,
                        kernel_size=1,
                        stride=1,
                        act_type=act_type,
                        norm_type=norm_type))
                self.downtranBlocks.append(
                    _conv_block(
                        num_features * (idx + 1),
                        num_features,
                        kernel_size=1,
                        stride=1,
                        act_type=act_type,
                        norm_type=norm_type))

        self.compress_out = _conv_block(
            num_groups * num_features, num_features, kernel_size=1, act_type=act_type, norm_type=norm_type)

        self.should_reset = True
        self.last_hidden = None

    def forward(self, x):
        if self.should_reset:
            self.last_hidden = torch.zeros(x.size(), device=x.device, dtype=x.dtype)
            self.last_hidden.copy_(x)
            self.should_reset = False

        x = torch.cat((x, self.last_hidden), dim=1)
        x = self.compress_in(x)

        lr_features = []
        hr_features = []
        lr_features.append(x)

        for idx in range(self.num_groups):
            LD_L = torch.cat(tuple(lr_features), 1)
            if idx > 0:
                LD_L = self.uptranBlocks[idx - 1](LD_L)
            LD_H = self.upBlocks[idx](LD_L)

            hr_features.append(LD_H)

            LD_H = torch.cat(tuple(hr_features), 1)
            if idx > 0:
                LD_H = self.downtranBlocks[idx - 1](LD_H)
            LD_L = self.downBlocks[idx](LD_H)

            lr_features.append(LD_L)

        del hr_features
        output = torch.cat(tuple(lr_features[1:]), 1)
        output = self.compress_out(output)

        self.last_hidden = output

        return output

    def reset_state(self):
        self.should_reset = True


class SRFBN(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_features,
                 num_steps,
                 num_groups,
                 upscale_factor,
                 act_type='prelu',
                 norm_type=None):
        super().__init__()
        stride, padding, kernel_size = _PROJECTION_TABLE[upscale_factor]

        self.num_steps = num_steps
        self.num_features = num_features
        self.upscale_factor = upscale_factor

        rgb_mean = (0.4488, 0.4371, 0.4040)
        rgb_std = (1.0, 1.0, 1.0)
        self.sub_mean = MeanShift(rgb_mean, rgb_std)

        self.conv_in = _conv_block(in_channels, 4 * num_features, kernel_size=3, act_type=act_type, norm_type=norm_type)
        self.feat_in = _conv_block(
            4 * num_features, num_features, kernel_size=1, act_type=act_type, norm_type=norm_type)

        self.block = FeedbackBlock(num_features, num_groups, upscale_factor, act_type, norm_type)

        self.out = _deconv_block(
            num_features,
            num_features,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            act_type='prelu',
            norm_type=norm_type)
        self.conv_out = _conv_block(num_features, out_channels, kernel_size=3, act_type=None, norm_type=norm_type)

        self.add_mean = MeanShift(rgb_mean, rgb_std, 1)

    def forward(self, x):
        self._reset_state()

        x = self.sub_mean(x)

        inter_res = nn.functional.interpolate(x, scale_factor=self.upscale_factor, mode='bilinear', align_corners=False)

        x = self.conv_in(x)
        x = self.feat_in(x)

        outs = []
        for _ in range(self.num_steps):
            h = self.block(x)

            h = torch.add(inter_res, self.conv_out(self.out(h)))
            h = self.add_mean(h)
            outs.append(h)

        return outs[-1]

    def _reset_state(self):
        self.block.reset_state()


class SRFBNArch(BaseSRArch):
    ARCH_NAME = 'srfbn'
    FAMILY = 'srfbn'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'sub_mean.weight',
            'add_mean.weight',
            'conv_in.0.weight',
            'feat_in.0.weight',
            'block.compress_in.0.weight',
            'block.upBlocks.0.0.weight',
            'block.downBlocks.0.0.weight',
            'block.compress_out.0.weight',
            'out.0.weight',
            'conv_out.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if 'body.0.0.weight' in keys:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        kernel_to_scale = {6: 2, 7: 3, 8: 4, 12: 8}
        deconv_kernel = state_dict['block.upBlocks.0.0.weight'].shape[2]
        scale = kernel_to_scale[deconv_kernel]

        num_groups = len(
            {k.split('.')[2]
             for k in state_dict if k.startswith('block.upBlocks.') and k.split('.')[2].isdigit()})

        act_type = 'relu'
        if 'conv_in.1.weight' in state_dict:
            act_type = 'prelu'

        cfg = dict(
            in_channels=state_dict['conv_in.0.weight'].shape[1],
            out_channels=state_dict['conv_out.0.weight'].shape[0],
            num_features=state_dict['feat_in.0.weight'].shape[0],
            num_steps=4,
            num_groups=num_groups,
            upscale_factor=scale,
            act_type=act_type,
        )
        cfg.update(overrides)

        model = SRFBN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(SRFBNArch)
