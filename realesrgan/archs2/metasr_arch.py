"""
MetaSR (Meta-Upscale Super-Resolution), self-contained.

Transcribed from the Apache-2.0 implementation:
https://github.com/Lornatang/MetaSR-PyTorch (metasr_arch.py + imgproc.py)
- Hu, Xuecai, Haoyu Mu, Xiangyu Zhang, Zihua Wang, Leijian Huang, and
  Yong Liu. "Meta-SR: A Magnification-Arbitrary Network for
  Super-Resolution." CVPR 2019.

Module attribute names are kept identical to the reference implementation
(conv1 / conv2 / trunk / global_feature_fusion / pos_to_weight) so
checkpoints trained with that codebase load with strict key matching.

Covers checkpoints whose keys look like:
  conv1.weight, conv2.weight,
  trunk.{i}.rdb.{j}.rb.0.weight, trunk.{i}.local_feature_fusion.weight,
  global_feature_fusion.0.weight, global_feature_fusion.1.weight,
  pos_to_weight.pos_to_weight.0.weight, pos_to_weight.pos_to_weight.2.weight

Inference caveats:
- Unlike every other arch in archs2, MetaSR predicts its upsampling kernels
  from sub-pixel coordinates at run time: forward(x) internally builds the
  weight-prediction pos_matrix for the requested magnification (default x4,
  overridable per call), exactly like the official inference script.
- Only integer magnifications are supported by this transcription path;
  fractional scales require the official masked pos_matrix selection.
- The meta-upsampler operates on inputs in [0, 1] and clamps its output to
  that range, unlike the mean-shift based models.
- The reference implementation hardcodes 3 output channels; the channel
  count is parametrized here so grayscale meta-trained checkpoints also run.
"""

import math
import torch
from torch import Tensor
from torch import nn as nn
from torch.nn import functional as F_torch

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class _ResidualBlock(nn.Module):

    def __init__(self, channels: int, growth_channels: int) -> None:
        super().__init__()
        self.rb = nn.Sequential(
            nn.Conv2d(channels, growth_channels, (3, 3), (1, 1), (1, 1)),
            nn.ReLU(True),
        )

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.rb(x)
        out = torch.cat([identity, out], 1)

        return out


class _ResidualDenseBlock(nn.Module):

    def __init__(self, channels: int, growth_channels: int, layers: int) -> None:
        super().__init__()
        rdb = []
        for index in range(layers):
            rdb.append(_ResidualBlock(channels + index * growth_channels, growth_channels))
        self.rdb = nn.Sequential(*rdb)
        self.local_feature_fusion = nn.Conv2d(channels + layers * growth_channels, channels, (1, 1), (1, 1), (0, 0))

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.rdb(x)
        out = self.local_feature_fusion(out)

        out = torch.add(out, identity)

        return out


class _PosToWeight(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pos_to_weight = nn.Sequential(
            nn.Linear(3, 256),
            nn.ReLU(True),
            nn.Linear(256, 3 * 3 * in_channels * out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        out = self.pos_to_weight(x)

        return out


def repeat(x: Tensor, upscale_factor: int) -> Tensor:
    batch_size, channels, height, width = x.size()
    out = x.view(batch_size, channels, height, 1, width, 1)

    upscale_factor = math.ceil(upscale_factor)
    out = torch.cat([out] * upscale_factor, 3)
    out = torch.cat([out] * upscale_factor, 5).permute(0, 3, 5, 1, 2, 4)

    out = out.contiguous().view(-1, channels, height, width)

    return out


def weight_prediction_matrix_from_lr(lr_image_height: int, lr_image_width: int, upscale_factor: float):
    sr_image_height, sr_image_width = int(upscale_factor * lr_image_height), int(upscale_factor * lr_image_width)

    upscale_factor_int = int(math.ceil(upscale_factor))

    height_offset = torch.ones(lr_image_height, upscale_factor_int, 1)
    width_offset = torch.ones(1, lr_image_width, upscale_factor_int)

    upscale_factor_matrix = torch.zeros(1, 1)
    upscale_factor_matrix[0, 0] = 1.0 / upscale_factor
    upscale_factor_matrix = torch.cat([upscale_factor_matrix] * (lr_image_height * lr_image_width *
                                                                 (upscale_factor_int**2)), 0)

    height_project_coord_offset = torch.arange(0, sr_image_height, 1).float().mul(1.0 / upscale_factor)
    width_project_coord_offset = torch.arange(0, sr_image_width, 1).float().mul(1.0 / upscale_factor)

    floor_height_project_coord_offset = torch.floor(height_project_coord_offset)
    floor_width_project_coord_offset = torch.floor(width_project_coord_offset)

    height_coord_offset = height_project_coord_offset - floor_height_project_coord_offset
    width_coord_offset = width_project_coord_offset - floor_width_project_coord_offset

    floor_height_project_coord_offset = floor_height_project_coord_offset.int()
    floor_width_project_coord_offset = floor_width_project_coord_offset.int()

    flag = 0
    number = 0
    for i in range(sr_image_height):
        if floor_height_project_coord_offset[i] == number:
            height_offset[floor_height_project_coord_offset[i], flag, 0] = height_coord_offset[i]
            flag += 1
        else:
            height_offset[floor_height_project_coord_offset[i], 0, 0] = height_coord_offset[i]
            number += 1
            flag = 1

    flag = 0
    number = 0
    for i in range(sr_image_width):
        if floor_width_project_coord_offset[i] == number:
            width_offset[0, floor_width_project_coord_offset[i], flag] = width_coord_offset[i]
            flag += 1
        else:
            width_offset[0, floor_width_project_coord_offset[i], 0] = width_coord_offset[i]
            number += 1
            flag = 1

    height_coord_offset = torch.cat([height_offset] * (upscale_factor_int * lr_image_width),
                                    2).view(-1, upscale_factor_int * lr_image_width, 1)
    width_coord_offset = torch.cat([width_offset] * (upscale_factor_int * lr_image_height),
                                   0).view(-1, upscale_factor_int * lr_image_width, 1)

    pos_matrix = torch.cat((height_coord_offset, width_coord_offset), 2)
    pos_matrix = pos_matrix.contiguous().view(1, -1, 2)

    pos_matrix = torch.cat((upscale_factor_matrix.view(1, -1, 1), pos_matrix), 2)

    return pos_matrix


class MetaSR_RDN(nn.Module):

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        channels: int = 64,
        num_rdb: int = 16,
        num_rb: int = 8,
        growth_channels: int = 64,
    ) -> None:
        super().__init__()
        self.num_rdb = num_rdb
        self.out_channels = out_channels

        self.conv1 = nn.Conv2d(in_channels, channels, (3, 3), (1, 1), (1, 1))
        self.conv2 = nn.Conv2d(channels, channels, (3, 3), (1, 1), (1, 1))

        trunk = []
        for _ in range(num_rdb):
            trunk.append(_ResidualDenseBlock(channels, growth_channels, num_rb))
        self.trunk = nn.Sequential(*trunk)

        self.global_feature_fusion = nn.Sequential(
            nn.Conv2d(int(num_rdb * channels), channels, (1, 1), (1, 1), (0, 0)),
            nn.Conv2d(channels, channels, (3, 3), (1, 1), (1, 1)),
        )

        self.pos_to_weight = _PosToWeight(channels, out_channels)

    def forward(self, x: Tensor, upscale_factor: int = 4) -> Tensor:
        pos_matrix = weight_prediction_matrix_from_lr(x.size(2), x.size(3), upscale_factor)
        return self._forward_impl(x, pos_matrix, upscale_factor)

    def _forward_impl(self, x: Tensor, pos_matrix: Tensor, upscale_factor: int) -> Tensor:
        out1 = self.conv1(x)
        out = self.conv2(out1)

        outs = []
        for i in range(self.num_rdb):
            out = self.trunk[i](out)
            outs.append(out)

        out = torch.cat(outs, 1)
        out = self.global_feature_fusion(out)
        out = torch.add(out1, out)

        pos_matrix = pos_matrix.view(pos_matrix.size(1), -1)
        local_weight = self.pos_to_weight(pos_matrix)

        repeat_out = repeat(out, upscale_factor)
        cols = F_torch.unfold(repeat_out, (3, 3), padding=1)

        upscale_factor = math.ceil(upscale_factor)
        cols = cols.contiguous().view(
            cols.size(0) // (upscale_factor**2), upscale_factor**2, cols.size(1), cols.size(2),
            1).permute(0, 1, 3, 4, 2).contiguous()

        local_weight = local_weight.contiguous().view(
            out.size(2), upscale_factor, out.size(3), upscale_factor, -1, self.out_channels).permute(1, 3, 0, 2, 4,
                                                                                                     5).contiguous()
        local_weight = local_weight.contiguous().view(upscale_factor**2,
                                                      out.size(2) * out.size(3), -1, self.out_channels)

        outs = torch.matmul(cols, local_weight).permute(0, 1, 4, 2, 3)
        outs = outs.contiguous().view(
            out.size(0), upscale_factor, upscale_factor, self.out_channels, out.size(2),
            out.size(3)).permute(0, 3, 4, 1, 5, 2)
        outs = outs.contiguous().view(
            out.size(0), self.out_channels, upscale_factor * out.size(2), upscale_factor * out.size(3))

        outs = outs.clamp_(0.0, 1.0)

        return outs


class MetaSRArch(BaseSRArch):
    ARCH_NAME = 'metasr'
    FAMILY = 'metasr'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'conv1.weight',
            'conv2.weight',
            'trunk.0.rdb.0.rb.0.weight',
            'trunk.0.local_feature_fusion.weight',
            'global_feature_fusion.0.weight',
            'global_feature_fusion.1.weight',
            'pos_to_weight.pos_to_weight.0.weight',
            'pos_to_weight.pos_to_weight.2.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if state_dict['conv1.weight'].shape[2] != 3:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        num_rdb = len({k.split('.')[1] for k in state_dict if k.startswith('trunk.') and k.split('.')[1].isdigit()})
        num_rb = len(
            {k.split('.')[3]
             for k in state_dict if k.startswith('trunk.0.rdb.') and k.split('.')[3].isdigit()})

        channels = state_dict['conv1.weight'].shape[0]
        out_channels = state_dict['pos_to_weight.pos_to_weight.2.weight'].shape[0] // (3 * 3 * channels)

        cfg = dict(
            in_channels=state_dict['conv1.weight'].shape[1],
            out_channels=out_channels,
            channels=channels,
            num_rdb=num_rdb,
            num_rb=num_rb,
            growth_channels=state_dict['trunk.0.rdb.0.rb.0.weight'].shape[0],
        )
        cfg.update(overrides)

        model = MetaSR_RDN(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(MetaSRArch)
