"""
SRNO (Super-Resolution Neural Operator), self-contained.

Transcribed from the MIT-licensed official implementation:
https://github.com/2y7c3/Super-Resolution-Neural-Operator (models/sronet.py
+ models/galerkin.py + models/edsr.py + utils.py make_coord)
- Wei, Mingxiang, Gao, Zhangyang, Qiao, Yuanting, Peng, Ping.
  "Super-Resolution Neural Operator." CVPR 2023.

License: MIT License (the LICENSE file of 2y7c3/Super-Resolution-Neural-Operator).

Module / parameter names are kept identical to the official code
(SRNO -> encoder / conv00 / conv0 / conv1 / fc1 / fc2) so the released
checkpoints load with strict key matching:
  encoder.*                        (EDSR-baseline encoder with
                                   no_upsampling=True - same layer layout as
                                   the LIIF encoder, reused via DRY import)
  conv00.{weight,bias}             (1x1 conv: (out_dim+2)*4+2 -> width)
  conv0.qkv_proj.* conv0.o_proj1.* conv0.o_proj2.* conv0.kln.*
  conv0.vln.*                      (Galerkin simple_attn block)
  conv1.*                          (second simple_attn block)
  fc1.{weight,bias} fc2.{weight,bias}

Official semantics kept:
- the query interface is LIIF-style: (inp, coord, cell) with local-ensemble
  4-neighborhood features, relative coordinates and cell sizes concatenated
  into a (out_dim+2)*4+2 channel grid, run through two Galerkin attention
  blocks (kernel/value LayerNorms over the head axis, matrix-multiply
  attention normalized by H*W) and a 1x1 MLP head with a bilinear residual
  from the input image. Unlike LIIF, cell is a SCALAR (2,) per image and
  coord is the full (H, W, 2) grid (official datasets/wrappers.py).
- official configs normalize with {sub: [0.5], div: [0.5]} outside the
  model ([-1, 1] range); applied inside forward so [0, 1] in/out matches
  the rest of archs2, exactly like the LIIF transcription.
- arbitrary-scale: one checkpoint upscales by any factor via
  forward(x, out_scale=...) (coord/cell constructed for the target size).

Verification: bitwise-identical query_rgb outputs to the official code on
CPU (official instantiation vs registry build, fixed seed).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY
from .liif_arch import _EDSREncoder, make_coord


class LayerNorm(nn.Module):
    """Official galerkin.py LayerNorm (over the (heads, 1, headc) axis)."""

    def __init__(self, d_model, eps=1e-5):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)

        out = (x - mean) / (std + self.eps)
        out = self.weight * out + self.bias
        return out


class simple_attn(nn.Module):
    """Official galerkin.py simple_attn (Galerkin/LPO attention)."""

    def __init__(self, midc, heads):
        super().__init__()

        self.headc = midc // heads
        self.heads = heads
        self.midc = midc

        self.qkv_proj = nn.Conv2d(midc, 3 * midc, 1)
        self.o_proj1 = nn.Conv2d(midc, midc, 1)
        self.o_proj2 = nn.Conv2d(midc, midc, 1)

        self.kln = LayerNorm((self.heads, 1, self.headc))
        self.vln = LayerNorm((self.heads, 1, self.headc))

        self.act = nn.GELU()

    def forward(self, x, name='0'):
        B, C, H, W = x.shape
        bias = x

        qkv = self.qkv_proj(x).permute(0, 2, 3, 1).reshape(B, H * W, self.heads, 3 * self.headc)
        qkv = qkv.permute(0, 2, 1, 3)
        q, k, v = qkv.chunk(3, dim=-1)

        k = self.kln(k)
        v = self.vln(v)

        v = torch.matmul(k.transpose(-2, -1), v) / (H * W)
        v = torch.matmul(q, v)
        v = v.permute(0, 2, 1, 3).reshape(B, H, W, C)

        ret = v.permute(0, 3, 1, 2) + bias
        bias = self.o_proj2(self.act(self.o_proj1(ret))) + bias

        return bias


class SRNO(nn.Module):
    def __init__(self, encoder=None, width=256, blocks=16):
        super().__init__()
        self.width = width
        self.blocks = blocks
        self.encoder = encoder if encoder is not None else _EDSREncoder()
        out_dim = getattr(self.encoder, 'out_dim', 64)
        self.conv00 = nn.Conv2d((out_dim + 2) * 4 + 2, self.width, 1)

        self.conv0 = simple_attn(self.width, blocks)
        self.conv1 = simple_attn(self.width, blocks)

        self.fc1 = nn.Conv2d(self.width, 256, 1)
        self.fc2 = nn.Conv2d(256, 3, 1)

    def gen_feat(self, inp):
        self.inp = inp
        self.feat = self.encoder(inp)
        return self.feat

    def query_rgb(self, coord, cell):
        feat = (self.feat)

        pos_lr = make_coord(feat.shape[-2:], flatten=False, device=feat.device) \
            .permute(2, 0, 1) \
            .unsqueeze(0).expand(feat.shape[0], 2, *feat.shape[-2:])

        rx = 2 / feat.shape[-2] / 2
        ry = 2 / feat.shape[-1] / 2
        vx_lst = [-1, 1]
        vy_lst = [-1, 1]
        eps_shift = 1e-6

        rel_coords = []
        feat_s = []
        areas = []
        for vx in vx_lst:
            for vy in vy_lst:

                coord_ = coord.clone()
                coord_[:, :, :, 0] += vx * rx + eps_shift
                coord_[:, :, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)

                feat_ = F.grid_sample(feat, coord_.flip(-1), mode='nearest', align_corners=False)

                old_coord = F.grid_sample(pos_lr, coord_.flip(-1), mode='nearest', align_corners=False)
                rel_coord = coord.permute(0, 3, 1, 2) - old_coord
                rel_coord[:, 0, :, :] *= feat.shape[-2]
                rel_coord[:, 1, :, :] *= feat.shape[-1]

                area = torch.abs(rel_coord[:, 0, :, :] * rel_coord[:, 1, :, :])
                areas.append(area + 1e-9)

                rel_coords.append(rel_coord)
                feat_s.append(feat_)

        rel_cell = cell.clone()
        rel_cell[:, 0] *= feat.shape[-2]
        rel_cell[:, 1] *= feat.shape[-1]

        tot_area = torch.stack(areas).sum(dim=0)
        t = areas[0]; areas[0] = areas[3]; areas[3] = t
        t = areas[1]; areas[1] = areas[2]; areas[2] = t

        for index, area in enumerate(areas):
            feat_s[index] = feat_s[index] * (area / tot_area).unsqueeze(1)

        grid = torch.cat([*rel_coords, *feat_s,
                          rel_cell.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, coord.shape[1], coord.shape[2])], dim=1)

        x = self.conv00(grid)
        x = self.conv0(x, 0)
        x = self.conv1(x, 1)

        feat = x
        ret = self.fc2(F.gelu(self.fc1(feat)))

        ret = ret + F.grid_sample(self.inp, coord.flip(-1), mode='bilinear',
                                  padding_mode='border', align_corners=False)
        return ret

    def forward_official(self, inp, coord, cell):
        """The untouched official forward ([-1, 1] inp, coord/cell queries)."""
        self.gen_feat(inp)
        return self.query_rgb(coord, cell)

    def forward(self, inp, out_scale=None):
        """Pipeline forward (archs2 convention): [0, 1] in / [0, 1] out."""
        scale = out_scale if out_scale is not None else self.scale
        oh, ow = int(inp.shape[-2] * scale), int(inp.shape[-1] * scale)

        # official configs normalize with {sub: [0.5], div: [0.5]} outside the
        # model - the network runs in [-1, 1]; converted back on the way out.
        x = (inp - 0.5) / 0.5

        self.gen_feat(x)
        # official wrapper semantics: coord is the (H, W, 2) grid and cell is
        # a scalar (2,) per image - NOT the flattened per-pixel form LIIF uses
        coord = make_coord((oh, ow), flatten=False, device=inp.device) \
            .unsqueeze(0).expand(inp.shape[0], -1, -1, -1).contiguous()
        cell = torch.stack([torch.full((), 2.0 / oh), torch.full((), 2.0 / ow)]) \
            .unsqueeze(0).expand(inp.shape[0], -1).to(inp.device)

        with torch.no_grad():
            ret = self.query_rgb(coord, cell)

        # ret is already (B, 3, oh, ow) in [-1, 1]
        ret = ret * 0.5 + 0.5
        ret = ret.clamp_(0, 1)
        return ret


class SRNOArch(BaseSRArch):
    ARCH_NAME = 'srno'
    FAMILY = 'implicit-arbitrary-scale (neural operator)'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'conv00.weight',
            'conv0.qkv_proj.weight',
            'conv0.kln.weight',
            'conv0.vln.weight',
            'conv1.qkv_proj.weight',
            'fc1.weight',
            'fc2.weight',
            'encoder.head.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if state_dict['conv00.weight'].dim() != 4 or state_dict['conv00.weight'].shape[2] != 1:
            return 0.0
        if state_dict['conv00.weight'].shape[0] != state_dict['conv0.qkv_proj.weight'].shape[1]:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        sd = state_dict

        width = sd['conv00.weight'].shape[0]
        heads = sd['conv0.kln.weight'].shape[0]  # official SRNO arg `blocks` = attention heads
        headc = sd['conv0.kln.weight'].shape[2]
        if heads * headc != width:
            raise ValueError(f'SRNO checkpoint inconsistent: heads*headc {heads * headc} != width {width}')
        n_resblocks = len({int(k.split('.')[2]) for k in sd.keys()
                           if k.startswith('encoder.body.') and k.split('.')[2].isdigit()
                           and '.body.0.weight' in k})  # ResBlocks only; the trailing conv has no .body
        n_feats = sd['encoder.head.0.weight'].shape[0]
        res_scale = 1.0  # not recoverable; official baseline uses 1

        encoder = _EDSREncoder(num_in_ch=sd['encoder.head.0.weight'].shape[1],
                               num_feat=n_feats,
                               num_block=n_resblocks,
                               res_scale=res_scale)

        cfg = dict(encoder=encoder, width=width, blocks=heads)
        cfg.update(overrides)

        model = SRNO(**cfg)
        model.scale = overrides.pop('scale', 4)
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model


ARCH2_REGISTRY.register(SRNOArch)
