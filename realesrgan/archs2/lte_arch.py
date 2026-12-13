"""
LTE (Local Texture Estimator for Implicit Representation Function),
self-contained.

Transcribed from the official jaewon-lee-b/lte implementation (BSD-3-Clause,
Copyright (c) 2022, jaewon-lee-b):
https://github.com/jaewon-lee-b/lte (models/lte.py)
- Jaewon Lee, Jihoon Yang, Sohyeon Lee, Doyeon Kim, Kyoung Mu Lee.
  "Local Texture Estimator for Implicit Representation Function." CVPR 2022.

Module attribute names are kept identical to the official implementation
(coef / freq / phase / imnet.layers / encoder.*) so the official released
checkpoints (lte-full, lte-local variants trained with this codebase) load
with strict key matching.

What this arch IS: an arbitrary-scale (continuous magnification) model like
LIIF, but the implicit function is conditioned on local Fourier features
(coefficient + dominant frequency + phase) estimated from a local window, so
texture reconstruction is much sharper than plain LIIF. One checkpoint
upscales by any factor.

Inference semantics faithfully copied from the official code:
- Same data normalization as LIIF: the official configs apply {sub: [0.5],
  div: [0.5]} OUTSIDE the model, so this wrapper converts [0, 1] -> [-1, 1]
  inside forward() and rescales the output back - numerically identical to
  running the official model the official way.
- The official query_rgb ends with a bilinear residual
  (`ret += grid_sample(self.inp, ...)`) added in the model's own input space.
  This transcription keeps that exactly.
- The official code hardcodes `.cuda()` for the coordinate field; this
  transcription allocates on the input tensor's device instead.
- Queries are processed in chunks to bound memory (per-point operation, so
  chunked results are identical to full-batch).
- Encoders covered in this stage: EDSR (baseline r16f64 and r32f256) and RDN
  - byte-identical official definitions, imported from liif_arch.
  SwinIR-encoder LTE checkpoints are recognized-and-rejected with a clear
  message for now (planned follow-up stage).

Note: `hidden_dim` (the Fourier feature width) is inferred from
coef.weight.shape[0]; the phase Linear maps 2 -> hidden_dim // 2, which is
asserted during build so malformed checkpoints fail loudly instead of
silently mis-loading.
"""

import re

import numpy as np
import torch
from torch import nn as nn
from torch.nn import functional as F_torch

from .base import BaseSRArch
from .liif_arch import _EDSREncoder, _RDNEncoder, _MLP, make_coord
from .registry import ARCH2_REGISTRY


class LTE(nn.Module):
    """Official LTE with an archs2-style forward: forward(x) upscales by
    self.scale (or a per-call out_scale, floats included). gen_feat /
    query_rgb keep the official signatures for arbitrary-coordinate queries."""

    DEFAULT_QUERY_CHUNK = 30000

    def __init__(self, encoder, imnet_in_dim, hidden_list=(256, 256, 256), imnet_out_dim=3,
                 hidden_dim=256, scale=4):
        super().__init__()
        self.scale = scale

        self.encoder = encoder
        # official LTE: coef/freq read the encoder feature width, the MLP reads
        # hidden_dim (the Fourier feature width)
        self.coef = nn.Conv2d(self.encoder.out_dim, hidden_dim, 3, padding=1)
        self.freq = nn.Conv2d(self.encoder.out_dim, hidden_dim, 3, padding=1)
        self.phase = nn.Linear(2, hidden_dim // 2, bias=False)

        self.imnet = _MLP(hidden_dim, imnet_out_dim, list(hidden_list))

    def gen_feat(self, inp):
        self.inp = inp
        self.feat_coord = make_coord(inp.shape[-2:], flatten=False, device=inp.device) \
            .permute(2, 0, 1) \
            .unsqueeze(0).expand(inp.shape[0], 2, *inp.shape[-2:])

        self.feat = self.encoder(inp)
        self.coeff = self.coef(self.feat)
        self.freqq = self.freq(self.feat)

    def query_rgb(self, coord, cell=None):
        feat = self.feat
        coef = self.coeff
        freq = self.freqq

        vx_lst = [-1, 1]
        vy_lst = [-1, 1]
        eps_shift = 1e-6

        # field radius (global: [-1, 1])
        rx = 2 / feat.shape[-2] / 2
        ry = 2 / feat.shape[-1] / 2

        feat_coord = self.feat_coord

        preds = []
        areas = []
        for vx in vx_lst:
            for vy in vy_lst:
                # prepare coefficient & frequency
                coord_ = coord.clone()
                coord_[:, :, 0] += vx * rx + eps_shift
                coord_[:, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)
                q_coef = F_torch.grid_sample(
                    coef, coord_.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False)[:, :, 0, :] \
                    .permute(0, 2, 1)
                q_freq = F_torch.grid_sample(
                    freq, coord_.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False)[:, :, 0, :] \
                    .permute(0, 2, 1)
                q_coord = F_torch.grid_sample(
                    feat_coord, coord_.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False)[:, :, 0, :] \
                    .permute(0, 2, 1)
                rel_coord = coord - q_coord
                rel_coord[:, :, 0] *= feat.shape[-2]
                rel_coord[:, :, 1] *= feat.shape[-1]

                # prepare cell
                rel_cell = cell.clone()
                rel_cell[:, :, 0] *= feat.shape[-2]
                rel_cell[:, :, 1] *= feat.shape[-1]

                # basis generation
                bs, q = coord.shape[:2]
                q_freq = torch.stack(torch.split(q_freq, 2, dim=-1), dim=-1)
                q_freq = torch.mul(q_freq, rel_coord.unsqueeze(-1))
                q_freq = torch.sum(q_freq, dim=-2)
                q_freq += self.phase(rel_cell.view((bs * q, -1))).view(bs, q, -1)
                q_freq = torch.cat((torch.cos(np.pi * q_freq), torch.sin(np.pi * q_freq)), dim=-1)

                inp = torch.mul(q_coef, q_freq)

                pred = self.imnet(inp.contiguous().view(bs * q, -1)).view(bs, q, -1)
                preds.append(pred)

                area = torch.abs(rel_coord[:, :, 0] * rel_coord[:, :, 1])
                areas.append(area + 1e-9)

        tot_area = torch.stack(areas).sum(dim=0)
        t = areas[0]; areas[0] = areas[3]; areas[3] = t
        t = areas[1]; areas[1] = areas[2]; areas[2] = t

        ret = 0
        for pred, area in zip(preds, areas):
            ret = ret + pred * (area / tot_area).unsqueeze(-1)
        ret += F_torch.grid_sample(self.inp, coord.flip(-1).unsqueeze(1), mode='bilinear',
                                   padding_mode='border', align_corners=False)[:, :, 0, :] \
            .permute(0, 2, 1)
        return ret

    def forward(self, inp, out_scale=None):
        scale = out_scale if out_scale is not None else self.scale
        oh, ow = int(inp.shape[-2] * scale), int(inp.shape[-1] * scale)

        # official configs normalize with {sub: [0.5], div: [0.5]} outside the
        # model - the network runs in [-1, 1]; converted back on the way out.
        x = (inp - 0.5) / 0.5

        self.gen_feat(x)
        coord = make_coord((oh, ow), device=inp.device).unsqueeze(0).expand(inp.shape[0], -1, -1)
        cell = torch.ones_like(coord)
        cell[:, :, 0] *= 2 / oh
        cell[:, :, 1] *= 2 / ow

        preds = []
        n = coord.shape[1]
        ql = 0
        while ql < n:
            qr = min(ql + self.DEFAULT_QUERY_CHUNK, n)
            preds.append(self.query_rgb(coord[:, ql:qr, :], cell[:, ql:qr, :]))
            ql = qr
        ret = torch.cat(preds, dim=1)

        ret = ret * 0.5 + 0.5
        ret = ret.view(inp.shape[0], oh, ow, 3).permute(0, 3, 1, 2).contiguous()
        ret = ret.clamp_(0, 1)
        return ret


class LTEArch(BaseSRArch):
    ARCH_NAME = 'lte'
    FAMILY = 'implicit-arbitrary-scale'

    # keys that indicate an encoder variant this stage cannot build yet
    _UNSUPPORTED_ENCODER_PATTERNS = (
        'encoder.body.0.body.CA.',  # RCAN encoder (channel attention)
        'encoder.relative_position',  # SwinIR encoder
        'encoder.attn.',  # SwinIR encoder (alt layout)
    )

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = ('coef.weight', 'freq.weight', 'phase.weight', 'imnet.layers.0.weight')
        if not all(req in keys for req in required):
            return 0.0
        has_edsr = 'encoder.head.0.weight' in keys and 'encoder.body.0.body.0.weight' in keys
        has_rdn = 'encoder.SFENet1.weight' in keys and 'encoder.GFF.0.weight' in keys
        if not (has_edsr or has_rdn):
            return 0.0
        if any(any(k.startswith(p) for k in keys) for p in cls._UNSUPPORTED_ENCODER_PATTERNS):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        keys = set(state_dict.keys())

        linear_indices = sorted(
            int(m.group(1))
            for m in (re.match(r'^imnet\.layers\.(\d+)\.weight$', k) for k in keys) if m
        )
        if not linear_indices or linear_indices != list(range(0, 2 * len(linear_indices), 2)):
            raise ValueError(f'unexpected imnet MLP layer layout: {linear_indices[:6]}...')

        in_dim = int(state_dict['imnet.layers.0.weight'].shape[1])
        out_dim = int(state_dict[f'imnet.layers.{linear_indices[-1]}.weight'].shape[0])
        hidden_list = [int(state_dict[f'imnet.layers.{i}.weight'].shape[0]) for i in linear_indices[:-1]]

        hidden_dim = overrides.pop('hidden_dim', int(state_dict['coef.weight'].shape[0]))
        if in_dim != hidden_dim:
            raise ValueError(
                f'imnet input width {in_dim} != inferred hidden_dim {hidden_dim} '
                f'(LTE imnet always takes exactly hidden_dim Fourier features)')
        if int(state_dict['phase.weight'].shape[0]) != hidden_dim // 2:
            raise ValueError(
                f'phase.weight maps to {int(state_dict["phase.weight"].shape[0])} channels, '
                f'expected hidden_dim // 2 = {hidden_dim // 2}')

        if 'encoder.head.0.weight' in keys:
            num_feat = int(state_dict['encoder.head.0.weight'].shape[0])
            num_block = len({
                m.group(1)
                for m in (re.match(r'^encoder\.body\.(\d+)\.body\.0\.weight$', k) for k in keys) if m
            })
            res_scale = overrides.pop('res_scale', None)
            if res_scale is None:
                res_scale = 0.1 if num_feat == 256 else 1.0
            encoder = _EDSREncoder(
                num_in_ch=int(state_dict['encoder.head.0.weight'].shape[1]),
                num_feat=num_feat,
                num_block=num_block,
                res_scale=res_scale,
                rgb_range=1.0,
            )
        elif 'encoder.SFENet1.weight' in keys:
            G0 = int(state_dict['encoder.SFENet1.weight'].shape[0])
            D = len({
                m.group(1)
                for m in (re.match(r'^encoder\.RDBs\.(\d+)\.convs\.0\.conv\.0\.weight$', k) for k in keys) if m
            })
            C = len({
                m.group(1)
                for m in (re.match(r'^encoder\.RDBs\.0\.convs\.(\d+)\.conv\.0\.weight$', k) for k in keys) if m
            })
            G = int(state_dict['encoder.RDBs.0.convs.0.conv.0.weight'].shape[0])
            encoder = _RDNEncoder(
                num_in_ch=int(state_dict['encoder.SFENet1.weight'].shape[1]),
                G0=G0, D=D, C=C, G=G,
            )
        else:  # pragma: no cover - detect() guarantees one of the two branches
            raise ValueError('no supported LTE encoder found in checkpoint')

        cfg = dict(
            encoder=encoder,
            imnet_in_dim=hidden_dim,
            hidden_list=hidden_list,
            imnet_out_dim=out_dim,
            hidden_dim=hidden_dim,
            scale=overrides.pop('scale', 4),
        )
        cfg.update(overrides)

        model = LTE(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(LTEArch)
