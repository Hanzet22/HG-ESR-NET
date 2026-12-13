"""
LIIF (Local Implicit Image Function), self-contained.

Transcribed from the official yinboc/liif implementation (BSD-3-Clause,
Copyright (c) 2020, Yinbo Chen):
https://github.com/yinboc/liif (models/liif.py, models/edsr.py, models/rdn.py,
models/mlp.py, utils.py)
- Yinbo Chen, Sifei Liu, Shalini De Mello.
  "Learning Continuous Image Representation with Local Implicit Image
  Function." CVPR 2021.

Module attribute names are kept identical to the official implementation
(encoder.sub_mean / encoder.add_mean / encoder.head / encoder.body,
imnet.layers, ...) so the official released checkpoints (edsr-baseline-liif,
edsr-liif, rdn-liif) and community checkpoints trained with the same codebase
load with strict key matching.

What this arch IS: an arbitrary-scale (continuous magnification) model. The
network encodes the LR image into a feature field and an MLP predicts the RGB
value at any continuous coordinate, so one checkpoint can upscale by any
factor - x2, x3, x4, x1.5, anything.

Inference semantics faithfully copied from the official code:
- The official configs normalize inputs with data_norm {sub: [0.5], div:
  [0.5]} OUTSIDE the model, i.e. the network itself operates in [-1, 1].
  This wrapper keeps the archs2/ convention ([0, 1] in, [0, 1] out) by doing
  that conversion inside forward() - numerically identical to running the
  official model on (x - 0.5) / 0.5 and rescaling its output by 0.5 + 0.5.
- The official EDSR encoder forward does NOT apply sub_mean/add_mean (those
  lines are commented out in the official code) - they exist in the
  state_dict but are skipped. This transcription keeps exactly that
  behaviour so the weights load strictly and inference matches.
- edsr (r32f256) uses res_scale=0.1, edsr-baseline (r16f64) uses 1.0. This is
  NOT recoverable from the state_dict (it is a forward-time constant), so the
  official defaults are applied by feature width and can be overridden with
  res_scale=... in build overrides.
- Queries are processed in chunks (official test.py uses eval_bsize=30000)
  to bound memory; chunking is per-point so results are identical.
- local_ensemble=True / feat_unfold=True / cell_decode=True are the official
  defaults. feat_unfold and cell_decode ARE recoverable from the imnet input
  width; local_ensemble is not (it changes no parameter shapes), so it
  defaults to True (every official release) and can be overridden.

Encoders covered in this stage: EDSR (baseline r16f64 and r32f256) and RDN
(A/B presets, sizes inferred). RCAN- and SwinIR-encoder LIIF checkpoints are
recognized-and-rejected with a clear message for now (planned follow-up
stage); detect() refuses them so they are not silently mis-built.
"""

import math
import re

import torch
from torch import nn as nn
from torch.nn import functional as F_torch

from .base import BaseSRArch
from .edsr_arch import MeanShift, ResBlock, default_conv
from .registry import ARCH2_REGISTRY


def make_coord(shape, flatten=True, device=None):
    """Make coordinates at grid centers - verbatim semantics of the official
    liif/utils.py make_coord (coordinate axis 0 = height, axis 1 = width)."""
    coord_seqs = []
    for i, n in enumerate(shape):
        v0, v1 = -1, 1
        r = (v1 - v0) / (2 * n)
        seq = v0 + r + (2 * r) * torch.arange(n, device=device).float()
        coord_seqs.append(seq)
    ret = torch.stack(torch.meshgrid(*coord_seqs, indexing='ij'), dim=-1)
    if flatten:
        ret = ret.view(-1, ret.shape[-1])
    return ret


class _EDSREncoder(nn.Module):
    """Official liif EDSR with no_upsampling=True: head + body only, and the
    mean-shift layers exist but are intentionally NOT applied in forward
    (exactly as in the official code)."""

    def __init__(self, num_in_ch=3, num_feat=64, num_block=16, res_scale=1.0, rgb_range=1.0):
        super().__init__()
        self.out_dim = num_feat
        self.res_scale = res_scale

        self.sub_mean = MeanShift(rgb_range)
        self.add_mean = MeanShift(rgb_range, sign=1)
        self.head = nn.Sequential(default_conv(num_in_ch, num_feat, 3))
        m_body = [ResBlock(default_conv, num_feat, 3, act=nn.ReLU(True), res_scale=res_scale)
                  for _ in range(num_block)]
        m_body.append(default_conv(num_feat, num_feat, 3))
        self.body = nn.Sequential(*m_body)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        res += x
        return res


class _RDBConv(nn.Module):
    def __init__(self, in_channels, grow_rate, k_size=3):
        super().__init__()
        self.conv = nn.Sequential(*[
            nn.Conv2d(in_channels, grow_rate, k_size, padding=(k_size - 1) // 2, stride=1),
            nn.ReLU()
        ])

    def forward(self, x):
        out = self.conv(x)
        return torch.cat((x, out), 1)


class _RDB(nn.Module):
    def __init__(self, grow_rate0, grow_rate, n_conv_layers, k_size=3):
        super().__init__()
        convs = []
        for c in range(n_conv_layers):
            convs.append(_RDBConv(grow_rate0 + c * grow_rate, grow_rate))
        self.convs = nn.Sequential(*convs)
        self.LFF = nn.Conv2d(grow_rate0 + n_conv_layers * grow_rate, grow_rate0, 1, padding=0, stride=1)

    def forward(self, x):
        return self.LFF(self.convs(x)) + x


class _RDNEncoder(nn.Module):
    """Official liif RDN with no_upsampling=True (no mean shift, no UPNet)."""

    def __init__(self, num_in_ch=3, G0=64, D=16, C=8, G=64, k_size=3):
        super().__init__()
        self.out_dim = G0
        self.D = D

        self.SFENet1 = nn.Conv2d(num_in_ch, G0, k_size, padding=(k_size - 1) // 2, stride=1)
        self.SFENet2 = nn.Conv2d(G0, G0, k_size, padding=(k_size - 1) // 2, stride=1)
        self.RDBs = nn.ModuleList([_RDB(G0, G, C) for _ in range(D)])
        self.GFF = nn.Sequential(*[
            nn.Conv2d(D * G0, G0, 1, padding=0, stride=1),
            nn.Conv2d(G0, G0, k_size, padding=(k_size - 1) // 2, stride=1),
        ])

    def forward(self, x):
        f__1 = self.SFENet1(x)
        x = self.SFENet2(f__1)
        rdb_outs = []
        for i in range(self.D):
            x = self.RDBs[i](x)
            rdb_outs.append(x)
        x = self.GFF(torch.cat(rdb_outs, 1))
        x += f__1
        return x


class _MLP(nn.Module):
    """Official liif MLP: attribute named `layers` so checkpoints match."""

    def __init__(self, in_dim, out_dim, hidden_list):
        super().__init__()
        layers = []
        lastv = in_dim
        for hidden in hidden_list:
            layers.append(nn.Linear(lastv, hidden))
            layers.append(nn.ReLU())
            lastv = hidden
        layers.append(nn.Linear(lastv, out_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        shape = x.shape[:-1]
        x = self.layers(x.view(-1, x.shape[-1]))
        return x.view(*shape, -1)


class LIIF(nn.Module):
    """Official LIIF with an archs2-style forward: forward(x) upscales by
    self.scale (or a per-call out_scale, floats included). gen_feat /
    query_rgb keep the official signatures for arbitrary-coordinate queries.

    `imnet_in_dim` is the encoder feature width BEFORE the feat_unfold/coord/
    cell extensions are appended (the constructor applies them itself, exactly
    like the official LIIF.__init__)."""

    DEFAULT_QUERY_CHUNK = 30000

    def __init__(self, encoder, imnet_in_dim, hidden_list=(256, 256, 256, 256), imnet_out_dim=3,
                 local_ensemble=True, feat_unfold=True, cell_decode=True, scale=4):
        super().__init__()
        self.local_ensemble = local_ensemble
        self.feat_unfold = feat_unfold
        self.cell_decode = cell_decode
        self.scale = scale

        self.encoder = encoder

        imnet_in = imnet_in_dim
        if self.feat_unfold:
            imnet_in *= 9
        imnet_in += 2  # attach coord
        if self.cell_decode:
            imnet_in += 2
        self.imnet = _MLP(imnet_in, imnet_out_dim, list(hidden_list))

    def gen_feat(self, inp):
        self.feat = self.encoder(inp)
        self.feat_coord = make_coord(self.feat.shape[-2:], flatten=False, device=inp.device) \
            .permute(2, 0, 1) \
            .unsqueeze(0).expand(self.feat.shape[0], 2, *self.feat.shape[-2:])

    def query_rgb(self, coord, cell=None):
        feat = self.feat

        if self.feat_unfold:
            feat = F_torch.unfold(feat, 3, padding=1).view(
                feat.shape[0], feat.shape[1] * 9, feat.shape[2], feat.shape[3])

        if self.local_ensemble:
            vx_lst = [-1, 1]
            vy_lst = [-1, 1]
            eps_shift = 1e-6
        else:
            vx_lst, vy_lst, eps_shift = [0], [0], 0

        # field radius (global: [-1, 1])
        rx = 2 / feat.shape[-2] / 2
        ry = 2 / feat.shape[-1] / 2

        feat_coord = self.feat_coord

        preds = []
        areas = []
        for vx in vx_lst:
            for vy in vy_lst:
                coord_ = coord.clone()
                coord_[:, :, 0] += vx * rx + eps_shift
                coord_[:, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)
                q_feat = F_torch.grid_sample(
                    feat, coord_.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False)[:, :, 0, :] \
                    .permute(0, 2, 1)
                q_coord = F_torch.grid_sample(
                    feat_coord, coord_.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False)[:, :, 0, :] \
                    .permute(0, 2, 1)
                rel_coord = coord - q_coord
                rel_coord[:, :, 0] *= feat.shape[-2]
                rel_coord[:, :, 1] *= feat.shape[-1]
                inp = torch.cat([q_feat, rel_coord], dim=-1)

                if self.cell_decode:
                    rel_cell = cell.clone()
                    rel_cell[:, :, 0] *= feat.shape[-2]
                    rel_cell[:, :, 1] *= feat.shape[-1]
                    inp = torch.cat([inp, rel_cell], dim=-1)

                bs, q = coord.shape[:2]
                pred = self.imnet(inp.view(bs * q, -1)).view(bs, q, -1)
                preds.append(pred)

                area = torch.abs(rel_coord[:, :, 0] * rel_coord[:, :, 1])
                areas.append(area + 1e-9)

        tot_area = torch.stack(areas).sum(dim=0)
        if self.local_ensemble:
            t = areas[0]; areas[0] = areas[3]; areas[3] = t
            t = areas[1]; areas[1] = areas[2]; areas[2] = t
        ret = 0
        for pred, area in zip(preds, areas):
            ret = ret + pred * (area / tot_area).unsqueeze(-1)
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


class LIIFArch(BaseSRArch):
    ARCH_NAME = 'liif'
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
        if 'imnet.layers.0.weight' not in keys:
            return 0.0
        # LTE shares the encoder + imnet layout but adds its texture estimator
        if any(k in keys for k in ('coef.weight', 'freq.weight', 'phase.weight')):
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

        if 'encoder.head.0.weight' in keys:
            num_feat = int(state_dict['encoder.head.0.weight'].shape[0])
            num_block = len({
                m.group(1)
                for m in (re.match(r'^encoder\.body\.(\d+)\.body\.0\.weight$', k) for k in keys) if m
            })
            res_scale = overrides.pop('res_scale', None)
            if res_scale is None:
                # official mapping: edsr-baseline r16f64 -> 1.0, edsr r32f256 -> 0.1
                res_scale = 0.1 if num_feat == 256 else 1.0
            encoder = _EDSREncoder(
                num_in_ch=int(state_dict['encoder.head.0.weight'].shape[1]),
                num_feat=num_feat,
                num_block=num_block,
                res_scale=res_scale,
                rgb_range=1.0,
            )
            feat_dim = num_feat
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
            feat_dim = G0
        else:  # pragma: no cover - detect() guarantees one of the two branches
            raise ValueError('no supported LIIF encoder found in checkpoint')

        # feat_unfold / cell_decode are recoverable from the imnet input width
        combos = []
        for unfold in (True, False):
            for cell in (True, False):
                combos.append(((9 if unfold else 1) * feat_dim + 2 + (2 if cell else 0), unfold, cell))
        matching = [c for c in combos if c[0] == in_dim]
        if not matching:
            raise ValueError(
                f'imnet input width {in_dim} does not match any LIIF composition for feat_dim={feat_dim} '
                f'(expected one of {sorted(c[0] for c in combos)})')
        _, feat_unfold, cell_decode = matching[0]

        local_ensemble = overrides.pop('local_ensemble', True)

        cfg = dict(
            encoder=encoder,
            imnet_in_dim=feat_dim,
            hidden_list=hidden_list,
            imnet_out_dim=out_dim,
            local_ensemble=local_ensemble,
            feat_unfold=feat_unfold,
            cell_decode=cell_decode,
            scale=overrides.pop('scale', 4),
        )
        cfg.update(overrides)

        model = LIIF(**cfg)
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(LIIFArch)
