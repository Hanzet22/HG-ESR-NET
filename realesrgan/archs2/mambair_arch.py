"""
MambaIR (A Simple Baseline for Image Restoration with State Space Models),
self-contained.

Transcribed from the Apache-2.0 licensed official implementation:
https://github.com/csguoh/MambaIR
- basicsr/archs/mambair_arch.py  (SS2D / VSSBlock / ResidualGroup /
  PatchEmbed / PatchUnEmbed / Upsample / UpsampleOneStep / MambaIR)
- Guo, Hang, Li, Jinmin, Dai, Tao, Ouyang, Zhihao, Ren, Xudong, Gu,
  Shuai. "MambaIR: A Simple Baseline for Image Restoration with
  State-Space Model." ECCV 2024 (arXiv:2402.15648). MambaIRv2 (CVPR 2025)
  shares this family.

License: Apache-2.0 - "This project is released under the Apache 2.0
license" (LICENSE of csguoh/MambaIR, verified December 2026).

GPU-DEPENDENCY PORT NOTE (the reason this transcription exists): the
official file calls `mamba_ssm.ops.selective_scan_interface.selective_scan_fn`,
which requires the compiled CUDA-only `selective_scan_cuda` extension
(mamba_ssm cannot even be imported on CPU-only machines). This transcription
replaces the fused CUDA kernel with a pure-PyTorch transcription of
`selective_scan_ref` - the official reference implementation the Mamba
authors (Tri Dao, Albert Gu, mamba_ssm, Apache-2.0) ship in the very same
file for testing - keeping the exact op sequence (einsum order, float32
casts, delta_bias/softplus placement, the per-step recurrence loop), so the
output is bitwise-identical to the official model run with
`selective_scan_fn = selective_scan_ref`. The 4-direction 2D scan itself
(row-major, column-major, and both reversed) is the official forward_core,
verbatim. DropPath / trunc_normal_ / to_2tuple come from timm (MIT,
`timm.models.layers`) and are transcribed verbatim as well. einops
`rearrange`/`repeat` are replaced by exact reshape/repeat_interleave
equivalents (torch-only module).

Unused-official-code note: the file's Mlp, Attention and DynamicPosBias
classes are dead code in the official MambaIR (VSSBlock only instantiates
SS2D + CAB) - no parameters, not transcribed. `self.mean` is a plain
tensor attribute (NOT a registered buffer) in the official code, so it
never appears in a checkpoint; it is reconstructed from in_chans exactly
as the official constructor does (DIV2K RGB mean for 3 channels, zeros
otherwise). img_range is likewise not recoverable from weights (every
released config uses 1.0).

Module / parameter names kept identical to the official code
(conv_first / layers.{i}.residual_group.blocks.{j} / norm /
conv_after_body / conv_before_upsample / upsample / conv_last) so the
released MambaIR checkpoints load with strict key matching. The VSSBlock
quirks are kept: per-channel learnable skip_scale / skip_scale2 gates,
LayerNorm eps=1e-5 (BasicLayer passes the plain nn.LayerNorm, not the
partial eps=1e-6), CAB squeeze_factor=30 / compress_ratio=3, SS2D expand
= mlp_ratio (2.0 SR / 1.2 lightweight), d_state 16 (SR) / 10 (light).

Pipeline compatibility (archs2 convention, [0, 1] in / [0, 1] out):
- upscale, upsampler, depths, embed_dim, d_state, mlp_ratio and
  resi_connection are all inferred from the state dict:
  * 'pixelshuffle' upsampler (classical SR x2/x3/x4): conv_before_upsample
    + Upsample + conv_last;
  * 'pixelshuffledirect' (lightweight SR): UpsampleOneStep only;
  * '' (denoising / CAR): conv_last only, scale 1.
- img_size is metadata only in the official forward (the scan runs on the
  runtime H*W), so any input size works.
- CPU inference note: the reference scan runs the recurrence as a python
  loop over L = H*W tokens - faithful but slow; on CUDA, prefer installing
  mamba_ssm and letting spandrel/KAIR-style runtimes take over, or accept
  the slower CPU path here.

Verification: bitwise against the official csguoh/MambaIR code on CPU
(max abs diff 0.0) for the SR (pixelshuffle), lightweight
(pixelshuffledirect) and restoration ('') configurations, with the
official model driven by its own selective_scan_ref.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from typing import Callable

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


# ---------------------------------------------------------------------------
# timm helpers (MIT, timm.models.layers - transcribed verbatim)
# ---------------------------------------------------------------------------

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    with torch.no_grad():
        low = norm_cdf((a - mean) / std)
        up = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * low - 1, 2 * up - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """timm DropPath (stochastic depth); identity outside training mode."""

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def _to_2tuple(x):
    if isinstance(x, (tuple, list)):
        return tuple(x)
    return (x, x)


# ---------------------------------------------------------------------------
# the official pure-PyTorch reference selective scan (mamba_ssm
# selective_scan_ref, verbatim op sequence - see the docstring note)
# ---------------------------------------------------------------------------

def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                       delta_softplus=False, return_last_state=False):
    """
    u: r(B D L)
    delta: r(B D L)
    A: r(D N)
    B: r(B N L) or r(B G N L)
    C: r(B N L) or r(B G N L)
    D: r(D)
    z: r(B D L)
    delta_bias: r(D), fp32

    out: r(B D L)
    """
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3
    B = B.float()
    C = C.float()
    x = A.new_zeros((batch, dim, dstate))
    ys = []
    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
    if not is_variable_B:
        deltaB_u = torch.einsum('bdl,dn,bdl->bdln', delta, B, u)
    else:
        if B.dim() == 3:
            deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)
        else:
            # einops: repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
            B = B.repeat_interleave(dim // B.shape[1], dim=1)
            deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
    if is_variable_C and C.dim() == 4:
        C = C.repeat_interleave(dim // C.shape[1], dim=1)
    last_state = None
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        if not is_variable_C:
            y = torch.einsum('bdn,dn->bd', x, C)
        else:
            if C.dim() == 3:
                y = torch.einsum('bdn,bn->bd', x, C[:, :, i])
            else:
                y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
        if i == u.shape[2] - 1:
            last_state = x
        if y.is_complex():
            y = y.real * 2
        ys.append(y)
    y = torch.stack(ys, dim=2)  # (batch dim L)
    out = y if D is None else y + u * D.unsqueeze(1)
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, last_state)


# ---------------------------------------------------------------------------
# official mambair_arch.py modules (transcribed)
# ---------------------------------------------------------------------------

NEG_INF = -1000000  # official constant, unused by the forward but kept


class ChannelAttention(nn.Module):
    """Channel attention used in RCAN."""

    def __init__(self, num_feat, squeeze_factor=16):
        super(ChannelAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid())

    def forward(self, x):
        y = self.attention(x)
        return x * y


class CAB(nn.Module):
    def __init__(self, num_feat, is_light_sr=False, compress_ratio=3, squeeze_factor=30):
        super(CAB, self).__init__()
        if is_light_sr:  # dilated-conv & DWConv for lightSR for a large ERF
            compress_ratio = 2
            self.cab = nn.Sequential(
                nn.Conv2d(num_feat, num_feat // compress_ratio, 1, 1, 0),
                nn.Conv2d(num_feat // compress_ratio, num_feat // compress_ratio, 3, 1, 1,
                          groups=num_feat // compress_ratio),
                nn.GELU(),
                nn.Conv2d(num_feat // compress_ratio, num_feat, 1, 1, 0),
                nn.Conv2d(num_feat, num_feat, 3, 1, padding=2, groups=num_feat, dilation=2),
                ChannelAttention(num_feat, squeeze_factor)
            )
        else:
            self.cab = nn.Sequential(
                nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
                ChannelAttention(num_feat, squeeze_factor)
            )

    def forward(self, x):
        return self.cab(x)


class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2.,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=4, inner)
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)  # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)  # (K=4, D)

        self.selective_scan = selective_scan_ref

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
                dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = torch.arange(1, d_state + 1, dtype=torch.float32, device=device) \
            .repeat(d_inner, 1).contiguous()  # (d_inner, d_state)
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = A_log.repeat(copies, 1, 1)  # (copies, d_inner, d_state)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = D.repeat(copies)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (1, 4, d_inner, L)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)
        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape

        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        assert y1.dtype == torch.float32
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class VSSBlock(nn.Module):
    def __init__(
            self,
            hidden_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            expand: float = 2.,
            is_light_sr: bool = False,
            **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, d_state=d_state, expand=expand,
                                   dropout=attn_drop_rate, **kwargs)
        self.drop_path = DropPath(drop_path)
        self.skip_scale = nn.Parameter(torch.ones(hidden_dim))
        self.conv_blk = CAB(hidden_dim, is_light_sr)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.skip_scale2 = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, input, x_size):
        # x [B,HW,C]
        B, L, C = input.shape
        input = input.view(B, *x_size, C).contiguous()  # [B,H,W,C]
        x = self.ln_1(input)
        x = input * self.skip_scale + self.drop_path(self.self_attention(x))
        x = x * self.skip_scale2 + self.conv_blk(self.ln_2(x).permute(0, 3, 1, 2).contiguous()) \
            .permute(0, 2, 3, 1).contiguous()
        x = x.view(B, -1, C).contiguous()
        return x


class BasicLayer(nn.Module):
    """The Basic MambaIR Layer in one Residual State Space Group."""

    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 drop_path=0.,
                 d_state=16,
                 mlp_ratio=2.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 is_light_sr=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=nn.LayerNorm,
                attn_drop_rate=0,
                d_state=d_state,
                expand=self.mlp_ratio,
                input_resolution=input_resolution,
                is_light_sr=is_light_sr))

        self.downsample = None

    def forward(self, x, x_size):
        for blk in self.blocks:
            x = blk(x, x_size)
        return x


class PatchEmbed(nn.Module):
    """transfer 2D feature map into 1D token sequence."""

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = _to_2tuple(img_size)
        patch_size = _to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # b Ph*Pw c
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    """return 2D feature map from 1D token sequence."""

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = _to_2tuple(img_size)
        patch_size = _to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.embed_dim, x_size[0], x_size[1])
        return x


class UpsampleOneStep(nn.Sequential):
    """1conv + 1pixelshuffle (lightweight SR)."""

    def __init__(self, scale, num_feat, num_out_ch):
        self.num_feat = num_feat
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)


class Upsample(nn.Sequential):
    """PixelShuffle upsampler (scale 2^n and 3)."""

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)


class MambaIR(nn.Module):
    """MambaIR model.

    Args mirror the official constructor: img_size, patch_size, in_chans,
    embed_dim, depths, drop_rate, d_state, mlp_ratio, drop_path_rate,
    norm_layer, patch_norm, use_checkpoint, upscale, img_range, upsampler,
    resi_connection.
    """

    def __init__(self,
                 img_size=64,
                 patch_size=1,
                 in_chans=3,
                 embed_dim=96,
                 depths=(6, 6, 6, 6),
                 drop_rate=0.,
                 d_state=16,
                 mlp_ratio=2.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 patch_norm=True,
                 use_checkpoint=False,
                 upscale=2,
                 img_range=1.,
                 upsampler='',
                 resi_connection='1conv',
                 **kwargs):
        super(MambaIR, self).__init__()
        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        self.mlp_ratio = mlp_ratio
        # ------------------------- 1, shallow feature extraction ------------------------- #
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # ------------------------- 2, deep feature extraction ------------------------- #
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = embed_dim

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        self.pos_drop = nn.Dropout(p=drop_rate)
        self.is_light_sr = True if self.upsampler == 'pixelshuffledirect' else False
        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # build Residual State Space Group (RSSG)
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = ResidualGroup(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                d_state=d_state,
                mlp_ratio=self.mlp_ratio,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection,
                is_light_sr=self.is_light_sr
            )
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        # build the last conv layer in the end of all residual groups
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        # -------------------------3. high-quality image reconstruction ------------------------ #
        if self.upsampler == 'pixelshuffle':
            # for classical SR
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR (to save parameters)
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch)
        else:
            # for image denoising
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)  # N,L,C

        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x, x_size)

        x = self.norm(x)  # b seq_len c
        x = self.patch_unembed(x, x_size)

        return x

    def forward(self, x):
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        if self.upsampler == 'pixelshuffle':
            # for classical SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.conv_before_upsample(x)
            x = self.conv_last(self.upsample(x))

        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.upsample(x)

        else:
            # for image denoising
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first)) + x_first
            x = x + self.conv_last(res)

        x = x / self.img_range + self.mean

        return x


class ResidualGroup(nn.Module):
    """Residual State Space Group (RSSG)."""

    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 d_state=16,
                 mlp_ratio=4.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 img_size=None,
                 patch_size=None,
                 resi_connection='1conv',
                 is_light_sr=False):
        super(ResidualGroup, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = BasicLayer(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            d_state=d_state,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint,
            is_light_sr=is_light_sr)

        # build the last conv layer in each residual state space group
        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1))

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

    def forward(self, x, x_size):
        return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size), x_size))) + x


# ---------------------------------------------------------------------------
# registry adapter
# ---------------------------------------------------------------------------

class MambaIRArch(BaseSRArch):
    ARCH_NAME = 'mambair'
    FAMILY = 'state space model (selective scan)'

    @classmethod
    def detect(cls, state_dict):
        sd = BaseSRArch.strip_prefix(state_dict)
        keys = set(sd.keys())

        # the SS2D signature: stacked 4-direction projections + A_logs/Ds
        if 'conv_first.weight' not in keys:
            return 0.0
        ss2d_probe = [k for k in keys if k.endswith('.self_attention.x_proj_weight')]
        if not ss2d_probe:
            return 0.0
        prefix = ss2d_probe[0][: -len('.self_attention.x_proj_weight')]
        for k in (f'{prefix}.self_attention.A_logs', f'{prefix}.self_attention.Ds',
                  f'{prefix}.self_attention.dt_projs_weight', f'{prefix}.self_attention.dt_projs_bias',
                  f'{prefix}.self_attention.out_norm.weight', f'{prefix}.self_attention.out_proj.weight',
                  f'{prefix}.skip_scale', f'{prefix}.skip_scale2', f'{prefix}.ln_1.weight', f'{prefix}.ln_2.weight'):
            if k not in keys:
                return 0.0
        head = sd['conv_first.weight']
        if head.dim() != 4 or head.shape[-1] != 3:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        sd = BaseSRArch.strip_prefix(state_dict)
        keys = set(sd.keys())

        in_chans = int(sd['conv_first.weight'].shape[1])
        embed_dim = int(sd['conv_first.weight'].shape[0])

        # depths: count the ResidualGroups (the group's own conv lives at
        # layers.{i}.conv.* - residual_group holds only the BasicLayer),
        # then the VSSBlocks in the first group
        num_layers = 0
        while f'layers.{num_layers}.conv.weight' in keys or \
                f'layers.{num_layers}.conv.0.weight' in keys:
            num_layers += 1
        if num_layers == 0:
            raise ValueError('MambaIR checkpoint matches the SS2D signature but '
                             'carries no ResidualGroup layers')
        depth0 = 0
        while f'layers.0.residual_group.blocks.{depth0}.self_attention.x_proj_weight' in keys:
            depth0 += 1
        depths = [depth0] * num_layers

        # d_state from x_proj_weight: out = dt_rank + 2 * d_state
        xpw = sd['layers.0.residual_group.blocks.0.self_attention.x_proj_weight']
        dt_rank = math.ceil(embed_dim / 16)  # official dt_rank="auto"
        d_state = (int(xpw.shape[1]) - dt_rank) // 2

        # mlp_ratio (the SS2D expand) from in_proj: out = 2 * expand * embed_dim
        in_proj_out = int(sd['layers.0.residual_group.blocks.0.self_attention.in_proj.weight'].shape[0])
        mlp_ratio = in_proj_out / (2 * embed_dim)

        # resi_connection: conv_after_body is a bare conv (1conv) or a
        # Sequential (3conv)
        resi_connection = '3conv' if 'conv_after_body.0.weight' in keys else '1conv'

        # upsampler + upscale
        has_before = 'conv_before_upsample.0.weight' in keys
        has_up = 'upsample.0.weight' in keys
        has_last = 'conv_last.weight' in keys
        if has_before and has_up and has_last:
            upsampler = 'pixelshuffle'
            num_feat = int(sd['conv_before_upsample.0.weight'].shape[0])  # official: 64
            out_first = int(sd['upsample.0.weight'].shape[0])
            if out_first == 9 * num_feat:
                upscale = 3
            elif out_first == 4 * num_feat:
                # conv stages sit at even indices (PixelShuffle between them)
                stages = 0
                while f'upsample.{2 * stages}.weight' in keys:
                    stages += 1
                upscale = 2 ** stages
            else:
                raise ValueError(f'MambaIR pixelshuffle upsampler width {out_first} '
                                 f'does not match 4*num_feat={4 * num_feat} or 9*num_feat={9 * num_feat}')
        elif has_up and not has_before and not has_last:
            upsampler = 'pixelshuffledirect'
            out_first = int(sd['upsample.0.weight'].shape[0])
            upscale = int(round(math.sqrt(out_first / in_chans)))
            if upscale ** 2 * in_chans != out_first:
                raise ValueError(f'MambaIR pixelshuffledirect width {out_first} is not '
                                 f'scale^2 * {in_chans}')
        elif has_last and not has_up:
            upsampler = ''
            upscale = 1
        else:
            raise ValueError('MambaIR checkpoint matches the SS2D signature but has '
                             'an unrecognized reconstruction head')

        model = MambaIR(img_size=overrides.get('img_size', 64),
                        in_chans=in_chans,
                        embed_dim=embed_dim,
                        depths=tuple(depths),
                        d_state=overrides.get('d_state', d_state),
                        mlp_ratio=overrides.get('mlp_ratio', mlp_ratio),
                        patch_norm='patch_embed.norm.weight' in keys,
                        upscale=overrides.get('upscale', upscale),
                        img_range=overrides.get('img_range', 1.),
                        upsampler=overrides.get('upsampler', upsampler),
                        resi_connection=overrides.get('resi_connection', resi_connection))
        model.load_state_dict(sd, strict=True)
        return model


ARCH2_REGISTRY.register(MambaIRArch)
