"""
MambaIRv2 (Attentive State Space Restoration, CVPR 2025), self-contained.

Transcribed from the Apache-2.0 licensed official implementation:
https://github.com/csguoh/MambaIR
- basicsr/archs/mambairv2_arch.py   (class MambaIRv2 - the classic SR /
  restoration base model, ConvFFN feed-forward)
- basicsr/archs/mambairv2light_arch.py (class MambaIRv2Light - the
  lightweight SR model, GatedMLP feed-forward)
- Guo, Hang, Guo, Yong, Zha, Yaohua, Zhang, Yulun, Li, Wenbo, Dai, Tao,
  Xia, Shu-Tao, Li, Yawei. "MambaIRv2: Attentive State Space Restoration."
  CVPR 2025 (arXiv:2411.15269).

License: Apache-2.0 - "This project is released under the Apache 2.0
license" (LICENSE of csguoh/MambaIR, verified December 2026; same repo /
LICENSE as the MambaIR v1 transcription in mambair_arch.py).

The official repo ships the two models as two near-identical files that
differ in exactly one block: AttentiveLayer.convffn1/2 instantiate
ConvFFN (MambaIRv2) or GatedMLP (MambaIRv2Light). This transcription
keeps a single shared AttentiveLayer with an `ffn=` selector and both
official top-level classes (MambaIRv2 / MambaIRv2Light), so each
variant's state dict keeps its official keys: ConvFFN ->
convffn{1,2}.dwconv.depthwise_conv.0.weight, GatedMLP ->
convffn{1,2}.sg.{norm,conv}.*. The RELEASED weights follow the official
test configs: lightSR x2/x3/x4 use MambaIRv2Light (GatedMLP, embed_dim=48,
depths 5x4, mlp_ratio=1.0, pixelshuffledirect), classic SR (Base/Small/
Large), Gaussian color denoising and JPEG CAR use MambaIRv2 (ConvFFN,
pixelshuffle / '' head).

GPU-DEPENDENCY PORT (inherited from the MambaIR v1 transcription): the
official file calls mamba_ssm's fused CUDA `selective_scan_fn` (not
importable on CPU-only machines). MambaIRv2 runs a single-scan (K=1)
selective scan, so the exact same pure-PyTorch transcription of the
authors' own `selective_scan_ref` reference (mambair_arch.py) is imported
and reused DRY - the K=1 einsum path of that port keeps the official op
sequence (einsum order, float32 casts, delta_bias/softplus placement,
per-step recurrence), and the v2 "Attentive State-space Equation" is the
official `Cs = Cs + prompt` add before the scan, verbatim. DropPath-free
WindowAttention (Swin-style relative position bias), index_reverse /
semantic_neighbor (the SGN semantic-guided unfold/fold), ConvFFN,
GatedMLP/Gate, PatchEmbed/UnEmbed and the Upsample/UpsampleOneStep heads
are transcribed verbatim. timm trunc_normal_/to_2tuple come from the
shared mambair transcription (MIT, timm.models.layers). einops `repeat`
is replaced by the exact repeat equivalent (torch-only module).

NON-DETERMINISM NOTE (official behavior, kept verbatim): ASSM routes
every token to one of num_tokens semantic embeddings with
F.gumbel_softmax(..., hard=True) which SAMPLES Gumbel noise each forward -
the SGN sort order and the prompts therefore differ between unseeded
runs. This is the official inference semantics: the authors' own test
configs run under `manual_seed: 10`. Everything except the routing
sampling is deterministic; seed the RNG for reproducible outputs.

Unused-official-code note: GatedMLP's `drop` module is nn.Dropout(0.) and
WindowAttention's qkv_bias flag only gates the wqkv linear outside the
attention itself; both are kept exactly as declared. `self.softmax`,
`self.lrelu`, `self.sigmoid` are parameter-less dead modules in the
official AttentiveLayer - kept for attribute fidelity (they contribute no
state_dict entries). `self.mean` is a plain tensor attribute (NOT a
registered buffer) reconstructed from in_chans exactly as the official
constructor does (DIV2K RGB mean for 3 channels, zeros otherwise);
img_range is not recoverable from weights (every released config uses
1.0); img_size/patch_size are metadata only (the scan runs on the runtime
H*W after the official reflection-flip padding to a window_size multiple).

Module / parameter names kept identical to the official code (conv_first /
layers.{i}.residual_group.layers.{j}.{norm1..4,wqkv,win_mhsa,assm,
convffn1,convffn2,embeddingA,scale1,scale2} / norm / conv_after_body /
conv_before_upsample / upsample / conv_last) so the released MambaIRv2
checkpoints load with strict key matching.

Pipeline compatibility (archs2 convention, [0, 1] in / [0, 1] out):
- upscale, upsampler, depths, embed_dim, d_state, mlp_ratio,
  num_heads (per stage), window_size, inner_rank, num_tokens,
  qkv_bias, convffn_kernel_size, resi_connection are all inferred from
  the state dict:
  * 'pixelshuffle' upsampler (classical SR x2/x3/x4): conv_before_upsample
    + Upsample + conv_last;
  * 'pixelshuffledirect' (lightweight SR): UpsampleOneStep only;
  * 'nearest+conv' (real-world SR x4): conv_up1/conv_up2/conv_hr chain;
  * '' (denoising / JPEG CAR): conv_last only, scale 1.
- The base-vs-light variant is read off the convffn keys and the matching
  official class is constructed.

Verification: bitwise against the official csguoh/MambaIR code on CPU
(max abs diff 0.0) for both variants (MambaIRv2 ConvFFN, MambaIRv2Light
GatedMLP), across the pixelshuffle x2/x4, pixelshuffledirect, '' and
nearest+conv heads, with the official model driven by the shared
selective_scan_ref transcription (the fused CUDA kernel is not importable
on CPU).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .mambair_arch import _to_2tuple, selective_scan_ref, trunc_normal_
from .registry import ARCH2_REGISTRY


def index_reverse(index):
    index_r = torch.zeros_like(index)
    ind = torch.arange(0, index.shape[-1]).to(index.device)
    for i in range(index.shape[0]):
        index_r[i, index[i, :]] = ind
    return index_r


def semantic_neighbor(x, index):
    dim = index.dim()
    assert x.shape[:dim] == index.shape, "x ({:}) and index ({:}) shape incompatible".format(x.shape, index.shape)

    for _ in range(x.dim() - index.dim()):
        index = index.unsqueeze(-1)
    index = index.expand(x.shape)

    shuffled_x = torch.gather(x, dim=dim - 1, index=index)
    return shuffled_x


class dwconv(nn.Module):
    def __init__(self, hidden_features, kernel_size=5):
        super(dwconv, self).__init__()
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_features, hidden_features, kernel_size=kernel_size, stride=1,
                      padding=(kernel_size - 1) // 2, dilation=1,
                      groups=hidden_features), nn.GELU())
        self.hidden_features = hidden_features

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, x_size[0], x_size[1]).contiguous()  # b Ph*Pw c
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x


class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, kernel_size=5, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.dwconv = dwconv(hidden_features=hidden_features, kernel_size=kernel_size)
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x, x_size):
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.dwconv(x, x_size)
        x = self.fc2(x)
        return x


class Gate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=2, groups=dim)  # DW Conv

    def forward(self, x, H, W):
        x1, x2 = x.chunk(2, dim=-1)
        B, N, C = x.shape
        x2 = self.conv(self.norm(x2).transpose(1, 2).contiguous().view(B, C // 2, H, W)).flatten(2) \
            .transpose(-1, -2).contiguous()

        return x1 * x2


class GatedMLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.sg = Gate(hidden_features // 2)
        self.fc2 = nn.Linear(hidden_features // 2, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, x_size):
        """
        Input: x: (B, H*W, C), H, W
        Output: x: (B, H*W, C)
        """
        H, W = x_size
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)

        x = self.sg(x, H, W)
        x = self.drop(x)

        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (b, h, w, c)
        window_size (int): window size

    Returns:
        windows: (num_windows*b, window_size, window_size, c)
    """
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)
    return windows


def window_reverse(windows, window_size, h, w):
    """
    Args:
        windows: (num_windows*b, window_size, window_size, c)
        window_size (int): Window size
        h (int): Height of image
        w (int): Width of image

    Returns:
        x: (b, h, w, c)
    """
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


class WindowAttention(nn.Module):
    r"""
    Shifted Window-based Multi-head Self-Attention

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        self.qkv_bias = qkv_bias
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        self.proj = nn.Linear(dim, dim)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv, rpi, mask=None):
        r"""
        Args:
            qkv: Input query, key, and value tokens with shape of (num_windows*b, n, c*3)
            rpi: Relative position index
            mask (0/-inf):  Mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        b_, n, c3 = qkv.shape
        c = c3 // 3
        qkv = qkv.reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[rpi.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}, qkv_bias={self.qkv_bias}'


class ASSM(nn.Module):
    def __init__(self, dim, d_state, input_resolution, num_tokens=64, inner_rank=128, mlp_ratio=2.):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_tokens = num_tokens
        self.inner_rank = inner_rank

        # Mamba params
        self.expand = mlp_ratio
        hidden = int(self.dim * self.expand)
        self.d_state = d_state
        self.selectiveScan = Selective_Scan(d_model=hidden, d_state=self.d_state, expand=1)
        self.out_norm = nn.LayerNorm(hidden)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(hidden, dim, bias=True)

        self.in_proj = nn.Sequential(
            nn.Conv2d(self.dim, hidden, 1, 1, 0),
        )

        self.CPE = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden),
        )

        self.embeddingB = nn.Embedding(self.num_tokens, self.inner_rank)  # [64,32] [32, 48] = [64,48]
        self.embeddingB.weight.data.uniform_(-1 / self.num_tokens, 1 / self.num_tokens)

        self.route = nn.Sequential(
            nn.Linear(self.dim, self.dim // 3),
            nn.GELU(),
            nn.Linear(self.dim // 3, self.num_tokens),
            nn.LogSoftmax(dim=-1)
        )

    def forward(self, x, x_size, token):
        B, n, C = x.shape
        H, W = x_size

        full_embedding = self.embeddingB.weight @ token.weight  # [128, C]

        pred_route = self.route(x)  # [B, HW, num_token]
        cls_policy = F.gumbel_softmax(pred_route, hard=True, dim=-1)  # [B, HW, num_token]

        prompt = torch.matmul(cls_policy, full_embedding).view(B, n, self.d_state)

        detached_index = torch.argmax(cls_policy.detach(), dim=-1, keepdim=False).view(B, n)  # [B, HW]
        x_sort_values, x_sort_indices = torch.sort(detached_index, dim=-1, stable=False)
        x_sort_indices_reverse = index_reverse(x_sort_indices)

        x = x.permute(0, 2, 1).reshape(B, C, H, W).contiguous()
        x = self.in_proj(x)
        x = x * torch.sigmoid(self.CPE(x))
        cc = x.shape[1]
        x = x.view(B, cc, -1).contiguous().permute(0, 2, 1)  # b,n,c

        semantic_x = semantic_neighbor(x, x_sort_indices)  # SGN-unfold
        y = self.selectiveScan(semantic_x, prompt)
        y = self.out_proj(self.out_norm(y))
        x = semantic_neighbor(y, x_sort_indices_reverse)  # SGN-fold

        return x


class Selective_Scan(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            expand=2.,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=4, inner)
        del self.dt_projs
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=1, merge=True)  # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=1, merge=True)  # (K=4, D, N)
        self.selective_scan = selective_scan_ref

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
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
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        # einops: repeat(torch.arange(...), "n -> d n", d=d_inner)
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

    def forward_core(self, x: torch.Tensor, prompt):
        B, L, C = x.shape
        K = 1  # mambairV2 needs noly 1 scan
        xs = x.permute(0, 2, 1).view(B, 1, C, L).contiguous()  # B, 1, C ,L

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)
        #  our ASE here ---
        Cs = Cs.float().view(B, K, -1, L) + prompt  # (b, k, d_state, l)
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

        return out_y[:, 0]

    def forward(self, x: torch.Tensor, prompt, **kwargs):
        b, l, c = prompt.shape
        prompt = prompt.permute(0, 2, 1).contiguous().view(b, 1, c, l)
        y = self.forward_core(x, prompt)  # [B, L, C]
        y = y.permute(0, 2, 1).contiguous()
        return y


class AttentiveLayer(nn.Module):
    """One attentive block: Window-MHSA part + Attentive State Space part.

    `ffn` selects the feed-forward block the official repo ships as two
    separate files: 'convffn' = basicsr/archs/mambairv2_arch.py
    (class MambaIRv2), 'gatedmlp' = basicsr/archs/mambairv2light_arch.py
    (class MambaIRv2Light). Both build exactly the official state dict of
    their file.
    """

    def __init__(self,
                 dim,
                 d_state,
                 input_resolution,
                 num_heads,
                 window_size,
                 shift_size,
                 inner_rank,
                 num_tokens,
                 convffn_kernel_size,
                 mlp_ratio,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 is_last=False,
                 ffn='convffn',
                 ):
        super().__init__()

        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.convffn_kernel_size = convffn_kernel_size
        self.num_tokens = num_tokens
        self.softmax = nn.Softmax(dim=-1)
        self.lrelu = nn.LeakyReLU()
        self.sigmoid = nn.Sigmoid()
        self.is_last = is_last
        self.inner_rank = inner_rank

        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        self.norm4 = norm_layer(dim)

        layer_scale = 1e-4
        self.scale1 = nn.Parameter(layer_scale * torch.ones(dim), requires_grad=True)
        self.scale2 = nn.Parameter(layer_scale * torch.ones(dim), requires_grad=True)

        self.wqkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)

        self.win_mhsa = WindowAttention(
            self.dim,
            window_size=_to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
        )

        self.assm = ASSM(
            self.dim,
            d_state,
            input_resolution=input_resolution,
            num_tokens=num_tokens,
            inner_rank=inner_rank,
            mlp_ratio=mlp_ratio
        )

        mlp_hidden_dim = int(dim * self.mlp_ratio)
        if ffn == 'convffn':
            # official mambairv2_arch.py (class MambaIRv2)
            self.convffn1 = ConvFFN(in_features=dim, hidden_features=mlp_hidden_dim,
                                    kernel_size=convffn_kernel_size, )
            self.convffn2 = ConvFFN(in_features=dim, hidden_features=mlp_hidden_dim,
                                    kernel_size=convffn_kernel_size, )
        elif ffn == 'gatedmlp':
            # official mambairv2light_arch.py (class MambaIRv2Light)
            self.convffn1 = GatedMLP(in_features=dim, hidden_features=mlp_hidden_dim, out_features=dim)
            self.convffn2 = GatedMLP(in_features=dim, hidden_features=mlp_hidden_dim, out_features=dim)
        else:
            raise ValueError(f'unknown MambaIRv2 ffn variant: {ffn!r}')

        self.embeddingA = nn.Embedding(self.inner_rank, d_state)
        self.embeddingA.weight.data.uniform_(-1 / self.inner_rank, 1 / self.inner_rank)

    def forward(self, x, x_size, params):
        h, w = x_size
        b, n, c = x.shape
        c3 = 3 * c

        # part1: Window-MHSA
        shortcut = x
        x = self.norm1(x)
        qkv = self.wqkv(x)
        qkv = qkv.reshape(b, h, w, c3)
        if self.shift_size > 0:
            shifted_qkv = torch.roll(qkv, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = params['attn_mask']
        else:
            shifted_qkv = qkv
            attn_mask = None
        x_windows = window_partition(shifted_qkv, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c3)
        attn_windows = self.win_mhsa(x_windows, rpi=params['rpi_sa'], mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = window_reverse(attn_windows, self.window_size, h, w)  # b h' w' c
        if self.shift_size > 0:
            attn_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_x = shifted_x
        x_win = attn_x.view(b, n, c) + shortcut
        x_win = self.convffn1(self.norm2(x_win), x_size) + x_win
        x = shortcut * self.scale1 + x_win

        # part2: Attentive State Space
        shortcut = x
        x_aca = self.assm(self.norm3(x), x_size, self.embeddingA) + x
        x = x_aca + self.convffn2(self.norm4(x_aca), x_size)
        x = shortcut * self.scale2 + x

        return x


class BasicBlock(nn.Module):
    """ A basic ASSB for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        idx (int): Block index.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        num_tokens (int): Token number for each token dictionary.
        convffn_kernel_size (int): Convolutional kernel size for ConvFFN.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
    """

    def __init__(self,
                 dim,
                 d_state,
                 input_resolution,
                 idx,
                 depth,
                 num_heads,
                 window_size,
                 inner_rank,
                 num_tokens,
                 convffn_kernel_size,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 downsample=None, use_checkpoint=False, ffn='convffn'):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.idx = idx

        self.layers = nn.ModuleList()
        for i in range(depth):
            self.layers.append(
                AttentiveLayer(
                    dim=dim,
                    d_state=d_state,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    inner_rank=inner_rank,
                    num_tokens=num_tokens,
                    convffn_kernel_size=convffn_kernel_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    is_last=i == depth - 1,
                    ffn=ffn,
                )
            )

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size, params):
        b, n, c = x.shape
        for layer in self.layers:
            x = layer(x, x_size, params)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}'


class ASSB(nn.Module):
    def __init__(self,
                 dim,
                 d_state,
                 idx,
                 input_resolution,
                 depth,
                 num_heads,
                 window_size,
                 inner_rank,
                 num_tokens,
                 convffn_kernel_size,
                 mlp_ratio,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 img_size=224,
                 patch_size=4,
                 resi_connection='1conv',
                 ffn='convffn', ):
        super(ASSB, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

        self.residual_group = BasicBlock(
            dim=dim,
            d_state=d_state,
            input_resolution=input_resolution,
            idx=idx,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            num_tokens=num_tokens,
            inner_rank=inner_rank,
            convffn_kernel_size=convffn_kernel_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint,
            ffn=ffn,
        )

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1))

    def forward(self, x, x_size, params):
        return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size, params), x_size))) + x


class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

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
    r""" Image to Patch Unembedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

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
        x = x.transpose(1, 2).view(x.shape[0], self.embed_dim, x_size[0], x_size[1])  # b Ph*Pw c
        return x


class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        self.scale = scale
        self.num_feat = num_feat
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


class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module (the difference with Upsample is that it always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.

    """

    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)


class _MambaIRv2Base(nn.Module):
    """Shared body of the two official top-level classes.

    The official repo duplicates this whole constructor/forward verbatim in
    mambairv2_arch.py (MambaIRv2) and mambairv2light_arch.py
    (MambaIRv2Light); the only difference between the two files is the FFN
    class used by AttentiveLayer. Sharing it here keeps the transcription
    DRY without touching a single state dict key - MambaIRv2 passes
    ffn='convffn', MambaIRv2Light passes ffn='gatedmlp'.
    """

    _FFN_VARIANT = 'convffn'

    def __init__(self,
                 img_size=64,
                 patch_size=1,
                 in_chans=3,
                 embed_dim=48,
                 d_state=8,
                 depths=(6, 6, 6, 6,),
                 num_heads=(4, 4, 4, 4,),
                 window_size=16,
                 inner_rank=32,
                 num_tokens=64,
                 convffn_kernel_size=5,
                 mlp_ratio=2.,
                 qkv_bias=True,
                 norm_layer=nn.LayerNorm,
                 ape=False,
                 patch_norm=True,
                 use_checkpoint=False,
                 upscale=2,
                 img_range=1.,
                 upsampler='',
                 resi_connection='1conv',
                 **kwargs):
        super().__init__()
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

        # ------------------------- 1, shallow feature extraction ------------------------- #
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # ------------------------- 2, deep feature extraction ------------------------- #
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio
        self.window_size = window_size

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # merge non-overlapping patches into image
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        # relative position index
        relative_position_index_SA = self.calculate_rpi_sa()
        self.register_buffer('relative_position_index_SA', relative_position_index_SA)

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = ASSB(
                dim=embed_dim,
                d_state=d_state,
                idx=i_layer,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                inner_rank=inner_rank,
                num_tokens=num_tokens,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection,
                ffn=self._FFN_VARIANT,
            )
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        # build the last conv layer in deep feature extraction
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        # ------------------------- 3, high quality image reconstruction ------------------------- #
        if self.upsampler == 'pixelshuffle':
            # for classical SR
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR (to save parameters)
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch,
                                            (patches_resolution[0], patches_resolution[1]))
        elif self.upsampler == 'nearest+conv':
            # for real-world SR (less artifacts)
            assert self.upscale == 4, 'only support x4 now.'
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            # for image denoising and JPEG compression artifact reduction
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

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x, params):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed

        for layer in self.layers:
            x = layer(x, x_size, params)

        x = self.norm(x)  # b seq_len c
        x = self.patch_unembed(x, x_size)

        return x

    def calculate_rpi_sa(self):
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        return relative_position_index

    def calculate_mask(self, x_size):
        h, w = x_size
        img_mask = torch.zeros((1, h, w, 1))  # 1 h w 1
        h_slices = (slice(0, -self.window_size), slice(-self.window_size,
                                                       -(self.window_size // 2)), slice(-(self.window_size // 2), None))
        w_slices = (slice(0, -self.window_size), slice(-self.window_size,
                                                       -(self.window_size // 2)), slice(-(self.window_size // 2), None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # nw, window_size, window_size, 1
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def forward(self, x):
        # padding
        h_ori, w_ori = x.size()[-2], x.size()[-1]
        mod = self.window_size
        h_pad = ((h_ori + mod - 1) // mod) * mod - h_ori
        w_pad = ((w_ori + mod - 1) // mod) * mod - w_ori
        h, w = h_ori + h_pad, w_ori + w_pad
        x = torch.cat([x, torch.flip(x, [2])], 2)[:, :, :h, :]
        x = torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, :w]

        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        attn_mask = self.calculate_mask([h, w]).to(x.device)
        params = {'attn_mask': attn_mask, 'rpi_sa': self.relative_position_index_SA}

        if self.upsampler == 'pixelshuffle':
            # for classical SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x, params)) + x
            x = self.conv_before_upsample(x)
            x = self.conv_last(self.upsample(x))
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x, params)) + x
            x = self.upsample(x)
        elif self.upsampler == 'nearest+conv':
            # for real-world SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x, params)) + x
            x = self.conv_before_upsample(x)
            x = self.lrelu(self.conv_up1(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.lrelu(self.conv_up2(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.conv_last(self.lrelu(self.conv_hr(x)))
        else:
            # for image denoising and JPEG compression artifact reduction
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first, params)) + x_first
            x = x + self.conv_last(res)

        x = x / self.img_range + self.mean

        # unpadding
        x = x[..., :h_ori * self.upscale, :w_ori * self.upscale]

        return x


class MambaIRv2(_MambaIRv2Base):
    """MambaIRv2 (official mambairv2_arch.py): ConvFFN feed-forward."""

    _FFN_VARIANT = 'convffn'


class MambaIRv2Light(_MambaIRv2Base):
    """MambaIRv2Light (official mambairv2light_arch.py): GatedMLP feed-forward."""

    _FFN_VARIANT = 'gatedmlp'


# ---------------------------------------------------------------------------
# registry adapter
# ---------------------------------------------------------------------------

class MambaIRv2Arch(BaseSRArch):
    ARCH_NAME = 'mambairv2'
    FAMILY = 'attentive state space model (window attention + single-scan selective scan)'

    @classmethod
    def detect(cls, state_dict):
        sd = BaseSRArch.strip_prefix(state_dict)
        keys = set(sd.keys())

        # the v2 signature: the ASSM's stacked single-scan projections +
        # the wqkv window-attention linear. MambaIR v1 uses
        # .self_attention.x_proj_weight (SS2D) instead and shares every
        # other top-level name, so the two never collide.
        if 'conv_first.weight' not in keys:
            return 0.0
        assm_probe = [k for k in keys if k.endswith('.assm.selectiveScan.x_proj_weight')]
        if not assm_probe:
            return 0.0
        prefix = assm_probe[0][: -len('.assm.selectiveScan.x_proj_weight')]
        for k in (f'{prefix}.assm.selectiveScan.dt_projs_weight',
                  f'{prefix}.assm.selectiveScan.dt_projs_bias',
                  f'{prefix}.assm.selectiveScan.A_logs',
                  f'{prefix}.assm.selectiveScan.Ds',
                  f'{prefix}.assm.out_norm.weight',
                  f'{prefix}.assm.out_proj.weight',
                  f'{prefix}.assm.in_proj.0.weight',
                  f'{prefix}.assm.CPE.0.weight',
                  f'{prefix}.assm.embeddingB.weight',
                  f'{prefix}.assm.route.0.weight',
                  f'{prefix}.embeddingA.weight',
                  f'{prefix}.wqkv.weight',
                  f'{prefix}.win_mhsa.relative_position_bias_table',
                  f'{prefix}.win_mhsa.proj.weight',
                  f'{prefix}.norm1.weight', f'{prefix}.norm3.weight',
                  f'{prefix}.scale1', f'{prefix}.scale2'):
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

        # depth0 / depths: count the ASSBs (the group's own conv lives at
        # layers.{i}.conv.* - residual_group holds only the BasicBlock),
        # then the AttentiveLayers in the first group
        num_layers = 0
        while f'layers.{num_layers}.conv.weight' in keys or \
                f'layers.{num_layers}.conv.0.weight' in keys:
            num_layers += 1
        if num_layers == 0:
            raise ValueError('MambaIRv2 checkpoint matches the ASSM signature but '
                             'carries no ASSB layers')
        depth0 = 0
        while f'layers.0.residual_group.layers.{depth0}.norm1.weight' in keys:
            depth0 += 1
        depths = [depth0] * num_layers

        # num_heads per stage + window_size from the relative position bias
        # table: rows = (2w - 1)^2, cols = num_heads
        num_heads = []
        window_size = None
        for i in range(num_layers):
            table = sd[f'layers.{i}.residual_group.layers.0.win_mhsa.relative_position_bias_table']
            rows, heads = int(table.shape[0]), int(table.shape[1])
            side = math.isqrt(rows)
            if side * side != rows or side % 2 == 0:
                raise ValueError(f'MambaIRv2 stage {i}: relative_position_bias_table has {rows} rows, '
                                 f'not an odd square ((2*window-1)^2)')
            w = (side + 1) // 2
            if window_size is None:
                window_size = w
            elif w != window_size:
                raise ValueError(f'MambaIRv2 stage {i}: window size {w} differs from stage 0 ({window_size})')
            num_heads.append(heads)

        # d_state / inner_rank from the per-layer token dictionary embeddingA
        # (inner_rank, d_state); num_tokens from embeddingB (num_tokens, inner_rank)
        emb_a = sd['layers.0.residual_group.layers.0.embeddingA.weight']
        emb_b = sd['layers.0.residual_group.layers.0.assm.embeddingB.weight']
        inner_rank, d_state = int(emb_a.shape[0]), int(emb_a.shape[1])
        num_tokens = int(emb_b.shape[0])
        if int(emb_b.shape[1]) != inner_rank:
            raise ValueError('MambaIRv2 checkpoint: embeddingB width does not match embeddingA rows')

        # mlp_ratio from the feed-forward fc1 (hidden = dim * mlp_ratio);
        # cross-checked against the ASSM in_proj width (hidden = dim * expand)
        ffn1 = sd['layers.0.residual_group.layers.0.convffn1.fc1.weight']
        mlp_ratio = int(ffn1.shape[0]) / embed_dim
        assm_hidden = int(sd['layers.0.residual_group.layers.0.assm.in_proj.0.weight'].shape[0])
        if assm_hidden != int(embed_dim * mlp_ratio):
            raise ValueError(f'MambaIRv2 checkpoint: convffn implies mlp_ratio={mlp_ratio} but the '
                             f'ASSM in_proj width {assm_hidden} implies {assm_hidden / embed_dim}')

        # qkv_bias
        qkv_bias = f'layers.0.residual_group.layers.0.wqkv.bias' in keys

        # the base-vs-light variant: ConvFFN carries the depthwise dwconv,
        # GatedMLP carries the gated sg conv
        if f'layers.0.residual_group.layers.0.convffn1.sg.conv.weight' in keys:
            variant_cls, convffn_kernel_size = MambaIRv2Light, 5
        elif f'layers.0.residual_group.layers.0.convffn1.dwconv.depthwise_conv.0.weight' in keys:
            variant_cls = MambaIRv2
            convffn_kernel_size = int(
                sd['layers.0.residual_group.layers.0.convffn1.dwconv.depthwise_conv.0.weight'].shape[-1])
        else:
            raise ValueError('MambaIRv2 checkpoint matches the ASSM signature but its convffn block '
                             'is neither ConvFFN nor GatedMLP')

        # ape: absolute_pos_embed exists only when ape=True; patch_size=1
        # makes num_patches = img_size^2
        ape = 'absolute_pos_embed' in keys
        if ape:
            img_size = int(round(math.isqrt(int(sd['absolute_pos_embed'].shape[1]))))
        else:
            img_size = 64

        # resi_connection: conv_after_body is a bare conv (1conv) or a
        # Sequential (3conv)
        resi_connection = '3conv' if 'conv_after_body.0.weight' in keys else '1conv'

        # upsampler + upscale
        has_before = 'conv_before_upsample.0.weight' in keys
        has_up = 'upsample.0.weight' in keys
        has_last = 'conv_last.weight' in keys
        has_nc = 'conv_up1.weight' in keys and 'conv_up2.weight' in keys and 'conv_hr.weight' in keys
        if has_nc:
            upsampler = 'nearest+conv'
            upscale = 4
        elif has_before and has_up and has_last:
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
                raise ValueError(f'MambaIRv2 pixelshuffle upsampler width {out_first} '
                                 f'does not match 4*num_feat={4 * num_feat} or 9*num_feat={9 * num_feat}')
        elif has_up and not has_before and not has_last:
            upsampler = 'pixelshuffledirect'
            out_first = int(sd['upsample.0.weight'].shape[0])
            upscale = int(round(math.sqrt(out_first / in_chans)))
            if upscale ** 2 * in_chans != out_first:
                raise ValueError(f'MambaIRv2 pixelshuffledirect width {out_first} is not '
                                 f'scale^2 * {in_chans}')
        elif has_last and not has_up:
            upsampler = ''
            upscale = 1
        else:
            raise ValueError('MambaIRv2 checkpoint matches the ASSM signature but has '
                             'an unrecognized reconstruction head')

        model = variant_cls(img_size=overrides.get('img_size', img_size),
                            in_chans=in_chans,
                            embed_dim=embed_dim,
                            depths=tuple(depths),
                            num_heads=tuple(num_heads),
                            d_state=overrides.get('d_state', d_state),
                            window_size=overrides.get('window_size', window_size),
                            inner_rank=overrides.get('inner_rank', inner_rank),
                            num_tokens=overrides.get('num_tokens', num_tokens),
                            convffn_kernel_size=overrides.get('convffn_kernel_size', convffn_kernel_size),
                            mlp_ratio=overrides.get('mlp_ratio', mlp_ratio),
                            qkv_bias=overrides.get('qkv_bias', qkv_bias),
                            ape=overrides.get('ape', ape),
                            patch_norm='patch_embed.norm.weight' in keys,
                            upscale=overrides.get('upscale', upscale),
                            img_range=overrides.get('img_range', 1.),
                            upsampler=overrides.get('upsampler', upsampler),
                            resi_connection=overrides.get('resi_connection', resi_connection))
        model.load_state_dict(sd, strict=True)
        return model


ARCH2_REGISTRY.register(MambaIRv2Arch)
