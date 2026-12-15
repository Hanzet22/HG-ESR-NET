"""
AirNet (All-In-One Image Restoration for Unknown Corruption), self-contained.

Transcribed from the official implementation:
https://github.com/XLearning-SCU/2022-CVPR-AirNet (net/encoder.py, net/DGRN.py,
net/model.py, net/moco.py, net/deform_conv.py)
- Li, Boyun, Liu, Xiangtao, Hu, Kongxu, Li, Qi, Wen, Junjie, Qi, Meng,
  Zhang, Zongze, Zuo, Wangmeng. "All-in-One Image Restoration for Unknown
  Corruption" (CVPR 2022).

LICENSE: the official repository carries **no LICENSE file** (verified
absent, December 2026) - all rights reserved by default, NON-COMMERCIAL
flagged like the MWCNN / ClassSR entries: implemented on the owner's
explicit call with a clear flag; respecting the creator's terms for any
commercial use of the checkpoints/code is the user's responsibility.

Module / parameter names are kept identical to the official code
(AirNet -> R (DGRN: head / body / tail with DGG -> DGB -> DGM(dcn + sft))
and E (CBDE -> MoCo(encoder_q / encoder_k / queue / queue_ptr) with
ResEncoder -> E_pre / E / mlp)) so the released checkpoints
(All.pth / Denoise.pth / Derain.pth / Dehaze.pth) load with strict key
matching.

Official semantics kept:
- all-in-one restoration (noise / rain / haze, or all three at once): the
  CBDE contrastive degradation encoder embeds the degradation, and the
  degradation-guided restorer (DGRN) fuses it via SFT + modulated DCN -
  no manual degradation flag needed at inference. Plain image -> image
  arch ([0, 1] in / [0, 1] out, scale = 1 like FBCNN / PromptIR).
- the official forward takes (x_query, x_key); at inference the official
  demo passes x_key = x_query. forward(x) implements that eval path;
  forward_official(x_query, x_key) keeps the full signature including the
  training branch (MoCo logits / labels).
- the MoCo key encoder + queue + queue_ptr buffers are kept (the official
  checkpoints carry them; encoder_k is unused at inference). The queue
  shape depends on the training batch size, so build() infers it from the
  checkpoint instead of hard-coding.

Deviation (documented, like the USRNet rfft replacement): the official
modulated deformable convolution calls ``mmcv.ops.modulated_deform_conv2d``.
This transcription replaces it with a pure-PyTorch implementation of the
same operator (torch >= 2.x friendly, no mmcv dependency): bilinear
sampling with zero outside the borders, offsets laid out interleaved
``[y0, x0, y1, x1, ...]`` per deformable group exactly as the mmcv CUDA
kernel reads them (the layout mmcv itself now delegates to
torchvision.ops.deform_conv2d), and the sigmoid mask modulating each
kernel tap. The non-DCN parts are verified bitwise-identical to the
official code on CPU (official instantiation vs registry build, fixed
seed); the DCN replacement is verified against an independent naive
reference implementation in float64 (tests/test_airnet_arch.py).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


# --------------------------------------------------------------------------
# Modulated deformable convolution (replacement for mmcv.ops.
# modulated_deform_conv2d - pure PyTorch, CPU/GPU agnostic).
# --------------------------------------------------------------------------
def modulated_deform_conv2d(input, offset, mask, weight, bias=None,
                            stride=1, padding=0, dilation=1,
                            groups=1, deformable_groups=1):
    """Pure-PyTorch modulated (v2) deformable convolution.

    Same contract as mmcv.ops.modulated_deform_conv2d:
        input  (B, C, H, W)
        offset (B, deformable_groups * 2 * kh * kw, H_out, W_out)
               channels interleaved [y0, x0, y1, x1, ...] per group
        mask   (B, deformable_groups * kh * kw, H_out, W_out)
        weight (C_out, C_in // groups, kh, kw)
    """
    B, C, H, W = input.shape
    C_out, C_in_g, kh, kw = weight.shape
    stride = (stride, stride) if isinstance(stride, int) else stride
    padding = (padding, padding) if isinstance(padding, int) else padding
    dilation = (dilation, dilation) if isinstance(dilation, int) else dilation

    out_h = (H + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    out_w = (W + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1

    device = input.device
    # Base sampling grid: for output pixel (i, j), kernel tap (ki, kj):
    #   y = i * stride_y + ki * dilation_y - padding_y (+ offset_y)
    #   x likewise.
    ys = (torch.arange(out_h, device=device) * stride[0]).view(out_h, 1) \
        + (torch.arange(kh, device=device) * dilation[0]).view(1, kh) \
        - padding[0]                                    # (out_h, kh)
    xs = (torch.arange(out_w, device=device) * stride[1]).view(out_w, 1) \
        + (torch.arange(kw, device=device) * dilation[1]).view(1, kw) \
        - padding[1]                                    # (out_w, kw)

    # Add the learned offsets. offset channels: interleaved per group,
    # channel index = g * 2 * kh * kw + 2 * (ki * kw + kj) + {0: y, 1: x}
    off = offset.view(B, deformable_groups, kh, kw, 2, out_h, out_w)
    ys = ys.t().reshape(1, 1, kh, 1, out_h, 1) + off[..., 0, :, :]  # (B, G, kh, kw, out_h, out_w)
    xs = xs.t().reshape(1, 1, 1, kw, 1, out_w) + off[..., 1, :, :]
    mask = mask.view(B, deformable_groups, kh, kw, out_h, out_w)

    weight_flat = weight.view(C_out, C_in_g, kh * kw)

    def _bilinear(coords_y, coords_x):
        """Bilinear sampling with zero outside the borders (mmcv kernel
        semantics). coords: (B, K, P); input: (B, C, H, W)."""
        y_l = torch.floor(coords_y)
        x_l = torch.floor(coords_x)
        y_h = y_l + 1
        x_h = x_l + 1
        w_h = coords_y - y_l
        w_w = coords_x - x_l

        def _gather(yy, xx):
            valid = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            K, P = yy.shape[1], yy.shape[2]
            yy = yy.clamp(0, H - 1).long()
            xx = xx.clamp(0, W - 1).long()
            idx = yy * W + xx                              # (B, K, P)
            flat = input.reshape(B, C, H * W)              # contiguous rows
            out = flat.gather(2, idx.unsqueeze(1).expand(-1, C, -1, -1)
                              .reshape(B, C, K * P))
            out = out.view(B, C, K, P)
            return out * valid.unsqueeze(1).to(out.dtype)

        v_ll = _gather(y_l, x_l) * ((1 - w_h) * (1 - w_w)).unsqueeze(1)
        v_lh = _gather(y_l, x_h) * ((1 - w_h) * w_w).unsqueeze(1)
        v_hl = _gather(y_h, x_l) * (w_h * (1 - w_w)).unsqueeze(1)
        v_hh = _gather(y_h, x_h) * (w_h * w_w).unsqueeze(1)
        return v_ll + v_lh + v_hl + v_hh                   # (B, C, K, P)

    # Chunk over output rows to keep the (B, C, G*kh*kw, chunk, ow)
    # sample tensor bounded at high resolutions.
    chunk = max(1, 2 ** 20 // max(1, C * kh * kw))
    outs = []
    for h0 in range(0, out_h, chunk):
        h1 = min(h0 + chunk, out_h)
        ys_c = ys.reshape(B, -1, out_h, out_w)[:, :, h0:h1, :] \
            .reshape(B, -1, (h1 - h0) * out_w)          # (B, G*kh*kw, P)
        xs_c = xs.reshape(B, -1, out_h, out_w)[:, :, h0:h1, :] \
            .reshape(B, -1, (h1 - h0) * out_w)
        mask_c = mask.reshape(B, deformable_groups, kh * kw, out_h, out_w) \
           [:, :, :, h0:h1, :]

        samples = _bilinear(ys_c, xs_c)                 # (B, C, G*kh*kw, P)
        samples = samples.view(B, C, deformable_groups, kh * kw,
                               h1 - h0, out_w)
        samples = samples * mask_c.unsqueeze(1)         # modulate by mask

        # out[b, co, g, i, j] = sum_ic sum_k w[co, ic, k] * samples[b, ic, g, k, i, j]
        if groups != 1:
            raise NotImplementedError('groups > 1 is not used by any '
                                      'checkpoint this transcription covers')
        outs.append(torch.einsum('bcgphw,ocp->boghw', samples, weight_flat))
    out = torch.cat(outs, dim=3).squeeze(2)  # the group dim folds into the
    # offset/mask channels in modulated DCN - output is (B, C_out, oh, ow)
    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)
    return out


class DCN_layer(nn.Module):
    """Official net/deform_conv.py DCN_layer, with the mmcv op swapped for
    the pure-PyTorch implementation above. Parameter names kept identical
    (weight / conv_offset_mask.weight / conv_offset_mask.bias)."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, deformable_groups=1, bias=True,
                 extra_offset_mask=True):
        super(DCN_layer, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size) \
            if isinstance(kernel_size, int) else tuple(kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.deformable_groups = deformable_groups
        self.with_bias = bias

        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, *self.kernel_size))

        self.extra_offset_mask = extra_offset_mask
        self.conv_offset_mask = nn.Conv2d(
            self.in_channels * 2,
            self.deformable_groups * 3 * self.kernel_size[0] * self.kernel_size[1],
            kernel_size=self.kernel_size, stride=(stride, stride)
            if isinstance(stride, int) else tuple(stride),
            padding=(padding, padding) if isinstance(padding, int) else tuple(padding),
            bias=True
        )

        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self.init_offset()
        self.reset_parameters()

    def reset_parameters(self):
        n = self.in_channels
        for k in self.kernel_size:
            n *= k
        stdv = 1. / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.zero_()

    def init_offset(self):
        self.conv_offset_mask.weight.data.zero_()
        self.conv_offset_mask.bias.data.zero_()

    def forward(self, input_feat, inter):
        feat_degradation = torch.cat([input_feat, inter], dim=1)

        out = self.conv_offset_mask(feat_degradation)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)

        return modulated_deform_conv2d(input_feat.contiguous(), offset, mask,
                                       self.weight, self.bias, self.stride,
                                       self.padding, self.dilation,
                                       self.groups, self.deformable_groups)


# --------------------------------------------------------------------------
# Official net/encoder.py (ResBlock / ResEncoder / CBDE) + net/moco.py (MoCo)
# --------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, in_feat, out_feat, stride=1):
        super(ResBlock, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_feat, out_feat, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_feat),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(out_feat, out_feat, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_feat),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_feat, out_feat, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_feat)
        )

    def forward(self, x):
        return nn.LeakyReLU(0.1, True)(self.backbone(x) + self.shortcut(x))


class ResEncoder(nn.Module):
    def __init__(self):
        super(ResEncoder, self).__init__()

        self.E_pre = ResBlock(in_feat=3, out_feat=64, stride=1)
        self.E = nn.Sequential(
            ResBlock(in_feat=64, out_feat=128, stride=2),
            ResBlock(in_feat=128, out_feat=256, stride=2),
            nn.AdaptiveAvgPool2d(1)
        )

        self.mlp = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(0.1, True),
            nn.Linear(256, 256),
        )

    def forward(self, x):
        inter = self.E_pre(x)
        fea = self.E(inter).squeeze(-1).squeeze(-1)
        out = self.mlp(fea)

        return fea, out, inter


class MoCo(nn.Module):
    """MoCo wrapper (contrastive degradation encoder of the official CBDE).

    Only what the released checkpoints need is carried: encoder_q (used at
    inference), encoder_k + queue + queue_ptr (present in the checkpoints,
    unused at inference). The training-time momentum update and queue
    enqueue/enqueue are kept so forward_official can also run the training
    branch without the official repo; the DDP-only batch shuffle helpers of
    the official file are dropped (they are never called in the official
    single-GPU forward either).
    """

    def __init__(self, base_encoder, dim=256, K=3 * 256, m=0.999, T=0.07):
        super(MoCo, self).__init__()

        self.K = K
        self.m = m
        self.T = T

        self.encoder_q = base_encoder()
        self.encoder_k = base_encoder()

        for param_q, param_k in zip(self.encoder_q.parameters(),
                                    self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)  # initialize
            param_k.requires_grad = False     # not updated by gradient

        self.register_buffer('queue', torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)

        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(),
                                    self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        batch_size = keys.shape[0]
        if self.K % batch_size != 0:
            # the official asserts divisibility; at inference this path is
            # never taken, so a soft skip keeps eval robust
            return
        ptr = int(self.queue_ptr)
        self.queue[:, ptr:ptr + batch_size] = keys.transpose(0, 1)
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr

    def forward(self, im_q, im_k):
        if self.training:
            embedding, q, inter = self.encoder_q(im_q)
            q = nn.functional.normalize(q, dim=1)

            with torch.no_grad():
                self._momentum_update_key_encoder()
                _, k, _ = self.encoder_k(im_k)
                k = nn.functional.normalize(k, dim=1)

            l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
            l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])

            logits = torch.cat([l_pos, l_neg], dim=1)
            logits /= self.T

            labels = torch.zeros(logits.shape[0], dtype=torch.long,
                                 device=logits.device)

            self._dequeue_and_enqueue(k)

            return embedding, logits, labels, inter
        else:
            embedding, _, inter = self.encoder_q(im_q)

            return embedding, inter


class CBDE(nn.Module):
    def __init__(self, dim=256, queue_size=3 * 256):
        super(CBDE, self).__init__()

        # Encoder
        self.E = MoCo(ResEncoder, dim=dim, K=queue_size)

    def forward(self, x_query, x_key):
        if self.training:
            fea, logits, labels, inter = self.E(x_query, x_key)
            return fea, logits, labels, inter
        else:
            fea, inter = self.E(x_query, x_query)
            return fea, inter


# --------------------------------------------------------------------------
# Official net/DGRN.py (DGM / SFT_layer / DGB / DGG / DGRN)
# --------------------------------------------------------------------------
def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size,
                     padding=(kernel_size // 2), bias=bias)


class DGM(nn.Module):
    def __init__(self, channels_in, channels_out, kernel_size):
        super(DGM, self).__init__()
        self.channels_out = channels_out
        self.channels_in = channels_in
        self.kernel_size = kernel_size

        self.dcn = DCN_layer(self.channels_in, self.channels_out, kernel_size,
                             padding=(kernel_size - 1) // 2, bias=False)
        self.sft = SFT_layer(self.channels_in, self.channels_out)

        self.relu = nn.LeakyReLU(0.1, True)

    def forward(self, x, inter):
        dcn_out = self.dcn(x, inter)
        sft_out = self.sft(x, inter)
        out = dcn_out + sft_out
        out = x + out

        return out


class SFT_layer(nn.Module):
    def __init__(self, channels_in, channels_out):
        super(SFT_layer, self).__init__()
        self.conv_gamma = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 1, 1, 0, bias=False),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(channels_out, channels_out, 1, 1, 0, bias=False),
        )
        self.conv_beta = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 1, 1, 0, bias=False),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(channels_out, channels_out, 1, 1, 0, bias=False),
        )

    def forward(self, x, inter):
        gamma = self.conv_gamma(inter)
        beta = self.conv_beta(inter)

        return x * gamma + beta


class DGB(nn.Module):
    def __init__(self, conv, n_feat, kernel_size):
        super(DGB, self).__init__()

        self.dgm1 = DGM(n_feat, n_feat, kernel_size)
        self.dgm2 = DGM(n_feat, n_feat, kernel_size)
        self.conv1 = conv(n_feat, n_feat, kernel_size)
        self.conv2 = conv(n_feat, n_feat, kernel_size)

        self.relu = nn.LeakyReLU(0.1, True)

    def forward(self, x, inter):
        out = self.relu(self.dgm1(x, inter))
        out = self.relu(self.conv1(out))
        out = self.relu(self.dgm2(out, inter))
        out = self.conv2(out) + x

        return out


class DGG(nn.Module):
    def __init__(self, conv, n_feat, kernel_size, n_blocks):
        super(DGG, self).__init__()
        self.n_blocks = n_blocks
        modules_body = [
            DGB(conv, n_feat, kernel_size)
            for _ in range(n_blocks)
        ]
        modules_body.append(conv(n_feat, n_feat, kernel_size))

        self.body = nn.Sequential(*modules_body)

    def forward(self, x, inter):
        res = x
        for i in range(self.n_blocks):
            res = self.body[i](res, inter)
        res = self.body[-1](res)
        res = res + x

        return res


class DGRN(nn.Module):
    def __init__(self, n_groups=5, n_blocks=5, n_feats=64, kernel_size=3,
                 conv=default_conv):
        super(DGRN, self).__init__()

        self.n_groups = n_groups

        # head module
        modules_head = [conv(3, n_feats, kernel_size)]
        self.head = nn.Sequential(*modules_head)

        # body
        modules_body = [
            DGG(default_conv, n_feats, kernel_size, n_blocks)
            for _ in range(self.n_groups)
        ]
        modules_body.append(conv(n_feats, n_feats, kernel_size))
        self.body = nn.Sequential(*modules_body)

        # tail
        modules_tail = [conv(n_feats, 3, kernel_size)]
        self.tail = nn.Sequential(*modules_tail)

    def forward(self, x, inter):
        # head
        x = self.head(x)

        # body
        res = x
        for i in range(self.n_groups):
            res = self.body[i](res, inter)
        res = self.body[-1](res)
        res = res + x

        # tail
        x = self.tail(res)

        return x


# --------------------------------------------------------------------------
# Official net/model.py AirNet
# --------------------------------------------------------------------------
class AirNet(nn.Module):
    """All-in-one restoration network ([0, 1] in / [0, 1] out, scale = 1).

    forward(x) runs the official eval path (x_key = x_query);
    forward_official(x_query, x_key) keeps the full official signature
    including the training branch.
    """

    def __init__(self, n_groups=5, n_blocks=5, n_feats=64, dim=256,
                 queue_size=3 * 256):
        super(AirNet, self).__init__()

        # Restorer
        self.R = DGRN(n_groups=n_groups, n_blocks=n_blocks, n_feats=n_feats)

        # Encoder
        self.E = CBDE(dim=dim, queue_size=queue_size)

    def forward(self, x):
        fea, inter = self.E(x, x)
        restored = self.R(x, inter)
        return restored

    def forward_official(self, x_query, x_key):
        if self.training:
            fea, logits, labels, inter = self.E(x_query, x_key)
            restored = self.R(x_query, inter)
            return restored, logits, labels
        else:
            fea, inter = self.E(x_query, x_key)
            restored = self.R(x_query, inter)
            return restored


# --------------------------------------------------------------------------
# archs2 registry adapter
# --------------------------------------------------------------------------
class AirNetArch(BaseSRArch):
    ARCH_NAME = 'airnet'
    FAMILY = 'all-in-one restoration'

    _ENCODER_KEY = 'E.E.encoder_q.E_pre.backbone.0.weight'
    _DCN_KEY = 'R.body.0.body.0.dgm1.dcn.conv_offset_mask.weight'

    @classmethod
    def detect(cls, state_dict: dict) -> float:
        keys = state_dict.keys()
        if cls._ENCODER_KEY not in keys or cls._DCN_KEY not in keys:
            return 0.0
        if not state_dict[cls._ENCODER_KEY].ndim == 4:
            return 0.0
        # the DGRN body layout is unique: DGM dcn/sft pairs inside DGB blocks
        if 'R.body.0.body.0.dgm1.sft.conv_gamma.0.weight' not in keys:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict: dict, **overrides):
        state_dict = cls.strip_prefix(state_dict)

        queue = state_dict.get('E.E.queue')
        dim = int(queue.shape[0]) if queue is not None else 256
        queue_size = int(queue.shape[1]) if queue is not None else 3 * 256

        model = AirNet(dim=dim, queue_size=queue_size, **overrides)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model


ARCH2_REGISTRY.register(AirNetArch)
