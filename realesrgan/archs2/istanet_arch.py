"""
ISTA-Net (Interpretable Optimization-Inspired Deep Network for Image
Compressive Sensing), self-contained.

Transcribed from the official implementation:
https://github.com/jianzhangcs/ISTA-Net-PyTorch (Train_CS_ISTA_Net.py,
classes BasicBlock / ISTANet)
- Zhang, Jian, Ghanem, Bernard. "ISTA-Net: Interpretable Optimization-
  Inspired Deep Network for Image Compressive Sensing" (CVPR 2018).

LICENSE: the official repository carries **no LICENSE file** (verified
absent, December 2026) - all rights reserved by default, **NON-COMMERCIAL
flagged** per the owner's standing call for unlicensed official repos
(same treatment as MWCNN / ClassSR / AirNet); respecting the creator's
terms for commercial use of the checkpoints/code is the user's
responsibility.

This is the optimization-inspired deep-unfolding family (Addendum #31),
sibling of the plug-and-play USRNet entry: ISTA-Net unfolds `layer_num`
(official 9) ISTA phases, each BasicBlock being
    x <- x - lambda * (x @ PhiTPhi) + lambda * PhiTb      (gradient step)
    forward: conv1 (32x1x3x3, xavier) -> ReLU -> conv2 (32x32x3x3)
    soft-threshold: sign(z) * ReLU(|z| - soft_thr)          (prox of sparsity)
    backward: conv1_backward (32x32x3x3) -> ReLU -> conv2_backward (1x32x3x3)
    symmetric branch: conv path re-applied to the unthresholded x_forward
All parameter names (lambda_step / soft_thr / conv1_forward / conv2_forward
/ conv1_backward / conv2_backward, under fcs.<i>/) are kept identical so the
official released net_params_*.pkl checkpoints load with strict key
matching.

Official semantics kept:
- forward_official(Phix, Phi, Qinit) preserves the exact signature: the
  sampling matrix Phi (n_measure x 1089) and the linear initialization
  Qinit (1089 x n_measure) are RUN-TIME inputs, not weights (they depend
  on the CS ratio; the official computes Qinit = X Y^T (Y Y^T)^-1 from the
  training set). Nothing is invented for them.
- reconstruction blocks are 33x33 (1089 = 33^2) and the convenience
  `forward` assembles a stride-32 block grid exactly as the official
  TEST_CS_ISTA_Net.py (image sizes must be multiples of 32; the last block
  start is clamped so the 33-wide block always fits - small overlap on the
  final block, last write wins). Without an external sampling matrix the
  convenience path defaults Phi = Qinit = I_1089 (identity measurement).
- forward_official returns [x_final, layers_sym] in the official layout.

Verification: bitwise on CPU (official classes vs this transcription,
fixed seed, max abs diff 0.0) plus registry round-trip tests.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY

BLOCK = 33
BLOCK_SQ = BLOCK * BLOCK  # 1089


class BasicBlock(nn.Module):
    """Official ISTA-Net phase, parameter names kept identical."""

    def __init__(self):
        super(BasicBlock, self).__init__()

        self.lambda_step = nn.Parameter(torch.Tensor([0.5]))
        self.soft_thr = nn.Parameter(torch.Tensor([0.01]))

        self.conv1_forward = nn.Parameter(init.xavier_normal_(torch.Tensor(32, 1, 3, 3)))
        self.conv2_forward = nn.Parameter(init.xavier_normal_(torch.Tensor(32, 32, 3, 3)))
        self.conv1_backward = nn.Parameter(init.xavier_normal_(torch.Tensor(32, 32, 3, 3)))
        self.conv2_backward = nn.Parameter(init.xavier_normal_(torch.Tensor(1, 32, 3, 3)))

    def forward(self, x, PhiTPhi, PhiTb):
        x = x - self.lambda_step * torch.mm(x, PhiTPhi)
        x = x + self.lambda_step * PhiTb
        x_input = x.view(-1, 1, BLOCK, BLOCK)

        x = F.conv2d(x_input, self.conv1_forward, padding=1)
        x = F.relu(x)
        x_forward = F.conv2d(x, self.conv2_forward, padding=1)

        x = torch.mul(torch.sign(x_forward), F.relu(torch.abs(x_forward) - self.soft_thr))

        x = F.conv2d(x, self.conv1_backward, padding=1)
        x = F.relu(x)
        x_backward = F.conv2d(x, self.conv2_backward, padding=1)

        x_pred = x_backward.view(-1, BLOCK_SQ)

        x = F.conv2d(x_forward, self.conv1_backward, padding=1)
        x = F.relu(x)
        x_est = F.conv2d(x, self.conv2_backward, padding=1)
        symloss = x_est - x_input

        return [x_pred, symloss]


class ISTANet(nn.Module):
    """Official ISTANet unfolding network, LayerNo phases (official 9)."""

    def __init__(self, LayerNo=9):
        super(ISTANet, self).__init__()
        self.LayerNo = LayerNo
        onelayer = []
        for i in range(LayerNo):
            onelayer.append(BasicBlock())
        self.fcs = nn.ModuleList(onelayer)

    def forward_official(self, Phix, Phi, Qinit):
        """Official signature: Phix (B, n_measure), Phi (n_measure, 1089),
        Qinit (1089, n_measure) - all run-time inputs, none are weights."""
        PhiTPhi = torch.mm(torch.transpose(Phi, 0, 1), Phi)
        PhiTb = torch.mm(Phix, Phi)

        x = torch.mm(Phix, torch.transpose(Qinit, 0, 1))

        layers_sym = []   # for computing symmetric loss

        for i in range(self.LayerNo):
            x, layer_sym = self.fcs[i](x, PhiTPhi, PhiTb)
            layers_sym.append(layer_sym)

        x_final = x

        return [x_final, layers_sym]

    def forward(self, x):
        """archs2 image-to-image convenience over the official path: x is
        (B, 1, H, W) with H, W multiples of 32; the sampling matrix defaults
        to the Identity on 33x33 blocks (each block is its own measurement,
        Phi = I_1089) so the network runs end-to-end without an external
        .mat file; a real CS measurement with its own Phi/Qinit goes through
        forward_official."""
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError('ISTA-Net expects grayscale (B, 1, H, W)')
        B, C, H, W = x.shape
        if H % 32 or W % 32:
            raise ValueError(f'image sides must be multiples of 32, got {H}x{W}')
        device = x.device
        phi = torch.eye(BLOCK_SQ, device=device, dtype=x.dtype)
        qinit = torch.eye(BLOCK_SQ, device=device, dtype=x.dtype)

        nb_y = (H - 1) // 32 + 1
        nb_x = (W - 1) // 32 + 1
        # stride-32 grid; the last start is clamped so the 33-wide block
        # always fits (small overlap on the final block, last write wins)
        starts_y = [min(by * 32, H - BLOCK) for by in range(nb_y)]
        starts_x = [min(bx * 32, W - BLOCK) for bx in range(nb_x)]
        blocks = torch.empty(B, nb_y * nb_x, BLOCK_SQ, device=device, dtype=x.dtype)
        i = 0
        for sy in starts_y:
            for sx in starts_x:
                blocks[:, i] = x[:, 0, sy:sy + BLOCK, sx:sx + BLOCK].reshape(B, BLOCK_SQ)
                i += 1

        out, _ = self.forward_official(blocks.view(-1, BLOCK_SQ), phi, qinit)

        y = torch.empty(B, 1, H, W, device=device, dtype=x.dtype)
        i = 0
        for sy in starts_y:
            for sx in starts_x:
                blk = out[i].view(B, BLOCK, BLOCK)
                y[:, 0, sy:sy + BLOCK, sx:sx + BLOCK] = blk
                i += 1
        return y.clamp(0, 1)


class ISTANetArch(BaseSRArch):
    ARCH_NAME = 'istanet'
    FAMILY = 'optimization-inspired deep unfolding'

    _FIRST_KEY = 'fcs.0.lambda_step'
    _CONV_KEY = 'fcs.0.conv1_forward'

    @classmethod
    def detect(cls, state_dict: dict) -> float:
        keys = state_dict.keys()
        if cls._FIRST_KEY not in keys or cls._CONV_KEY not in keys:
            return 0.0
        w = state_dict[cls._CONV_KEY]
        # the official layout: 32 3x3 kernels on a single input channel
        if w.ndim != 4 or w.shape[1] != 1 or w.shape[0] != 32:
            return 0.0
        if 'fcs.0.conv2_backward.weight' in keys and \
                state_dict['fcs.0.conv2_backward.weight'].shape[0] != 1:
            return 0.0
        # every phase carries all five parameter tensors
        phases = {k.split('.')[1] for k in keys if k.startswith('fcs.')}
        for p in phases:
            if not {'lambda_step', 'soft_thr', 'conv1_forward', 'conv2_forward',
                    'conv1_backward', 'conv2_backward'} <= \
                    {k.split('.')[2] for k in keys if k.startswith(f'fcs.{p}.')}:
                return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict: dict, **overrides):
        state_dict = cls.strip_prefix(state_dict)
        depth = 1 + max((int(k.split('.')[1]) for k in state_dict
                         if k.startswith('fcs.') and k != cls._FIRST_KEY
                         and k.split('.')[1].isdigit()), default=0)
        model = ISTANet(LayerNo=depth, **overrides)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model


ARCH2_REGISTRY.register(ISTANetArch)
