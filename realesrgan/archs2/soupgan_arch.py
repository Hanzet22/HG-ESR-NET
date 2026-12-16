"""SOUP-GAN (Super-resolution Optimized Using Perceptual-tuned GAN), self-contained.

Transcribed from the BSD-3-Clause official release:
https://github.com/Mayo-Radiology-Informatics-Lab/SOUP-GAN (LICENSE verified
verbatim December 2026) and its KevinSR PyPI package (KevinSR-0.1.20 sdist)
- Zhang, Kuan, et al. "SOUP-GAN: Super-Resolution MRI Using Generative
  Adversarial Networks." Bioengineering 8(2):73, 2022.

The official release ships the two inference networks as TensorFlow SavedModels
(`Thick-to-thin` and `Thin-to-thin`, fetched from the Drive links in the
official KevinSR/SOUP.py) - there is no official PyTorch code. This file is a
structure-exact PyTorch transcription of the SavedModel graph, dumped from the
keras metadata embedded in saved_model.pb / keras_metadata.pb:

  input_images (B, D, H, W, 1)  ->  identity "normalization" Lambda (the
  official pipeline feeds intensities rescaled to 0..10000, SOUP.py
  rescale_img(max_val=10000))
  -> 5 parallel attention branches (branch b = Conv3D 1->32 + ReLU,
     Conv3D 32->32 + ReLU, Conv3D 32->1 + ReLU, residual add of the input),
     stacked on a new last axis and blended by the (B, 5) `input_indexes`
     tensor through the official Dot(axes=-1) - the attention_coeff schedule
     in KevinSR/SOUP.py maps a Z sampling factor to these 5 branches
  -> refinement trunk (Conv3D 1->32 + ReLU, then Conv3D 32->32 + ReLU x12)
  -> 5 output heads hanging off the last trunk activation, each
     (Conv3D 32->32 + ReLU, Conv3D 32->1), re-blended by the same indexes
  -> global residual add of the blended base reconstruction (the
     `normalization_3` identity Lambda + AddV2 in the keras graph)
  -> output_images (B, D, H, W, 1), identity output Lambda

All 38 convolutions are 3x3x3 stride 1 with `same` padding, which for odd
kernels is exactly torch Conv3d(padding=1) - no padding-mode port needed.
Module attribute names are the official TF variable names (conv3d,
conv3d_1, ..., conv3d_37) so checkpoints converted with
scripts/convert_soupgan_tf.py load with strict key matching (only the TF
kernel (k,k,k,in,out) -> torch weight (out,in,k,k,k) permutation is applied).

Honest scope notes:
  - TF vs PyTorch use different CPU conv kernels, so equality against the
    official SavedModel is recorded as a max-abs-diff measurement
    (~1e-4 relative at the 0..10000 intensity scale), not a bit-exact claim.
  - SOUP-GAN is a per-volume 2.5D refinement: it does NOT magnify H/W. The Z
    (slice-direction) upsampling happens outside the network (the official
    pipeline zooms first, the GAN removes the interpolation blur), so
    self.scale is 1 and the engine's outscale resize handles magnification,
    same convention as SRCNN/DPIR.
  - forward() accepts the standard (B, C, H, W) engine tensor: C > 1 channels
    are treated as a stack of C grayscale slices (the 2.5D model needs a
    slice dimension); the (B, 5) attention indexes default to branch 0
    (Z factor <= 2) unless passed explicitly. The official
    attention_coeff(Z_FAC) schedule is included verbatim for callers that
    know their slice factor.
"""

import torch
import torch.nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


def attention_coeff(target_slices, z_factor):
    """Official KevinSR/SOUP.py attention_coeff (verbatim, numpy semantics).

    Maps a Z sampling factor to the 5 branch weights the keras Dot consumes.
    ``target_slices`` only provides the batch/entry count; pass a (B, 5)
    tensor out of this to forward().
    """
    import numpy as np

    count = target_slices if isinstance(target_slices, int) else target_slices.shape[0]
    index = np.zeros((count, 5))
    if z_factor < 2:
        index[:, 0] = 1
    elif z_factor < 3:
        t = z_factor - 2
        index[:, 0] = 1 - t
        index[:, 1] = t
    elif z_factor < 4:
        t = z_factor - 3
        index[:, 1] = 1 - t
        index[:, 2] = t
    elif z_factor < 5:
        t = z_factor - 4
        index[:, 2] = 1 - t
        index[:, 3] = t
    elif z_factor < 6:
        t = z_factor - 5
        index[:, 3] = 1 - t
        index[:, 4] = t
    else:
        index[:, 4] = 1
    return index


MAX_VAL = 10000


def rescale_img(image, max_val=MAX_VAL):
    """Official KevinSR/SOUP.py rescale_img (verbatim numpy)."""
    image = image - image.min()
    image = (torch.clamp(image, min=0) / image.max()) * max_val
    return image


class SOUPGANNetwork(nn.Module):
    """The official thin_from_thick keras graph, transcribed.

    The 38 conv layers keep their official TF variable names (conv3d ...
    conv3d_37); branch membership follows the keras inbound-node tables:
    branches b in 0..4 own conv3d_{3b} (1->32), conv3d_{3b+1} (32->32),
    conv3d_{3b+2} (32->1); the trunk owns conv3d_15 (1->32) and
    conv3d_16..conv3d_28 (32->32); the 5 heads own conv3d_29 (from the
    conv3d_28 leg) and (conv3d_30, conv3d_31), (conv3d_32, conv3d_33),
    (conv3d_34, conv3d_35), (conv3d_36, conv3d_37) hanging off the
    activation_27 leg.
    """

    BRANCH_LAYERS = tuple((3 * b, 3 * b + 1, 3 * b + 2) for b in range(5))
    HEAD_LAYERS = ((28, 29), (30, 31), (32, 33), (34, 35), (36, 37))
    # trunk convs feeding activation_27 (relu of conv3d_27): the 5 output
    # heads ALL hang off activation_27 in the keras graph - head (28, 29)
    # consumes it through conv3d_28 + relu, the other four through
    # conv3d_30/32/34/36 + relu
    TRUNK_LAYERS = tuple(range(15, 28))

    def __init__(self, num_feat=32, num_branches=5):
        super().__init__()
        self.num_branches = num_branches

        # branch bank: conv3d_{3b} (1->32), conv3d_{3b+1} (32->32),
        # conv3d_{3b+2} (32->1) - official names kept as attributes
        self.conv3d = nn.Conv3d(1, num_feat, 3, padding=1)
        self.conv3d_1 = nn.Conv3d(num_feat, num_feat, 3, padding=1)
        self.conv3d_2 = nn.Conv3d(num_feat, 1, 3, padding=1)
        self.conv3d_3 = nn.Conv3d(1, num_feat, 3, padding=1)
        self.conv3d_4 = nn.Conv3d(num_feat, num_feat, 3, padding=1)
        self.conv3d_5 = nn.Conv3d(num_feat, 1, 3, padding=1)
        self.conv3d_6 = nn.Conv3d(1, num_feat, 3, padding=1)
        self.conv3d_7 = nn.Conv3d(num_feat, num_feat, 3, padding=1)
        self.conv3d_8 = nn.Conv3d(num_feat, 1, 3, padding=1)
        self.conv3d_9 = nn.Conv3d(1, num_feat, 3, padding=1)
        self.conv3d_10 = nn.Conv3d(num_feat, num_feat, 3, padding=1)
        self.conv3d_11 = nn.Conv3d(num_feat, 1, 3, padding=1)
        self.conv3d_12 = nn.Conv3d(1, num_feat, 3, padding=1)
        self.conv3d_13 = nn.Conv3d(num_feat, num_feat, 3, padding=1)
        self.conv3d_14 = nn.Conv3d(num_feat, 1, 3, padding=1)

        # refinement trunk: conv3d_15 (1->32) + conv3d_16..conv3d_28 (32->32)
        self.conv3d_15 = nn.Conv3d(1, num_feat, 3, padding=1)
        for i in range(16, 29):
            setattr(self, f'conv3d_{i}', nn.Conv3d(num_feat, num_feat, 3, padding=1))

        # heads: (conv3d_28, conv3d_29) deep leg, then 4 legs off activation_27
        self.conv3d_29 = nn.Conv3d(num_feat, 1, 3, padding=1)
        for i in (30, 32, 34, 36):
            setattr(self, f'conv3d_{i}', nn.Conv3d(num_feat, num_feat, 3, padding=1))
        for i in (31, 33, 35, 37):
            setattr(self, f'conv3d_{i}', nn.Conv3d(num_feat, 1, 3, padding=1))

        self.scale = 1  # 2.5D slice refinement at native in-plane resolution

    def _blend(self, stack, indexes):
        # official Dot(axes=-1) between (B,5,D,H,W) and (B,5)
        return (stack * indexes[:, :, None, None, None]).sum(dim=1, keepdim=True)

    @staticmethod
    def _lname(i):
        # official TF layer names: conv3d (the first layer has no numeric suffix)
        return 'conv3d' if i == 0 else f'conv3d_{i}'

    def forward(self, x, indexes=None):
        """SOUP-GAN forward.

        Accepted inputs:
          - (B, C, H, W) engine tensor: the C channels are treated as a stack
            of C grayscale slices (D = C)
          - (B, 1, D, H, W) torch volume order
          - (B, D, H, W, 1) official TF volume order (auto-permuted, output
            comes back in the same order)

        Intensities follow the official pipeline scale 0..10000
        (rescale_img(max_val=10000)); the keras "normalization" Lambda is an
        identity. indexes: optional (B, 5) attention weights - defaults to
        branch 0 (Z factor <= 2). Returns (B, 1, D, H, W) (or the TF order
        (B, D, H, W, 1) when given).
        """
        tf_order = False
        if x.dim() == 5 and x.shape[-1] == 1 and x.shape[1] != 1:
            tf_order = True
            x = x.permute(0, 4, 1, 2, 3)  # (B,D,H,W,1) -> (B,1,D,H,W)
        elif x.dim() == 4:
            x = x.unsqueeze(1)  # (B,C,H,W) -> (B,1,C,H,W): channels = slices
        if indexes is None:
            indexes = x.new_zeros(x.shape[0], self.num_branches)
            indexes[:, 0] = 1.0
        elif not torch.is_tensor(indexes):
            indexes = x.new_tensor(indexes)
        if indexes.dim() == 1:
            indexes = indexes[None, :]

        # identity normalization (official Lambda)
        normed = x

        # attention branch bank with per-branch residual
        branch_outs = []
        for first, mid, last in self.BRANCH_LAYERS:
            h = torch.relu(getattr(self, self._lname(first))(normed))
            h = torch.relu(getattr(self, self._lname(mid))(h))
            h = torch.relu(getattr(self, self._lname(last))(h))
            branch_outs.append((h + normed).squeeze(1))  # (B,D,H,W)
        branch_stack = torch.stack(branch_outs, dim=1)  # (B,5,D,H,W)
        base = self._blend(branch_stack, indexes)

        # refinement trunk: conv3d_15 + relu, then conv3d_16..conv3d_27 + relu
        # -> t holds activation_27
        t = torch.relu(self.conv3d_15(base))
        for i in self.TRUNK_LAYERS[1:]:
            t = torch.relu(getattr(self, self._lname(i))(t))

        # output heads, re-blended by the same indexes - the keras graph has
        # NO activation after the final 32->1 conv of each head (its output
        # goes straight to ExpandDims/Concatenate/Dot)
        head_outs = []
        for first, last in self.HEAD_LAYERS:
            h = torch.relu(getattr(self, self._lname(first))(t))
            h = getattr(self, self._lname(last))(h)
            head_outs.append(h.squeeze(1))  # (B,D,H,W)
        refined = self._blend(torch.stack(head_outs, dim=1), indexes)

        # global residual (AddV2_5) + identity output Lambda
        out = refined + base
        if tf_order:
            out = out.permute(0, 2, 3, 4, 1)  # (B,1,D,H,W) -> (B,D,H,W,1)
        return out


class SOUPGANArch(BaseSRArch):
    ARCH_NAME = 'soupgan'
    FAMILY = 'soupgan'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        # distinctive 5D conv3d signature under the official TF layer names
        if 'conv3d.weight' not in keys or 'conv3d.bias' not in keys:
            return 0.0
        if 'conv3d_37.weight' not in keys or 'conv3d_15.weight' not in keys:
            return 0.0
        w = state_dict['conv3d.weight']
        if w.dim() != 5 or w.shape[0] != 32 or w.shape[1] != 1:
            return 0.0
        conv_keys = [k for k in keys if k.startswith('conv3d_') and k.endswith('.weight')]
        if len(conv_keys) != 37:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        cfg = dict(num_feat=None, num_branches=5)
        cfg['num_feat'] = int(state_dict['conv3d.weight'].shape[0])
        cfg.update(overrides)
        model = SOUPGANNetwork(num_feat=cfg['num_feat'], num_branches=cfg['num_branches'])
        model.load_state_dict(state_dict, strict=True)
        return model


ARCH2_REGISTRY.register(SOUPGANArch)
