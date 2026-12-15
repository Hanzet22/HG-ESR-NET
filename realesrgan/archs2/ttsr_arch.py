"""
TTSR (Learning Texture Transformer Network for Image Super-Resolution), self-contained.

Transcribed from the MIT-licensed official implementation:
https://github.com/researchmm/TTSR (model/TTSR.py + model/MainNet.py +
model/SearchTransfer.py + model/LTE.py, and utils.py MeanShift)
- Yang, Chao, An, Zhe, Liu, Chen, Hu, Yun, Huang, Kai. "Learning Texture
  Transformer Network for Image Super-Resolution." CVPR 2020.

License: MIT License - "Copyright (c) 2022 Multimedia Research"
(the LICENSE file of researchmm/TTSR).

Module / parameter names are kept identical to the official code
(TTSR -> MainNet / LTE / LTE_copy / SearchTransfer) so checkpoints trained
with that codebase load with strict key matching:
  MainNet.SFE.conv_head.weight, MainNet.RB11.* / RB21.* / RB22.* / RB31.*,
  MainNet.merge_tail.*, LTE.slice{1,2,3}.* (VGG19 feature slices),
  LTE.sub_mean.*, LTE_copy.* (a frozen copy of LTE kept for the official
  transferal-perceptual-loss interface; it is refreshed from LTE at
  inference time and its weights ship inside the released checkpoints).

Official semantics kept:
- internal range [-1, 1]: the official model consumes (x / 127.5 - 1) RGB.
- the forward core takes FOUR tensors: lr (LR image), lrsr (bicubic
  upscaled LR), ref (reference image), refsr (bicubic upscaled ref).
- scale is fixed at 4 by the network topology (three PixelShuffle stages)
  and is not a run-time parameter.
- output is clamped to [-1, 1] by the official MergeTail; the pipeline
  forward maps back to [0, 1].

Pipeline compatibility (archs2 convention, [0, 1] in / [0, 1] out):
- forward(x, ref=None, refsr=None) runs the official core with lrsr
  computed by a MATLAB-style bicubic resize (half-pixel convention,
  a=-0.5 kernel, antialiased downscale - equivalent to the official PIL
  Image.BICUBIC preprocessing in dataset/cufed.py).
- when no reference image is supplied the model falls back to
  self-reference mode (ref = refsr = lrsr): the texture transformer
  searches inside the bicubic-upscaled LR itself. Texture transfer works
  best when a real reference is passed.
- the untouched official forward is exposed as forward_core(lr, lrsr,
  ref, refsr) and the transferal-perceptual branch as
  transferal_features(sr), both in official [-1, 1] range.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class MeanShift(nn.Conv2d):
    """Official TTSR utils.py MeanShift (EDSR-style), used inside LTE."""

    def __init__(self, rgb_range, rgb_mean, rgb_std, sign=-1):
        super(MeanShift, self).__init__(3, 3, kernel_size=1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1)
        self.weight.data.div_(std.view(3, 1, 1, 1))
        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean)
        self.bias.data.div_(std)
        self.weight.requires_grad = False
        self.bias.requires_grad = False


def conv1x1(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=1,
                     stride=stride, padding=0, bias=True)


def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3,
                     stride=stride, padding=1, bias=True)


class ResBlock(nn.Module):
    """Official TTSR MainNet ResBlock (ReLU, res_scale multiplier)."""

    def __init__(self, in_channels, out_channels, stride=1, downsample=None, res_scale=1):
        super(ResBlock, self).__init__()
        self.res_scale = res_scale
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)

    def forward(self, x):
        x1 = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = out * self.res_scale + x1
        return out


class SFE(nn.Module):
    def __init__(self, num_res_blocks, n_feats, res_scale):
        super(SFE, self).__init__()
        self.num_res_blocks = num_res_blocks
        self.conv_head = conv3x3(3, n_feats)

        self.RBs = nn.ModuleList()
        for i in range(self.num_res_blocks):
            self.RBs.append(ResBlock(in_channels=n_feats, out_channels=n_feats,
                                     res_scale=res_scale))

        self.conv_tail = conv3x3(n_feats, n_feats)

    def forward(self, x):
        x = F.relu(self.conv_head(x))
        x1 = x
        for i in range(self.num_res_blocks):
            x = self.RBs[i](x)
        x = self.conv_tail(x)
        x = x + x1
        return x


class CSFI2(nn.Module):
    def __init__(self, n_feats):
        super(CSFI2, self).__init__()
        self.conv12 = conv1x1(n_feats, n_feats)
        self.conv21 = conv3x3(n_feats, n_feats, 2)

        self.conv_merge1 = conv3x3(n_feats * 2, n_feats)
        self.conv_merge2 = conv3x3(n_feats * 2, n_feats)

    def forward(self, x1, x2):
        x12 = F.interpolate(x1, scale_factor=2, mode='bicubic')
        x12 = F.relu(self.conv12(x12))
        x21 = F.relu(self.conv21(x2))

        x1 = F.relu(self.conv_merge1(torch.cat((x1, x21), dim=1)))
        x2 = F.relu(self.conv_merge2(torch.cat((x2, x12), dim=1)))

        return x1, x2


class CSFI3(nn.Module):
    def __init__(self, n_feats):
        super(CSFI3, self).__init__()
        self.conv12 = conv1x1(n_feats, n_feats)
        self.conv13 = conv1x1(n_feats, n_feats)

        self.conv21 = conv3x3(n_feats, n_feats, 2)
        self.conv23 = conv1x1(n_feats, n_feats)

        self.conv31_1 = conv3x3(n_feats, n_feats, 2)
        self.conv31_2 = conv3x3(n_feats, n_feats, 2)
        self.conv32 = conv3x3(n_feats, n_feats, 2)

        self.conv_merge1 = conv3x3(n_feats * 3, n_feats)
        self.conv_merge2 = conv3x3(n_feats * 3, n_feats)
        self.conv_merge3 = conv3x3(n_feats * 3, n_feats)

    def forward(self, x1, x2, x3):
        x12 = F.interpolate(x1, scale_factor=2, mode='bicubic')
        x12 = F.relu(self.conv12(x12))
        x13 = F.interpolate(x1, scale_factor=4, mode='bicubic')
        x13 = F.relu(self.conv13(x13))

        x21 = F.relu(self.conv21(x2))
        x23 = F.interpolate(x2, scale_factor=2, mode='bicubic')
        x23 = F.relu(self.conv23(x23))

        x31 = F.relu(self.conv31_1(x3))
        x31 = F.relu(self.conv31_2(x31))
        x32 = F.relu(self.conv32(x3))

        x1 = F.relu(self.conv_merge1(torch.cat((x1, x21, x31), dim=1)))
        x2 = F.relu(self.conv_merge2(torch.cat((x2, x12, x32), dim=1)))
        x3 = F.relu(self.conv_merge3(torch.cat((x3, x13, x23), dim=1)))

        return x1, x2, x3


class MergeTail(nn.Module):
    def __init__(self, n_feats):
        super(MergeTail, self).__init__()
        self.conv13 = conv1x1(n_feats, n_feats)
        self.conv23 = conv1x1(n_feats, n_feats)
        self.conv_merge = conv3x3(n_feats * 3, n_feats)
        self.conv_tail1 = conv3x3(n_feats, n_feats // 2)
        self.conv_tail2 = conv1x1(n_feats // 2, 3)

    def forward(self, x1, x2, x3):
        x13 = F.interpolate(x1, scale_factor=4, mode='bicubic')
        x13 = F.relu(self.conv13(x13))
        x23 = F.interpolate(x2, scale_factor=2, mode='bicubic')
        x23 = F.relu(self.conv23(x23))

        x = F.relu(self.conv_merge(torch.cat((x3, x13, x23), dim=1)))
        x = self.conv_tail1(x)
        x = self.conv_tail2(x)
        x = torch.clamp(x, -1, 1)

        return x


class MainNet(nn.Module):
    def __init__(self, num_res_blocks, n_feats, res_scale):
        super(MainNet, self).__init__()
        self.num_res_blocks = num_res_blocks  ### a list containing number of resblocks of different stages
        self.n_feats = n_feats

        self.SFE = SFE(self.num_res_blocks[0], n_feats, res_scale)

        ### stage11
        self.conv11_head = conv3x3(256 + n_feats, n_feats)
        self.RB11 = nn.ModuleList()
        for i in range(self.num_res_blocks[1]):
            self.RB11.append(ResBlock(in_channels=n_feats, out_channels=n_feats,
                                      res_scale=res_scale))
        self.conv11_tail = conv3x3(n_feats, n_feats)

        ### subpixel 1 -> 2
        self.conv12 = conv3x3(n_feats, n_feats * 4)
        self.ps12 = nn.PixelShuffle(2)

        ### stage21, 22
        self.conv22_head = conv3x3(128 + n_feats, n_feats)

        self.ex12 = CSFI2(n_feats)

        self.RB21 = nn.ModuleList()
        self.RB22 = nn.ModuleList()
        for i in range(self.num_res_blocks[2]):
            self.RB21.append(ResBlock(in_channels=n_feats, out_channels=n_feats,
                                      res_scale=res_scale))
            self.RB22.append(ResBlock(in_channels=n_feats, out_channels=n_feats,
                                      res_scale=res_scale))

        self.conv21_tail = conv3x3(n_feats, n_feats)
        self.conv22_tail = conv3x3(n_feats, n_feats)

        ### subpixel 2 -> 3
        self.conv23 = conv3x3(n_feats, n_feats * 4)
        self.ps23 = nn.PixelShuffle(2)

        ### stage31, 32, 33
        self.conv33_head = conv3x3(64 + n_feats, n_feats)

        self.ex123 = CSFI3(n_feats)

        self.RB31 = nn.ModuleList()
        self.RB32 = nn.ModuleList()
        self.RB33 = nn.ModuleList()
        for i in range(self.num_res_blocks[3]):
            self.RB31.append(ResBlock(in_channels=n_feats, out_channels=n_feats,
                                      res_scale=res_scale))
            self.RB32.append(ResBlock(in_channels=n_feats, out_channels=n_feats,
                                      res_scale=res_scale))
            self.RB33.append(ResBlock(in_channels=n_feats, out_channels=n_feats,
                                      res_scale=res_scale))

        self.conv31_tail = conv3x3(n_feats, n_feats)
        self.conv32_tail = conv3x3(n_feats, n_feats)
        self.conv33_tail = conv3x3(n_feats, n_feats)

        self.merge_tail = MergeTail(n_feats)

    def forward(self, x, S=None, T_lv3=None, T_lv2=None, T_lv1=None):
        ### shallow feature extraction
        x = self.SFE(x)

        ### stage11
        x11 = x

        ### soft-attention
        x11_res = x11
        x11_res = torch.cat((x11_res, T_lv3), dim=1)
        x11_res = self.conv11_head(x11_res)
        x11_res = x11_res * S
        x11 = x11 + x11_res

        x11_res = x11

        for i in range(self.num_res_blocks[1]):
            x11_res = self.RB11[i](x11_res)
        x11_res = self.conv11_tail(x11_res)
        x11 = x11 + x11_res

        ### stage21, 22
        x21 = x11
        x21_res = x21
        x22 = self.conv12(x11)
        x22 = F.relu(self.ps12(x22))

        ### soft-attention
        x22_res = x22
        x22_res = torch.cat((x22_res, T_lv2), dim=1)
        x22_res = self.conv22_head(x22_res)
        x22_res = x22_res * F.interpolate(S, scale_factor=2, mode='bicubic')
        x22 = x22 + x22_res

        x22_res = x22

        x21_res, x22_res = self.ex12(x21_res, x22_res)

        for i in range(self.num_res_blocks[2]):
            x21_res = self.RB21[i](x21_res)
            x22_res = self.RB22[i](x22_res)

        x21_res = self.conv21_tail(x21_res)
        x22_res = self.conv22_tail(x22_res)
        x21 = x21 + x21_res
        x22 = x22 + x22_res

        ### stage31, 32, 33
        x31 = x21
        x31_res = x31
        x32 = x22
        x32_res = x32
        x33 = self.conv23(x22)
        x33 = F.relu(self.ps23(x33))

        ### soft-attention
        x33_res = x33
        x33_res = torch.cat((x33_res, T_lv1), dim=1)
        x33_res = self.conv33_head(x33_res)
        x33_res = x33_res * F.interpolate(S, scale_factor=4, mode='bicubic')
        x33 = x33 + x33_res

        x33_res = x33

        x31_res, x32_res, x33_res = self.ex123(x31_res, x32_res, x33_res)

        for i in range(self.num_res_blocks[3]):
            x31_res = self.RB31[i](x31_res)
            x32_res = self.RB32[i](x32_res)
            x33_res = self.RB33[i](x33_res)

        x31_res = self.conv31_tail(x31_res)
        x32_res = self.conv32_tail(x32_res)
        x33_res = self.conv33_tail(x33_res)
        x31 = x31 + x31_res
        x32 = x32 + x32_res
        x33 = x33 + x33_res

        x = self.merge_tail(x31, x32, x33)

        return x


class SearchTransfer(nn.Module):
    def __init__(self):
        super(SearchTransfer, self).__init__()

    def bis(self, input, dim, index):
        # batch index select
        # input: [N, ?, ?, ...]
        # dim: scalar > 0
        # index: [N, idx]
        views = [input.size(0)] + [1 if i != dim else -1 for i in range(1, len(input.size()))]
        expanse = list(input.size())
        expanse[0] = -1
        expanse[dim] = -1
        index = index.view(views).expand(expanse)
        return torch.gather(input, dim, index)

    def forward(self, lrsr_lv3, refsr_lv3, ref_lv1, ref_lv2, ref_lv3):
        ### search
        lrsr_lv3_unfold = F.unfold(lrsr_lv3, kernel_size=(3, 3), padding=1)
        refsr_lv3_unfold = F.unfold(refsr_lv3, kernel_size=(3, 3), padding=1)
        refsr_lv3_unfold = refsr_lv3_unfold.permute(0, 2, 1)

        refsr_lv3_unfold = F.normalize(refsr_lv3_unfold, dim=2)  # [N, Hr*Wr, C*k*k]
        lrsr_lv3_unfold = F.normalize(lrsr_lv3_unfold, dim=1)  # [N, C*k*k, H*W]

        R_lv3 = torch.bmm(refsr_lv3_unfold, lrsr_lv3_unfold)  # [N, Hr*Wr, H*W]
        R_lv3_star, R_lv3_star_arg = torch.max(R_lv3, dim=1)  # [N, H*W]

        ### transfer
        ref_lv3_unfold = F.unfold(ref_lv3, kernel_size=(3, 3), padding=1)
        ref_lv2_unfold = F.unfold(ref_lv2, kernel_size=(6, 6), padding=2, stride=2)
        ref_lv1_unfold = F.unfold(ref_lv1, kernel_size=(12, 12), padding=4, stride=4)

        T_lv3_unfold = self.bis(ref_lv3_unfold, 2, R_lv3_star_arg)
        T_lv2_unfold = self.bis(ref_lv2_unfold, 2, R_lv3_star_arg)
        T_lv1_unfold = self.bis(ref_lv1_unfold, 2, R_lv3_star_arg)

        T_lv3 = F.fold(T_lv3_unfold, output_size=lrsr_lv3.size()[-2:], kernel_size=(3, 3), padding=1) / (3. * 3.)
        T_lv2 = F.fold(T_lv2_unfold, output_size=(lrsr_lv3.size(2) * 2, lrsr_lv3.size(3) * 2), kernel_size=(6, 6),
                       padding=2, stride=2) / (3. * 3.)
        T_lv1 = F.fold(T_lv1_unfold, output_size=(lrsr_lv3.size(2) * 4, lrsr_lv3.size(3) * 4), kernel_size=(12, 12),
                       padding=4, stride=4) / (3. * 3.)

        S = R_lv3_star.view(R_lv3_star.size(0), 1, lrsr_lv3.size(2), lrsr_lv3.size(3))

        return S, T_lv3, T_lv2, T_lv1


class LTE(torch.nn.Module):
    """Official TTSR LTE: VGG19 feature slices + MeanShift.

    The official code builds the slices from torchvision's
    vgg19(pretrained=True).features; this transcription declares the exact
    same layer sequence (features[0:2], [2:7], [7:12], registered under
    their original vgg indices) directly so no 550 MB pretrained download
    is triggered at build time - the conv weights then come from the
    checkpoint with strict key matching (slice1.0 / slice2.2 / slice2.5 /
    slice3.7 / slice3.10), identical to what the official model saves.
    """

    def __init__(self, requires_grad=True, rgb_range=1):
        super(LTE, self).__init__()

        ### VGG19 features[0:12] replicated without the pretrained download.
        ### The official code adds the torchvision vgg19 feature modules to the
        ### slices with their ORIGINAL indices (add_module(str(x), ...)), so
        ### checkpoint keys are slice2.2 / slice2.5 / slice3.7 / slice3.10 -
        ### exactly replicated here.
        vgg_features = [
            nn.Conv2d(3, 64, kernel_size=3, padding=1),     # features[0]
            nn.ReLU(inplace=True),                          # features[1]
            nn.Conv2d(64, 64, kernel_size=3, padding=1),    # features[2]
            nn.ReLU(inplace=True),                          # features[3]
            nn.MaxPool2d(kernel_size=2, stride=2),          # features[4]
            nn.Conv2d(64, 128, kernel_size=3, padding=1),   # features[5]
            nn.ReLU(inplace=True),                          # features[6]
            nn.Conv2d(128, 128, kernel_size=3, padding=1),  # features[7]
            nn.ReLU(inplace=True),                          # features[8]
            nn.MaxPool2d(kernel_size=2, stride=2),          # features[9]
            nn.Conv2d(128, 256, kernel_size=3, padding=1),  # features[10]
            nn.ReLU(inplace=True),                          # features[11]
        ]

        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()

        for x in range(2):
            self.slice1.add_module(str(x), vgg_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_features[x])
        if not requires_grad:
            for param in self.slice1.parameters():
                param.requires_grad = requires_grad
            for param in self.slice2.parameters():
                param.requires_grad = requires_grad
            for param in self.slice3.parameters():
                param.requires_grad = requires_grad

        vgg_mean = (0.485, 0.456, 0.406)
        vgg_std = (0.229 * rgb_range, 0.224 * rgb_range, 0.225 * rgb_range)
        self.sub_mean = MeanShift(rgb_range, vgg_mean, vgg_std)

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.slice1(x)
        x_lv1 = x
        x = self.slice2(x)
        x_lv2 = x
        x = self.slice3(x)
        x_lv3 = x
        return x_lv1, x_lv2, x_lv3


class TTSR(nn.Module):
    """Official TTSR wrapper, unchanged in structure (MainNet + LTE + LTE_copy
    + SearchTransfer). forward() adds the archs2 [0, 1] pipeline mode on top
    of the untouched official core."""

    def __init__(self, num_res_blocks, n_feats, res_scale):
        super(TTSR, self).__init__()
        self.num_res_blocks = num_res_blocks  # list of 4 stage block counts
        self.n_feats = n_feats
        self.res_scale = res_scale
        self.scale = 4  # fixed by the three-stage PixelShuffle topology
        self.MainNet = MainNet(num_res_blocks=self.num_res_blocks, n_feats=self.n_feats,
                               res_scale=self.res_scale)
        self.LTE = LTE(requires_grad=True)
        self.LTE_copy = LTE(requires_grad=False)  ### used in transferal perceptual loss
        self.SearchTransfer = SearchTransfer()

    # ------------------------------------------------------------------
    # archs2 pipeline mode: [0, 1] in, [0, 1] out, optional reference
    # ------------------------------------------------------------------
    def forward(self, x, ref=None, refsr=None):
        """Pipeline forward.

        x: LR image in [0, 1] (B, 3, H, W), H and W divisible by 4 (the
        official CUFED preprocessing crops to multiples of 4).
        ref: optional reference image in [0, 1] at its own size (Hr, Wr
        divisible by 4, any size). Defaults to self-reference mode, which
        uses the bicubic-upscaled LR (lrsr) as its own reference - the
        same role the official LR_sr plays when no external reference
        exists.
        refsr: optional precomputed counterpart of ref (the official
        Ref_sr = bicubic-down x4 then bicubic-up x4 round trip of Ref).
        When ref is given without refsr, the round trip is computed here
        with the same MATLAB-style bicubic used for lrsr.
        """
        if x.dim() != 4 or x.shape[1] != 3:
            raise ValueError(f'TTSR expects an RGB tensor (B, 3, H, W), got {tuple(x.shape)}')
        h, w = x.shape[-2:]
        if h % 4 or w % 4:
            raise ValueError('TTSR requires input H and W divisible by 4 '
                             f'(official CUFED preprocessing crops to multiples of 4), got {h}x{w}')

        lr = x * 2. - 1.
        lrsr = mat_bicubic_resize(lr, self.scale)
        if ref is None:
            ref_in = lrsr
            refsr_in = lrsr
        else:
            rh, rw = ref.shape[-2:]
            if rh % 4 or rw % 4:
                raise ValueError('TTSR reference H and W must be divisible by 4')
            ref_in = ref * 2. - 1.
            if refsr is None:
                # official Ref_sr construction: bicubic down x4, up x4
                refsr_in = mat_bicubic_resize(mat_bicubic_resize(ref_in, 1 / self.scale), self.scale)
            else:
                refsr_in = refsr * 2. - 1.

        sr = self.forward_core(lr, lrsr, ref_in, refsr_in)
        return (sr + 1.) / 2.

    # ------------------------------------------------------------------
    # untouched official interface ([-1, 1] tensors)
    # ------------------------------------------------------------------
    def forward_core(self, lr=None, lrsr=None, ref=None, refsr=None):
        _, _, lrsr_lv3 = self.LTE((lrsr.detach() + 1.) / 2.)
        _, _, refsr_lv3 = self.LTE((refsr.detach() + 1.) / 2.)

        ref_lv1, ref_lv2, ref_lv3 = self.LTE((ref.detach() + 1.) / 2.)

        S, T_lv3, T_lv2, T_lv1 = self.SearchTransfer(lrsr_lv3, refsr_lv3, ref_lv1, ref_lv2, ref_lv3)

        sr = self.MainNet(lr, S, T_lv3, T_lv2, T_lv1)

        return sr

    def transferal_features(self, sr):
        """Official transferal-perceptual-loss branch: refresh LTE_copy from
        LTE and return its three feature levels for (sr + 1) / 2."""
        self.LTE_copy.load_state_dict(self.LTE.state_dict())
        sr_lv1, sr_lv2, sr_lv3 = self.LTE_copy((sr + 1.) / 2.)
        return sr_lv1, sr_lv2, sr_lv3


def mat_bicubic_resize(x, scale, antialias=True):
    """MATLAB-style bicubic resize (half-pixel convention, a=-0.5 kernel,
    replicate-clamped borders, antialiased support scaling for downscaling)
    - the tensor equivalent of the official TTSR preprocessing
    `Image.fromarray(...).resize((w, h), Image.BICUBIC)` in dataset/cufed.py,
    which produces both LR (downscale, antialiased) and LR_sr / Ref_sr
    (upscale + down-then-up round trip)."""
    import math

    if scale == 1:
        return x
    if scale > 1:
        antialias = False

    def _cubic(t):
        absx = t.abs()
        absx2 = absx * absx
        absx3 = absx2 * absx
        return ((1.5 * absx3 - 2.5 * absx2 + 1.) * (absx <= 1.).to(absx.dtype)
                + (-0.5 * absx3 + 2.5 * absx2 - 4. * absx + 2.)
                * ((absx > 1.) & (absx <= 2.)).to(absx.dtype))

    def _weights_indices(in_length, out_length, scale):
        kernel_width = 4.0  # bicubic
        if scale < 1 and antialias:
            kernel_width = kernel_width / scale
        u = (torch.linspace(1, out_length, out_length) / scale
             + 0.5 * (1 - 1 / scale))
        left = torch.floor(u - kernel_width / 2)
        p = int(math.ceil(kernel_width)) + 2
        indices = left.view(out_length, 1).expand(out_length, p) \
            + torch.linspace(0, p - 1, p).view(1, p).expand(out_length, p)
        distance_to_center = u.view(out_length, 1).expand(out_length, p) - indices
        if scale < 1 and antialias:
            weights = scale * _cubic(distance_to_center.view(-1, 1)).view(out_length, p)
        else:
            weights = _cubic(distance_to_center.view(-1, 1)).view(out_length, p)
        weights = weights / weights.sum(dim=1, keepdim=True)
        indices = indices.clamp(0, in_length - 1).long()
        return weights, indices  # (out, P)

    b, c, h, w = x.shape
    out_h, out_w = int(round(h * scale)), int(round(w * scale))

    weights, indices = _weights_indices(w, out_w, scale)
    xr = x.index_select(3, indices.reshape(-1)).view(b, c, h, out_w, indices.shape[1])
    out = (xr * weights.view(1, 1, 1, out_w, indices.shape[1]).to(x.dtype)).sum(-1)

    weights, indices = _weights_indices(h, out_h, scale)
    yr = out.index_select(2, indices.reshape(-1)).view(b, c, out_h, indices.shape[1], out_w)
    out = (yr * weights.view(1, 1, out_h, indices.shape[1], 1).to(out.dtype)).sum(-2)

    return out


class TTSRArch(BaseSRArch):
    ARCH_NAME = 'ttsr'
    FAMILY = 'reference-based (texture transformer)'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'MainNet.SFE.conv_head.weight',
            'MainNet.conv11_head.weight',
            'MainNet.conv22_head.weight',
            'MainNet.conv33_head.weight',
            'MainNet.merge_tail.conv_merge.weight',
            'LTE.slice1.0.weight',
            'LTE.slice2.2.weight',
            'LTE.slice2.5.weight',
            'LTE.slice3.7.weight',
            'LTE.slice3.10.weight',
            'LTE.sub_mean.weight',
            'LTE_copy.slice1.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if state_dict['MainNet.SFE.conv_head.weight'].dim() != 4 \
                or state_dict['MainNet.SFE.conv_head.weight'].shape[2] != 3:
            return 0.0
        if state_dict['LTE.slice1.0.weight'].shape != (64, 3, 3, 3):
            return 0.0
        if state_dict['LTE.slice3.7.weight'].shape[1] != 128:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        sd = state_dict

        def count_blocks(prefix):
            pos = len(prefix.rstrip('.').split('.'))
            return len({int(k.split('.')[pos]) for k in sd.keys()
                        if k.startswith(prefix) and k.split('.')[pos].isdigit()
                        and k.endswith('.conv1.weight')})

        n_feats = sd['MainNet.SFE.conv_head.weight'].shape[0]
        num_res_blocks = [
            count_blocks('MainNet.SFE.RBs.'),
            count_blocks('MainNet.RB11.'),
            count_blocks('MainNet.RB21.'),
            count_blocks('MainNet.RB31.'),
        ]
        if any(n == 0 for n in num_res_blocks):
            raise ValueError(f'TTSR checkpoint has an unexpected block layout: {num_res_blocks}')
        # res_scale is a plain python float on the official ResBlocks and is
        # therefore NOT recoverable from a checkpoint - released TTSR models
        # use the official default 1.0.
        res_scale = overrides.pop('res_scale', 1.0)

        cfg = dict(num_res_blocks=num_res_blocks, n_feats=n_feats, res_scale=res_scale)
        cfg.update(overrides)

        model = TTSR(**cfg)
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model


ARCH2_REGISTRY.register(TTSRArch)
