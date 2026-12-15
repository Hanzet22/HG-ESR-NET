"""
ClassSR (class-routed SR - data-characteristic routing), self-contained.

Transcribed from the official implementation:
https://github.com/Xiangtaokong/ClassSR (codes/models/archs/classSR_rcan_arch.py
+ RCAN_arch.py + arch_util.py)
- Kong, Xiangtao, Zhao, Xiangyuan, Jiang, Ting, Chang, Xiaokang, Ma, Lu,
  Zhang, Shengjin, Lu, Yapeng, Zhang, Yulun, Zuo, Wangmeng. "ClassSR:
  A General Framework to Accelerate Super-Resolution Networks by Data
  Characteristic." CVPR 2021.

LICENSE STATUS: the official repository carries NO LICENSE file (checked
December 2026 via the GitHub API) - all rights reserved by default.
**NON-COMMERCIAL flagged**, exactly like the MWCNN entry: implemented on the
owner's explicit call, but do not use ClassSR arch code or checkpoints in a
commercial product before clearing it with the authors.

Module / parameter names are kept identical to the official code so released
ClassSR checkpoints load with strict key matching:
  classifier.CondNet.{0,2,4,6,8}.weight + classifier.lastOut.{weight,bias}
  net{1,2,3}.{sub_mean,add_mean,head,body,tail}.*   (three RCAN variants,
    n_feats 36 / 50 / 64, n_resgroups=10, n_resblocks=20, reduction=16)

Official semantics kept:
- inputs in [0, 1]: the official test path loads LR images as
  float32/255; the RCAN MeanShift uses the DIV2K RGB mean with
  rgb_range=1, and the classifier consumes x / 255. exactly as in the
  official forward().
- inference (official is_train=False path): EVERY sample is classified
  independently and routed HARD to exactly one of the three RCAN nets
  (easy -> net1 36f, medium -> net2 50f, hard -> net3 64f); the softmax
  class probabilities are returned alongside the output.
- the official is_train=True path (soft blend p1*out1 + p2*out2 + p3*out3)
  is exposed as forward_blend(x) - useful as a quality/uncertainty signal.
- scale is fixed at 4 by the official topology.

The heavy routing (one net per sub-image) is what makes ClassSR an
efficiency family: on large images the easy tiles never touch the big
64-feature network.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


def initialize_weights(net_l, scale=1):
    """Official arch_util.initialize_weights."""
    import torch.nn.init as init
    if not isinstance(net_l, list):
        net_l = [net_l]
    for net in net_l:
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                m.weight.data *= scale  # for residual block
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias.data, 0.0)


def default_conv(in_channels, out_channels, kernel_size, bias=True):
    """Official arch_util.default_conv."""
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size // 2), bias=bias)


class MeanShift(nn.Conv2d):
    """Official arch_util.MeanShift (EDSR-style)."""

    def __init__(self, rgb_range, rgb_mean, rgb_std, sign=-1):
        super(MeanShift, self).__init__(3, 3, kernel_size=1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1)
        self.weight.data.div_(std.view(3, 1, 1, 1))
        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean)
        self.bias.data.div_(std)
        self.requires_grad = False


## Channel Attention (CA) Layer
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()
        # global average pooling: feature --> point
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # feature channel downscale and upscale --> channel weight
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


## Residual Channel Attention Block (RCAB)
class RCAB(nn.Module):
    def __init__(
            self, conv, n_feat, kernel_size, reduction,
            bias=True, bn=False, act=nn.ReLU(True), res_scale=1):
        super(RCAB, self).__init__()
        modules_body = []
        for i in range(2):
            modules_body.append(conv(n_feat, n_feat, kernel_size, bias=bias))
            if bn: modules_body.append(nn.BatchNorm2d(n_feat))
            if i == 0: modules_body.append(act)
        modules_body.append(CALayer(n_feat, reduction))
        self.body = nn.Sequential(*modules_body)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x)
        res += x
        return res


## Residual Group (RG)
class ResidualGroup(nn.Module):
    def __init__(self, conv, n_feat, kernel_size, reduction, act, res_scale, n_resblocks):
        super(ResidualGroup, self).__init__()
        modules_body = [
            RCAB(
                conv, n_feat, kernel_size, reduction, bias=True, bn=False, act=nn.ReLU(True), res_scale=1)
            for _ in range(n_resblocks)]
        modules_body.append(conv(n_feat, n_feat, kernel_size))
        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res


class Upsampler(nn.Sequential):
    def __init__(self, conv, scale, n_feat, bn=False, act=False, bias=True):
        m = []
        if (scale & (scale - 1)) == 0:    # Is scale = 2^n?
            for _ in range(int(math.log(scale, 2))):
                m.append(conv(n_feat, 4 * n_feat, 3, bias))
                m.append(nn.PixelShuffle(2))
                if bn: m.append(nn.BatchNorm2d(n_feat))
                if act: m.append(act())
        elif scale == 3:
            m.append(conv(n_feat, 9 * n_feat, 3, bias))
            m.append(nn.PixelShuffle(3))
            if bn: m.append(nn.BatchNorm2d(n_feat))
            if act: m.append(act())
        else:
            raise NotImplementedError

        super(Upsampler, self).__init__(*m)


## Residual Channel Attention Network (RCAN)
class RCAN(nn.Module):
    ''' modified RCAN '''

    def __init__(self, n_resgroups, n_resblocks, n_feats, res_scale, n_colors, rgb_range, scale, reduction,
                 conv=default_conv):
        super(RCAN, self).__init__()

        n_resgroups = n_resgroups
        n_resblocks = n_resblocks
        n_feats = n_feats
        kernel_size = 3
        reduction = reduction
        scale = scale
        act = nn.ReLU(True)

        # RGB mean for DIV2K
        rgb_mean = (0.4488, 0.4371, 0.4040)
        rgb_std = (1.0, 1.0, 1.0)
        self.sub_mean = MeanShift(rgb_range, rgb_mean, rgb_std)

        # define head module
        modules_head = [conv(n_colors, n_feats, kernel_size)]

        # define body module
        modules_body = [
            ResidualGroup(
                conv, n_feats, kernel_size, reduction, act=act, res_scale=res_scale, n_resblocks=n_resblocks)
            for _ in range(n_resgroups)]

        modules_body.append(conv(n_feats, n_feats, kernel_size))

        # define tail module
        modules_tail = [
            Upsampler(conv, scale, n_feats, act=False),
            conv(n_feats, n_colors, kernel_size)]

        self.add_mean = MeanShift(rgb_range, rgb_mean, rgb_std, 1)

        self.head = nn.Sequential(*modules_head)
        self.body = nn.Sequential(*modules_body)
        self.tail = nn.Sequential(*modules_tail)

        initialize_weights([self.head, self.body, self.tail], 0.1)

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.head(x)

        res = self.body(x)
        res += x

        x = self.tail(res)
        x = self.add_mean(x)

        return x


class Classifier(nn.Module):
    """Official ClassSR Classifier (CondNet + lastOut)."""

    def __init__(self, in_nc=3, n_classes=3):
        super(Classifier, self).__init__()
        self.lastOut = nn.Linear(32, n_classes)

        # Condition network
        self.CondNet = nn.Sequential(nn.Conv2d(in_nc, 128, 4, 4), nn.LeakyReLU(0.1, True),
                                     nn.Conv2d(128, 128, 1), nn.LeakyReLU(0.1, True),
                                     nn.Conv2d(128, 128, 1), nn.LeakyReLU(0.1, True),
                                     nn.Conv2d(128, 128, 1), nn.LeakyReLU(0.1, True),
                                     nn.Conv2d(128, 32, 1))
        initialize_weights([self.CondNet], 0.1)

    def forward(self, x):
        out = self.CondNet(x)
        out = nn.AvgPool2d(out.size()[2])(out)
        out = out.view(out.size(0), -1)
        out = self.lastOut(out)
        return out


class classSR_3class_rcan(nn.Module):
    """Official classSR_3class_rcan. forward() adds the archs2 [0, 1]
    pipeline mode on top of the untouched official routing."""

    def __init__(self, in_nc=3, out_nc=3, n_feats=(36, 50, 64),
                 n_resgroups=10, n_resblocks=20, reduction=16, scale=4, n_classes=3):
        super(classSR_3class_rcan, self).__init__()
        self.upscale = scale
        self.scale = scale
        self.n_classes = n_classes
        self.classifier = Classifier(in_nc=in_nc, n_classes=n_classes)

        rcans = []
        for nf in n_feats:
            rcans.append(RCAN(n_resgroups=n_resgroups, n_resblocks=n_resblocks, n_feats=nf, res_scale=1,
                              n_colors=in_nc, rgb_range=1,
                              scale=scale, reduction=reduction))
        self.net1, self.net2, self.net3 = rcans

    # ------------------------------------------------------------------
    # archs2 pipeline mode: [0, 1] in, [0, 1] out, per-sample hard routing
    # (official is_train=False path, batch loop kept for bit-exactness)
    # ------------------------------------------------------------------
    def forward(self, x):
        """x in [0, 1] (B, 3, H, W); H and W must be divisible by 4
        (ClassSR tiles sub-images in multiples of the scale)."""
        if x.dim() != 4 or x.shape[1] != 3:
            raise ValueError(f'ClassSR expects an RGB tensor (B, 3, H, W), got {tuple(x.shape)}')
        h, w = x.shape[-2:]
        if h % 4 or w % 4:
            raise ValueError('ClassSR requires input H and W divisible by 4 '
                             '(the official pipeline tiles sub-images in multiples of the scale)')

        outs = []
        for i in range(x.shape[0]):
            class_type = self.classifier(x[i].unsqueeze(0) / 255.)
            flag = torch.max(class_type, 1)[1].data.squeeze()
            if flag == 0:
                out = self.net1(x[i].unsqueeze(0))
            elif flag == 1:
                out = self.net2(x[i].unsqueeze(0))
            elif flag == 2:
                out = self.net3(x[i].unsqueeze(0))
            else:  # released checkpoints are 3-class; be explicit about anything else
                raise ValueError(f'ClassSR classifier produced class {flag} (only 3 routes exist)')
            outs.append(out)
        return torch.cat(outs, 0)

    def classify(self, x):
        """Official class probabilities per sample (the routing signal)."""
        p = F.softmax(self.classifier(x / 255.), dim=1)
        return p

    def forward_blend(self, x):
        """Official is_train=True path: softmax-blend of all three nets
        (soft routing - deterministic, also usable as an ensemble)."""
        p = self.classify(x)
        p = p.view(p.shape[0], 3, 1, 1, 1)
        out1 = self.net1(x)
        out2 = self.net2(x)
        out3 = self.net3(x)
        stacked = torch.stack([out1, out2, out3], dim=1)
        return (p * stacked).sum(dim=1)

    # ------------------------------------------------------------------
    # untouched official interface
    # ------------------------------------------------------------------
    def forward_official(self, x, is_train):
        """The official forward(), unchanged (x at the official scale)."""
        if is_train:
            self.net1.eval()
            self.net2.eval()
            self.net3.eval()
            class_type = self.classifier(x / 255.)
            p = F.softmax(class_type, dim=1)
            out1 = self.net1(x)
            out2 = self.net2(x)
            out3 = self.net3(x)

            p1 = p[:, 0].unsqueeze(1).unsqueeze(2).unsqueeze(3)
            p2 = p[:, 1].unsqueeze(1).unsqueeze(2).unsqueeze(3)
            p3 = p[:, 2].unsqueeze(1).unsqueeze(2).unsqueeze(3)
            out = p1 * out1 + p2 * out2 + p3 * out3
            return out, p
        else:
            out_res = None
            type_res = None
            for i in range(len(x)):
                class_type = self.classifier(x[i].unsqueeze(0) / 255.)
                flag = torch.max(class_type, 1)[1].data.squeeze()
                p = F.softmax(class_type, dim=1)
                if flag == 0:
                    out = self.net1(x[i].unsqueeze(0))
                elif flag == 1:
                    out = self.net2(x[i].unsqueeze(0))
                elif flag == 2:
                    out = self.net3(x[i].unsqueeze(0))
                if i == 0:
                    out_res = out
                    type_res = p
                else:
                    out_res = torch.cat((out_res, out), 0)
                    type_res = torch.cat((type_res, p), 0)
            return out_res, type_res


class ClassSRArch(BaseSRArch):
    ARCH_NAME = 'classsr'
    FAMILY = 'class-routed efficient SR (no official license - NON-COMMERCIAL)'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'classifier.CondNet.0.weight',
            'classifier.lastOut.weight',
            'net1.head.0.weight',
            'net2.head.0.weight',
            'net3.head.0.weight',
            'net1.tail.0.0.weight',
            'net1.sub_mean.weight',
            'net1.add_mean.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if state_dict['classifier.lastOut.weight'].shape[1] != 32:
            return 0.0
        # three nets with DIFFERENT widths (36/50/64 on the official models)
        nf1 = state_dict['net1.head.0.weight'].shape[0]
        nf2 = state_dict['net2.head.0.weight'].shape[0]
        nf3 = state_dict['net3.head.0.weight'].shape[0]
        if not (nf1 < nf2 < nf3):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        sd = state_dict

        def count(prefix):
            return len({int(k.split('.')[2]) for k in sd.keys()
                        if k.startswith(prefix) and k.split('.')[2].isdigit()})

        n_resgroups = count('net1.body.') - 1  # last body entry is the trailing conv
        if n_resgroups <= 0:
            raise ValueError(f'ClassSR checkpoint has an unexpected body layout ({n_resgroups} groups)')
        # RCABs inside the first group (index 0)
        n_resblocks = len({int(k.split('.')[4]) for k in sd.keys()
                           if k.startswith('net1.body.0.body.') and k.split('.')[4].isdigit()
                           and k.endswith('.conv_du.0.weight')})
        n_feats = tuple(sd[f'net{i}.head.0.weight'].shape[0] for i in (1, 2, 3))
        # infer reduction from net3 (the widest net): 64 -> 4 means 16; the
        # narrow nets use floor division (36 // 16 == 2) which would
        # back-solve to a wrong 18
        reduction = sd['net3.head.0.weight'].shape[0] // sd['net3.body.0.body.0.body.3.conv_du.0.weight'].shape[0]
        n_classes = sd['classifier.lastOut.weight'].shape[0]
        scale = overrides.pop('scale', 4)

        cfg = dict(in_nc=sd['net1.head.0.weight'].shape[1],
                   out_nc=sd['net1.tail.1.weight'].shape[0],
                   n_feats=n_feats, n_resgroups=n_resgroups, n_resblocks=n_resblocks,
                   reduction=reduction, scale=scale, n_classes=n_classes)
        cfg.update(overrides)

        model = classSR_3class_rcan(**cfg)
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model


ARCH2_REGISTRY.register(ClassSRArch)
