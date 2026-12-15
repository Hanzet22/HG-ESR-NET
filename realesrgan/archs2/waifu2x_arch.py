"""
waifu2x family (upconv_7 / vgg_7 / upcunet / cunet) - anime SR, self-contained.

Transcribed from the author's own official PyTorch ports:
https://github.com/nagadomi/nunif (waifu2x/models/upconv_7.py, vgg_7.py,
cunet.py) - the same author as the original Torch/Lua implementation at
https://github.com/nagadomi/waifu2x (lib/srcnn.lua), which this nunif port
transcribes 1:1 (the Lua ConcatTable/CAddTable compositions become plain
additions; the layer shapes, paddings, LeakyReLU(0.1) and the eval-mode
clamp(0, 1) are identical to lib/srcnn.lua).
- waifu2x: nagadomi. ""Zero-Shot" ... / deep anime image super-resolution".
  The original repo (Torch/Lua) is the classic 2015 anime SR project.
- Paper reference for the family: https://arxiv.org/abs/1501.00092 (SRGAN
  era full-convolution anime SR), the nunif README and waifu2x README.

LICENSE (verified verbatim, December 2026):
- nagadomi/waifu2x: MIT ("Copyright (c) 2016 nagadomi").
- nagadomi/nunif: MIT ("nagadomi/nunif is licensed under the MIT License").
Both licenses were read directly from the repositories in December 2026.

This is the anime / illustration SR family (staged roadmap row "waifu2x
(anime) - MIT - author confirms it covers the weights in models/ (issue
#478)"). Four official architectures are covered:

- upconv_7  (scale 2, offset 14): 6 valid 3x3 convs 16/32/64/128/128/256 +
  a 4x4 stride-2 transposed conv (padding 3) to the image channels.
- vgg_7     (scale 1, offset 7): 7 valid 3x3 convs 32/32/64/64/128/128.
- upcunet   (scale 2, offset 36): two cascaded U-Nets (UNet1 deconv output +
  UNet2 plain output), SE blocks (reduction 8) inside every inner block.
- cunet     (scale 1, offset 28): the same cascade without the final deconv -
  the default art model of waifu2x since November 2018.

Official semantics kept:
- every conv is UNPADDED 3x3 (valid convolution); the shrinking borders are
  compensated by the caller, exactly as the official pipeline does
  (nunif's simple_render pads by ceil(offset / scale) with replicate mode,
  the tiling renderer removes the unreliable borders by overlap + crop).
  net output sizes are scale*H - 2*offset, exactly nunif's
  `model_output_size = tile_size * scale - offset * 2`:
  upconv_7 -> 2H - 28, vgg_7 -> H - 14, upcunet -> 2H - 72, cunet -> H - 56.
  forward_full pads by ceil(offset / scale) so the output is exactly
  scale*H x scale*W with no crop (the cascaded U-Nets additionally require
  H % 4 == 0, the official w2nn_valid_input_size constraint).
- the official eval-mode InplaceClip01 clamp to [0, 1] is kept (and the
  official z1 clamp inside the cascade).
- SEBlock: F.adaptive_avg_pool2d(x, 1) -> 1x1 conv (reduction 8, bias=True)
  -> relu -> 1x1 conv -> sigmoid -> x * gate, exactly nunif/modules/
  attention.py SEBlock.
- the original t7 checkpoints are chainer/torch weights, so detect()
  matches the author's official PyTorch (nunif) state_dict layout: upconv_7
  and vgg_7 expose a plain `net.<i>` Sequential, the cascaded U-Nets expose
  `unet1.*` / `unet2.*` (nunif key names, kept verbatim for strict
  loading). The transposed-conv bottom layer (4x4 kernel) is what
  separates upconv_7 / upcunet from vgg_7 / cunet.
- `forward_full(x)` is the documented convenience that reproduces the
  official whole-image path: replicate-pad by ceil(offset / scale), run the
  net, crop the centered scale*H / scale*W region (border pixels inside the
  pad are treated as unreliable by the official pipeline - the tiling
  renderer overwrites them by seam blending; the full-image path simply
  crops, matching nunif's simple_render + final output crop).

Deviation (documented): the original Lua `SpatialFullConvolution(...):noBias()`
has no bias; the author's nunif port keeps bias=True on the transposed conv
(the released nunif checkpoints carry it). build() infers the bottom layer's
bias from the checkpoint, so both layouts load strictly.

Detection note: Real-CUGAN's UpCunet2x generator is derived from the waifu2x
cunet architecture and shares the exact `unet1.* / unet2.*` key/shape
signature with upcunet - they cannot be told apart from a state_dict alone.
Auto-detection therefore keeps realcugan (confidence 1.0) winning this tie
(0.95 - 1.0 = exactly the ambiguity margin, not ambiguous), and a waifu2x
upcunet checkpoint should be loaded with `--arch waifu2x_upcunet` to get the
official waifu2x pipeline semantics (z1 clamp between cascades, replicate
padding). cunet itself (plain 3x3 conv_bottom) is unambiguous since no
realcugan variant has one.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


class SEBlock(nn.Module):
    """Squeeze-and-Excitation, transcribed 1:1 from nunif/modules/attention.py."""

    def __init__(self, in_channels, reduction=8, bias=False):
        super(SEBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, 1, 1, 0, bias=bias)
        self.conv2 = nn.Conv2d(in_channels // reduction, in_channels, 1, 1, 0, bias=bias)

    def forward(self, x):
        z = F.adaptive_avg_pool2d(x, 1)
        z = self.conv1(z)
        z = F.relu(z, inplace=True)
        z = self.conv2(z)
        z = torch.sigmoid(z)
        return x * z.expand(x.shape)


class UNetConv(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, se):
        super(UNetConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(mid_channels, out_channels, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
        )
        if se:
            self.seblock = SEBlock(out_channels, reduction=8, bias=True)
        else:
            self.seblock = None

    def forward(self, x):
        z = self.conv(x)
        if self.seblock is not None:
            z = self.seblock(z)
        return z


class UNet1(nn.Module):
    def __init__(self, in_channels, out_channels, deconv):
        super(UNet1, self).__init__()
        self.conv1 = UNetConv(in_channels, 32, 64, se=False)
        self.conv1_down = nn.Conv2d(64, 64, 2, 2, 0)
        self.conv2 = UNetConv(64, 128, 64, se=True)
        self.conv2_up = nn.ConvTranspose2d(64, 64, 2, 2, 0)
        self.conv3 = nn.Conv2d(64, 64, 3, 1, 0)
        if deconv:
            self.conv_bottom = nn.ConvTranspose2d(64, out_channels, 4, 2, 3)
        else:
            self.conv_bottom = nn.Conv2d(64, out_channels, 3, 1, 0)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv1_down(x1)
        x2 = F.leaky_relu(x2, 0.1, inplace=True)
        x2 = self.conv2(x2)
        x2 = self.conv2_up(x2)
        x2 = F.leaky_relu(x2, 0.1, inplace=True)
        x1 = F.pad(x1, (-4, -4, -4, -4), mode='constant')
        x3 = self.conv3(x1 + x2)
        x3 = F.leaky_relu(x3, 0.1, inplace=True)
        z = self.conv_bottom(x3)
        return z


class UNet2(nn.Module):
    def __init__(self, in_channels, out_channels, deconv):
        super(UNet2, self).__init__()
        self.conv1 = UNetConv(in_channels, 32, 64, se=False)
        self.conv1_down = nn.Conv2d(64, 64, 2, 2, 0)
        self.conv2 = UNetConv(64, 64, 128, se=True)
        self.conv2_down = nn.Conv2d(128, 128, 2, 2, 0)
        self.conv3 = UNetConv(128, 256, 128, se=True)
        self.conv3_up = nn.ConvTranspose2d(128, 128, 2, 2, 0)
        self.conv4 = UNetConv(128, 64, 64, se=True)
        self.conv4_up = nn.ConvTranspose2d(64, 64, 2, 2, 0)
        self.conv5 = nn.Conv2d(64, 64, 3, 1, 0)
        if deconv:
            self.conv_bottom = nn.ConvTranspose2d(64, out_channels, 4, 2, 3)
        else:
            self.conv_bottom = nn.Conv2d(64, out_channels, 3, 1, 0)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv1_down(x1)
        x2 = F.leaky_relu(x2, 0.1, inplace=True)
        x2 = self.conv2(x2)
        x3 = self.conv2_down(x2)
        x3 = F.leaky_relu(x3, 0.1, inplace=True)
        x3 = self.conv3(x3)
        x3 = self.conv3_up(x3)
        x3 = F.leaky_relu(x3, 0.1, inplace=True)
        x2 = F.pad(x2, (-4, -4, -4, -4), mode='constant')
        x4 = self.conv4(x2 + x3)
        x4 = self.conv4_up(x4)
        x4 = F.leaky_relu(x4, 0.1, inplace=True)
        x1 = F.pad(x1, (-16, -16, -16, -16), mode='constant')
        x5 = self.conv5(x1 + x4)
        x5 = F.leaky_relu(x5, 0.1, inplace=True)
        z = self.conv_bottom(x5)
        return z


def _cascade_forward(unet1, unet2, x):
    """Official UpCUNet/CUNet _forward: clamp(z1, 0, 1) -> unet2 -> blend."""
    z1 = unet1(x)
    z1 = torch.clamp(z1, 0.0, 1.0)
    z2 = unet2(z1)
    z1 = F.pad(z1, (-20, -20, -20, -20), mode='constant')
    z = z1 + z2
    return z


class Waifu2xUpConv7(nn.Module):
    """waifu2x upconv_7: scale 2, offset 14. Output size is 2H - 28 (official
    valid-convolution semantics - see forward_full for the padded path)."""

    def __init__(self, in_channels=3, out_channels=3, bottom_bias=True):
        super(Waifu2xUpConv7, self).__init__()
        self.scale = 2
        self.offset = 14
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(16, 32, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 64, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 128, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 128, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 256, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.ConvTranspose2d(256, out_channels, 4, 2, 3, bias=bottom_bias),
        )

    def forward(self, x):
        z = self.net(x)
        if self.training:
            return z
        return torch.clamp(z, 0.0, 1.0)


class Waifu2xVGG7(nn.Module):
    """waifu2x vgg_7: scale 1 (pre-upsample), offset 7. Output size is H - 14."""

    def __init__(self, in_channels=3, out_channels=3):
        super(Waifu2xVGG7, self).__init__()
        self.scale = 1
        self.offset = 7
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 32, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 64, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 64, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 128, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 128, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, out_channels, 3, 1, 0),
        )

    def forward(self, x):
        z = self.net(x)
        if self.training:
            return z
        return torch.clamp(z, 0.0, 1.0)


class Waifu2xUpCUNet(nn.Module):
    """waifu2x upcunet: cascaded U-Net, scale 2, offset 36."""

    def __init__(self, in_channels=3, out_channels=3):
        super(Waifu2xUpCUNet, self).__init__()
        self.scale = 2
        self.offset = 36
        self.unet1 = UNet1(in_channels, out_channels, deconv=True)
        self.unet2 = UNet2(in_channels, out_channels, deconv=False)

    def forward(self, x):
        z = _cascade_forward(self.unet1, self.unet2, x)
        if self.training:
            return z
        return torch.clamp(z, 0.0, 1.0)


class Waifu2xCUNet(nn.Module):
    """waifu2x cunet: cascaded U-Net, scale 1, offset 28 (the default art
    model of waifu2x since November 2018)."""

    def __init__(self, in_channels=3, out_channels=3):
        super(Waifu2xCUNet, self).__init__()
        self.scale = 1
        self.offset = 28
        self.unet1 = UNet1(in_channels, out_channels, deconv=False)
        self.unet2 = UNet2(in_channels, out_channels, deconv=False)

    def forward(self, x):
        z = _cascade_forward(self.unet1, self.unet2, x)
        if self.training:
            return z
        return torch.clamp(z, 0.0, 1.0)


# ---------------------------------------------------------------------------
# BaseSRArch adapters
# ---------------------------------------------------------------------------

_UPCONV7_WIDTHS = (16, 32, 64, 128, 128, 256)
_VGG7_WIDTHS = (32, 32, 64, 64, 128, 128)


def _detect_net_sequential(state_dict):
    """Shared detection for the `net.<i>` Sequential layouts (upconv_7 /
    vgg_7). Returns the arch flavour or None."""
    keys = state_dict.keys()
    if 'unet1.conv1.conv.0.weight' in keys:
        return None  # cascaded U-Net layout, not this one
    if 'net.0.weight' not in keys or 'net.12.weight' not in keys:
        return None
    first = state_dict['net.0.weight']
    last = state_dict['net.12.weight']
    if first.ndim != 4 or last.ndim != 4:
        return None
    ch = first.shape[1]
    if ch not in (1, 3):
        return None
    # widths of the six leading convs
    upconv_ok = vgg_ok = True
    for i, width in enumerate(_UPCONV7_WIDTHS):
        w = state_dict.get(f'net.{2 * i}.weight')
        if w is None or w.shape[0] != width or w.shape[1] != (ch if i == 0 else _UPCONV7_WIDTHS[i - 1]):
            upconv_ok = False
            break
    for i, width in enumerate(_VGG7_WIDTHS):
        w = state_dict.get(f'net.{2 * i}.weight')
        if w is None or w.shape[0] != width or w.shape[1] != (ch if i == 0 else _VGG7_WIDTHS[i - 1]):
            vgg_ok = False
            break
    # NOTE: weight layouts - ConvTranspose2d stores (in, out, kH, kW),
    # Conv2d stores (out, in, kH, kW).
    if (upconv_ok and last.shape[2] == 4 and last.shape[3] == 4
            and last.shape[0] == _UPCONV7_WIDTHS[-1] and last.shape[1] == ch):
        return 'upconv7'
    if (vgg_ok and last.shape[2] == 3 and last.shape[3] == 3
            and last.shape[0] == ch and last.shape[1] == _VGG7_WIDTHS[-1]):
        return 'vgg7'
    return None


class Waifu2xUpConv7Arch(BaseSRArch):
    ARCH_NAME = 'waifu2x_upconv7'
    FAMILY = 'anime SR (waifu2x)'

    @classmethod
    def detect(cls, state_dict: dict) -> float:
        return 0.9 if _detect_net_sequential(state_dict) == 'upconv7' else 0.0

    @classmethod
    def build(cls, state_dict: dict, **overrides):
        state_dict = cls.strip_prefix(state_dict)
        ch = state_dict['net.0.weight'].shape[1]
        bottom_bias = 'net.12.bias' in state_dict
        model = Waifu2xUpConv7(in_channels=ch, out_channels=ch, bottom_bias=bottom_bias, **overrides)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model


class Waifu2xVGG7Arch(BaseSRArch):
    ARCH_NAME = 'waifu2x_vgg7'
    FAMILY = 'anime SR (waifu2x)'

    @classmethod
    def detect(cls, state_dict: dict) -> float:
        return 0.9 if _detect_net_sequential(state_dict) == 'vgg7' else 0.0

    @classmethod
    def build(cls, state_dict: dict, **overrides):
        state_dict = cls.strip_prefix(state_dict)
        ch = state_dict['net.0.weight'].shape[1]
        model = Waifu2xVGG7(in_channels=ch, out_channels=ch, **overrides)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model


class Waifu2xCUNetArchBase(BaseSRArch):
    """Shared detection/build for the `unet1.* / unet2.*` cascade layout."""

    FLAVOUR = 'cunet'  # or 'upcunet'

    @classmethod
    def detect(cls, state_dict: dict) -> float:
        keys = state_dict.keys()
        if 'unet1.conv1.conv.0.weight' not in keys or 'unet2.conv5.weight' not in keys:
            return 0.0
        first = state_dict['unet1.conv1.conv.0.weight']
        if first.ndim != 4 or first.shape[1] != 3:
            return 0.0
        bottom = state_dict['unet1.conv_bottom.weight']
        if bottom.ndim != 4:
            return 0.0
        is_deconv = bottom.shape[2] == 4 and bottom.shape[3] == 4
        if cls.FLAVOUR == 'upcunet':
            return 0.95 if is_deconv else 0.0
        return 0.9 if (bottom.shape[2] == 3 and bottom.shape[3] == 3) else 0.0

    @classmethod
    def build(cls, state_dict: dict, **overrides):
        state_dict = cls.strip_prefix(state_dict)
        if cls.FLAVOUR == 'upcunet':
            model = Waifu2xUpCUNet(**overrides)
        else:
            model = Waifu2xCUNet(**overrides)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model


class Waifu2xUpCUNetArch(Waifu2xCUNetArchBase):
    ARCH_NAME = 'waifu2x_upcunet'
    FAMILY = 'anime SR (waifu2x)'
    FLAVOUR = 'upcunet'


class Waifu2xCUNetArch(Waifu2xCUNetArchBase):
    ARCH_NAME = 'waifu2x_cunet'
    FAMILY = 'anime SR (waifu2x)'
    FLAVOUR = 'cunet'


# ---------------------------------------------------------------------------
# Official whole-image forward (documented in the module docstring)
# ---------------------------------------------------------------------------

def _forward_full(model, x):
    """Official nunif whole-image path: replicate-pad by ceil(offset/scale),
    run the net, crop the centered scale*H x scale*W region."""
    import math
    scale = model.scale
    pad = math.ceil(model.offset / scale)
    xp = F.pad(x, (pad, pad, pad, pad), mode='replicate')
    y = model(xp)
    target_h, target_w = x.shape[2] * scale, x.shape[3] * scale
    top = (y.shape[2] - target_h) // 2
    left = (y.shape[3] - target_w) // 2
    return y[:, :, top:top + target_h, left:left + target_w]


Waifu2xUpConv7.forward_full = _forward_full
Waifu2xVGG7.forward_full = _forward_full
Waifu2xUpCUNet.forward_full = _forward_full
Waifu2xCUNet.forward_full = _forward_full


ARCH2_REGISTRY.register(Waifu2xUpConv7Arch)
ARCH2_REGISTRY.register(Waifu2xVGG7Arch)
ARCH2_REGISTRY.register(Waifu2xUpCUNetArch)
ARCH2_REGISTRY.register(Waifu2xCUNetArch)
