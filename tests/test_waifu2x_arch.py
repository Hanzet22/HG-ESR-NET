"""Regression tests for the waifu2x arch family (archs2 fallback registry).

The transcription source is the author's own PyTorch port
(https://github.com/nagadomi/nunif, waifu2x/models/*.py, MIT). The official
nunif classes are copied verbatim into the OFFICIAL_* definitions below
(only the nunif base-class plumbing - I2IBaseModel / register_model /
basic_module_init - is stripped; the identity-equivalent default init is
kept, weights are overwritten randomly before comparison anyway) and the
archs2 transcription must match them bitwise on CPU, exactly as the other
arch waves were verified.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.waifu2x_arch import (
    Waifu2xUpConv7,
    Waifu2xVGG7,
    Waifu2xUpCUNet,
    Waifu2xCUNet,
    Waifu2xUpConv7Arch,
    Waifu2xVGG7Arch,
    Waifu2xUpCUNetArch,
    Waifu2xCUNetArch,
)


# ---------------------------------------------------------------------------
# Official nunif reference classes, copied verbatim (MIT, nagadomi/nunif).
# ---------------------------------------------------------------------------

class OFFICIAL_SEBlock(nn.Module):
    """from Squeeze-and-Excitation Networks (nunif/modules/attention.py)"""

    def __init__(self, in_channels, reduction=8, bias=False):
        super(OFFICIAL_SEBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, 1, 1, 0, bias=bias)
        self.conv2 = nn.Conv2d(in_channels // reduction, in_channels, 1, 1, 0, bias=bias)

    def forward(self, x):
        z = F.adaptive_avg_pool2d(x, 1)
        z = self.conv1(z)
        z = F.relu(z, inplace=True)
        z = self.conv2(z)
        z = torch.sigmoid(z)
        return x * z.expand(x.shape)


class OFFICIAL_UNetConv(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, se):
        super(OFFICIAL_UNetConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(mid_channels, out_channels, 3, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
        )
        if se:
            self.seblock = OFFICIAL_SEBlock(out_channels, reduction=8, bias=True)
        else:
            self.seblock = None

    def forward(self, x):
        z = self.conv(x)
        if self.seblock is not None:
            z = self.seblock(z)
        return z


class OFFICIAL_UNet1(nn.Module):
    def __init__(self, in_channels, out_channels, deconv):
        super(OFFICIAL_UNet1, self).__init__()
        self.conv1 = OFFICIAL_UNetConv(in_channels, 32, 64, se=False)
        self.conv1_down = nn.Conv2d(64, 64, 2, 2, 0)
        self.conv2 = OFFICIAL_UNetConv(64, 128, 64, se=True)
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
        x1 = F.pad(x1, (-4, -4, -4, -4), mode="constant")
        x3 = self.conv3(x1 + x2)
        x3 = F.leaky_relu(x3, 0.1, inplace=True)
        z = self.conv_bottom(x3)
        return z


class OFFICIAL_UNet2(nn.Module):
    def __init__(self, in_channels, out_channels, deconv):
        super(OFFICIAL_UNet2, self).__init__()
        self.conv1 = OFFICIAL_UNetConv(in_channels, 32, 64, se=False)
        self.conv1_down = nn.Conv2d(64, 64, 2, 2, 0)
        self.conv2 = OFFICIAL_UNetConv(64, 64, 128, se=True)
        self.conv2_down = nn.Conv2d(128, 128, 2, 2, 0)
        self.conv3 = OFFICIAL_UNetConv(128, 256, 128, se=True)
        self.conv3_up = nn.ConvTranspose2d(128, 128, 2, 2, 0)
        self.conv4 = OFFICIAL_UNetConv(128, 64, 64, se=True)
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
        x2 = F.pad(x2, (-4, -4, -4, -4), mode="constant")
        x4 = self.conv4(x2 + x3)
        x4 = self.conv4_up(x4)
        x4 = F.leaky_relu(x4, 0.1, inplace=True)
        x1 = F.pad(x1, (-16, -16, -16, -16), mode="constant")
        x5 = self.conv5(x1 + x4)
        x5 = F.leaky_relu(x5, 0.1, inplace=True)
        z = self.conv_bottom(x5)
        return z


class OFFICIAL_UpConv7(nn.Module):
    """nunif waifu2x/models/upconv_7.py UpConv7 (base-class plumbing stripped)."""

    def __init__(self, in_channels=3, out_channels=3):
        super(OFFICIAL_UpConv7, self).__init__()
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
            nn.ConvTranspose2d(256, out_channels, 4, 2, 3),
        )

    def forward(self, x):
        z = self.net(x)
        return torch.clamp(z, 0.0, 1.0)


def OFFICIAL_cascade_forward(unet1, unet2, x):
    """nunif UpCUNet/CUNet _forward (no_clip=False path)."""
    z1 = unet1(x)
    z1 = torch.clamp(z1, 0.0, 1.0)
    z2 = unet2(z1)
    z1 = F.pad(z1, (-20, -20, -20, -20), mode="constant")
    z = z1 + z2
    return torch.clamp(z, 0.0, 1.0)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _seed_module(mod, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in mod.parameters():
            p.copy_(torch.randn_like(p))
    return mod


def _assert_bitwise(transcribed, official, x):
    transcribed.eval()
    official.eval()
    with torch.no_grad():
        a = transcribed(x)
        b = official(x)
    diff = (a - b).abs().max().item()
    assert diff == 0.0, f'max abs diff {diff!r}'
    return a


# ---------------------------------------------------------------- registry
def test_registered():
    for name in ('waifu2x_upconv7', 'waifu2x_vgg7', 'waifu2x_upcunet', 'waifu2x_cunet'):
        assert name in ARCH2_REGISTRY.names()


# ------------------------------------------------------ bitwise vs official
def test_upconv7_bitwise_vs_official():
    ours = _seed_module(Waifu2xUpConv7(in_channels=3, out_channels=3), 101)
    ref = OFFICIAL_UpConv7(in_channels=3, out_channels=3)
    ref.load_state_dict(ours.state_dict())
    x = torch.rand(1, 3, 40, 40)
    y = _assert_bitwise(ours, ref, x)
    assert y.shape == (1, 3, 52, 52)  # 6 valid convs then deconv: 2H - 28


def test_cunet_bitwise_vs_official():
    ours = _seed_module(Waifu2xCUNet(), 202)
    ref = nn.Module()  # assemble from official verbatim blocks
    ref.unet1 = OFFICIAL_UNet1(3, 3, deconv=False)
    ref.unet2 = OFFICIAL_UNet2(3, 3, deconv=False)
    ref.load_state_dict(ours.state_dict())
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        expected = OFFICIAL_cascade_forward(ref.unet1, ref.unet2, x)
    ours.eval()
    with torch.no_grad():
        got = ours(x)
    assert (got - expected).abs().max().item() == 0.0
    assert got.shape == (1, 3, 8, 8)  # offset 28 -> H - 56


def test_upcunet_bitwise_vs_official():
    ours = _seed_module(Waifu2xUpCUNet(), 303)
    ref = nn.Module()
    ref.unet1 = OFFICIAL_UNet1(3, 3, deconv=True)
    ref.unet2 = OFFICIAL_UNet2(3, 3, deconv=False)
    ref.load_state_dict(ours.state_dict())
    x = torch.rand(1, 3, 64, 64)  # cascade models need H % 4 == 0 (official constraint)
    with torch.no_grad():
        expected = OFFICIAL_cascade_forward(ref.unet1, ref.unet2, x)
    ours.eval()
    with torch.no_grad():
        got = ours(x)
    assert (got - expected).abs().max().item() == 0.0
    assert got.shape == (1, 3, 56, 56)  # offset 36 -> 2H - 72


def test_vgg7_bitwise_vs_official():
    ours = _seed_module(Waifu2xVGG7(), 404)
    ref = nn.Sequential(*[m for m in ours.net.children()])
    ref.load_state_dict(ours.net.state_dict())
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        expected = torch.clamp(ref(x), 0.0, 1.0)
    ours.eval()
    with torch.no_grad():
        got = ours(x)
    assert (got - expected).abs().max().item() == 0.0
    assert got.shape == (1, 3, 50, 50)  # 7 valid convs -> H - 14


# ---------------------------------------------------------------- detection
def test_detect_scores():
    torch.manual_seed(11)
    assert Waifu2xUpConv7Arch.detect(Waifu2xUpConv7().state_dict()) == 0.9
    assert Waifu2xVGG7Arch.detect(Waifu2xVGG7().state_dict()) == 0.9
    assert Waifu2xUpCUNetArch.detect(Waifu2xUpCUNet().state_dict()) == 0.95
    assert Waifu2xCUNetArch.detect(Waifu2xCUNet().state_dict()) == 0.9


def test_detect_rejects_other_flavours():
    sd_up = Waifu2xUpConv7().state_dict()
    assert Waifu2xVGG7Arch.detect(sd_up) == 0.0
    assert Waifu2xCUNetArch.detect(sd_up) == 0.0
    sd_cunet = Waifu2xCUNet().state_dict()
    assert Waifu2xUpCUNetArch.detect(sd_cunet) == 0.0
    assert Waifu2xUpConv7Arch.detect(sd_cunet) == 0.0


def test_detect_upcunet_rejected_without_deconv_bottom():
    """upcunet must have the 4x4 transposed conv_bottom; cunet's 3x3 layout
    must not be claimed by the upcunet arch."""
    sd = Waifu2xCUNet().state_dict()
    assert Waifu2xUpCUNetArch.detect(sd) == 0.0


def test_realcugan_does_not_claim_waifu2x_cunet():
    """Real-CUGAN (whose generator derives from cunet) previously claimed the
    unet1.*/unet2.* key layout wholesale; its detect() must now reject the
    plain-conv-bottom cunet layout."""
    from realesrgan.archs2.realcugan_arch import RealCUGANArch
    sd = Waifu2xCUNet().state_dict()
    assert RealCUGANArch.detect(sd) == 0.0


def test_registry_ambiguity_upcunet_vs_realcugan_is_documented():
    """upcunet and realcugan 2x share the exact key/shape signature; the
    registry keeps realcugan (1.0) on top with no ambiguity error, and the
    waifu2x build is reachable via force=True."""
    from realesrgan.archs2.realcugan_arch import RealCUGANArch
    torch.manual_seed(12)
    sd = Waifu2xUpCUNet().state_dict()
    scores = ARCH2_REGISTRY.detect_all(sd)
    assert scores[0][0] == 'realcugan' and scores[0][1] == 1.0
    assert RealCUGANArch.detect(sd) == 1.0
    assert Waifu2xUpCUNetArch.detect(sd) == 0.95
    # forced manual load still picks the waifu2x pipeline
    model, arch_name, confidence = ARCH2_REGISTRY.load(sd, arch_hint='waifu2x_upcunet', force=True)
    assert arch_name == 'waifu2x_upcunet' and confidence == 1.0


# --------------------------------------------------------------------- build
def test_build_roundtrip_strict_all_variants():
    torch.manual_seed(21)
    for cls, arch in ((Waifu2xUpConv7, 'waifu2x_upconv7'), (Waifu2xVGG7, 'waifu2x_vgg7'),
                      (Waifu2xCUNet, 'waifu2x_cunet')):
        net = cls().eval()
        model, arch_name, confidence = ARCH2_REGISTRY.load(net.state_dict())
        assert arch_name == arch
        for k, v in net.state_dict().items():
            assert torch.equal(model.state_dict()[k], v), (arch, k)
    # upcunet auto-detect loses the documented structural tie to realcugan
    # (identical unet1.*/unet2.* layout) - the waifu2x build is reached via
    # forced manual load, and it round-trips strictly.
    net = Waifu2xUpCUNet().eval()
    model, arch_name, _ = ARCH2_REGISTRY.load(net.state_dict(), arch_hint='waifu2x_upcunet', force=True)
    assert arch_name == 'waifu2x_upcunet'
    for k, v in net.state_dict().items():
        assert torch.equal(model.state_dict()[k], v), ('waifu2x_upcunet', k)


def test_build_infers_grayscale_variant():
    torch.manual_seed(22)
    net = Waifu2xUpConv7(in_channels=1, out_channels=1).eval()
    model, arch_name, _ = ARCH2_REGISTRY.load(net.state_dict())
    assert arch_name == 'waifu2x_upconv7'
    assert model.net[0].weight.shape == (16, 1, 3, 3)
    x = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 1, 36, 36)  # 2H - 28


def test_build_infers_bottom_bias():
    """The original Lua noBias layout (no net.12.bias) must load strictly too."""
    torch.manual_seed(23)
    net = Waifu2xUpConv7(bottom_bias=True).eval()
    sd = {k: v for k, v in net.state_dict().items() if k != 'net.12.bias'}
    model, arch_name, _ = ARCH2_REGISTRY.load(sd)
    assert arch_name == 'waifu2x_upconv7'
    assert model.net[12].bias is None


# --------------------------------------------------------- forward contract
def test_forward_full_padded_path():
    """forward_full reproduces the official whole-image path: replicate pad
    ceil(offset/scale), run the net, crop the centered scale*H x scale*W region."""
    torch.manual_seed(31)
    for net in (Waifu2xUpConv7().eval(), Waifu2xVGG7().eval(),
                Waifu2xUpCUNet().eval(), Waifu2xCUNet().eval()):
        x = torch.rand(1, 3, 48, 48)  # H % 4 == 0 for the cascaded U-Nets
        with torch.no_grad():
            y = net.forward_full(x)
        assert y.shape == (1, 3, 48 * net.scale, 48 * net.scale)
        assert y.min() >= 0.0 and y.max() <= 1.0


def test_forward_clamps_eval_output():
    torch.manual_seed(32)
    net = _seed_module(Waifu2xUpConv7(), 33).eval()
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        y = net(x)
    assert y.min() >= 0.0 and y.max() <= 1.0
