"""Regression tests for the AirNet arch (archs2 fallback registry).

Random-weight round trip - no external checkpoint files needed. Covers the
strict registry round trip, detection (including wrapped checkpoints and
rejection of neighbours), the pure-PyTorch modulated deformable convolution
(plain-conv equivalence at zero offset and a float64 cross-check against an
independent naive reference), and the [0, 1] pipeline contract.
"""

import pytest
import torch
import torch.nn.functional as F

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.airnet_arch import AirNet, AirNetArch, DCN_layer


@pytest.fixture(scope='module')
def airnet():
    torch.manual_seed(123)
    return AirNet().eval()


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'airnet' in ARCH2_REGISTRY.names()


# ------------------------------------------------------------------ detect
def test_detect_exact(airnet):
    assert AirNetArch.detect(airnet.state_dict()) == 1.0


def test_detect_wrapped_checkpoint(airnet):
    wrapped = {'params': airnet.state_dict()}
    assert AirNetArch.detect(AirNetArch.strip_prefix(wrapped)) == 1.0


def test_detect_rejects_rrdbnet():
    from realesrgan.archs2.rrdbnet_arch import RRDBNet
    torch.manual_seed(5)
    sd = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64,
                 num_block=2).state_dict()
    assert AirNetArch.detect(sd) == 0.0


def test_detect_rejects_promptir():
    from realesrgan.archs2.promptir_arch import PromptIR
    torch.manual_seed(6)
    sd = PromptIR(inp_channels=3, out_channels=3, dim=18,
                  num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
                  heads=[1, 2, 4, 8], decoder=True).state_dict()
    assert AirNetArch.detect(sd) == 0.0


# ------------------------------------------------------------------- build
def test_build_roundtrip_strict(airnet):
    model, arch_name, confidence = ARCH2_REGISTRY.load(airnet.state_dict())
    assert arch_name == 'airnet'
    assert confidence == 1.0
    # every parameter and buffer (incl. MoCo encoder_k / queue / queue_ptr)
    # must have come back identical
    for k, v in airnet.state_dict().items():
        assert torch.equal(model.state_dict()[k], v), k


def test_build_infers_queue_size():
    torch.manual_seed(9)
    m = AirNet(queue_size=640).eval()
    model, _, _ = ARCH2_REGISTRY.load(m.state_dict())
    assert model.E.E.queue.shape == m.E.E.queue.shape == (256, 640)


# ------------------------------------------------- pure-torch modulated DCN
def test_dcn_zero_offset_equals_plain_conv():
    torch.manual_seed(4)
    x = torch.randn(1, 8, 12, 12)
    weight = torch.randn(6, 8, 3, 3)
    bias = torch.randn(6)
    from realesrgan.archs2.airnet_arch import modulated_deform_conv2d
    out = modulated_deform_conv2d(x, torch.zeros(1, 18, 12, 12),
                                  torch.ones(1, 9, 12, 12),
                                  weight, bias, 1, 1, 1)
    ref = F.conv2d(x, weight, bias, 1, 1)
    assert torch.equal(out, ref)


def test_dcn_matches_naive_reference_float64():
    """The mmcv-op replacement is cross-checked in float64 against an
    independent scalar-loop reference of the modulated deformable
    convolution (bilinear zero-outside sampling, interleaved
    [y0, x0, y1, x1, ...] offset layout, sigmoid mask modulation)."""
    torch.manual_seed(8)
    layer = DCN_layer(8, 6, 3, padding=1, bias=False).double()
    x = torch.randn(1, 8, 10, 10).double()
    inter = torch.randn(1, 8, 10, 10).double()
    out = layer(x, inter)

    cat = layer.conv_offset_mask(torch.cat([x, inter], dim=1))
    o1, o2, mask = torch.chunk(cat, 3, dim=1)
    offset = torch.cat((o1, o2), dim=1)
    mask = torch.sigmoid(mask)

    H = W = 10
    ref = torch.zeros(1, 6, H, W, dtype=torch.float64)
    for i in range(H):
        for j in range(W):
            for oc in range(6):
                s = 0.0
                for ki in range(3):
                    for kj in range(3):
                        k = ki * 3 + kj
                        dy = offset[0, 2 * k, i, j].item()
                        dx = offset[0, 2 * k + 1, i, j].item()
                        y = i + ki - 1 + dy
                        xx = j + kj - 1 + dx
                        y0 = int(torch.floor(torch.tensor(y)))
                        x0 = int(torch.floor(torch.tensor(xx)))
                        wy, wx = y - y0, xx - x0

                        def gv(yc, xc, wgt):
                            if 0 <= yc < H and 0 <= xc < W:
                                return x[0, :, yc, xc] * wgt
                            return torch.zeros(8, dtype=torch.float64)

                        v = (gv(y0, x0, (1 - wy) * (1 - wx))
                             + gv(y0, x0 + 1, (1 - wy) * wx)
                             + gv(y0 + 1, x0, wy * (1 - wx))
                             + gv(y0 + 1, x0 + 1, wy * wx))
                        s += (mask[0, k, i, j]
                              * v * layer.weight[oc, :, ki, kj]).sum().item()
                ref[0, oc, i, j] = s
    assert (out - ref).abs().max().item() < 1e-12


# ----------------------------------------------------------- pipeline contract
def test_forward_range_and_shape(airnet):
    torch.manual_seed(11)
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        y = airnet(x)
    assert y.shape == x.shape
    assert getattr(airnet, 'scale', 1) == 1 or 'scale' not in dir(airnet)
    # restored image is not clamped by the arch itself (the pipeline's
    # rescaler clamps); outputs stay in a sane range for [0, 1] inputs
    assert y.abs().max().item() < 10.0


def test_forward_official_matches_eval_path(airnet):
    torch.manual_seed(13)
    x = torch.rand(1, 3, 24, 24)
    was_training = airnet.training
    with torch.no_grad():
        y_eval = airnet(x)
        y_official = airnet.forward_official(x, x)
    assert torch.equal(y_eval, y_official)
    assert not was_training
