"""Regression tests for the ISTA-Net arch (archs2 fallback registry).

The official classes (copied verbatim from Train_CS_ISTA_Net.py) are
instantiated against the transcription: bitwise output equality on CPU.
Plus registry round trip, detection, and the block-grid convenience path.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.istanet_arch import ISTANet, ISTANetArch


# --- official reference classes, copied verbatim from the official file ---
class OfficialBasicBlock(torch.nn.Module):
    def __init__(self):
        super(OfficialBasicBlock, self).__init__()
        self.lambda_step = nn.Parameter(torch.Tensor([0.5]))
        self.soft_thr = nn.Parameter(torch.Tensor([0.01]))
        self.conv1_forward = nn.Parameter(init.xavier_normal_(torch.Tensor(32, 1, 3, 3)))
        self.conv2_forward = nn.Parameter(init.xavier_normal_(torch.Tensor(32, 32, 3, 3)))
        self.conv1_backward = nn.Parameter(init.xavier_normal_(torch.Tensor(32, 32, 3, 3)))
        self.conv2_backward = nn.Parameter(init.xavier_normal_(torch.Tensor(1, 32, 3, 3)))

    def forward(self, x, PhiTPhi, PhiTb):
        x = x - self.lambda_step * torch.mm(x, PhiTPhi)
        x = x + self.lambda_step * PhiTb
        x_input = x.view(-1, 1, 33, 33)
        x = F.conv2d(x_input, self.conv1_forward, padding=1)
        x = F.relu(x)
        x_forward = F.conv2d(x, self.conv2_forward, padding=1)
        x = torch.mul(torch.sign(x_forward), F.relu(torch.abs(x_forward) - self.soft_thr))
        x = F.conv2d(x, self.conv1_backward, padding=1)
        x = F.relu(x)
        x_backward = F.conv2d(x, self.conv2_backward, padding=1)
        x_pred = x_backward.view(-1, 1089)
        x = F.conv2d(x_forward, self.conv1_backward, padding=1)
        x = F.relu(x)
        x_est = F.conv2d(x, self.conv2_backward, padding=1)
        symloss = x_est - x_input
        return [x_pred, symloss]


class OfficialISTANet(torch.nn.Module):
    def __init__(self, LayerNo):
        super(OfficialISTANet, self).__init__()
        self.LayerNo = LayerNo
        onelayer = []
        for i in range(LayerNo):
            onelayer.append(OfficialBasicBlock())
        self.fcs = nn.ModuleList(onelayer)

    def forward(self, Phix, Phi, Qinit):
        PhiTPhi = torch.mm(torch.transpose(Phi, 0, 1), Phi)
        PhiTb = torch.mm(Phix, Phi)
        x = torch.mm(Phix, torch.transpose(Qinit, 0, 1))
        layers_sym = []
        for i in range(self.LayerNo):
            x, layer_sym = self.fcs[i](x, PhiTPhi, PhiTb)
            layers_sym.append(layer_sym)
        return [x, layers_sym]


def test_bitwise_vs_official():
    """Official instantiation vs transcription, same seed and weights."""
    torch.manual_seed(404)
    official = OfficialISTANet(9).eval()
    torch.manual_seed(404)
    ported = ISTANet(9).eval()
    # same seed => xavier draws must line up phase by phase
    for (k_on, v_on), (k_p, v_p) in zip(official.state_dict().items(),
                                        ported.state_dict().items()):
        assert k_on == k_p
        assert torch.equal(v_on, v_p), k_on

    torch.manual_seed(77)
    phix = torch.rand(4, 272)
    phi = torch.rand(272, 1089)
    qinit = torch.rand(1089, 272)
    with torch.no_grad():
        out_official, sym_official = official(phix, phi, qinit)
        out_ported, sym_ported = ported.forward_official(phix, phi, qinit)
    assert (out_official - out_ported).abs().max().item() == 0.0
    assert (sym_official[0] - sym_ported[0]).abs().max().item() == 0.0


def test_strict_checkpoint_load():
    """Official state_dict (net_params_*.pkl layout) loads strictly."""
    torch.manual_seed(405)
    official = OfficialISTANet(9).eval()
    ported = ISTANet(9).eval()
    ported.load_state_dict(official.state_dict(), strict=True)


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'istanet' in ARCH2_REGISTRY.names()


def test_detect_exact():
    torch.manual_seed(406)
    net = ISTANet(9).eval()
    assert ISTANetArch.detect(net.state_dict()) == 1.0


def test_detect_rejects_partial_layout():
    torch.manual_seed(407)
    sd = ISTANet(9).eval().state_dict()
    sd.pop('fcs.4.conv1_forward')
    assert ISTANetArch.detect(sd) == 0.0


def test_detect_rejects_rrdbnet():
    from realesrgan.archs2.rrdbnet_arch import RRDBNet
    torch.manual_seed(5)
    sd = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64,
                 num_block=2).state_dict()
    assert ISTANetArch.detect(sd) == 0.0


def test_build_infers_depth():
    torch.manual_seed(408)
    net = ISTANet(9).eval()
    model, arch_name, confidence = ARCH2_REGISTRY.load(net.state_dict())
    assert arch_name == 'istanet' and confidence == 1.0
    assert model.LayerNo == 9


# ------------------------------------------------------- block convenience
def test_forward_image_blocks():
    torch.manual_seed(409)
    net = ISTANet(9).eval()
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        y = net(x)
    assert y.shape == (1, 1, 64, 64)
    assert y.min() >= 0.0 and y.max() <= 1.0


def test_forward_rejects_non_grayscale():
    net = ISTANet(9).eval()
    try:
        net(torch.rand(1, 3, 64, 64))
        raise AssertionError('should have raised')
    except ValueError:
        pass
