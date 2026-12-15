"""Regression tests for the LatticeNet arch (archs2 fallback registry).

The reference implementation (ymff0592/super-resolution - the only public
PyTorch LatticeNet, no LICENSE, NON-COMMERCIAL flagged) is exercised through
random-weight round trips: x2/x3/x4 releases, the CC mean+std attention
signature, the backward TDM fusion and strict registry round trips.
"""

import pytest
import torch

from realesrgan.archs2.latticenet_arch import CC, LatticeNet, LatticeNetArch
from realesrgan.archs2.registry import ARCH2_REGISTRY


def _make(scale, n_feats=64, n_units=4, seed=0):
    torch.manual_seed(seed)
    return LatticeNet(n_feats=n_feats, scale=scale, n_units=n_units)


@pytest.fixture(scope='module')
def latticenet_x4():
    return _make(4, seed=41)


@pytest.fixture(scope='module')
def latticenet_x2():
    return _make(2, seed=42)


@pytest.fixture(scope='module')
def latticenet_x3():
    return _make(3, seed=43)


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'latticenet' in ARCH2_REGISTRY.names()


# ------------------------------------------------------------------ detect
def test_detect_full_confidence(latticenet_x4):
    assert LatticeNetArch.detect(latticenet_x4.state_dict()) == 1.0


def test_detect_all_scales(latticenet_x2, latticenet_x3):
    assert LatticeNetArch.detect(latticenet_x2.state_dict()) == 1.0
    assert LatticeNetArch.detect(latticenet_x3.state_dict()) == 1.0


def test_detect_wrapped_checkpoint(latticenet_x4):
    wrapped = {'params': latticenet_x4.state_dict()}
    assert LatticeNetArch.detect(LatticeNetArch.strip_prefix(wrapped)) == 1.0


@pytest.fixture(scope='module')
def rrdbnet_sd():
    from realesrgan.archs2.rrdbnet_arch import RRDBNet
    torch.manual_seed(7)
    return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=2).state_dict()


def test_detect_rejects_rrdbnet(rrdbnet_sd):
    assert LatticeNetArch.detect(rrdbnet_sd) == 0.0


def test_detect_rejects_missing_cc_signature(latticenet_x4):
    sd = dict(latticenet_x4.state_dict())
    del sd['body_unit1.fea_ca1.conv_std.0.weight']
    assert LatticeNetArch.detect(sd) == 0.0


# ------------------------------------------------------------------- build
@pytest.mark.parametrize('scale', [2, 3, 4])
def test_build_round_trip(scale):
    net = _make(scale, seed=50 + scale)
    sd = net.state_dict()
    model = LatticeNetArch.build(sd)
    model.load_state_dict(sd, strict=True)
    for k, v in sd.items():
        assert torch.equal(dict(model.state_dict())[k], v)


def test_build_infers_scale(latticenet_x2, latticenet_x3, latticenet_x4):
    for net, scale in ((latticenet_x2, 2), (latticenet_x3, 3), (latticenet_x4, 4)):
        model = LatticeNetArch.build(net.state_dict())
        lr = torch.rand(1, 3, 8, 8)
        with torch.no_grad():
            y = model(lr)
        assert y.shape == (1, 3, 8 * scale, 8 * scale)


def test_build_rejects_bad_tail_channels(latticenet_x4):
    sd = dict(latticenet_x4.state_dict())
    sd['tail.1.weight'] = torch.randn(50, 64, 3, 3)  # not 3 * scale^2
    with pytest.raises(ValueError):
        LatticeNetArch.build(sd)


# -------------------------------------------------------------------- CC
def test_cc_attention_uses_mean_and_std():
    torch.manual_seed(11)
    cc = CC(64)
    x = torch.rand(1, 64, 8, 8)
    y = cc(x)
    # CC emits a (B, C, 1, 1) coefficient map - callers broadcast-multiply it
    assert y.shape == (1, 64, 1, 1)
    # sigmoid heads -> coefficients in (0, 1)
    assert (y >= 0).all() and (y <= 1).all()
    # constant spatial input: unbiased std over the spatial dim is 0
    x_const = torch.full((1, 64, 8, 8), 0.5)
    y_const = cc(x_const)
    assert torch.isfinite(y_const).all()


def test_cc_matches_naive_reference():
    torch.manual_seed(12)
    cc = CC(64)
    x = torch.rand(2, 64, 6, 7)
    # naive reference of the CC forward
    pooled = torch.nn.functional.adaptive_avg_pool2d(x, 1)
    ca_mean = cc.conv_mean(pooled)
    std = x.view(2, 64, -1).std(dim=2, keepdim=True).view(2, 64, 1, 1)
    ca_var = cc.conv_std(std)
    expected = (ca_mean + ca_var) / 2.0
    assert torch.equal(cc(x), expected)


# ------------------------------------------------------------- forward
def test_forward_deterministic(latticenet_x4):
    net = latticenet_x4.eval()
    x = torch.rand(1, 3, 10, 14)
    with torch.no_grad():
        assert torch.equal(net(x), net(x))


def test_forward_div2k_mean_shift_round_trip():
    # sub_mean / add_mean are an identity-weight mean shift pair: with the
    # checkpoint defaults the conv stack output flows through unchanged bias
    net = _make(2, seed=13).eval()
    sd = net.state_dict()
    assert torch.equal(sd['sub_mean.weight'], torch.eye(3).view(3, 3, 1, 1))
    assert torch.allclose(sd['sub_mean.bias'], -255.0 * torch.tensor([0.4488, 0.4371, 0.4040]))
    assert torch.allclose(sd['add_mean.bias'], 255.0 * torch.tensor([0.4488, 0.4371, 0.4040]))


def test_forward_tdm_fusion_runs(latticenet_x4):
    net = latticenet_x4.eval()
    x = torch.rand(1, 3, 8, 8)
    with torch.no_grad():
        y = net(x)
    assert y.shape == (1, 3, 32, 32) and torch.isfinite(y).all()


# ------------------------------------------------- registry hybrid load
def test_registry_hybrid_load(latticenet_x4):
    sd = latticenet_x4.state_dict()
    model, arch_name, confidence = ARCH2_REGISTRY.load(sd)
    assert arch_name == 'latticenet' and confidence == 1.0
    model.load_state_dict(sd, strict=True)
