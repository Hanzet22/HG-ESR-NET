"""Regression tests for the USRNet arch (archs2 fallback registry).

Covers the two released official variants (usrnet.pth 8 iterations / 64
hidden, usrnet_tiny.pth 6 / 32 / 16-wide UNet) through random-weight round
trips - no external checkpoint files needed. The FFT data module is
additionally exercised so the legacy-torch rfft/irfft modern port stays
honest (an unnormalized-inverse port would multiply every data step by the
FFT size and diverge).
"""

import pytest
import torch

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.usrnet_arch import (USRNet, USRNetArch, cabs2, cconj, cmul, p2o, r2c, upsample, _rfft)


@pytest.fixture(scope='module')
def usrnet_x4():
    torch.manual_seed(41)
    return USRNet(n_iter=8, h_nc=64, in_nc=4, out_nc=3, nc=[64, 128, 256, 512], nb=2)


@pytest.fixture(scope='module')
def usrnet_tiny_x4():
    torch.manual_seed(42)
    return USRNet(n_iter=6, h_nc=32, in_nc=4, out_nc=3, nc=[16, 32, 64, 128], nb=2)


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'usrnet' in ARCH2_REGISTRY.names()


# ------------------------------------------------------------------ detect
def test_detect_full_confidence_full_variant(usrnet_x4):
    assert USRNetArch.detect(usrnet_x4.state_dict()) == 1.0


def test_detect_full_confidence_tiny_variant(usrnet_tiny_x4):
    assert USRNetArch.detect(usrnet_tiny_x4.state_dict()) == 1.0


def test_detect_wrapped_checkpoint(usrnet_x4):
    wrapped = {'params': usrnet_x4.state_dict()}
    assert USRNetArch.detect(USRNetArch.strip_prefix(wrapped)) == 1.0


@pytest.fixture(scope='module')
def rrdbnet_sd():
    from realesrgan.archs2.rrdbnet_arch import RRDBNet
    torch.manual_seed(7)
    return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=2).state_dict()


def test_detect_rejects_rrdbnet(rrdbnet_sd):
    assert USRNetArch.detect(rrdbnet_sd) == 0.0


def test_detect_rejects_own_arch_with_d_weights(usrnet_x4):
    sd = dict(usrnet_x4.state_dict())
    sd['d.something.weight'] = torch.zeros(1)
    assert USRNetArch.detect(sd) == 0.0


# ------------------------------------------------------------------- build
def test_build_roundtrip_full(usrnet_x4):
    model, arch_name, confidence = ARCH2_REGISTRY.load(usrnet_x4.state_dict())
    assert arch_name == 'usrnet' and confidence == 1.0
    assert model.n == 8
    assert model.h.mlp[0].out_channels == 64
    assert model.p.m_head.weight.shape == usrnet_x4.p.m_head.weight.shape


def test_build_roundtrip_tiny(usrnet_tiny_x4):
    model, arch_name, _ = ARCH2_REGISTRY.load(usrnet_tiny_x4.state_dict())
    assert arch_name == 'usrnet'
    assert model.n == 6
    assert model.p.m_head.weight.shape == usrnet_tiny_x4.p.m_head.weight.shape


# ----------------------------------------------------------------- forward
def _delta_kernel(batch, device='cpu'):
    k = torch.zeros(batch, 1, 5, 5, device=device)
    k[:, 0, 2, 2] = 1.
    return k


def test_pipeline_forward_shapes(usrnet_tiny_x4):
    m = usrnet_tiny_x4.eval()
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (1, 3, 64, 64)
    assert torch.isfinite(y).all()


def test_pipeline_matches_official_with_defaults(usrnet_tiny_x4):
    m = usrnet_tiny_x4.eval()
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        y_pipeline = m(x)
        y_official = m.forward_official(x, _delta_kernel(1), 4, torch.zeros(1, 1, 1, 1))
    assert torch.equal(y_pipeline, y_official)


def test_forward_official_accepts_explicit_kernel_and_sigma(usrnet_tiny_x4):
    m = usrnet_tiny_x4.eval()
    x = torch.rand(1, 3, 16, 16)
    k = _delta_kernel(1)
    k[0, 0, 2, 1] = 0.5  # slightly non-identity kernel
    k = k / k.sum()
    with torch.no_grad():
        y = m.forward_official(x, k, 4, torch.full((1, 1, 1, 1), 0.05))
    assert y.shape == (1, 3, 64, 64)
    assert torch.isfinite(y).all()


def test_datamodule_delta_kernel_bounded(usrnet_tiny_x4):
    """Regression guard for the legacy torch.irfft 1/n normalization port:
    with a delta kernel the closed-form data step must stay bounded, never
    gaining the FFT size factor."""
    m = usrnet_tiny_x4.eval()
    y = torch.rand(1, 3, 8, 8)
    sf = 4
    k = _delta_kernel(1).repeat(1, 3, 1, 1)
    with torch.no_grad():
        FB = p2o(k, (8 * sf, 8 * sf))
        FBC = cconj(FB)
        F2B = r2c(cabs2(FB))
        STy = upsample(y, sf=sf)
        FBFy = cmul(FBC, _rfft(STy))
        x = torch.nn.functional.interpolate(y, scale_factor=sf, mode='nearest')
        alpha = torch.full((1, 1, 1, 1), 10.0)
        out = m.d(x, FB, FBC, F2B, FBFy, alpha, sf)
    assert torch.isfinite(out).all()
    assert out.abs().max() < 10.0
    # alpha >> 1 pulls the solution toward the current estimate; alpha small
    # pulls it toward the data (STy) - sanity anchor for both extremes
    assert out.abs().max() >= STy.abs().max() * 0.5


def test_iteration_does_not_explode(usrnet_tiny_x4):
    """Regression guard: the full unfolding must not diverge."""
    m = usrnet_tiny_x4.eval()
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        y = m(x)
    assert y.abs().max() < 1e3
