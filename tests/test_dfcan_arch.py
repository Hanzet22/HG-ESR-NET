"""Regression tests for the DFCAN arch (archs2 fallback registry).

The official implementation is Keras/TF with .h5 checkpoints (no PyTorch
state_dict exists), so verification is structural + functional: FFT helper
cross-checked against a numpy float64 reference, quadrant-swap semantics,
registry round trip of a random-weight DFCAN, detection behavior and the
[0, 1] grayscale contract.
"""

import numpy as np
import pytest
import torch

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.dfcan_arch import DFCAN, DFCANArch, fft2d_gamma, fftshift2d_resize


@pytest.fixture(scope='module')
def dfcan():
    torch.manual_seed(21)
    return DFCAN(scale=2).eval()


def test_fft2d_gamma_matches_numpy_reference():
    """|FFT(real, gamma=0.8)| cross-checked against numpy float64."""
    torch.manual_seed(1)
    x = torch.rand(1, 4, 16, 16, dtype=torch.float64)
    out = fft2d_gamma(x, gamma=0.8)
    ref = np.power(np.abs(np.fft.fft2(x.numpy())) + 1e-8, 0.8)
    assert np.abs(out.numpy() - ref).max() < 1e-10


def test_fftshift2d_quadrant_swap():
    """The four-quadrant swap must preserve the value multiset and match
    the official fs11/fs12/fs21/fs22 slice semantics exactly."""
    x = torch.arange(16, dtype=torch.float64).view(1, 1, 4, 4)
    out = fftshift2d_resize(x, size_psc=4)
    fs11 = x[:, :, 2:4, 2:4]
    fs12 = x[:, :, 2:4, 0:2]
    fs21 = x[:, :, 0:2, 2:4]
    fs22 = x[:, :, 0:2, 0:2]
    expected = torch.cat([torch.cat([fs11, fs21], dim=2),
                          torch.cat([fs12, fs22], dim=2)], dim=3)
    assert torch.equal(out, expected)
    assert torch.equal(out.flatten().sort().values, x.flatten().sort().values)


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'dfcan' in ARCH2_REGISTRY.names()


def test_detect_exact(dfcan):
    assert DFCANArch.detect(dfcan.state_dict()) == 0.85


def test_detect_rejects_rgb_first_conv():
    torch.manual_seed(2)
    sd = DFCAN(scale=2).state_dict()
    sd['head.weight'] = torch.randn(64, 3, 3, 3)
    assert DFCANArch.detect(sd) == 0.0


def test_detect_rejects_rrdbnet():
    from realesrgan.archs2.rrdbnet_arch import RRDBNet
    torch.manual_seed(5)
    sd = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64,
                 num_block=2).state_dict()
    assert DFCANArch.detect(sd) == 0.0


# ------------------------------------------------------------------- build
def test_build_roundtrip_strict(dfcan):
    model, arch_name, confidence = ARCH2_REGISTRY.load(dfcan.state_dict())
    assert arch_name == 'dfcan'
    assert confidence == 0.85
    for k, v in dfcan.state_dict().items():
        assert torch.equal(model.state_dict()[k], v), k


def test_build_infers_scale():
    torch.manual_seed(3)
    net = DFCAN(scale=4).eval()
    model, _, _ = ARCH2_REGISTRY.load(net.state_dict())
    assert model.scale == 4


# ----------------------------------------------------------- forward contract
def test_forward_shape_and_range(dfcan):
    torch.manual_seed(4)
    x = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        y = dfcan(x)
    assert y.shape == (1, 1, 64, 64)
    assert y.min() >= 0.0 and y.max() <= 1.0  # sigmoid output
    assert getattr(dfcan, 'scale') == 2


def test_forward_odd_size_runs(dfcan):
    """The official Keras build has a static 128x128 input (even sizes);
    the PyTorch port's dynamic shapes also accept odd sizes - the quadrant
    swap floors its halves, matching the official slice semantics."""
    x = torch.rand(1, 1, 29, 29)
    with torch.no_grad():
        y = dfcan(x)
    assert y.shape == (1, 1, 58, 58)
    assert y.min() >= 0.0 and y.max() <= 1.0
