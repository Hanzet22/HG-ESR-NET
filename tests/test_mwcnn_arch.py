"""Regression tests for the MWCNN arch (archs2 fallback registry).

Covers the official F160 grayscale layout (the "MWCNN_Haart_SRx" models of
lpj0/MWCNN_PyTorch) and community-style F64 / RGB variants through
random-weight round trips - no external checkpoint files needed.
"""

import pytest
import torch

from realesrgan.archs2.mwcnn_arch import DWT, IWT, MWCNN, MWCNNArch
from realesrgan.archs2.registry import ARCH2_REGISTRY


def _state_dict(model):
    """Random-weight state dict of the model (deterministic per instance)."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.fixture(scope='module')
def mwcnn_f160():
    torch.manual_seed(21)
    return MWCNN()  # official F160 configuration


@pytest.fixture(scope='module')
def mwcnn_f64():
    torch.manual_seed(22)
    return MWCNN(in_dwt=4, n_feats=64, out_dwt=4)  # MWCNN_M-style


@pytest.fixture(scope='module')
def mwcnn_rgb():
    torch.manual_seed(23)
    return MWCNN(in_dwt=12, n_feats=64, out_dwt=12)  # community RGB variant


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'mwcnn' in ARCH2_REGISTRY.names()


# ------------------------------------------------------------------ detect
def test_detect_full_confidence_official_layout(mwcnn_f160):
    assert MWCNNArch.detect(mwcnn_f160.state_dict()) == 1.0


def test_detect_full_confidence_f64(mwcnn_f64):
    assert MWCNNArch.detect(mwcnn_f64.state_dict()) == 1.0


def test_detect_full_confidence_rgb(mwcnn_rgb):
    assert MWCNNArch.detect(mwcnn_rgb.state_dict()) == 1.0


def test_detect_wrapped_checkpoint(mwcnn_f160):
    wrapped = {'params': mwcnn_f160.state_dict()}
    assert MWCNNArch.detect(MWCNNArch.strip_prefix(wrapped)) == 1.0


def test_detect_rejects_other_prefixes():
    assert MWCNNArch.detect({'conv1.weight': torch.zeros(1)}) == 0.0
    assert MWCNNArch.detect({}) == 0.0


def test_detect_rejects_extra_keys(mwcnn_f160):
    poisoned = dict(mwcnn_f160.state_dict())
    poisoned['upsample.0.weight'] = torch.zeros(1)
    assert MWCNNArch.detect(poisoned) == 0.0


def test_detect_rejects_non_bblock_depth(mwcnn_f160):
    poisoned = dict(mwcnn_f160.state_dict())
    poisoned['d_l1.0.conv.weight'] = poisoned.pop('d_l1.0.body.0.weight')
    assert MWCNNArch.detect(poisoned) == 0.0


# ------------------------------------------------------------------- build
def test_registry_round_trip_official(mwcnn_f160):
    sd = _state_dict(mwcnn_f160)
    model, name, conf = ARCH2_REGISTRY.load(sd)
    assert name == 'mwcnn' and conf == 1.0
    model.eval()
    x = torch.rand(1, 1, 16, 16)
    with torch.no_grad():
        assert torch.equal(model(x), mwcnn_f160(x))


def test_registry_round_trip_wrapped(mwcnn_f64):
    sd = _state_dict(mwcnn_f64)
    model, name, _ = ARCH2_REGISTRY.load({'params_ema': sd})
    assert name == 'mwcnn'
    model.eval()
    x = torch.rand(1, 1, 16, 16)
    with torch.no_grad():
        assert torch.equal(model(x), mwcnn_f64(x))


def test_hyperparameter_inference(mwcnn_f160):
    model, _, _ = ARCH2_REGISTRY.load(_state_dict(mwcnn_f160))
    # official F160 widths: head (4->160), d_l2 (640), pro_l3 (2560)
    assert model.head[0].body[0].weight.shape == (160, 4, 3, 3)
    assert model.d_l2[0].body[0].weight.shape == (640, 640, 3, 3)
    assert model.pro_l3[0].body[0].weight.shape == (640, 2560, 3, 3)
    assert model.tail[0].weight.shape == (4, 160, 3, 3)


def test_rgb_build_strict(mwcnn_rgb):
    model, name, _ = ARCH2_REGISTRY.load(_state_dict(mwcnn_rgb))
    assert name == 'mwcnn'
    assert model.head[0].body[0].weight.shape == (64, 12, 3, 3)


def test_bn_checkpoint_builds_strictly():
    torch.manual_seed(24)
    model = MWCNN(n_feats=32, bn=True)
    rebuilt, name, _ = ARCH2_REGISTRY.load(_state_dict(model))
    assert name == 'mwcnn'
    assert any(k.endswith('running_mean') for k in rebuilt.state_dict())


# ----------------------------------------------------------------- forward
def test_forward_shape_and_determinism(mwcnn_f160):
    x = torch.rand(1, 1, 16, 16)
    with torch.no_grad():
        y1, y2 = mwcnn_f160(x), mwcnn_f160(x)
    assert y1.shape == x.shape
    assert torch.equal(y1, y2)


def test_scale_idx_api(mwcnn_f160):
    assert mwcnn_f160.scale_idx == 0
    mwcnn_f160.set_scale(3)
    assert mwcnn_f160.scale_idx == 3


def test_odd_input_rejected(mwcnn_f160):
    with pytest.raises(RuntimeError):
        mwcnn_f160(torch.rand(1, 1, 15, 15))


def test_dwt_iwt_round_trip():
    x = torch.rand(1, 1, 16, 16)
    assert torch.allclose(IWT()(DWT()(x)), x, atol=1e-6)


def test_dwt_channel_layout():
    # Haar subbands quadruple the channels and halve the spatial size
    x = torch.rand(1, 3, 8, 8)
    y = DWT()(x)
    assert y.shape == (1, 12, 4, 4)
