"""Regression tests for the RLFN arch (archs2 fallback registry).

Covers all three released variants (RLFN 52f/6 blocks, RLFN_S 48f/6 blocks,
RLFN_Prune NTIRE 46f + mid 48/4 blocks) through random-weight round trips -
no external checkpoint files needed.
"""

import pytest
import torch

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.rfdn_arch import RFDNArch
from realesrgan.archs2.rlfn_arch import RLFN, RLFNArch


def _state_dict(model):
    """Random-weight state dict of the model (deterministic per instance)."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.fixture(scope='module')
def rlfn_x4():
    torch.manual_seed(31)
    return RLFN(feature_channels=52, num_blocks=6, upscale=4)  # official paper default


@pytest.fixture(scope='module')
def rlfn_s_x4():
    torch.manual_seed(32)
    return RLFN(feature_channels=48, num_blocks=6, upscale=4)  # RLFN_S


@pytest.fixture(scope='module')
def rlfn_ntire_x4():
    torch.manual_seed(33)
    return RLFN(feature_channels=46, num_blocks=4, mid_channels=48, upscale=4)  # NTIRE winner


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'rlfn' in ARCH2_REGISTRY.names()


# ------------------------------------------------------------------ detect
def test_detect_full_confidence_paper_variant(rlfn_x4):
    assert RLFNArch.detect(rlfn_x4.state_dict()) == 1.0


def test_detect_full_confidence_s_variant(rlfn_s_x4):
    assert RLFNArch.detect(rlfn_s_x4.state_dict()) == 1.0


def test_detect_full_confidence_ntire_variant(rlfn_ntire_x4):
    assert RLFNArch.detect(rlfn_ntire_x4.state_dict()) == 1.0


def test_detect_wrapped_checkpoint(rlfn_x4):
    wrapped = {'params_ema': rlfn_x4.state_dict()}
    assert RLFNArch.detect(RLFNArch.strip_prefix(wrapped)) == 1.0


def test_detect_rejects_other_prefixes():
    assert RLFNArch.detect({'fea_conv.weight': torch.zeros(1)}) == 0.0
    assert RLFNArch.detect({}) == 0.0


def test_detect_rejects_rfdb_style_keys():
    # RFDN-family RFDB blocks carry c4_r / c1_d keys - never an RLFN layout
    poisoned = {k.replace('.c5.', '.c1_d.') if '.c5.' in k else k: v
                for k, v in _state_dict(
                    RLFN(feature_channels=16, num_blocks=2, upscale=4)).items()}
    assert RLFNArch.detect(poisoned) == 0.0


def test_detect_rejects_extra_keys(rlfn_x4):
    poisoned = dict(rlfn_x4.state_dict())
    poisoned['upsample.0.weight'] = torch.zeros(1)
    assert RLFNArch.detect(poisoned) == 0.0


def test_rfdn_still_rejects_rlfn_layout(rlfn_x4):
    # the inverse direction: RFDN's detect must not claim an RLFN checkpoint
    assert RFDNArch.detect(rlfn_x4.state_dict()) == 0.0


# ------------------------------------------------------------------- build
def test_registry_round_trip_paper(rlfn_x4):
    sd = _state_dict(rlfn_x4)
    model, name, conf = ARCH2_REGISTRY.load(sd)
    assert name == 'rlfn' and conf == 1.0
    model.eval()
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        assert torch.equal(model(x), rlfn_x4(x))


def test_registry_round_trip_wrapped(rlfn_ntire_x4):
    model, name, _ = ARCH2_REGISTRY.load({'params': _state_dict(rlfn_ntire_x4)})
    assert name == 'rlfn'
    model.eval()
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        assert torch.equal(model(x), rlfn_ntire_x4(x))


def test_hyperparameter_inference_paper(rlfn_x4):
    model, _, _ = ARCH2_REGISTRY.load(_state_dict(rlfn_x4))
    assert model.conv_1.weight.shape == (52, 3, 3, 3)
    assert model.block_1.c1_r.weight.shape == (52, 52, 3, 3)  # mid == feature
    assert model.block_1.esa.conv1.weight.shape == (16, 52, 1, 1)  # esa_channels 16
    assert model.upsampler[0].out_channels == 48  # 3 * 4^2
    assert model.num_blocks == 6


def test_hyperparameter_inference_ntire(rlfn_ntire_x4):
    model, _, _ = ARCH2_REGISTRY.load(_state_dict(rlfn_ntire_x4))
    assert model.conv_1.weight.shape == (46, 3, 3, 3)
    assert model.block_1.c1_r.weight.shape == (48, 46, 3, 3)  # separate mid_channels
    assert model.num_blocks == 4


def test_scale_inference(rlfn_x4):
    model, _, _ = ARCH2_REGISTRY.load(_state_dict(rlfn_x4))
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        assert model(x).shape == (1, 3, 64, 64)


# ----------------------------------------------------------------- forward
def test_forward_shape_and_determinism(rlfn_x4):
    x = torch.rand(1, 3, 24, 24)
    with torch.no_grad():
        y1, y2 = rlfn_x4(x), rlfn_x4(x)
    assert y1.shape == (1, 3, 96, 96)
    assert torch.equal(y1, y2)  # pure conv net: deterministic


def test_leakyrelu_slope_official(rlfn_x4):
    # official activation: LeakyReLU(0.05, inplace)
    assert rlfn_x4.block_1.act.negative_slope == 0.05
    assert rlfn_x4.block_1.act.inplace is True


def test_esa_dead_relu_module(rlfn_x4):
    # official ESA declares self.relu but never calls it - parameter-less
    assert hasattr(rlfn_x4.block_1.esa, 'relu')
    assert len(list(rlfn_x4.block_1.esa.relu.parameters())) == 0
