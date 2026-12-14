"""Regression tests for the BSRN arch (archs2 fallback registry).

Covers the two released variants (BSRN x2/x3/x4 with Conv2d pointwise and
BSRN-S with Linear pointwise / RFDB blocks) through random-weight round
trips - no external checkpoint files needed.
"""

import pytest
import torch

from realesrgan.archs2.bsrn_arch import BSRN, BSRNArch
from realesrgan.archs2.registry import ARCH2_REGISTRY


def _state_dict(model):
    """Random-weight state dict of the model (deterministic per instance)."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.fixture(scope='module')
def bsrn_x4():
    torch.manual_seed(11)
    return BSRN(num_in_ch=3, num_feat=64, num_block=8, num_out_ch=3, upscale=4, linear_pw=False)


@pytest.fixture(scope='module')
def bsrn_x2():
    torch.manual_seed(12)
    return BSRN(num_in_ch=3, num_feat=64, num_block=8, num_out_ch=3, upscale=2, linear_pw=False)


@pytest.fixture(scope='module')
def bsrn_x3():
    torch.manual_seed(15)
    return BSRN(num_in_ch=3, num_feat=64, num_block=8, num_out_ch=3, upscale=3, linear_pw=False)


@pytest.fixture(scope='module')
def bsrn_s_x4():
    torch.manual_seed(13)
    return BSRN(num_in_ch=3, num_feat=48, num_block=5, num_out_ch=3, upscale=4, linear_pw=True)


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'bsrn' in ARCH2_REGISTRY.names()


# ------------------------------------------------------------------ detect
def test_detect_full_confidence_conv_variant(bsrn_x4):
    assert BSRNArch.detect(bsrn_x4.state_dict()) == 1.0


def test_detect_full_confidence_linear_variant(bsrn_s_x4):
    assert BSRNArch.detect(bsrn_s_x4.state_dict()) == 1.0


def test_detect_wrapped_checkpoint(bsrn_x4):
    wrapped = {'params_ema': bsrn_x4.state_dict()}
    assert BSRNArch.detect(BSRNArch.strip_prefix(wrapped)) == 1.0


def test_detect_rejects_other_archs(bsrn_x4):
    keys = set(bsrn_x4.state_dict())
    # RFDN-style flat conv keys
    assert BSRNArch.detect({'fea_conv.weight': None}) == 0.0
    # LIIF/LTE implicit archs (imnet layers)
    assert BSRNArch.detect({'imnet.layers.0.weight': None}) == 0.0
    # truncated checkpoint
    assert BSRNArch.detect({k: v for k, v in bsrn_x4.state_dict().items() if not k.startswith('B1.')}) == 0.0
    assert 'fea_conv.pw.weight' in keys  # sanity: the fixture really has BSRN keys


def test_detect_rejects_bscon_s_variant():
    # BSConvS uses pw1/pw2 pointwise keys; never released by the authors,
    # so detect() must not claim it.
    sd = {k.replace('.pw.', '.pw2.'): v for k, v in _state_dict(
        BSRN(num_in_ch=3, num_feat=16, num_block=2, upscale=4, linear_pw=False)).items()
        if not k.endswith('.pw.bias')}
    assert BSRNArch.detect(sd) == 0.0


# ------------------------------------------------------------------- build
@pytest.mark.parametrize('fixture_name, out_size', [
    ('bsrn_x4', 96),
    ('bsrn_x2', 48),
    ('bsrn_s_x4', 96),
])
def test_registry_round_trip(request, fixture_name, out_size):
    model = request.getfixturevalue(fixture_name)
    model.eval()
    sd = _state_dict(model)

    rebuilt = BSRNArch.build(sd)
    rebuilt.eval()

    x = torch.rand(1, 3, 24, 24)
    with torch.no_grad():
        a = model(x)
        b = rebuilt(x)
    assert a.shape == b.shape == (1, 3, out_size, out_size)
    assert torch.equal(a, b)  # bitwise: strict load preserves exact weights


def test_build_infers_hyperparameters(bsrn_s_x4):
    rebuilt = BSRNArch.build(_state_dict(bsrn_s_x4))
    assert rebuilt.num_block == 5
    assert rebuilt.linear_pw is True
    # Linear pointwise flavour: c1 must be nn.Linear
    import torch.nn as nn
    assert isinstance(rebuilt.c1, nn.Linear)
    assert hasattr(rebuilt.B1, 'cw') and hasattr(rebuilt.B1, 'conv_out')


def test_build_conv_variant_infers_scale(bsrn_x2):
    rebuilt = BSRNArch.build(_state_dict(bsrn_x2))
    assert rebuilt.num_block == 8
    assert rebuilt.linear_pw is False
    import torch.nn as nn
    assert isinstance(rebuilt.c1, nn.Conv2d)
    assert rebuilt.upsampler.upsampleOneStep[0].out_channels == 12  # 3 * 2^2


def test_build_accepts_wrapped_checkpoint(bsrn_x4):
    wrapped = {'params': _state_dict(bsrn_x4)}
    rebuilt = BSRNArch.build(BSRNArch.strip_prefix(wrapped))
    assert rebuilt.num_block == 8


# ----------------------------------------------------------------- forward
@pytest.mark.parametrize('fixture_name, out_size', [
    ('bsrn_x4', 96),
    ('bsrn_x3', 72),
    ('bsrn_s_x4', 96),
])
def test_output_shape_and_determinism(request, fixture_name, out_size):
    model = request.getfixturevalue(fixture_name)
    model.eval()
    x = torch.rand(1, 3, 24, 24)
    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)
    assert y1.shape == (1, 3, out_size, out_size)
    assert torch.equal(y1, y2)  # pure conv/linear net: deterministic


def test_input_12channel_replication_is_internal(bsrn_x4):
    # the 4x channel replication happens inside forward; the model itself
    # must still accept a plain 3-channel input
    x = torch.rand(2, 3, 16, 16)
    with torch.no_grad():
        y = bsrn_x4(x)
    assert y.shape == (2, 3, 64, 64)
