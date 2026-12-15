"""Regression tests for the SRNO and FBCNN archs (archs2 fallback registry).

Random-weight round trips - no external checkpoint files needed. SRNO is
additionally checked for deterministic queries (the official query
interface contract: same weights + same coord/cell -> identical output),
plus the arbitrary-scale pipeline contract. FBCNN covers the quality-factor
output, the external qf_input override and the pad-to-multiple-of-8 path.
"""

import pytest
import torch

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.srno_arch import SRNO, SRNOArch
from realesrgan.archs2.fbcnn_arch import FBCNN, FBCNNArch


@pytest.fixture(scope='module')
def srno():
    torch.manual_seed(51)
    return SRNO(width=256, blocks=16).eval()


@pytest.fixture(scope='module')
def fbcnn():
    torch.manual_seed(52)
    return FBCNN(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4).eval()


def _srno_state_dict():
    torch.manual_seed(51)
    return SRNO(width=256, blocks=16).state_dict()


def _fbcnn_state_dict():
    torch.manual_seed(52)
    return FBCNN(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4).state_dict()


# ---------------------------------------------------------------- registry
def test_registered():
    names = ARCH2_REGISTRY.names()
    assert 'srno' in names and 'fbcnn' in names


# ------------------------------------------------------------------ detect
def test_srno_detect(srno):
    assert SRNOArch.detect(srno.state_dict()) == 1.0


def test_fbcnn_detect(fbcnn):
    assert FBCNNArch.detect(fbcnn.state_dict()) == 1.0


def test_srno_detect_wrapped(srno):
    wrapped = {'params': srno.state_dict()}
    assert SRNOArch.detect(SRNOArch.strip_prefix(wrapped)) == 1.0


def test_detect_cross_reject():
    assert SRNOArch.detect(_fbcnn_state_dict()) == 0.0
    assert FBCNNArch.detect(_srno_state_dict()) == 0.0


# ------------------------------------------------------------------- build
def test_srno_build_roundtrip(srno):
    model, arch_name, confidence = ARCH2_REGISTRY.load(srno.state_dict())
    assert arch_name == 'srno' and confidence == 1.0
    assert model.width == srno.width and model.conv0.heads == 16
    assert model.encoder.head[0].weight.shape == srno.encoder.head[0].weight.shape


def test_fbcnn_build_roundtrip(fbcnn):
    model, arch_name, _ = ARCH2_REGISTRY.load(fbcnn.state_dict())
    assert arch_name == 'fbcnn'
    assert model.nb == 4 and model.qf_pred[10].out_features == 1


# ----------------------------------------------------------------- forward
def test_srno_pipeline_arbitrary_scale(srno):
    x = torch.rand(1, 3, 12, 12)
    with torch.no_grad():
        y4 = srno(x, out_scale=4)
        y25 = srno(x, out_scale=2.5)
    assert y4.shape == (1, 3, 48, 48)
    assert y25.shape == (1, 3, 30, 30)
    assert 0.0 <= y4.min() and y4.max() <= 1.0


def test_srno_query_deterministic(srno):
    """Same weights + same coord/cell -> identical query output."""
    from realesrgan.archs2.srno_arch import make_coord
    x = torch.rand(1, 3, 12, 12) * 2 - 1
    coord = make_coord((48, 48), flatten=False, device=x.device).unsqueeze(0)
    cell = torch.tensor([2 / 48, 2 / 48]).unsqueeze(0)
    with torch.no_grad():
        r1 = srno.forward_official(x, coord, cell)
        r2 = srno.forward_official(x, coord, cell)
    assert torch.equal(r1, r2)


def test_fbcnn_pipeline(fbcnn):
    x = torch.rand(1, 3, 48, 48)
    with torch.no_grad():
        y = fbcnn(x)
    assert y.shape == (1, 3, 48, 48)  # scale-1 restoration
    assert 0.0 <= y.min() and y.max() <= 1.0


def test_fbcnn_qf_input_override(fbcnn):
    """External qf_input must bypass the predicted quality factor."""
    x = torch.rand(1, 3, 24, 24)
    with torch.no_grad():
        _, qf_pred = fbcnn.forward_official(x)
        y7, _ = fbcnn.forward_official(x, qf_input=torch.full((1, 1), 0.7))
        y3, _ = fbcnn.forward_official(x, qf_input=torch.full((1, 1), 0.3))
    assert not torch.equal(y7, y3)
    assert 0 < qf_pred.min() and qf_pred.max() < 1


def test_fbcnn_pad_to_multiple_of_8(fbcnn):
    x = torch.rand(1, 3, 45, 51)  # not divisible by 8
    with torch.no_grad():
        y = fbcnn.forward_official(x)[0]
    assert y.shape == (1, 3, 45, 51)
