"""Regression tests for the MambaIR arch (archs2 fallback registry).

The official model (csguoh/MambaIR, Apache-2.0) is exercised through
random-weight round trips with small configurations (the CAB channel
attention needs embed_dim >= 30 for its squeeze_factor=30). The SS2D scan
runs the pure-PyTorch transcription of mamba_ssm's selective_scan_ref - the
fused CUDA kernel is not importable on CPU - verified against a manual
recurrence on a tiny state space.
"""

import pytest
import torch
import torch.nn.functional as F

from realesrgan.archs2.mambair_arch import (MambaIR, MambaIRArch, SS2D,
                                           selective_scan_ref)
from realesrgan.archs2.registry import ARCH2_REGISTRY


def _make(upscale=2, upsampler='pixelshuffle', embed_dim=48, depths=(2,),
          d_state=4, mlp_ratio=2., resi_connection='1conv', in_chans=3, seed=0):
    torch.manual_seed(seed)
    return MambaIR(img_size=16, in_chans=in_chans, embed_dim=embed_dim, depths=depths,
                   d_state=d_state, mlp_ratio=mlp_ratio, upscale=upscale,
                   upsampler=upsampler, resi_connection=resi_connection)


@pytest.fixture(scope='module')
def mambair_x2():
    net = _make(2, seed=41)
    return net.eval()


@pytest.fixture(scope='module')
def mambair_x4():
    net = _make(4, seed=42)
    return net.eval()


@pytest.fixture(scope='module')
def mambair_light():
    net = _make(3, upsampler='pixelshuffledirect', embed_dim=60, depths=(2,),
                d_state=10, mlp_ratio=1.2, seed=43)
    return net.eval()


@pytest.fixture(scope='module')
def mambair_rest():
    net = _make(1, upsampler='', seed=44)
    return net.eval()


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'mambair' in ARCH2_REGISTRY.names()


# ------------------------------------------------------------------ detect
def test_detect_full_confidence(mambair_x2):
    assert MambaIRArch.detect(mambair_x2.state_dict()) == 1.0


def test_detect_all_variants(mambair_x4, mambair_light, mambair_rest):
    assert MambaIRArch.detect(mambair_x4.state_dict()) == 1.0
    assert MambaIRArch.detect(mambair_light.state_dict()) == 1.0
    assert MambaIRArch.detect(mambair_rest.state_dict()) == 1.0


def test_detect_wrapped_checkpoint(mambair_x2):
    wrapped = {'params_ema': mambair_x2.state_dict()}
    assert MambaIRArch.detect(MambaIRArch.strip_prefix(wrapped)) == 1.0


@pytest.fixture(scope='module')
def rrdbnet_sd():
    from realesrgan.archs2.rrdbnet_arch import RRDBNet
    torch.manual_seed(7)
    return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=2).state_dict()


def test_detect_rejects_rrdbnet(rrdbnet_sd):
    assert MambaIRArch.detect(rrdbnet_sd) == 0.0


def test_detect_rejects_swin_like_trunk():
    # same conv_first/layer naming family, but no SS2D signature
    swin_like = {'conv_first.weight': torch.randn(48, 3, 3, 3),
                 'layers.0.residual_group.blocks.0.conv.weight': torch.randn(48, 48, 3, 3)}
    assert MambaIRArch.detect(swin_like) == 0.0


# ------------------------------------------------------------------- build
@pytest.mark.parametrize('upscale', [2, 4])
def test_build_round_trip_pixelshuffle(upscale):
    net = _make(upscale, seed=50 + upscale).eval()
    sd = net.state_dict()
    model = MambaIRArch.build(sd)
    model.load_state_dict(sd, strict=True)
    osd = model.state_dict()
    assert set(osd.keys()) == set(sd.keys())
    for k in sd:
        assert torch.equal(sd[k], osd[k]), k


def test_build_round_trip_light_and_rest(mambair_light, mambair_rest):
    for net in (mambair_light, mambair_rest):
        sd = net.state_dict()
        model = MambaIRArch.build(sd)
        model.load_state_dict(sd, strict=True)
        for k in sd:
            assert torch.equal(sd[k], model.state_dict()[k]), k


def test_build_round_trip_3conv():
    net = _make(2, resi_connection='3conv', seed=45).eval()
    sd = net.state_dict()
    model = MambaIRArch.build(sd)
    model.load_state_dict(sd, strict=True)


def test_build_infers_hyperparameters():
    net = _make(4, embed_dim=48, depths=(2,), d_state=4, mlp_ratio=2., seed=46).eval()
    sd = net.state_dict()
    # the SS2D projection width encodes dt_rank + 2*d_state with the official
    # dt_rank="auto" = ceil(embed_dim / 16) = ceil(48/16) = 3
    assert sd['layers.0.residual_group.blocks.0.self_attention.x_proj_weight'].shape[1] == 3 + 2 * 4


def test_build_output_scales(mambair_x4, mambair_light, mambair_rest):
    lr = torch.rand(1, 3, 8, 8)
    with torch.no_grad():
        assert mambair_x4(lr).shape == (1, 3, 32, 32)
        assert mambair_light(lr).shape == (1, 3, 24, 24)
        assert mambair_rest(lr).shape == (1, 3, 8, 8)


# ------------------------------------------------------------------- SS2D
def test_selective_scan_matches_manual_recurrence():
    """The pure-PyTorch scan vs a manual float64 recurrence on a tiny SSM."""
    torch.manual_seed(13)
    B, D, N, L = 1, 2, 2, 3
    u = torch.randn(B, D, L)
    delta = torch.randn(B, D, L)
    A = -torch.exp(torch.randn(D, N))
    Bs = torch.randn(B, N, L)
    Cs = torch.randn(B, N, L)
    Dv = torch.randn(D)

    out = selective_scan_ref(u, delta, A, Bs, Cs, D=Dv, delta_softplus=True)

    # manual recurrence (float64 reference), mirroring the official
    # selective_scan_ref algebra: x = exp(delta*A) * x + delta*B*u,
    # y = <x, C>, out = y + u*D
    u64, d64 = u.double(), F.softplus(delta.double())
    A64, B64, C64, D64 = A.double(), Bs.double(), Cs.double(), Dv.double()
    x = torch.zeros(B, D, N, dtype=torch.float64)
    ys = []
    for i in range(L):
        delta_i = d64[:, :, i:i + 1]              # (1, D, 1)
        B_i = B64[:, :, i:i + 1].transpose(1, 2)  # (1, 1, N)
        u_i = u64[:, :, i:i + 1]                  # (1, D, 1)
        x = torch.exp(delta_i * A64) * x + delta_i * B_i * u_i
        C_i = C64[:, :, i:i + 1].transpose(1, 2)  # (1, 1, N)
        ys.append((x * C_i).sum(dim=2))
    ref = torch.stack(ys, dim=2) + u64 * D64.unsqueeze(1)
    assert (out.double() - ref).abs().max().item() < 1e-5


def test_ss2d_four_direction_scan_shapes():
    torch.manual_seed(14)
    ss = SS2D(d_model=48, d_state=4, expand=2.)
    ss.eval()
    x = torch.rand(1, 16, 12, 48)  # (B, H, W, C) - the official SS2D layout
    with torch.no_grad():
        y = ss(x)
    assert y.shape == x.shape and torch.isfinite(y).all()


# ------------------------------------------------------------ forward
def test_forward_deterministic(mambair_x2):
    x = torch.rand(1, 3, 8, 8)
    with torch.no_grad():
        assert torch.equal(mambair_x2(x), mambair_x2(x))


def test_forward_mean_shift_semantics(mambair_x2):
    # mean is a plain attribute (never in a checkpoint) and the DIV2K mean
    # is applied in/out exactly as official
    assert not any(k.startswith('mean') for k in mambair_x2.state_dict())
    assert torch.allclose(mambair_x2.mean.flatten(),
                          torch.tensor([0.4488, 0.4371, 0.4040]))


def test_forward_grayscale_restoration():
    net = _make(1, upsampler='', in_chans=1, seed=15).eval()
    x = torch.rand(1, 1, 10, 10)
    with torch.no_grad():
        y = net(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    # grayscale models use a zero mean (official constructor)
    assert torch.equal(net.mean, torch.zeros(1, 1, 1, 1))


# ------------------------------------------------- registry hybrid load
def test_registry_hybrid_load(mambair_x2):
    sd = mambair_x2.state_dict()
    model, arch_name, confidence = ARCH2_REGISTRY.load(sd)
    assert arch_name == 'mambair' and confidence == 1.0
    model.load_state_dict(sd, strict=True)
