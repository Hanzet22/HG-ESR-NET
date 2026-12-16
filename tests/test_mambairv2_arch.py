"""Regression tests for the MambaIRv2 arch (archs2 fallback registry).

The official models (csguoh/MambaIR, Apache-2.0 - CVPR 2025 MambaIRv2) are
exercised through random-weight round trips with small configurations. The
ASSM scan runs the pure-PyTorch transcription of mamba_ssm's
selective_scan_ref shared with mambair_arch - the fused CUDA kernel is not
importable on CPU - verified against a manual float64 recurrence on a tiny
state space using the exact grouped (K=1, B/C) layout the v2 scan feeds it.

The bitwise comparison against the verbatim official files (both the ConvFFN
MambaIRv2 and the GatedMLP MambaIRv2Light, across the pixelshuffle /
pixelshuffledirect / '' / nearest+conv heads) is done with the official
reference copy in the developer harness; these tests pin the contracts that
guarantee it: strict key round trips, detection, hyperparameter inference
and the scan algebra.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from realesrgan.archs2.mambair_arch import MambaIRArch, selective_scan_ref
from realesrgan.archs2.mambairv2_arch import (MambaIRv2, MambaIRv2Arch,
                                              MambaIRv2Light)
from realesrgan.archs2.registry import ARCH2_REGISTRY


def _make_base(upscale=2, upsampler='pixelshuffle', embed_dim=48, depths=(2,),
               num_heads=(4,), d_state=8, mlp_ratio=2., window_size=8,
               inner_rank=32, num_tokens=64, resi_connection='1conv',
               in_chans=3, qkv_bias=True, seed=0):
    torch.manual_seed(seed)
    return MambaIRv2(img_size=16, in_chans=in_chans, embed_dim=embed_dim,
                     depths=depths, num_heads=num_heads, d_state=d_state,
                     window_size=window_size, inner_rank=inner_rank,
                     num_tokens=num_tokens, convffn_kernel_size=5,
                     mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                     upscale=upscale, upsampler=upsampler,
                     resi_connection=resi_connection)


def _make_light(upscale=2, upsampler='pixelshuffledirect', embed_dim=48,
                depths=(2,), num_heads=(4,), d_state=8, mlp_ratio=1.0,
                window_size=8, inner_rank=32, num_tokens=64, seed=0):
    torch.manual_seed(seed)
    return MambaIRv2Light(img_size=16, in_chans=3, embed_dim=embed_dim,
                          depths=depths, num_heads=num_heads, d_state=d_state,
                          window_size=window_size, inner_rank=inner_rank,
                          num_tokens=num_tokens, convffn_kernel_size=5,
                          mlp_ratio=mlp_ratio, upscale=upscale,
                          upsampler=upsampler)


@pytest.fixture(scope='module')
def v2_x2():
    return _make_base(2, seed=41).eval()


@pytest.fixture(scope='module')
def v2_x4():
    return _make_base(4, depths=(1,), seed=42).eval()


@pytest.fixture(scope='module')
def v2_rest():
    return _make_base(1, upsampler='', depths=(1,), seed=43).eval()


@pytest.fixture(scope='module')
def v2_light():
    return _make_light(2, seed=44).eval()


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'mambairv2' in ARCH2_REGISTRY.names()


# ------------------------------------------------------------------ detect
def test_detect_full_confidence_all_variants(v2_x2, v2_x4, v2_rest, v2_light):
    for net in (v2_x2, v2_x4, v2_rest, v2_light):
        assert MambaIRv2Arch.detect(net.state_dict()) == 1.0


def test_detect_wrapped_checkpoint(v2_x2):
    wrapped = {'params': v2_x2.state_dict()}
    assert MambaIRv2Arch.detect(MambaIRv2Arch.strip_prefix(wrapped)) == 1.0


@pytest.fixture(scope='module')
def rrdbnet_sd():
    from realesrgan.archs2.rrdbnet_arch import RRDBNet
    torch.manual_seed(7)
    return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=2).state_dict()


def test_detect_rejects_rrdbnet(rrdbnet_sd):
    assert MambaIRv2Arch.detect(rrdbnet_sd) == 0.0


def test_detect_rejects_mambair_v1_and_vice_versa():
    # v1 (SS2D, 4-direction scan) and v2 (ASSM, single scan + window
    # attention) share every top-level name - the detection must split them
    from realesrgan.archs2.mambair_arch import MambaIR
    torch.manual_seed(11)
    v1_net = MambaIR(img_size=16, embed_dim=48, depths=(2,), d_state=4,
                     mlp_ratio=2., upscale=2, upsampler='pixelshuffle').eval()
    v2_net = _make_base(2, depths=(1,), seed=12).eval()
    assert MambaIRv2Arch.detect(v1_net.state_dict()) == 0.0
    assert MambaIRArch.detect(v2_net.state_dict()) == 0.0


def test_detect_rejects_swin_like_trunk():
    # same conv_first/layer naming family, but no ASSM signature
    swin_like = {'conv_first.weight': torch.randn(48, 3, 3, 3),
                 'layers.0.residual_group.conv.weight': torch.randn(48, 48, 3, 3)}
    assert MambaIRv2Arch.detect(swin_like) == 0.0


# ------------------------------------------------------------------- build
@pytest.mark.parametrize('upscale', [2, 4])
def test_build_round_trip_pixelshuffle(upscale):
    net = _make_base(upscale, depths=(1,), seed=50 + upscale).eval()
    sd = net.state_dict()
    model = MambaIRv2Arch.build(sd)
    assert isinstance(model, MambaIRv2)
    model.load_state_dict(sd, strict=True)
    osd = model.state_dict()
    assert set(osd.keys()) == set(sd.keys())
    for k in sd:
        assert torch.equal(sd[k], osd[k]), k


def test_build_round_trip_light(v2_light):
    sd = v2_light.state_dict()
    model = MambaIRv2Arch.build(sd)
    assert isinstance(model, MambaIRv2Light)
    model.load_state_dict(sd, strict=True)
    for k in sd:
        assert torch.equal(sd[k], model.state_dict()[k]), k


def test_build_round_trip_rest_and_3conv(v2_rest):
    net = v2_rest
    sd = net.state_dict()
    MambaIRv2Arch.build(sd).load_state_dict(sd, strict=True)
    net3 = _make_base(2, depths=(1,), resi_connection='3conv', seed=46).eval()
    sd3 = net3.state_dict()
    MambaIRv2Arch.build(sd3).load_state_dict(sd3, strict=True)


def test_build_infers_hyperparameters(v2_x2):
    sd = v2_x2.state_dict()
    model = MambaIRv2Arch.build(sd)
    # window_size from the odd-square bias table: (2*8-1)^2 = 225 rows
    assert sd['layers.0.residual_group.layers.0.win_mhsa.relative_position_bias_table'].shape[0] == 225
    # d_state / inner_rank from embeddingA (inner_rank, d_state)
    assert sd['layers.0.residual_group.layers.0.embeddingA.weight'].shape == (32, 8)
    # num_tokens from embeddingB (num_tokens, inner_rank)
    assert sd['layers.0.residual_group.layers.0.assm.embeddingB.weight'].shape == (64, 32)
    # the scan's d_inner = dim * mlp_ratio and dt_rank = ceil(d_inner / 16)
    hidden = int(48 * 2.0)
    assert sd['layers.0.residual_group.layers.0.assm.selectiveScan.x_proj_weight'].shape[1] == \
        math.ceil(hidden / 16) + 2 * 8
    assert model.upscale == 2 and model.upsampler == 'pixelshuffle'


def test_build_output_scales(v2_x4, v2_light, v2_rest):
    lr = torch.rand(1, 3, 8, 8)
    with torch.no_grad():
        assert v2_x4(lr).shape == (1, 3, 32, 32)
        assert v2_light(lr).shape == (1, 3, 16, 16)
        assert v2_rest(lr).shape == (1, 3, 8, 8)


def test_build_official_light_config_matches_official_hyperparameters():
    # the official test_MambaIRv2_lightSR_x2.yml network block
    net = MambaIRv2Light(img_size=64, in_chans=3, embed_dim=48, d_state=8,
                         depths=(5, 5, 5, 5), num_heads=(4, 4, 4, 4),
                         window_size=16, inner_rank=32, num_tokens=64,
                         convffn_kernel_size=5, mlp_ratio=1.0,
                         upsampler='pixelshuffledirect', upscale=2)
    sd = net.state_dict()
    model = MambaIRv2Arch.build(sd)
    assert isinstance(model, MambaIRv2Light)
    model.load_state_dict(sd, strict=True)
    assert model.upscale == 2 and model.upsampler == 'pixelshuffledirect'


# --------------------------------------------------- selective scan (K=1)
def test_selective_scan_matches_manual_recurrence_grouped_bc():
    """The K=1 scan vs a manual float64 recurrence, using the exact
    grouped (b, 1, N, L) B/C layout the v2 forward_core feeds in (the
    official 'ASE' path adds the prompt to Cs before the call)."""
    torch.manual_seed(13)
    B, D, N, L = 1, 4, 2, 3  # D = d_inner; the v2 K=1 path repeats B/C to D
    u = torch.randn(B, D, L)
    delta = torch.randn(B, D, L)
    A = -torch.exp(torch.randn(D, N))
    Bs = torch.randn(B, 1, N, L)
    Cs = torch.randn(B, 1, N, L) + 0.5  # the prompt add, folded in here
    Dv = torch.randn(D)
    dt_bias = torch.randn(D)

    out = selective_scan_ref(u, delta, A, Bs, Cs, D=Dv, delta_bias=dt_bias,
                             delta_softplus=True)

    # manual recurrence (float64): B/C are constant across the D channels
    u64, d64 = u.double(), F.softplus(delta.double() + dt_bias.double()[..., None])
    A64, D64 = A.double(), Dv.double()
    B64 = Bs.double().squeeze(1)  # (B, N, L) - same for every channel
    C64 = Cs.double().squeeze(1)
    x = torch.zeros(B, D, N, dtype=torch.float64)
    ys = []
    for i in range(L):
        delta_i = d64[:, :, i:i + 1]              # (1, D, 1)
        B_i = B64[:, :, i:i + 1]                  # (1, N, 1) -> (1, 1, N)
        u_i = u64[:, :, i:i + 1]                  # (1, D, 1)
        x = torch.exp(delta_i * A64) * x + delta_i * B_i.transpose(1, 2) * u_i
        C_i = C64[:, :, i:i + 1].transpose(1, 2)  # (1, 1, N)
        ys.append((x * C_i).sum(dim=2))
    ref = torch.stack(ys, dim=2) + u64 * D64.unsqueeze(1)
    assert (out.double() - ref).abs().max().item() < 1e-5


def test_assm_semantic_neighbour_roundtrip():
    # SGN unfold/fold: semantic_neighbor(y, reverse(sort(idx))) restores
    # the original token order exactly
    from realesrgan.archs2.mambairv2_arch import index_reverse, semantic_neighbor
    torch.manual_seed(17)
    idx = torch.randint(0, 4, (1, 10))
    x = torch.randn(1, 10, 6)
    sorted_x = semantic_neighbor(x, torch.sort(idx, dim=-1)[1])
    rev = index_reverse(torch.sort(idx, dim=-1)[1])
    restored = semantic_neighbor(sorted_x, rev)
    assert torch.equal(restored, x)


def test_window_attention_shapes():
    from realesrgan.archs2.mambairv2_arch import WindowAttention, window_partition, window_reverse
    torch.manual_seed(18)
    dim, window, heads = 48, 8, 4
    attn = WindowAttention(dim, (window, window), heads).eval()
    rpi = MambaIRv2(img_size=16, window_size=window, embed_dim=dim,
                    depths=(1,), num_heads=(heads,), upsampler='', upscale=1)
    # qkv input for one window: (b_*nw, w*w, 3c)
    qkv = torch.randn(2, window * window, 3 * dim)
    with torch.no_grad():
        y = attn(qkv, rpi=rpi.relative_position_index_SA, mask=None)
    assert y.shape == (2, window * window, dim)
    # window partition/reverse is an exact round trip
    grid = torch.randn(1, 16, 16, dim)
    assert torch.equal(window_reverse(window_partition(grid, window), window, 16, 16), grid)


# ------------------------------------------------------------ forward
def test_forward_seed_deterministic(v2_x2):
    x = torch.rand(1, 3, 8, 8)
    with torch.no_grad():
        torch.manual_seed(100)
        y1 = v2_x2(x)
        torch.manual_seed(100)
        y2 = v2_x2(x)
        torch.manual_seed(101)
        y3 = v2_x2(x)
    assert torch.equal(y1, y2)
    # the gumbel routing samples noise - a different seed gives a different
    # result (official inference semantics, kept verbatim)
    assert not torch.equal(y1, y3)


def test_forward_mean_shift_semantics(v2_x2):
    # mean is a plain attribute (never in a checkpoint) and the DIV2K mean
    # is applied in/out exactly as official
    assert not any(k.startswith('mean') for k in v2_x2.state_dict())
    assert torch.allclose(v2_x2.mean.flatten(), torch.tensor([0.4488, 0.4371, 0.4040]))


def test_forward_padding_semantics():
    # non-multiple-of-window inputs are reflection-padded and unpadded
    net = _make_base(2, depths=(1,), window_size=8, seed=47).eval()
    x = torch.rand(1, 3, 12, 12)
    with torch.no_grad():
        y = net(x)
    assert y.shape == (1, 3, 24, 24) and torch.isfinite(y).all()


def test_forward_grayscale_restoration():
    net = _make_base(1, upsampler='', depths=(1,), in_chans=1, seed=15).eval()
    x = torch.rand(1, 1, 10, 10)
    with torch.no_grad():
        y = net(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    # grayscale models use a zero mean (official constructor)
    assert torch.equal(net.mean, torch.zeros(1, 1, 1, 1))


# ------------------------------------------------- registry hybrid load
def test_registry_hybrid_load(v2_x2):
    sd = v2_x2.state_dict()
    model, arch_name, confidence = ARCH2_REGISTRY.load(sd)
    assert arch_name == 'mambairv2' and confidence == 1.0
    model.load_state_dict(sd, strict=True)


def test_registry_hybrid_load_light(v2_light):
    sd = v2_light.state_dict()
    model, arch_name, confidence = ARCH2_REGISTRY.load(sd)
    assert arch_name == 'mambairv2' and confidence == 1.0
    assert isinstance(model, MambaIRv2Light)
    model.load_state_dict(sd, strict=True)
