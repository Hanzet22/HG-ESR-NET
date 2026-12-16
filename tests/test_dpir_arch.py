"""Regression tests for the DPIR arch (archs2 fallback registry).

Covers the released official variants (drunet_gray in_nc=2/out_nc=1,
drunet_color in_nc=4/out_nc=3, both nc=[64, 128, 256, 512] nb=4) through
random-weight round trips - no external checkpoint files needed. The HQS
plug-and-play loop is exercised on a small DRUNet so the schedule, the
modulo-16 denoiser padding and the x8 self-ensemble stay honest.
"""

import numpy as np
import pytest
import torch

from realesrgan.archs2.dpir_arch import (DRUNet, DPIRArch, HQSPlugAndPlay,
                                         augment_img_tensor4)
from realesrgan.archs2.registry import ARCH2_REGISTRY


@pytest.fixture(scope='module')
def drunet_gray():
    torch.manual_seed(41)
    return DRUNet(in_nc=2, out_nc=1, nc=[64, 128, 256, 512], nb=4, act_mode='R')


@pytest.fixture(scope='module')
def drunet_color():
    torch.manual_seed(42)
    return DRUNet(in_nc=4, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode='R')


@pytest.fixture(scope='module')
def drunet_small():
    torch.manual_seed(43)
    return DRUNet(in_nc=2, out_nc=1, nc=[16, 32, 64, 128], nb=2, act_mode='R')


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'dpir' in ARCH2_REGISTRY.names()


# ------------------------------------------------------------------ detect
def test_detect_full_confidence_gray(drunet_gray):
    assert DPIRArch.detect(drunet_gray.state_dict()) == 1.0


def test_detect_full_confidence_color(drunet_color):
    assert DPIRArch.detect(drunet_color.state_dict()) == 1.0


def test_detect_full_confidence_small_variant(drunet_small):
    assert DPIRArch.detect(drunet_small.state_dict()) == 1.0


def test_detect_wrapped_checkpoint(drunet_gray):
    wrapped = {'params_ema': drunet_gray.state_dict()}
    assert DPIRArch.detect(DPIRArch.strip_prefix(wrapped)) == 1.0


@pytest.fixture(scope='module')
def rrdbnet_sd():
    from realesrgan.archs2.rrdbnet_arch import RRDBNet
    torch.manual_seed(7)
    return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=2).state_dict()


def test_detect_rejects_rrdbnet(rrdbnet_sd):
    assert DPIRArch.detect(rrdbnet_sd) == 0.0


def test_detect_rejects_usrnet_nested_trunk(drunet_gray):
    # the USRNet family nests the same trunk under p./h./d. prefixes
    nested = {f'p.{k}': v for k, v in drunet_gray.state_dict().items()}
    assert DPIRArch.detect(nested) == 0.0


def test_detect_rejects_biased_checkpoint(drunet_gray):
    sd = dict(drunet_gray.state_dict())
    sd['m_head.bias'] = torch.zeros(64)
    assert DPIRArch.detect(sd) == 0.0


def test_detect_rejects_wrong_kernel_size(drunet_gray):
    sd = dict(drunet_gray.state_dict())
    sd['m_down1.4.weight'] = torch.randn(128, 64, 3, 3)
    assert DPIRArch.detect(sd) == 0.0


def test_detect_rejects_wrong_channel_convention(drunet_gray):
    # denoiser convention: in_nc = out_nc + 1 (the noise-level map)
    sd = dict(drunet_gray.state_dict())
    sd['m_head.weight'] = torch.randn(64, 3, 3, 3)
    assert DPIRArch.detect(sd) == 0.0


# ------------------------------------------------------------------- build
def test_build_round_trip_gray(drunet_gray):
    sd = drunet_gray.state_dict()
    model = DPIRArch.build(sd)
    assert isinstance(model, HQSPlugAndPlay)
    model.load_state_dict(sd, strict=True)
    for k, v in sd.items():
        assert torch.equal(dict(model.denoiser.state_dict())[k], v)


def test_build_infers_hyperparameters(drunet_small):
    model = DPIRArch.build(drunet_small.state_dict())
    den = model.denoiser
    assert den.m_head.in_channels == 2 and den.m_head.out_channels == 16
    assert den.m_down1[2].out_channels == 32  # nb=2 -> strideconv at index 2
    assert den.m_tail.out_channels == 1


def test_build_overrides():
    torch.manual_seed(9)
    sd = DRUNet(in_nc=2, out_nc=1, nc=[16, 32, 64, 128], nb=2, act_mode='R').state_dict()
    model = DPIRArch.build(sd, n_iter=5, sf=2, x8=True)
    assert model.n_iter == 5 and model.sf == 2 and model.x8 is True


# -------------------------------------------------------------- denoiser
def test_denoise_keeps_spatial_size(drunet_small):
    model = HQSPlugAndPlay(drunet_small, n_iter=2)
    model.eval()
    x = torch.rand(1, 1, 21, 27)  # deliberately not a multiple of 16
    with torch.no_grad():
        y = model.denoise(x, torch.tensor([[[[7.65 / 255.]]]]))
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_denoise_noise_map_broadcast(drunet_small):
    model = HQSPlugAndPlay(drunet_small, n_iter=2)
    model.eval()
    x = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        y = model.denoise(x, torch.tensor([[[[0.03]]]]))
    assert torch.isfinite(y).all()
    # noise map is concatenated per call, never stored
    assert model.denoiser.m_head.in_channels == 2


# ------------------------------------------------------- get_rho_sigma
def test_get_rho_sigma_schedule_official_defaults():
    rhos, sigmas = HQSPlugAndPlay.get_rho_sigma(sigma=0.255 / 255., iter_num=24,
                                                modelSigma1=49.0, modelSigma2=2.0, w=1.0)
    assert len(rhos) == len(sigmas) == 24
    assert np.isclose(sigmas[0] * 255., 49.0)
    assert np.isclose(sigmas[-1] * 255., 2.0)
    for r, s in zip(rhos, sigmas):
        assert np.isclose(r, 0.23 * (0.255 / 255.) ** 2 / s ** 2)


def test_get_rho_sigma_weighted_mix():
    # w=0.5: the logspace and linspace schedules are averaged (official semantics)
    rhos, sigmas = HQSPlugAndPlay.get_rho_sigma(sigma=2.55 / 255., iter_num=15,
                                                modelSigma1=49.0, modelSigma2=2.55, w=0.5)
    log = np.logspace(np.log10(49.0), np.log10(2.55), 15)
    lin = np.linspace(49.0, 2.55, 15)
    assert np.allclose(np.asarray(sigmas) * 255., (log * 0.5 + lin * 0.5))


# ----------------------------------------------------------- x8 augment
def test_augment_modes_match_official_table():
    x = torch.rand(1, 2, 5, 6)
    checks = {
        0: x,
        1: x.rot90(1, [2, 3]).flip([2]),
        2: x.flip([2]),
        3: x.rot90(3, [2, 3]),
        4: x.rot90(2, [2, 3]).flip([2]),
        5: x.rot90(1, [2, 3]),
        6: x.rot90(2, [2, 3]),
        7: x.rot90(3, [2, 3]).flip([2]),
    }
    for mode, expected in checks.items():
        assert torch.equal(augment_img_tensor4(x, mode), expected), mode


def test_augment_unaugment_pair_is_identity():
    # the official loop un-augments modes 3/5 with (8 - i % 8), everything
    # else with the same mode
    x = torch.rand(1, 3, 4, 5)
    for mode in range(8):
        back = 8 - mode if mode in (3, 5) else mode
        assert torch.allclose(augment_img_tensor4(augment_img_tensor4(x, mode), back), x), mode


# ------------------------------------------------------------ HQS loop
@pytest.fixture(scope='module')
def hqs_small():
    torch.manual_seed(11)
    den = DRUNet(in_nc=2, out_nc=1, nc=[16, 32, 64, 128], nb=2, act_mode='R')
    return HQSPlugAndPlay(den, n_iter=6, modelSigma1=49.0, x8=False)


def test_forward_shape_and_range(hqs_small):
    hqs_small.eval()
    lr = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        y = hqs_small(lr, sf=2)
    assert y.shape == (1, 1, 64, 64)
    assert torch.isfinite(y).all()


def test_forward_deterministic(hqs_small):
    hqs_small.eval()
    lr = torch.rand(1, 1, 24, 24)
    with torch.no_grad():
        y1 = hqs_small(lr, sf=2)
        y2 = hqs_small(lr, sf=2)
    assert torch.equal(y1, y2)


def test_forward_x8_close_to_plain(hqs_small):
    # the x8 self-ensemble is a stochastic-model averaging trick; on a
    # deterministic DRUNet it only alters the augmentation composition
    hqs_small.eval()
    lr = torch.rand(1, 1, 16, 16)
    with torch.no_grad():
        y = hqs_small(lr, sf=2)
        y8 = hqs_small(lr, sf=2, x8=True)
    assert y8.shape == y.shape and torch.isfinite(y8).all()
    assert (y8 - y).abs().max() < 0.5


def test_forward_noise_level_changes_result(hqs_small):
    hqs_small.eval()
    lr = torch.rand(1, 1, 16, 16)
    with torch.no_grad():
        y0 = hqs_small(lr, sf=2, noise_level=0.0)
        yn = hqs_small(lr, sf=2, noise_level=7.65 / 255.)
    assert not torch.equal(y0, yn)


def test_forward_custom_kernel(hqs_small):
    # a real blur kernel must change the data solution (non-blind path)
    hqs_small.eval()
    lr = torch.rand(1, 1, 16, 16)
    k = torch.zeros(1, 1, 5, 5)
    k[:, :, 1:4, 1:4] = 1. / 9.  # 3x3 box kernel
    with torch.no_grad():
        y_delta = hqs_small(lr, sf=2, k=None)
        y_box = hqs_small(lr, sf=2, k=k)
    assert not torch.equal(y_delta, y_box)


def test_forward_rgb_variant():
    torch.manual_seed(13)
    den = DRUNet(in_nc=4, out_nc=3, nc=[16, 32, 64, 128], nb=2, act_mode='R')
    hqs = HQSPlugAndPlay(den, n_iter=3)
    hqs.eval()
    lr = torch.rand(1, 3, 20, 20)
    with torch.no_grad():
        y = hqs(lr, sf=2)
    assert y.shape == (1, 3, 40, 40) and torch.isfinite(y).all()


# ------------------------------------------------- registry hybrid load
def test_registry_hybrid_load(drunet_small):
    torch.manual_seed(21)
    sd = drunet_small.state_dict()
    model, arch_name, confidence = ARCH2_REGISTRY.load(sd)
    assert arch_name == 'dpir' and confidence == 1.0
    model.load_state_dict(sd, strict=True)
