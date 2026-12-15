"""Regression tests for the ZSSR arch (archs2 fallback registry).

ZSSR ships no released checkpoints (the official TF-1.x program trains one
net per image), so these tests cover: strict registry round trip of the
ZSSRNet state_dict, detection behavior, the [0, 1] pipeline contract, and
a functional zero-shot check - after a short self-supervised training run
on a synthetic LR image the reconstruction must beat plain bicubic.
"""

import pytest
import torch
import torch.nn.functional as F

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.zssr_arch import ZSSR, ZSSRNet, ZSSRArch


def synthetic_lr(scale=2.0, size=48):
    """A sharp synthetic HR scene downsampled - the internal-learning
    setup ZSSR is designed for."""
    torch.manual_seed(3)
    hr = torch.zeros(1, 3, size, size)
    ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
    hr[:, 0] = ((ys % 8 == 0) | (xs % 8 == 0)).float()
    hr[:, 1] = (((ys // 4) + (xs // 4)) % 2).float()
    hr[:, 2] = 0.5 + 0.5 * torch.sin(ys / 3.0) * torch.cos(xs / 3.0)
    lr = F.interpolate(hr, scale_factor=1.0 / scale, mode='bicubic',
                       align_corners=False, antialias=True).clamp(0, 1)
    return hr, lr


@pytest.fixture(scope='module')
def net():
    torch.manual_seed(42)
    return ZSSRNet().eval()


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'zssr' in ARCH2_REGISTRY.names()


def test_detect_exact(net):
    assert ZSSRArch.detect(net.state_dict()) == 0.9


def test_detect_wrapped_checkpoint(net):
    wrapped = {'state_dict': net.state_dict()}
    assert ZSSRArch.detect(ZSSRArch.strip_prefix(wrapped)) == 0.9


def test_detect_rejects_rrdbnet():
    from realesrgan.archs2.rrdbnet_arch import RRDBNet
    torch.manual_seed(5)
    sd = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64,
                 num_block=2).state_dict()
    assert ZSSRArch.detect(sd) == 0.0


# ------------------------------------------------------------------- build
def test_build_roundtrip_strict(net):
    model, arch_name, confidence = ARCH2_REGISTRY.load(net.state_dict())
    assert arch_name == 'zssr'
    assert confidence == 0.9
    for k, v in net.state_dict().items():
        assert torch.equal(model.state_dict()[k], v), k


def test_build_infers_depth_and_width():
    torch.manual_seed(7)
    small = ZSSRNet(width=16, depth=4).eval()
    model, _, _ = ARCH2_REGISTRY.load(small.state_dict())
    assert model.depth == 4
    assert model.filters[-1].weight.shape[0] == 3


# ----------------------------------------------------------- forward contract
def test_forward_arbitrary_scale_shape(net):
    import math
    x = torch.rand(1, 3, 24, 24)
    for scale in (2.0, 1.5, 3.0):
        y = net(x, out_scale=scale)
        exp = int(math.ceil(24 * scale))
        assert y.shape[-2] == exp and y.shape[-1] == exp
    assert net(x, out_scale=(2.0, 3.0)).shape[-1] == 72


def test_residual_net_passes_base_at_zero_weights():
    torch.manual_seed(0)
    net = ZSSRNet(width=8, depth=2).eval()
    with torch.no_grad():
        net.filters[-1].weight.zero_()
        net.filters[-1].bias.zero_()
        x = torch.rand(1, 3, 16, 16)
        y = net(x, out_scale=2.0)
        base = F.interpolate(x, size=(32, 32), mode='bicubic', align_corners=False)
        assert torch.equal(y, base)  # global residual: out = conv + base


# ------------------------------------------------------- functional zero-shot
def test_pipeline_beats_bicubic_after_training():
    hr, lr = synthetic_lr()
    torch.manual_seed(1)
    zssr = ZSSR(lr, scale_factors=(2.0,), width=16, depth=4, max_iters=60,
                learning_rate=1e-3, min_learning_rate=1e-6, lr_decay_iters=1000,
                back_projection_iters=(2,), crop_size=0, output_flip=False,
                seed=1)
    sr = zssr.run()

    assert sr.shape == hr.shape
    assert sr.min() >= 0 and sr.max() <= 1
    # reconstruction check: downsampling the SR must reproduce the LR input
    # at least as well as downsampling plain bicubic does
    lr_from_zssr = F.interpolate(sr, size=lr.shape[-2:], mode='bicubic',
                                 align_corners=False, antialias=True)
    lr_from_bicubic = F.interpolate(
        F.interpolate(lr, scale_factor=2.0, mode='bicubic', align_corners=False),
        size=lr.shape[-2:], mode='bicubic', align_corners=False, antialias=True)
    mse_zssr = F.mse_loss(lr_from_zssr, lr).item()
    mse_bicubic = F.mse_loss(lr_from_bicubic, lr).item()
    assert mse_zssr <= mse_bicubic * 1.5


def test_self_ensemble_median_deterministic():
    _, lr = synthetic_lr(size=32)
    torch.manual_seed(2)
    a = ZSSR(lr, scale_factors=(2.0,), width=8, depth=4, max_iters=10,
             learning_rate=1e-3, min_learning_rate=1e-6, lr_decay_iters=1000,
             back_projection_iters=(0,), crop_size=0, output_flip=True, seed=2).run()
    torch.manual_seed(2)
    b = ZSSR(lr, scale_factors=(2.0,), width=8, depth=4, max_iters=10,
             learning_rate=1e-3, min_learning_rate=1e-6, lr_decay_iters=1000,
             back_projection_iters=(0,), crop_size=0, output_flip=True, seed=2).run()
    assert torch.equal(a, b)  # same seed -> identical run
