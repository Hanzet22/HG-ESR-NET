"""SOUP-GAN regression tests: TF-SavedModel-derived contracts, weight-key
layout (official TF layer names), attention blending, residual structure and
detect/build round trips.

The numeric comparison against the official TF SavedModels (both Thick-to-thin
and Thin-to-thin, max abs diff ~7e-7 relative at the 0..10000 scale) is
recorded in VERSION.md; these tests keep the same contracts green without
TensorFlow installed.
"""

import pytest
import torch

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.soupgan_arch import SOUPGANNetwork, SOUPGANArch, attention_coeff


def make_state_dict(num_feat=32, seed=0):
    """A valid SOUP-GAN state dict with the official TF layer-name layout."""
    g = torch.Generator().manual_seed(seed)
    sd = {}

    def conv(name, cin, cout):
        sd[f'{name}.weight'] = torch.randn(cout, cin, 3, 3, 3, generator=g) * 0.1
        sd[f'{name}.bias'] = torch.randn(cout, generator=g) * 0.1

    conv('conv3d', 1, num_feat)
    for b in range(5):
        conv(f'conv3d_{3 * b + 1}', num_feat, num_feat)
        conv(f'conv3d_{3 * b + 2}', num_feat, 1)
        if b < 4:
            conv(f'conv3d_{3 * (b + 1)}', 1, num_feat)
    conv('conv3d_15', 1, num_feat)
    for i in range(16, 29):
        conv(f'conv3d_{i}', num_feat, num_feat)
    conv('conv3d_29', num_feat, 1)
    for i in (30, 32, 34, 36):
        conv(f'conv3d_{i}', num_feat, num_feat)
    for i in (31, 33, 35, 37):
        conv(f'conv3d_{i}', num_feat, 1)
    return sd


def test_registry_name_present():
    assert 'soupgan' in ARCH2_REGISTRY.names()


def test_detect_valid_and_invalid():
    sd = make_state_dict()
    assert SOUPGANArch.detect(sd) == 1.0
    assert len([k for k in sd if k.startswith('conv3d_') and k.endswith('.weight')]) == 37
    bad = dict(sd)
    del bad['conv3d_15.weight']
    assert SOUPGANArch.detect(bad) == 0.0
    assert SOUPGANArch.detect({'body.0.weight': torch.zeros(1, 1, 3, 3)}) == 0.0


def test_strict_roundtrip_and_hyperparameter_inference():
    sd = make_state_dict(num_feat=6, seed=1)
    built = SOUPGANArch.build({k: v.clone() for k, v in sd.items()})
    assert built.conv3d.weight.shape == (6, 1, 3, 3, 3)
    assert built.conv3d_16.weight.shape == (6, 6, 3, 3, 3)
    assert built.conv3d_29.weight.shape == (1, 6, 3, 3, 3)
    assert built.conv3d_37.weight.shape == (1, 6, 3, 3, 3)
    assert built.scale == 1
    for k, v in built.state_dict().items():
        assert torch.equal(v, sd[k])


def test_forward_shapes_engine_and_tf_order():
    sd = make_state_dict()
    model = SOUPGANArch.build(sd).eval()
    x = torch.randn(2, 5, 16, 16)  # engine order: C channels = 5 slices
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1, 5, 16, 16)
    xt = torch.randn(1, 8, 12, 12, 1)  # official TF order
    with torch.no_grad():
        out_tf = model(xt)
    assert out_tf.shape == (1, 8, 12, 12, 1)
    # explicit torch-order volume input
    xv = torch.randn(1, 1, 6, 10, 10)
    with torch.no_grad():
        assert model(xv).shape == (1, 1, 6, 10, 10)


def test_attention_index_blending():
    """The keras Dot(axes=-1) contract: branch weights pick the blend."""
    torch.manual_seed(0)
    model = SOUPGANNetwork(num_feat=4).eval()
    x = torch.rand(1, 4, 8, 8) * 10000
    idx = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
    with torch.no_grad():
        out2 = model(x, idx)
        out_def = model(x)  # defaults to branch 0
    idx0 = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])
    with torch.no_grad():
        out0 = model(x, idx0)
    assert torch.allclose(out_def, out0)
    assert not torch.allclose(out0, out2)


def test_zero_weights_residual_identity():
    """With all convs zeroed the network collapses to its residual paths."""
    sd = make_state_dict()
    for k in sd:
        torch.nn.init.zeros_(sd[k])
    model = SOUPGANArch.build(sd).eval()
    x = torch.rand(1, 3, 8, 8) * 10000
    with torch.no_grad():
        out = model(x)
    # branch residual (per-branch +x) and the global residual (+base) both
    # collapse onto x: every branch returns x, blend keeps x, refined 0 + base x
    assert torch.allclose(out.squeeze(1), x, atol=1e-4)


def test_attention_coeff_schedule():
    import numpy as np
    idx = attention_coeff(1, 2.0)
    assert np.allclose(idx, [[1.0, 0.0, 0.0, 0.0, 0.0]])
    idx = attention_coeff(1, 2.5)
    assert np.allclose(idx, [[0.5, 0.5, 0.0, 0.0, 0.0]])
    idx = attention_coeff(1, 3.75)
    assert np.allclose(idx, [[0.0, 0.25, 0.75, 0.0, 0.0]])
    idx = attention_coeff(1, 7.0)
    assert np.allclose(idx, [[0.0, 0.0, 0.0, 0.0, 1.0]])


def test_deterministic():
    sd = make_state_dict(seed=3)
    model = SOUPGANArch.build(sd).eval()
    x = torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        a = model(x)
        b = model(x)
    assert torch.equal(a, b)


def test_scale_contract():
    model = SOUPGANNetwork()
    assert model.scale == 1
