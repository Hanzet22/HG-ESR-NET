"""Anime4K regression tests: embedded S/M tables, converter-payload loading,
detect/build contracts, x2 scale, pixel-shuffle/residual semantics and
determinism.

The full comparison against an independent literal emulation of the official
GLSL shader semantics (explicit taps, GLSL M*v orientation, scatter
pixel-shuffle; max abs diff ~2.4e-07 float32 across S/M/L) is recorded in
VERSION.md; these tests keep the same contracts green without the shader
files.
"""

import pytest
import torch
import torch.nn.functional as F

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.anime4k_arch import Anime4KCNNx2, Anime4KArch, _ANIME4K_EMBEDDED


def make_payload(num_layers=3, k=3, seed=0):
    """A synthetic converter payload (scripts/convert_anime4k_glsl.py shape)."""
    g = torch.Generator().manual_seed(seed)
    spec = []
    sd = {}
    saves = [f'feat_{i}' for i in range(num_layers)]
    for i, save in enumerate(saves):
        entry = {
            'save': save,
            'binds': ['MAIN'] if i == 0 else [saves[i - 1]],
            'kind': 'conv',
            'k': k,
            'macros': [['MAIN', 0]] if i == 0 else [[saves[i - 1], 1], [saves[i - 1], -1]],
        }
        spec.append(entry)
        sd[f'convs.{save}.weight'] = torch.randn(4, 4 * len(entry['macros']), k, k, generator=g) * 0.1
        sd[f'convs.{save}.bias'] = torch.randn(4, generator=g) * 0.1
    payload = {'state_dict': sd, 'spec': spec,
               'shuffle': {'style': 'gray', 'sources': [saves[-1]]}}
    return payload


def test_registry_name_present():
    assert 'anime4k' in ARCH2_REGISTRY.names()


def test_embedded_variants_exist():
    assert set(_ANIME4K_EMBEDDED.keys()) >= {'s', 'm'}
    for name in ('s', 'm'):
        data = _ANIME4K_EMBEDDED[name]
        assert data['shuffle']['style'] == 'gray'
        assert data['spec'][0]['macros'][0] == ['MAIN', 0]  # raw MAIN sample
        for entry in data['spec'][1:-1]:
            assert len(entry['macros']) == 2  # pos + neg relu split
        assert len(data['spec'][-1]['macros']) >= 2  # 1x1 concat sources


def test_build_default_and_variants():
    m = Anime4KArch.build(None)  # canonical variant 'm'
    assert m.scale == 2
    assert len(m.spec) == 8  # 7 convs + 1x1 concat
    s = Anime4KArch.build(None, variant='s')
    assert len(s.spec) == 4
    with pytest.raises(KeyError):
        Anime4KArch.build(None, variant='nope')


def test_forward_x2_scale_and_range():
    model = Anime4KArch.build(None, variant='s').eval()
    x = torch.rand(1, 3, 16, 12)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 3, 32, 24)
    # the CNN refines a bilinear x2 of the input; with random weights the
    # output stays finite and close in magnitude to the residual
    up = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
    assert (out - up).abs().max() < 10.0


def test_zero_weights_collapses_to_bilinear_residual():
    data = _ANIME4K_EMBEDDED['s']
    sd = {}
    for save, pair in data['weights'].items():
        sd[f'convs.{save}.weight'] = torch.zeros_like(torch.tensor(pair['weight']))
        sd[f'convs.{save}.bias'] = torch.zeros_like(torch.tensor(pair['bias']))
    spec, shuffle = data['spec'], data['shuffle']
    model = Anime4KCNNx2(spec, shuffle).eval()
    model.load_state_dict(sd, strict=True)
    x = torch.rand(1, 3, 8, 8)
    with torch.no_grad():
        out = model(x)
    up = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
    assert torch.allclose(out, up, atol=1e-6)


def test_detect_payload_and_rejections():
    payload = make_payload()
    assert Anime4KArch.detect(payload) == 1.0
    assert Anime4KArch.detect(payload['state_dict']) == 0.0  # bare sd never claims
    assert Anime4KArch.detect({'body.0.weight': torch.zeros(1, 1, 3, 3)}) == 0.0


def test_build_from_converter_payload():
    payload = make_payload(num_layers=4, seed=2)
    model = Anime4KArch.build(payload).eval()
    assert model.scale == 2
    assert len(model.spec) == 4
    for k, v in payload['state_dict'].items():
        assert torch.equal(model.state_dict()[k], v)
    x = torch.rand(1, 3, 8, 8)
    with torch.no_grad():
        assert model(x).shape == (1, 3, 16, 16)


def test_build_rejects_bare_state_dict():
    with pytest.raises(ValueError):
        Anime4KArch.build({'convs.feat_0.weight': torch.zeros(4, 4, 3, 3)})


def test_pixel_shuffle_semantics():
    """Depth-to-Space: out[2i+iy, 2j+ix] = in[iy*2+ix, i, j]."""
    torch.manual_seed(0)
    spec = [{'save': 'f0', 'binds': ['MAIN'], 'kind': 'conv', 'k': 3, 'macros': [['MAIN', 0]]}]
    sd = {'convs.f0.weight': torch.zeros(4, 4, 3, 3), 'convs.f0.bias': torch.zeros(4)}
    model = Anime4KCNNx2(spec, {'style': 'gray', 'sources': ['f0']}).eval()
    model.load_state_dict(sd, strict=True)
    # make conv output = identity: weight identity on rgb channels, zero bias
    w = torch.zeros(4, 4, 3, 3)
    for c in range(3):
        w[c, c, 1, 1] = 1.0
    model.convs['f0'].weight.data = w
    x = torch.rand(1, 3, 4, 4)
    # zero out alpha row so only rgb passes: use weight rows 0..2 identity
    with torch.no_grad():
        maps = model.convs['f0'](torch.cat([x, torch.zeros_like(x[:, :1])], dim=1))
        assert torch.allclose(maps[:, :3], x)
        out = model(x)
    # out = bilinear(x) + pixelshuffle(maps): verify the shuffle cell mapping
    up = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
    c = maps  # full 4-channel source: channel iy*2+ix fills cell (ix, iy)
    shuffled = torch.zeros_like(up)
    for iy in range(2):
        for ix in range(2):
            shuffled[:, :, iy::2, ix::2] = c[:, iy * 2 + ix:iy * 2 + ix + 1]
    assert torch.allclose(out, up + shuffled.expand(-1, 3, -1, -1), atol=1e-6)


def test_deterministic():
    model = Anime4KArch.build(None, variant='m').eval()
    x = torch.rand(1, 3, 8, 8)
    with torch.no_grad():
        a = model(x)
        b = model(x)
    assert torch.equal(a, b)
