"""Unit tests for the implicit / arbitrary-scale archs2/ registry entries
(LIIF + LTE).

These build synthetic state_dicts whose key names and shapes are identical to
the official released checkpoints (yinboc/liif edsr-baseline-liif,
edsr-liif, rdn-liif; jaewon-lee-b/lte lte-full), round-trip them through the
archs2 registry (detect -> build -> strict load), and exercise the wrapper
forward (fixed scale, float scale, chunked queries).

Real-checkpoint numeric equivalence against the official repositories is
verified separately (see the PR description) - it needs the upstream repos
and is not suitable for CI.
"""

import math

import pytest
import torch

from realesrgan.archs2.liif_arch import LIIF, LIIFArch, _EDSREncoder, _MLP, _RDNEncoder
from realesrgan.archs2.lte_arch import LTE, LTEArch
from realesrgan.archs2.registry import ARCH2_REGISTRY


def _edsr_baseline_encoder():
    return _EDSREncoder(num_in_ch=3, num_feat=64, num_block=16, res_scale=1.0)


def _edsr_r32_encoder():
    return _EDSREncoder(num_in_ch=3, num_feat=256, num_block=32, res_scale=0.1)


def _rdn_encoder():
    return _RDNEncoder(num_in_ch=3, G0=64, D=16, C=8, G=64)


def _liif_edsr_baseline():
    """Shape-compatible stand-in for the official edsr-baseline-liif release
    (feat 64, 16 blocks, imnet 580 -> [256, 256, 256, 256] -> 3)."""
    return LIIF(encoder=_edsr_baseline_encoder(), imnet_in_dim=64,
                hidden_list=[256, 256, 256, 256])


def _liif_edsr_r32():
    return LIIF(encoder=_edsr_r32_encoder(), imnet_in_dim=256,
                hidden_list=[256, 256, 256, 256])


def _liif_rdn():
    return LIIF(encoder=_rdn_encoder(), imnet_in_dim=64,
                hidden_list=[256, 256, 256, 256])


def _lte_edsr_baseline():
    """Shape-compatible stand-in for the official lte-full release
    (hidden_dim 256, imnet 256 -> [256, 256, 256] -> 3)."""
    return LTE(encoder=_edsr_baseline_encoder(), imnet_in_dim=256,
               hidden_list=[256, 256, 256], hidden_dim=256)


def _meta_key_check(model):
    """The keys that make these checkpoints auto-detectable must all be present."""
    keys = set(model.state_dict().keys())
    assert 'imnet.layers.0.weight' in keys
    assert 'encoder.head.0.weight' in keys


def _save_wrapped(model, tmp_path, wrap='raw'):
    sd = model.state_dict()
    payload = sd if wrap == 'raw' else {wrap: sd}
    path = tmp_path / f'model_{wrap}.pth'
    torch.save(payload, str(path))
    return path


def _load_via_registry(path, arch_hint=None):
    from realesrgan.universal_loader import _read_checkpoint

    sd = _read_checkpoint(str(path), device='cpu')
    model, arch_name, confidence = ARCH2_REGISTRY.load(sd, arch_hint=arch_hint)
    return model, arch_name, confidence


# ---------------------------------------------------------------------------
# registry round trip: detect -> build -> strict load
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('wrap', ['raw', 'params_ema', 'params', 'state_dict'])
def test_liif_edsr_baseline_roundtrip(tmp_path, wrap):
    original = _liif_edsr_baseline()
    _meta_key_check(original)
    path = _save_wrapped(original, tmp_path, wrap)

    model, arch_name, confidence = _load_via_registry(path)
    assert arch_name == 'liif'
    assert confidence == pytest.approx(1.0)
    assert model.scale == 4
    model.eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 8, 8))
    assert tuple(out.shape) == (1, 3, 32, 32)


def test_liif_rdn_encoder_roundtrip(tmp_path):
    path = _save_wrapped(_liif_rdn(), tmp_path)
    model, arch_name, _ = _load_via_registry(path)
    assert arch_name == 'liif'
    model.eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 8, 8))
    assert tuple(out.shape) == (1, 3, 32, 32)


def test_lte_edsr_baseline_roundtrip(tmp_path):
    original = _lte_edsr_baseline()
    path = _save_wrapped(original, tmp_path)

    model, arch_name, confidence = _load_via_registry(path)
    assert arch_name == 'lte'
    assert confidence == pytest.approx(1.0)
    model.eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 8, 8))
    assert tuple(out.shape) == (1, 3, 32, 32)


def test_lte_rdn_encoder_roundtrip(tmp_path):
    original = LTE(encoder=_rdn_encoder(), imnet_in_dim=64, hidden_list=[256, 256, 256], hidden_dim=256)
    path = _save_wrapped(original, tmp_path)
    model, arch_name, _ = _load_via_registry(path)
    assert arch_name == 'lte'
    model.eval()
    with torch.no_grad():
        assert tuple(model(torch.rand(1, 3, 8, 8)).shape) == (1, 3, 32, 32)


def test_liif_edsr_r32_uses_official_res_scale(tmp_path):
    # the official edsr-liif (r32f256) release trains with res_scale=0.1;
    # build must default to it and the model must expose it for overrides.
    model, arch_name, _ = _load_via_registry(_save_wrapped(_liif_edsr_r32(), tmp_path))
    assert arch_name == 'liif'
    assert model.encoder.res_scale == pytest.approx(0.1)


def test_arbitrary_float_scale(tmp_path):
    model, _, _ = _load_via_registry(_save_wrapped(_liif_edsr_baseline(), tmp_path))
    model.eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 8, 8), out_scale=2.5)
    assert tuple(out.shape) == (1, 3, 20, 20)


# ---------------------------------------------------------------------------
# detect() must not steal checkpoints it cannot build
# ---------------------------------------------------------------------------

def test_liif_detect_rejects_lte_and_viceversa():
    liif_sd = _liif_edsr_baseline().state_dict()
    lte_sd = _lte_edsr_baseline().state_dict()
    assert LIIFArch.detect(LIIFArch.strip_prefix(liif_sd)) == 1.0
    assert LIIFArch.detect(LIIFArch.strip_prefix(lte_sd)) == 0.0
    assert LTEArch.detect(LTEArch.strip_prefix(lte_sd)) == 1.0
    assert LTEArch.detect(LTEArch.strip_prefix(liif_sd)) == 0.0


def test_liif_detect_rejects_rcan_encoder():
    # RCAN-encoder LIIF checkpoints carry channel-attention keys inside the
    # encoder body - not buildable in this stage, so detect must refuse them.
    sd = _liif_edsr_baseline().state_dict()
    sd['encoder.body.0.body.CA.conv_du.0.weight'] = torch.zeros(16, 64, 1, 1)
    assert LIIFArch.detect(LIIFArch.strip_prefix(sd)) == 0.0
    assert LTEArch.detect(LTEArch.strip_prefix(sd)) == 0.0


def test_liif_detect_rejects_non_implicit_archs():
    # e.g. an EDSR checkpoint from archs2/edsr_arch.py has no imnet
    from realesrgan.archs2.edsr_arch import EDSR

    edsr_sd = EDSR(num_block=2).state_dict()
    assert LIIFArch.detect(LIIFArch.strip_prefix(edsr_sd)) == 0.0
    assert LTEArch.detect(LTEArch.strip_prefix(edsr_sd)) == 0.0


def test_detect_all_prefers_liif_lte(tmp_path):
    sd = LIIFArch.strip_prefix(_liif_edsr_baseline().state_dict())
    names_scores = dict(ARCH2_REGISTRY.detect_all(sd))
    assert names_scores.get('liif') == pytest.approx(1.0)
    assert 'metasr' not in names_scores


# ---------------------------------------------------------------------------
# forward semantics
# ---------------------------------------------------------------------------

def test_output_range_and_determinism(tmp_path):
    model, _, _ = _load_via_registry(_save_wrapped(_liif_edsr_baseline(), tmp_path))
    model.eval()
    x = torch.rand(1, 3, 12, 12)
    with torch.no_grad():
        a = model(x)
        b = model(x)
    assert torch.equal(a, b)
    assert float(a.min()) >= 0.0
    assert float(a.max()) <= 1.0


def test_chunked_query_matches_unchunked(tmp_path):
    # chunking is per-point; the chunked wrapper output must equal a single
    # full-query pass over all coordinates.
    model, _, _ = _load_via_registry(_save_wrapped(_liif_edsr_baseline(), tmp_path))
    model.eval()
    x = torch.rand(1, 3, 6, 6)
    with torch.no_grad():
        chunked = model(x)

        # unchunked: query all coordinates in one go
        from realesrgan.archs2.liif_arch import make_coord
        oh = ow = 6 * 4
        xin = (x - 0.5) / 0.5
        model.gen_feat(xin)
        coord = make_coord((oh, ow), device=x.device).unsqueeze(0)
        cell = torch.ones_like(coord)
        cell[:, :, 0] *= 2 / oh
        cell[:, :, 1] *= 2 / ow
        full = model.query_rgb(coord, cell)
        full = (full * 0.5 + 0.5).view(1, oh, ow, 3).permute(0, 3, 1, 2).clamp_(0, 1)

    assert torch.allclose(chunked, full, rtol=1e-5, atol=1e-6)


def test_scale_attribute_exposed_for_loader_meta(tmp_path):
    model, _, _ = _load_via_registry(_save_wrapped(_lte_edsr_baseline(), tmp_path))
    assert getattr(model, 'scale', None) == 4
