"""V1.6.4 log-driven loader fixes (Hanzet22-patch-4 run log).

The real-batch inference log exposed two loader gaps, both reproduced against
the actual public checkpoints (official edsr_baseline_x4-6b446fab.pt and
KAIR's imdn_x4.pth) and fixed here:

  1. EDSR scale     - the arch built its upsampler correctly but never stored
                      a scale attribute, so the universal loader reported
                      scale None and a perfectly runnable run crashed with
                      'Could not infer scale from checkpoint'. Fixed two
                      ways: EDSR now stores self.scale like its sibling archs,
                      and _probe_torch_scale() infers the factor with a tiny
                      eager zero-input probe for every other arch that lacks
                      the attribute.
  2. IMDN variant   - KAIR's imdn_x4.pth stores a BARE upsampling conv
                      (model.2.weight, pixel_shuffle applied in forward),
                      while the ofsoundof variant stores a Sequential
                      (model.2.0.weight, PixelShuffle inside). detect()
                      rejected the KAIR variant outright; both now load.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from realesrgan.archs2.edsr_arch import EDSR
from realesrgan.archs2.imdn_arch import IMDN
from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.universal_loader import _probe_torch_scale, load_sr_model


@pytest.fixture(scope='module')
def edsr_checkpoint(tmp_path_factory):
    """A synthetic official-shape EDSR x4 checkpoint (2 PixelShuffle stages)."""
    model = EDSR(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=4, scale=4)
    path = tmp_path_factory.mktemp('edsr') / 'edsr_baseline_x4.pt'
    torch.save(model.state_dict(), path)
    return str(path), model


@pytest.fixture(scope='module')
def imdn_shuffled_checkpoint(tmp_path_factory):
    """The ofsoundof variant: Sequential upsampler, keys model.2.0.weight."""
    model = IMDN(in_nc=3, out_nc=3, nc=64, nb=2, upscale=4, upsampler='shuffled')
    path = tmp_path_factory.mktemp('imdn-shuffled') / 'imdn_shuffled_x4.pth'
    torch.save(model.state_dict(), path)
    return str(path), model


@pytest.fixture(scope='module')
def imdn_kair_checkpoint(tmp_path_factory):
    """The KAIR variant: bare upsampling conv, keys model.2.weight."""
    model = IMDN(in_nc=3, out_nc=3, nc=64, nb=2, upscale=4, upsampler='plain')
    path = tmp_path_factory.mktemp('imdn-kair') / 'imdn_x4.pth'
    torch.save(model.state_dict(), path)
    return str(path), model


def test_edsr_stores_scale_attribute():
    model = EDSR(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=4, scale=4)
    assert model.scale == 4
    assert 'scale' not in model.state_dict()


def test_edsr_scale_inferred_from_real_checkpoint(edsr_checkpoint):
    path, reference = edsr_checkpoint
    model, meta = load_sr_model(path, device='cpu')
    assert meta['backend'] == 'archs2' and meta['arch'] == 'edsr'
    assert meta['scale'] == 4
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert out.shape == reference(x).shape


def test_probe_torch_scale_infers_integer_factor(edsr_checkpoint):
    _, reference = edsr_checkpoint
    assert _probe_torch_scale(reference) == 4


def test_probe_torch_scale_honest_edge_cases():

    class Identity(torch.nn.Module):

        def forward(self, x):
            return x

    assert _probe_torch_scale(Identity()) == 1

    class Shrinker(torch.nn.Module):

        def forward(self, x):
            return torch.nn.functional.avg_pool2d(x, 2)

    assert _probe_torch_scale(Shrinker()) is None

    class Awkward(torch.nn.Module):

        def forward(self, x):
            return torch.zeros(1, 3, 100, 100)

    assert _probe_torch_scale(Awkward()) is None

    class Broken(torch.nn.Module):

        def forward(self, x):
            raise RuntimeError('probe must survive this')

    assert _probe_torch_scale(Broken()) is None


def test_imdn_kair_variant_detected_and_built(imdn_kair_checkpoint):
    path, reference = imdn_kair_checkpoint
    state_dict = torch.load(path, map_location='cpu', weights_only=True)
    assert 'model.2.weight' in state_dict and 'model.2.0.weight' not in state_dict
    assert ARCH2_REGISTRY.detect_all(state_dict)[0][0] == 'imdn'
    model, meta = load_sr_model(path, device='cpu')
    assert meta['arch'] == 'imdn' and meta['scale'] == 4
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 3, 128, 128)
    assert out.shape == reference(x).shape


def test_imdn_shuffled_variant_still_loads(imdn_shuffled_checkpoint):
    path, reference = imdn_shuffled_checkpoint
    model, meta = load_sr_model(path, device='cpu')
    assert meta['arch'] == 'imdn' and meta['scale'] == 4
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert out.shape == reference(x).shape == (1, 3, 128, 128)


def test_imdn_variants_are_distinct_state_dicts(imdn_kair_checkpoint, imdn_shuffled_checkpoint):
    kair = torch.load(imdn_kair_checkpoint[0], map_location='cpu', weights_only=True)
    shuffled = torch.load(imdn_shuffled_checkpoint[0], map_location='cpu', weights_only=True)
    assert set(kair.keys()) != set(shuffled.keys())
    assert ARCH2_REGISTRY.detect_all(kair)[0][0] == 'imdn'
    assert ARCH2_REGISTRY.detect_all(shuffled)[0][0] == 'imdn'


def test_imdn_rejects_unknown_upsampler():
    with pytest.raises(NotImplementedError):
        IMDN(upsampler='bogus')
