"""Regression tests for the PromptIR arch (archs2 fallback registry).

Random-weight round trip - no external checkpoint files needed. Covers the
decoder=True (prompt modules present, the official released layout) and
decoder=False (no prompts) builds, the registry round trip and the
[0, 1] pipeline contract.
"""

import pytest
import torch

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.promptir_arch import PromptIR, PromptIRArch


@pytest.fixture(scope='module')
def promptir():
    torch.manual_seed(61)
    return PromptIR(inp_channels=3, out_channels=3, dim=48,
                    num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
                    heads=[1, 2, 4, 8], decoder=True).eval()


@pytest.fixture(scope='module')
def promptir_noprompt():
    torch.manual_seed(62)
    return PromptIR(inp_channels=3, out_channels=3, dim=48,
                    num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
                    heads=[1, 2, 4, 8], decoder=False).eval()


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'promptir' in ARCH2_REGISTRY.names()


# ------------------------------------------------------------------ detect
def test_detect_prompt_variant(promptir):
    assert PromptIRArch.detect(promptir.state_dict()) == 1.0


def test_detect_noprompt_variant(promptir_noprompt):
    assert PromptIRArch.detect(promptir_noprompt.state_dict()) == 1.0


def test_detect_wrapped_checkpoint(promptir):
    wrapped = {'params_ema': promptir.state_dict()}
    assert PromptIRArch.detect(PromptIRArch.strip_prefix(wrapped)) == 1.0


def test_detect_rejects_fbcnn():
    from realesrgan.archs2.fbcnn_arch import FBCNN
    torch.manual_seed(5)
    sd = FBCNN(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4).state_dict()
    assert PromptIRArch.detect(sd) == 0.0


# ------------------------------------------------------------------- build
def test_build_roundtrip_prompt_variant(promptir):
    model, arch_name, confidence = ARCH2_REGISTRY.load(promptir.state_dict())
    assert arch_name == 'promptir' and confidence == 1.0
    assert model.decoder is True
    assert len(model.encoder_level1) == 1 and len(model.latent) == 1
    assert model.patch_embed.proj.weight.shape == promptir.patch_embed.proj.weight.shape
    assert hasattr(model, 'prompt1')


def test_build_roundtrip_noprompt_variant(promptir_noprompt):
    model, arch_name, _ = ARCH2_REGISTRY.load(promptir_noprompt.state_dict())
    assert arch_name == 'promptir'
    assert model.decoder is False
    assert not hasattr(model, 'prompt1')


# ----------------------------------------------------------------- forward
def test_pipeline_contract(promptir):
    x = torch.rand(1, 3, 24, 24)
    with torch.no_grad():
        y = promptir(x)
    assert y.shape == x.shape  # scale-1 restoration
    assert 0.0 <= y.min() and y.max() <= 1.0


def test_forward_is_residual(promptir):
    """Official forward: output conv + input image (clamped by the pipeline)."""
    x = torch.rand(1, 3, 24, 24)
    with torch.no_grad():
        y_pipeline = promptir(x)
        y_official = promptir.forward_official(x)
    assert torch.equal(y_pipeline, y_official.clamp(0, 1))


def test_deterministic(promptir):
    x = torch.rand(1, 3, 24, 24)
    with torch.no_grad():
        y1 = promptir(x)
        y2 = promptir(x)
    assert torch.equal(y1, y2)
