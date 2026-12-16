"""VQFR regression tests: registry contracts, hyperparameter inference,
strict round trips, forward shapes and the mutual v1/v2 exclusion.

The full bitwise comparison against the official TencentARC/VQFR code
(einops/timm reference, both v1 and v2, max abs diff 0.0) is recorded in
VERSION.md; these tests keep the same contracts green without einops.
"""

import pytest
import torch

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.vqfr_arch import VQFRv1, VQFRv2, VQFRv1Arch, VQFRv2Arch


V2_CFG = dict(
    base_channels=32,
    channel_multipliers=[1, 2, 2, 4, 4, 8],
    num_enc_blocks=2,
    use_enc_attention=True,
    num_dec_blocks=2,
    use_dec_attention=True,
    code_dim=32,
    inpfeat_dim=32,
    align_opt={'cond_channels': 32, 'deformable_groups': 2},
    code_selection_mode='Predict',
    quantizer_opt={'type': 'L2VectorQuantizer', 'num_code': 64, 'code_dim': 32, 'spatial_size': [2, 2]},
)

V1_CFG = dict(
    base_channels=32,
    proj_patch_size=32,
    resolution_scale_rates=[1, 2, 2, 2, 2, 2],
    channel_multipliers=[1, 1, 2, 2, 2, 4],
    encoder_num_blocks=2,
    decoder_num_blocks=3,
    quant_level=['Level_32'],
    inpfeat_extraction_opt={'in_dim': 3, 'out_dim': 32},
    align_from_patch=32,
    align_opt={
        'Level_32': {'cond_channels': 32, 'cond_downscale_rate': 32, 'deformable_groups': 2},
        'Level_16': {'cond_channels': 32, 'cond_downscale_rate': 16, 'deformable_groups': 2},
        'Level_8': {'cond_channels': 32, 'cond_downscale_rate': 8, 'deformable_groups': 2},
        'Level_4': {'cond_channels': 32, 'cond_downscale_rate': 4, 'deformable_groups': 2},
        'Level_2': {'cond_channels': 32, 'cond_downscale_rate': 2, 'deformable_groups': 2},
        'Level_1': {'cond_channels': 32, 'cond_downscale_rate': 1, 'deformable_groups': 2},
    },
    quantizer_opt={
        'Level_32': {
            'type': 'L2VectorQuantizerKmeans',
            'in_dim': 128,
            'num_code': 64,
            'code_dim': 32,
            'reservoir_size': 128,
            'reestimate_iters': 2000,
            'reestimate_maxiters': -1,
            'warmup_iters': -1,
        }
    },
)


def test_registry_names_present():
    names = ARCH2_REGISTRY.names()
    assert 'vqfrv1' in names
    assert 'vqfrv2' in names


def test_vqfrv2_detect_and_strict_roundtrip():
    torch.manual_seed(0)
    ref = VQFRv2(**V2_CFG).eval()
    sd = ref.state_dict()
    assert VQFRv2Arch.detect(sd) == 1.0
    assert VQFRv1Arch.detect(sd) == 0.0  # mutual exclusion
    built = VQFRv2Arch.build({k: v.clone() for k, v in sd.items()})
    built.eval()
    assert set(built.state_dict().keys()) == set(sd.keys())
    for k, v in sd.items():
        assert torch.equal(built.state_dict()[k], v)


def test_vqfrv2_forward_shape_and_fidelity_ratio():
    torch.manual_seed(0)
    model = VQFRv2Arch.build(dict(VQFRv2(**V2_CFG).state_dict()), spatial_size=[2, 2]).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out1 = model(x, fidelity_ratio=1.0)['main_dec']
        out0 = model(x, fidelity_ratio=0.0)['main_dec']
        res = model(x)
    assert out1.shape == (1, 3, 64, 64)
    assert out0.shape == (1, 3, 64, 64)
    assert set(res.keys()) == {'enc_feat', 'quant_logit', 'texture_dec', 'main_dec'}
    assert not torch.allclose(out0, out1)


def test_vqfrv2_nearest_mode():
    torch.manual_seed(0)
    cfg = dict(V2_CFG)
    cfg['code_selection_mode'] = 'Nearest'
    model = VQFRv2(**cfg).eval()
    assert model.feat2index is None
    sd = model.state_dict()
    assert VQFRv2Arch.detect(sd) == 1.0
    built = VQFRv2Arch.build({k: v.clone() for k, v in sd.items()}).eval()
    assert built.feat2index is None
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out = built(x)['main_dec']
    assert out.shape == (1, 3, 64, 64)


def test_vqfrv2_hyperparameter_inference():
    torch.manual_seed(0)
    ref = VQFRv2(**V2_CFG).eval()
    sd = ref.state_dict()
    built = VQFRv2Arch.build({k: v.clone() for k, v in sd.items()})
    assert built.quantizer.num_code == 64
    assert built.quantizer.code_dim == 32
    assert built.quantizer.spatial_size == [16, 16]  # documented default
    assert built.inpfeat_extraction.out_channels == 32
    assert built.inpfeat_extraction.in_channels == 3
    assert built.encoder.conv_in.in_channels == 3
    # channel progression inferred: base 8, multipliers [1, 2, 2, 4, 4, 8]
    assert built.encoder.conv_in.out_channels == 32
    assert built.encoder.blocks[5][1].conv1.out_channels == 256
    assert built.main_branch.align_func_dict['Level_32'].dcn.deformable_groups == 2
    assert built.main_branch.align_func_dict['Level_32'].cond_downscale_rate == 32


def test_vqfrv1_detect_and_strict_roundtrip():
    torch.manual_seed(0)
    ref = VQFRv1(**V1_CFG).eval()
    sd = ref.state_dict()
    assert VQFRv1Arch.detect(sd) == 1.0
    assert VQFRv2Arch.detect(sd) == 0.0  # mutual exclusion
    built = VQFRv1Arch.build({k: v.clone() for k, v in sd.items()})
    built.eval()
    assert set(built.state_dict().keys()) == set(sd.keys())
    for k, v in sd.items():
        assert torch.equal(built.state_dict()[k], v)


def test_vqfrv1_hyperparameter_inference():
    torch.manual_seed(0)
    ref = VQFRv1(**V1_CFG).eval()
    sd = ref.state_dict()
    built = VQFRv1Arch.build({k: v.clone() for k, v in sd.items()})
    assert built.encoder.log_size == 5
    assert built.encoder.resolution_scalerate_dict['Level_1'] == 1
    assert built.encoder.resolution_scalerate_dict['Level_32'] == 2
    assert built.encoder.channel_dict['Level_32'] == 128  # base 32 x multiplier 4
    assert len(built.decoder.decoder_dict['Level_1']) == 3  # decoder_num_blocks
    assert built.quantizer.quantize_dict['Level_32'].num_code == 64
    assert built.quantizer.quantize_dict['Level_32'].code_dim == 32
    assert built.main_decoder.align_func_dict['Level_32'].downsample.scale_factor == 32
    assert built.main_decoder.align_func_dict['Level_1'].downsample.scale_factor == 1


def test_vqfrv1_forward_shape_and_scale():
    torch.manual_seed(0)
    model = VQFRv1Arch.build(dict(VQFRv1(**V1_CFG).state_dict())).eval()
    assert model.scale == 1
    x = torch.randn(1, 3, 64, 64)  # multiple of proj_patch_size 32
    with torch.no_grad():
        res = model(x)
    assert res['dec'].shape == (1, 3, 64, 64)
    assert res['main_dec'].shape == (1, 3, 64, 64)


def test_vqfrv1_usage_tracking_in_eval():
    torch.manual_seed(0)
    model = VQFRv1(**V1_CFG).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        model(x)
    usage = model.quantizer.get_usage()['Level_32']
    assert 0.0 < float(usage) <= 1.0


def test_detect_rejects_foreign_state_dicts():
    rrdb_like = {'body.0.weight': torch.zeros(64, 3, 3, 3)}
    assert VQFRv1Arch.detect(rrdb_like) == 0.0
    assert VQFRv2Arch.detect(rrdb_like) == 0.0


def test_vqfrv2_deterministic():
    torch.manual_seed(0)
    model = VQFRv2Arch.build(dict(VQFRv2(**V2_CFG).state_dict()), spatial_size=[2, 2]).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        a = model(x)['main_dec']
        b = model(x)['main_dec']
    assert torch.equal(a, b)
