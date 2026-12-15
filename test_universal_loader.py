import pytest
import torch

from realesrgan.universal_loader import (UniversalLoadError, load_sr_model,
                                         spandrel_arch_names)


# `tests` fixtures: use tiny synthetic .pth checkpoints that the archs2
# fallback registry recognizes, so the loader works without downloading
# community models.


def _make_edsr_like(scale=4):
    from realesrgan.archs2.edsr_arch import EDSR
    torch.manual_seed(0)
    net = EDSR(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1,
               upscale=scale)
    net.eval()
    return net


def _save(net, tmp_path):
    p = tmp_path / 'model.pth'
    torch.save(net.state_dict(), p)
    return str(p)


def test_fallback_edsr_roundtrip(tmp_path):
    net = _make_edsr_like()
    p = _save(net, tmp_path)
    model, meta = load_sr_model(p)
    assert meta['backend'] == 'archs2'
    assert meta['arch'] == 'edsr'
    x = torch.rand(1, 3, 8, 8)
    with torch.no_grad():
        y = model(x)
    assert y.shape[-1] == x.shape[-1] * 4


def test_load_rejects_missing_file(tmp_path):
    with pytest.raises(Exception):
        load_sr_model(str(tmp_path / 'nope.pth'))


def test_load_rejects_onnx_through_torch_path(tmp_path):
    p = tmp_path / 'x.onnx'
    p.write_text('dummy')
    with pytest.raises(UniversalLoadError):
        load_sr_model(str(p))


def test_spandrel_names_is_list():
    names = spandrel_arch_names(use_extra_arches=False)
    assert isinstance(names, list)
