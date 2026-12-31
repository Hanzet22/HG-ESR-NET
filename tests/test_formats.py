"""
Checkpoint-format and model-URL plumbing tests.

Standalone pytest suite for the two plumbing modules of the universal loader
stack - no basicsr, no network:

  1. realesrgan.universal_loader - content-based checkpoint format detection
     (detect_checkpoint_format / looks_like_onnx_header), the ONNX rejection
     path of load_sr_model, and _read_checkpoint dispatching on file bytes
     instead of file names
  2. realesrgan.model_url - share-link normalization, content-based extension
     sniffing, and resolve_model_url's 404 diagnosis + cache-hit extension
     fix (the downloader is monkeypatched out, so nothing is fetched)

The other test files in this directory are the old basicsr-dependent suite;
run ONLY this file with:

    python3 -m pytest tests/test_formats.py -v -o addopts=

(-o addopts= clears the repo-wide `addopts = tests/` pinned in setup.cfg,
which would otherwise also collect the basicsr-dependent files and error out
without that package installed.)
"""

import base64
import os
import urllib.error

import pytest
import torch
from torch.nn import functional as F

try:
    import onnxruntime  # noqa: F401
    HAS_ONNXRUNTIME = True
except ImportError:  # pragma: no cover - environment without the ONNX runtime
    HAS_ONNXRUNTIME = False

from realesrgan.model_url import ModelURLError, _sniff_checkpoint_extension, normalize_model_url, resolve_model_url
from realesrgan.universal_loader import (ONNXSRModelAdapter, UniversalLoadError, _read_checkpoint,
                                         detect_checkpoint_format, load_onnx_model, load_sr_model,
                                         looks_like_onnx_header)

# Real pytorch 2.x ONNX export prefix: ir_version varint (0x08 0x08) followed by
# the producer-name field. The string 'ONNX' does NOT appear at a fixed offset
# (see looks_like_onnx_header docstring), so this prefix is the honest fake.
ONNX_HEADER = b'\x08\x08\x12\x07pytorch\x1a\x052.2'


def _write_bytes(path, data):
    with open(path, 'wb') as f:
        f.write(data)


# --- 1. content-based checkpoint format detection --------------------------


def test_detect_checkpoint_format_onnx_bytes(tmp_path):
    """ONNX protobuf bytes are detected as 'onnx' whatever the extension says."""
    for name in ('model.onnx', 'model.pth'):
        path = tmp_path / name
        _write_bytes(path, ONNX_HEADER + b'\x00' * 32)
        assert detect_checkpoint_format(str(path)) == 'onnx'


def test_detect_checkpoint_format_torch_zip(tmp_path):
    """A torch.save() zip archive (PK magic) is detected as 'torch'."""
    path = tmp_path / 'model.pth'
    torch.save({'weight': torch.ones(1)}, str(path))
    assert detect_checkpoint_format(str(path)) == 'torch'


def test_detect_checkpoint_format_legacy_pickle(tmp_path):
    """A legacy \\x80 protocol pickle (pre-zip torch checkpoint) is 'torch' too.

    Byte 8 must not be '{' so the safetensors sniffing cannot claim it.
    """
    path = tmp_path / 'legacy.pth'
    _write_bytes(path, b'\x80\x02\x12\x03abcd\x04\x00\x00\x00')
    assert detect_checkpoint_format(str(path)) == 'torch'


def test_detect_checkpoint_format_safetensors(tmp_path):
    """Safetensors content (8-byte header length + '{') wins over a .pth name."""
    from safetensors.torch import save_file

    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    for name in ('model.safetensors', 'model.pth'):
        path = tmp_path / name
        save_file({'weight': tensor}, str(path))
        assert detect_checkpoint_format(str(path)) == 'safetensors'


def test_looks_like_onnx_header_rejects_other_formats():
    """The ONNX tag check must not claim torch zip / legacy pickle bytes."""
    assert looks_like_onnx_header(ONNX_HEADER)
    assert not looks_like_onnx_header(b'PK\x03\x04\x14\x00\x00\x00\x00\x00\x00\x00')  # torch zip
    assert not looks_like_onnx_header(b'\x80\x02\x12\x03abcd\x04')  # legacy pickle
    assert not looks_like_onnx_header(b'\x08')  # too short for tag byte + varint


# --- 2. load_sr_model rejects ONNX bytes ------------------------------------


def test_load_sr_model_rejects_onnx_named_pth(tmp_path):
    """ONNX bytes under a .pth name raise UniversalLoadError naming ONNX,
    instead of crashing inside torch.load with an unreadable pickle error."""
    path = tmp_path / 'model.pth'
    _write_bytes(path, ONNX_HEADER + b'\x00' * 32)
    with pytest.raises(UniversalLoadError) as excinfo:
        load_sr_model(str(path))
    assert 'ONNX' in str(excinfo.value)


# --- 3. _read_checkpoint dispatches on bytes, not names ---------------------


def test_read_checkpoint_safetensors_content_under_pth_name(tmp_path):
    """Safetensors content takes the safetensors reader path even named .pth."""
    from safetensors.torch import save_file

    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    path = tmp_path / 'x.pth'
    save_file({'weight': tensor}, str(path))
    state_dict = _read_checkpoint(str(path))
    assert isinstance(state_dict, dict)
    assert torch.equal(state_dict['weight'], tensor)


def test_read_checkpoint_torch_zip_content_under_onnx_name(tmp_path):
    """Torch zip content takes the torch.load path even named .onnx."""
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    path = tmp_path / 'x.onnx'
    torch.save({'weight': tensor}, str(path))
    state_dict = _read_checkpoint(str(path))
    assert isinstance(state_dict, dict)
    assert torch.equal(state_dict['weight'], tensor)


# --- 4. normalize_model_url: share link -> direct download ------------------


def test_normalize_model_url_huggingface_blob_to_resolve():
    blob = 'https://huggingface.co/ai-forever/Real-ESRGAN/blob/main/RealESRGAN_x4.pth'
    assert normalize_model_url(blob) == 'https://huggingface.co/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x4.pth'


def test_normalize_model_url_huggingface_resolve_passthrough():
    url = 'https://huggingface.co/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x4.pth'
    assert normalize_model_url(url) == url


def test_normalize_model_url_civitai_page_to_api_download():
    page = 'https://civitai.com/models/12345'
    assert normalize_model_url(page) == 'https://civitai.com/api/download/models/12345'
    versioned = 'https://civitai.com/models/12345/my-model?modelVersionId=999'
    assert normalize_model_url(versioned) == 'https://civitai.com/api/download/models/999'


def test_normalize_model_url_github_gitlab_blob_to_raw():
    gh = 'https://github.com/owner/repo/blob/main/models/sub/net.pth'
    assert normalize_model_url(gh) == 'https://raw.githubusercontent.com/owner/repo/main/models/sub/net.pth'
    gl = 'https://gitlab.com/group/sub/repo/-/blob/main/net.pth'
    assert normalize_model_url(gl) == 'https://gitlab.com/group/sub/repo/-/raw/main/net.pth'


def test_normalize_model_url_gdrive_file_link():
    url = 'https://drive.google.com/file/d/1AbC_dEf-123/view?usp=sharing'
    assert normalize_model_url(url) == 'https://drive.google.com/uc?export=download&id=1AbC_dEf-123'


def test_normalize_model_url_onedrive_share_to_api():
    url = 'https://1drv.ms/u/s!ExampleShareToken123'
    out = normalize_model_url(url)
    prefix = 'https://api.onedrive.com/v1.0/shares/u!'
    suffix = '/root/content'
    assert out.startswith(prefix) and out.endswith(suffix)
    token = out[len(prefix):-len(suffix)]
    padded = token + '=' * (-len(token) % 4)
    # the share token is the base64url encoding of the share URL itself
    assert base64.urlsafe_b64decode(padded).decode('utf-8') == url


def test_normalize_model_url_rejects_non_http():
    with pytest.raises(ModelURLError):
        normalize_model_url('ftp://example.com/model.pth')
    with pytest.raises(ModelURLError):
        normalize_model_url('/local/path/model.pth')


# --- 5. _sniff_checkpoint_extension -----------------------------------------


def test_sniff_checkpoint_extension_by_content(tmp_path):
    """The cache-file extension comes from the magic bytes, never the name."""
    from safetensors.torch import save_file

    onnx_path = tmp_path / 'a'
    _write_bytes(onnx_path, ONNX_HEADER)
    assert _sniff_checkpoint_extension(str(onnx_path)) == '.onnx'

    st_path = tmp_path / 'b'
    save_file({'weight': torch.ones(1)}, str(st_path))
    assert _sniff_checkpoint_extension(str(st_path)) == '.safetensors'

    zip_path = tmp_path / 'c'
    torch.save({'weight': torch.ones(1)}, str(zip_path))
    assert _sniff_checkpoint_extension(str(zip_path)) == '.pth'


# --- 6. resolve_model_url: 404 diagnosis + cache-hit rename -----------------


def test_resolve_model_url_404_mentions_tag_page(monkeypatch, tmp_path):
    """A 404 on a GitHub release asset surfaces the /releases/tag/ check hint."""
    url = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v1.0.0/RealESRGAN_x4plus.pth'

    def fake_load_file_from_url(**kwargs):
        raise urllib.error.HTTPError(kwargs['url'], 404, 'Not Found', None, None)

    monkeypatch.setattr('realesrgan.utils.load_file_from_url', fake_load_file_from_url)
    with pytest.raises(ModelURLError) as excinfo:
        resolve_model_url(url, str(tmp_path))
    message = str(excinfo.value)
    assert '404' in message
    assert '/releases/tag/' in message
    assert '/releases/tag/v1.0.0' in message


def test_resolve_model_url_cache_hit_fixes_wrong_extension(monkeypatch, tmp_path):
    """A cached file whose extension lies about its bytes is renamed on hit.

    The cache base name is patched to a constant so the hit branch is exercised
    deterministically (a real name is sha256(url)[:16]). ONNX bytes stored as
    .pth must come back as .onnx without ever reaching the downloader - the
    patched load_file_from_url below is only a tripwire that keeps the test
    network-free if the hit branch were broken.
    """
    cache_dir = tmp_path / 'weights' / 'from_url'
    cache_dir.mkdir(parents=True)
    _write_bytes(cache_dir / 'abcd1234.pth', ONNX_HEADER + b'\x00' * 32)

    def fake_load_file_from_url(url, model_dir=None, progress=True, file_name=None):
        return os.path.join(model_dir, file_name)  # simulate the downloader

    monkeypatch.setattr('realesrgan.model_url._cache_filename', lambda url, file_id=None: 'abcd1234')
    monkeypatch.setattr('realesrgan.utils.load_file_from_url', fake_load_file_from_url)

    out = resolve_model_url('https://example.com/models/abcd1234.onnx', str(tmp_path))
    assert out.endswith('.onnx')
    assert out == str(cache_dir / 'abcd1234.onnx')
    assert not (cache_dir / 'abcd1234.pth').exists()


# --- 7. ONNX path: load_onnx_model + ONNXSRModelAdapter ---------------------


def _export_tiny_onnx(path):
    """Export a deterministic 2x ONNX SR model: nearest-2x upsample + 1x1 identity conv."""
    model = torch.nn.Sequential(
        torch.nn.Upsample(scale_factor=2, mode='nearest'),
        torch.nn.Conv2d(3, 3, kernel_size=1, bias=False),
    )
    with torch.no_grad():
        model[1].weight.copy_(torch.eye(3).view(3, 3, 1, 1))
    dummy = torch.rand(1, 3, 8, 8)
    export_kwargs = dict(
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {
                0: 'batch',
                2: 'height',
                3: 'width'
            },
            'output': {
                0: 'batch',
                2: 'height',
                3: 'width'
            }
        },
        opset_version=17,
    )
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **export_kwargs)
    except TypeError:
        # torch versions without the `dynamo` parameter on torch.onnx.export
        torch.onnx.export(model, dummy, str(path), **export_kwargs)


@pytest.mark.skipif(not HAS_ONNXRUNTIME, reason='onnxruntime is not installed')
def test_onnx_adapter_contract(tmp_path):
    """load_onnx_model infers scale=2 and the adapter keeps the nn.Module call surface."""
    onnx_path = tmp_path / 'tiny.onnx'
    _export_tiny_onnx(onnx_path)

    session, meta = load_onnx_model(str(onnx_path))
    assert meta['backend'] == 'onnxruntime'
    assert meta['arch'] == 'ONNX'
    assert meta['scale'] == 2  # dynamic dims -> inferred by the zero-input probe

    adapter = ONNXSRModelAdapter(session, meta)
    x = torch.rand(1, 3, 8, 8)
    out = adapter(x)
    assert out.shape == (1, 3, 16, 16)
    assert out.dtype == x.dtype
    # identity conv makes the ONNX output exactly the nearest-neighbor upsample
    assert torch.equal(out, F.interpolate(x, scale_factor=2, mode='nearest'))

    # eval/to/half are no-ops returning self (RealESRGANer calls them post-load)
    assert adapter.eval() is adapter
    assert adapter.to('cpu') is adapter
    assert adapter.half() is adapter
