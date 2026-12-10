# This file deploys a Replicate copy of HG-ESR-NET through the universal
# loader - any ESRGAN-family checkpoint (official names, OpenModelDB,
# HuggingFace, your own training) is auto-detected by spandrel, with the
# archs2/ registry as fallback. No basicsr, no gfpgan.
#
# Build and push your own copy:  cog push r8.im/<your-user>/hg-esr-net
# Try locally:                   cog predict -i img=@inputs/3D_Furry.jpg -i outscale=4

import os
import tempfile
import torch

from inference_realesrgan import _apply_exif_orientation, _read_image, _save_image
from realesrgan import RealESRGANer
from realesrgan.model_url import resolve_model_url

try:
    from cog import BasePredictor, Input, Path
except Exception:
    print('please install cog: pip install cog')

DEFAULT_MODEL = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'


class Predictor(BasePredictor):

    def setup(self):
        self.half = torch.cuda.is_available()

    def predict(
        self,
        img: Path = Input(description='Input image (any format the universal reader supports: '
                          '8/16/32-bit, float, RGBA, palette, CMYK, TGA, HDR...)'),
        model: str = Input(
            description='Checkpoint to load - a direct URL (GitHub releases, HuggingFace resolve, '
            'OpenModelDB download link) or a path inside the container. The '
            'architecture and scale are auto-detected.',
            default=DEFAULT_MODEL),
        outscale: float = Input(description='Final rescaling factor', default=4),
        tile: int = Input(
            description='Tile size for large images. 0 disables tiling; if you hit out-of-memory, '
            'try 400 or 256.',
            default=0),
        fp32: bool = Input(
            description='Run in full precision instead of fp16 (slower, for GPUs '
            'with poor fp16 support)',
            default=False),
    ) -> Path:
        print(f'img: {img}. model: {model}. outscale: {outscale}. tile: {tile}. fp32: {fp32}.')

        model_path = model
        if model_path.startswith(('http://', 'https://')):
            model_path = resolve_model_url(model_path, os.path.dirname(os.path.abspath(__file__)))

        upsampler = RealESRGANer(
            scale=None,
            model_path=model_path,
            model=None,
            tile=max(0, tile),
            tile_pad=10,
            pre_pad=0,
            half=self.half and not fp32,
            gpu_id=None,
            use_extra_arches=False)

        bgr = _read_image(str(img))
        if bgr is None:
            raise ValueError(f'{img} is not readable as an image by OpenCV or Pillow')
        bgr, exif_rotated = _apply_exif_orientation(bgr, str(img))
        if exif_rotated:
            print('applied EXIF orientation - output will match how viewers display the image')
        rgba = bgr.ndim == 3 and bgr.shape[2] == 4

        output, _ = upsampler.enhance(bgr, outscale=outscale)

        out_path = Path(tempfile.mkdtemp()) / 'out.png'
        if not _save_image(str(out_path), output):
            raise ValueError(f'could not save the result as {out_path}')
        print(f'saved {out_path} ({(rgba and "RGBA") or "RGB"}, {output.shape[1]}x{output.shape[0]})')
        return out_path
