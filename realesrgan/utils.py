import cv2
import logging
import math
import numpy as np
import os
import queue
import threading
import torch
from torch.nn import functional as F

logger = logging.getLogger('realesrgan.utils')

try:
    # basicsr's download helper is convenient but optional now - only needed
    # if the caller passes a model_path starting with https://. If basicsr
    # isn't installed (it's no longer a hard dependency, see requirements.txt),
    # fall back to a small local implementation.
    from basicsr.utils.download_util import load_file_from_url
except ImportError:
    from torch.hub import download_url_to_file
    from urllib.parse import urlparse

    def load_file_from_url(url, model_dir=None, progress=True, file_name=None):
        os.makedirs(model_dir, exist_ok=True)
        filename = file_name or os.path.basename(urlparse(url).path)
        dest = os.path.join(model_dir, filename)
        if not os.path.isfile(dest):
            download_url_to_file(url, dest, progress=progress)
        return dest


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def normalize_to_unit_float(img):
    """Map an image of any supported dtype to float32 in [0, 1].

    Returns (img_float32, max_range, out_dtype) so the result can be mapped
    back with denormalize_from_unit_float(). Supported dtypes:

      - unsigned integers (8/16/32-bit, and wider if a format ever carries
        them): normalized by the dtype's full scale (255, 65535, 4294967295,
        ...), output cast back to the input dtype
      - signed integers with no negative samples: treated like the matching
        unsigned scale
      - floats (16/32/64-bit): by convention already [0, 1] (HDR/LDR float
        TIFF/PNG); values are clipped to [0, 1], output cast back to the
        input dtype. Floats storing 0-255 (seen in the wild from tools that
        exported floats without scaling) are detected by their maximum and
        normalized accordingly; anything above 255 - e.g. Radiance HDR with
        physical luminance values - is normalized by its own maximum so
        bright-enough model input is preserved.

    The old heuristic (np.max(img) > 256 -> 16-bit) broke 16-bit images whose
    samples never exceed 256 and float images in [0, 1] (which got divided by
    255 and came out nearly black); dtype-based handling fixes both.
    """
    if img.dtype.kind == 'b':
        img = img.astype(np.uint8) * 255
    if img.dtype.kind == 'c':
        raise ValueError('complex-valued images are not supported '
                         f'(got dtype {img.dtype})')
    if img.dtype.kind == 'f':
        img_max = float(img.max()) if img.size else 0.0
        if img_max <= 1.0:
            max_range = 1.0
        elif img_max <= 255.0:
            max_range = 255.0
        else:
            max_range = img_max
            logger.debug(f'float image with max {img_max:g} outside usual ranges - '
                         'normalizing by its own maximum')
        return img.astype(np.float64) / max_range, max_range, img.dtype
    if img.dtype.kind in 'ui':
        info = np.iinfo(img.dtype)
        if img.dtype.kind == 'i' and img.size and img.min() < 0:
            raise ValueError('signed-integer image contains negative samples '
                             f'(min {img.min()}) - shift to unsigned before upscaling')
        return img.astype(np.float64) / info.max, info.max, img.dtype
    raise ValueError(f'unsupported image dtype {img.dtype}')


def denormalize_from_unit_float(img, max_range, out_dtype):
    """Map a [0, 1] float image back to max_range scale and out_dtype.

    The scaling runs in float64: float32 cannot represent 32-bit integer
    scales exactly (4294967295 rounds to 2**32), which would wrap the
    brightest samples back to 0 on the final cast.
    """
    img = img.astype(np.float64) * float(max_range)
    if out_dtype.kind in 'iub':
        info = np.iinfo(out_dtype) if out_dtype.kind in 'iu' else None
        high = info.max if info else 255
        return np.clip(np.rint(img), 0, high).astype(out_dtype)
    return np.clip(img, 0, max_range).astype(out_dtype, casting='unsafe')


def safe_resize(img, dsize, interpolation=cv2.INTER_LANCZOS4):
    """cv2.resize with an upcast guard for dtypes OpenCV cannot resize
    (uint32, int32, float16, float64): those are resized as float32 and cast
    back, so 32/64-bit outputs do not crash on the final --outscale resize.
    """
    if img.dtype in (np.uint8, np.uint16, np.int16, np.float32):
        return cv2.resize(img, dsize, interpolation=interpolation)
    out = cv2.resize(img.astype(np.float32), dsize, interpolation=interpolation)
    return _cast_like(out, img)


def _bgr_to_gray(img):
    """cv2.cvtColor COLOR_BGR2GRAY equivalent that also accepts 64F data
    (OpenCV's color conversions only support 8U/16U/32F, which would crash
    on float64 inputs from 32-bit integer sources)."""
    return img[..., 2] * 0.299 + img[..., 1] * 0.587 + img[..., 0] * 0.114


def _cast_like(img, ref):
    """Cast img back to ref's dtype with integer rounding when ref is integral."""
    if ref.dtype.kind in 'iub':
        info = np.iinfo(ref.dtype) if ref.dtype.kind in 'iu' else None
        high = info.max if info else 255
        return np.clip(np.rint(img), 0, high).astype(ref.dtype)
    return np.clip(img, 0, None).astype(ref.dtype, casting='unsafe')


class RealESRGANer():
    """A helper class for upsampling images with RealESRGAN.

    Args:
        scale (int): Upsampling scale factor used in the networks. It is usually 2 or 4.
            Optional if model_path is given and model=None - the scale will be
            inferred from the checkpoint via universal_loader when possible.
        model_path (str): The path to the pretrained model. It can be urls (will first download it automatically).
        model (nn.Module): The defined network. Default: None.
            If None, model_path is loaded through realesrgan.universal_loader
            (spandrel primary, archs2/ fallback, supports .pth/.ckpt/.pt/.safetensors)
            instead of requiring the caller to pre-construct the right nn.Module.
            Pass a constructed nn.Module here to keep the old explicit-arch behavior.
        arch (str): Optional architecture hint forwarded to universal_loader's
            archs2/ fallback when model=None and spandrel doesn't recognize the
            checkpoint. Ignored if model is not None. Default: None.
        tile (int): As too large images result in the out of GPU memory issue, so this tile option will first crop
            input images into tiles, and then process each of them. Finally, they will be merged into one image.
            0 denotes for do not use tile. Default: 0.
        tile_pad (int): The pad size for each tile, to remove border artifacts. Default: 10.
        pre_pad (int): Pad the input images to avoid border artifacts. Default: 10.
        half (float): Whether to use half precision during inference. Default: False.
    """

    def __init__(self,
                 scale=None,
                 model_path=None,
                 dni_weight=None,
                 model=None,
                 arch=None,
                 tile=0,
                 tile_pad=10,
                 pre_pad=10,
                 half=False,
                 device=None,
                 gpu_id=None,
                 show_tile_progress=True):
        if model_path is None:
            raise ValueError('model_path is required.')
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.mod_scale = None
        self.show_tile_progress = show_tile_progress
        self.half = half

        # initialize device
        # note: `is not None`, not truthiness - gpu_id=0 (the first GPU) must
        # not silently fall through to the plain-'cuda' branch
        if gpu_id is not None:
            self.device = torch.device(
                f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu') if device is None else device
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device is None else device

        # resolve model_path (download if it's a URL) before either load path below
        def _resolve(path):
            if path.startswith(('https://', 'http://')):
                return load_file_from_url(
                    url=path, model_dir=os.path.join(ROOT_DIR, 'weights'), progress=True, file_name=None)
            return path

        if isinstance(model_path, list):
            model_path = [_resolve(p) for p in model_path]
        else:
            model_path = _resolve(model_path)

        if model is not None:
            # --- Explicit-arch path (backward compatible with pre-existing callers) ---
            if scale is None:
                raise ValueError('scale must be given when a pre-constructed model is passed.')
            self.scale = scale

            if isinstance(model_path, list):
                # dni
                assert len(model_path) == len(dni_weight), 'model_path and dni_weight should have the save length.'
                loadnet = self.dni(model_path[0], model_path[1], dni_weight)
            else:
                loadnet = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)

            # prefer to use params_ema
            if 'params_ema' in loadnet:
                keyname = 'params_ema'
            elif 'params' in loadnet:
                keyname = 'params'
            else:
                keyname = None  # raw state_dict, no wrapping
            state_dict = loadnet[keyname] if keyname else loadnet
            model.load_state_dict(state_dict, strict=True)
        else:
            # --- Universal loader path (spandrel primary, archs2/ fallback) ---
            from .universal_loader import load_sr_model
            if isinstance(model_path, list):
                # dni against two universally-loaded checkpoints of the same arch
                assert len(model_path) == len(dni_weight), 'model_path and dni_weight should have the save length.'
                model, meta_a = load_sr_model(model_path[0], arch_hint=arch, device='cpu')
                sd_a = model.state_dict()
                model_b, _ = load_sr_model(model_path[1], arch_hint=arch, device='cpu')
                sd_b = model_b.state_dict()
                if set(sd_a.keys()) != set(sd_b.keys()):
                    raise ValueError(f'Cannot dni {model_path[0]} and {model_path[1]}: the two checkpoints have '
                                     f'different state_dict keys ({len(sd_a)} vs {len(sd_b)} keys). Both models '
                                     f'must share the exact same architecture for weight interpolation.')
                missing = [k for k in sd_a if k not in sd_b or sd_a[k].shape != sd_b[k].shape]
                if missing:
                    raise ValueError(f'Cannot dni {model_path[0]} and {model_path[1]}: shape mismatch for keys '
                                     f'like {missing[:3]}... The two checkpoints must be the same architecture '
                                     f'with identical layer shapes for weight interpolation.')
                interpolated = {k: dni_weight[0] * v + dni_weight[1] * sd_b[k] for k, v in sd_a.items()}
                model.load_state_dict(interpolated, strict=True)
                meta = meta_a
            else:
                model, meta = load_sr_model(model_path, arch_hint=arch, device='cpu')

            if scale is None:
                if meta.get('scale') is None:
                    backend_name = meta.get('backend')
                    arch_name = meta.get('arch')
                    raise ValueError(f'Could not infer scale from checkpoint (backend={backend_name}, '
                                     f'arch={arch_name}). Pass scale= explicitly.')
                self.scale = meta['scale']
            else:
                self.scale = scale
            self._load_meta = meta  # kept for introspection / logging by callers

        model.eval()
        self.model = model.to(self.device)
        if self.half:
            self.model = self.model.half()

    def dni(self, net_a, net_b, dni_weight, key='params', loc='cpu'):
        """Deep network interpolation.

        ``Paper: Deep Network Interpolation for Continuous Imagery Effect Transition``
        """
        try:
            net_a = torch.load(net_a, map_location=torch.device(loc), weights_only=True)
            net_b = torch.load(net_b, map_location=torch.device(loc), weights_only=True)
        except Exception as e:
            logger.warning(f'[dni] weights_only=True load failed ({e}); retrying with '
                           f'weights_only=False. Only do this for checkpoints from a source you '
                           f'trust - full unpickling can execute arbitrary code.')
            net_a = torch.load(net_a, map_location=torch.device(loc), weights_only=False)
            net_b = torch.load(net_b, map_location=torch.device(loc), weights_only=False)
        for k, v_a in net_a[key].items():
            net_a[key][k] = dni_weight[0] * v_a + dni_weight[1] * net_b[key][k]
        return net_a

    def pre_process(self, img):
        """Pre-process, such as pre-pad and mod pad, so that the images can be divisible
        """
        img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
        self.img = img.unsqueeze(0).to(self.device)
        if self.half:
            self.img = self.img.half()

        # pre_pad
        if self.pre_pad != 0:
            self.img = F.pad(self.img, (0, self.pre_pad, 0, self.pre_pad), 'reflect')
        # mod pad for divisible borders
        if self.scale == 2:
            self.mod_scale = 2
        elif self.scale == 1:
            self.mod_scale = 4
        if self.mod_scale is not None:
            self.mod_pad_h, self.mod_pad_w = 0, 0
            _, _, h, w = self.img.size()
            if (h % self.mod_scale != 0):
                self.mod_pad_h = (self.mod_scale - h % self.mod_scale)
            if (w % self.mod_scale != 0):
                self.mod_pad_w = (self.mod_scale - w % self.mod_scale)
            self.img = F.pad(self.img, (0, self.mod_pad_w, 0, self.mod_pad_h), 'reflect')

    def process(self):
        # model inference
        self.output = self.model(self.img)

    def tile_process(self):
        """It will first crop input images to tiles, and then process each tile.
        Finally, all the processed tiles are merged into one images.

        Modified from: https://github.com/ata4/esrgan-launcher

        OOM handling: if a tile is too large for available VRAM, this
        automatically retries that tile at half size (recursively, down to
        a minimum) instead of silently corrupting the output or crashing
        with an unrelated UnboundLocalError on the next line.
        """
        batch, channel, height, width = self.img.shape
        output_height = height * self.scale
        output_width = width * self.scale
        output_shape = (batch, channel, output_height, output_width)

        # start with black image
        self.output = self.img.new_zeros(output_shape)
        tiles_x = math.ceil(width / self.tile_size)
        tiles_y = math.ceil(height / self.tile_size)

        # loop over all tiles
        for y in range(tiles_y):
            for x in range(tiles_x):
                # extract tile from input image
                ofs_x = x * self.tile_size
                ofs_y = y * self.tile_size
                # input tile area on total image
                input_start_x = ofs_x
                input_end_x = min(ofs_x + self.tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + self.tile_size, height)

                # input tile area on total image with padding
                input_start_x_pad = max(input_start_x - self.tile_pad, 0)
                input_end_x_pad = min(input_end_x + self.tile_pad, width)
                input_start_y_pad = max(input_start_y - self.tile_pad, 0)
                input_end_y_pad = min(input_end_y + self.tile_pad, height)

                # input tile dimensions
                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y
                tile_idx = y * tiles_x + x + 1
                input_tile = self.img[:, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad]

                # upscale tile, with automatic OOM recovery (retry at reduced
                # sub-tile size) instead of silently continuing with no output_tile
                output_tile = self._process_tile_with_oom_retry(input_tile)
                if self.show_tile_progress:
                    print(f'\tTile {tile_idx}/{tiles_x * tiles_y}')
                else:
                    logger.debug(f'Tile {tile_idx}/{tiles_x * tiles_y}')

                # output tile area on total image
                output_start_x = input_start_x * self.scale
                output_end_x = input_end_x * self.scale
                output_start_y = input_start_y * self.scale
                output_end_y = input_end_y * self.scale

                # output tile area without padding
                output_start_x_tile = (input_start_x - input_start_x_pad) * self.scale
                output_end_x_tile = output_start_x_tile + input_tile_width * self.scale
                output_start_y_tile = (input_start_y - input_start_y_pad) * self.scale
                output_end_y_tile = output_start_y_tile + input_tile_height * self.scale

                # put tile into output image
                self.output[:, :, output_start_y:output_end_y,
                            output_start_x:output_end_x] = output_tile[:, :, output_start_y_tile:output_end_y_tile,
                                                                       output_start_x_tile:output_end_x_tile]

    def _process_tile_with_oom_retry(self, input_tile, _depth=0):
        """Run the model on one tile. On CUDA OOM, free cached memory and
        retry the SAME tile split into 4 quadrants processed separately,
        halving effective memory pressure per forward pass. Recurses up to
        _MAX_OOM_RETRY_DEPTH times before giving up with a clear error -
        this never silently drops a tile or corrupts the output.
        """
        try:
            with torch.no_grad():
                return self.model(input_tile)
        except RuntimeError as error:
            is_oom = isinstance(error, torch.cuda.OutOfMemoryError) if hasattr(torch.cuda, 'OutOfMemoryError') \
                else 'out of memory' in str(error).lower()
            if not is_oom:
                raise  # not an OOM - a real bug, don't swallow it into the retry path
            torch.cuda.empty_cache()
            if _depth >= self._MAX_OOM_RETRY_DEPTH:
                raise RuntimeError(f'CUDA out of memory after {_depth} automatic retries at reduced sub-tile '
                                   f'size. This tile still does not fit in available VRAM even at the smallest '
                                   f'retry size. Reduce --tile further, use --fp32 off (fp16) if not already, '
                                   f'or use a GPU/runtime with more VRAM. Original error: {error}') from error

            _, _, h, w = input_tile.shape
            if h <= 32 or w <= 32:
                # Too small to usefully quarter further - fail clearly rather
                # than loop toward a degenerate 0-size tensor.
                raise RuntimeError(f'CUDA out of memory on a tile already reduced to {h}x{w} pixels - cannot '
                                   f'reduce further. This model/precision combination does not fit in available '
                                   f'VRAM even at minimal tile size. Original error: {error}') from error

            logger.warning(f'[tile_process] CUDA OOM on a {h}x{w} tile (retry {_depth + 1}/'
                           f'{self._MAX_OOM_RETRY_DEPTH}) - splitting into quadrants and retrying. '
                           f'This will be slower for this tile; consider lowering --tile to avoid '
                           f'triggering this automatically next time.')
            mid_h, mid_w = h // 2, w // 2
            quadrants_in = [
                input_tile[:, :, :mid_h, :mid_w],
                input_tile[:, :, :mid_h, mid_w:],
                input_tile[:, :, mid_h:, :mid_w],
                input_tile[:, :, mid_h:, mid_w:],
            ]
            quadrants_out = [self._process_tile_with_oom_retry(q, _depth=_depth + 1) for q in quadrants_in]
            top = torch.cat([quadrants_out[0], quadrants_out[1]], dim=3)
            bottom = torch.cat([quadrants_out[2], quadrants_out[3]], dim=3)
            return torch.cat([top, bottom], dim=2)

    _MAX_OOM_RETRY_DEPTH = 3

    def post_process(self):
        # remove extra pad
        if self.mod_scale is not None:
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0:h - self.mod_pad_h * self.scale, 0:w - self.mod_pad_w * self.scale]
        # remove prepad
        if self.pre_pad != 0:
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0:h - self.pre_pad * self.scale, 0:w - self.pre_pad * self.scale]
        return self.output

    @torch.no_grad()
    def enhance(self, img, outscale=None, alpha_upsampler='realesrgan'):
        h_input, w_input = img.shape[0:2]
        # img: numpy
        img, max_range, out_dtype = normalize_to_unit_float(img)
        if len(img.shape) == 2:  # gray image
            img_mode = 'L'
            img = np.repeat(img[..., None], 3, axis=2)
        elif img.shape[2] == 4:  # RGBA image with alpha channel
            img_mode = 'RGBA'
            alpha = img[:, :, 3]
            img = img[:, :, 0:3]
            img = img[:, :, [2, 1, 0]]
            if alpha_upsampler == 'realesrgan':
                alpha = np.repeat(alpha[..., None], 3, axis=2)
        else:
            img_mode = 'RGB'
            img = img[:, :, [2, 1, 0]]

        # ------------------- process image (without the alpha channel) ------------------- #
        self.pre_process(img)
        if self.tile_size > 0:
            self.tile_process()
        else:
            self.process()
        output_img = self.post_process()
        output_img = output_img.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        output_img = np.transpose(output_img[[2, 1, 0], :, :], (1, 2, 0))
        if img_mode == 'L':
            output_img = _bgr_to_gray(output_img)

        # ------------------- process the alpha channel if necessary ------------------- #
        if img_mode == 'RGBA':
            if alpha_upsampler == 'realesrgan':
                self.pre_process(alpha)
                if self.tile_size > 0:
                    self.tile_process()
                else:
                    self.process()
                output_alpha = self.post_process()
                output_alpha = output_alpha.data.squeeze().float().cpu().clamp_(0, 1).numpy()
                output_alpha = np.transpose(output_alpha[[2, 1, 0], :, :], (1, 2, 0))
                output_alpha = _bgr_to_gray(output_alpha)
            else:  # use the cv2 resize for alpha channel
                h, w = alpha.shape[0:2]
                output_alpha = cv2.resize(alpha, (w * self.scale, h * self.scale), interpolation=cv2.INTER_LINEAR)

            # merge the alpha channel
            output_img = np.concatenate([output_img, output_alpha[..., None]], axis=2)

        # ------------------------------ return ------------------------------ #
        output = denormalize_from_unit_float(output_img, max_range, out_dtype)

        if outscale is not None and outscale != float(self.scale):
            output = safe_resize(output, (
                int(w_input * outscale),
                int(h_input * outscale),
            ))

        # Free cached (but no-longer-referenced) CUDA memory between calls to
        # enhance(). This does NOT reduce peak memory during a single image's
        # tile processing (that's handled by _process_tile_with_oom_retry
        # above) - it prevents fragmentation from accumulating across many
        # enhance() calls in one process (e.g. batch-processing a folder of
        # images), which otherwise can make a later image OOM at a tile size
        # that worked fine for earlier images in the same run.
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

        return output, img_mode


class PrefetchReader(threading.Thread):
    """Prefetch images.

    Args:
        img_list (list[str]): A image list of image paths to be read.
        num_prefetch_queue (int): Number of prefetch queue.
    """

    def __init__(self, img_list, num_prefetch_queue):
        super().__init__()
        self.que = queue.Queue(num_prefetch_queue)
        self.img_list = img_list

    def run(self):
        for img_path in self.img_list:
            img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            self.que.put(img)

        self.que.put(None)

    def __next__(self):
        next_item = self.que.get()
        if next_item is None:
            raise StopIteration
        return next_item

    def __iter__(self):
        return self


class IOConsumer(threading.Thread):

    def __init__(self, opt, que, qid):
        super().__init__()
        self._queue = que
        self.qid = qid
        self.opt = opt

    def run(self):
        while True:
            msg = self._queue.get()
            if isinstance(msg, str) and msg == 'quit':
                break

            output = msg['output']
            save_path = msg['save_path']
            cv2.imwrite(save_path, output)
        logger.debug(f'IO worker {self.qid} is done.')
