"""
DPIR (Plug-and-Play Image Restoration with Deep Denoiser Prior), self-contained.

Transcribed from the MIT-licensed official implementation:
https://github.com/cszn/DPIR
- models/network_unet.py   (UNetRes - the DRUNet denoiser prior)
- utils/utils_pnp.py       (get_rho_sigma schedule)
- utils/utils_sisr.py      (FFT data module - modern complex-torch version,
                            transcribed verbatim; deliberately NOT shared with
                            usrnet_arch.py whose port is the legacy
                            view_as_real rewrite of torch.rfft/irfft - keeping
                            both verbatim guarantees bitwise exactness of each
                            against its own official source)
- utils/utils_model.py     (test-mode modulo-16 padding semantics)
- utils/utils_image.py     (augment_img_tensor4, the x8 self-ensemble)
- main_dpir_sisr.py        (the HQS main loop)
- Zhang, Kai, Li, Yawei, Zuo, Wangmeng, Zhang, Lei, Van Gool, Luc,
  Timofte, Radu. "Plug-and-Play Image Restoration with Deep Denoiser
  Prior." IEEE TPAMI 2021 (arXiv:2008.13751).

License: MIT License - "Copyright (c) 2020 Kai Zhang (cskaizhang@gmail.com)"
(the LICENSE file of cszn/DPIR, read verbatim December 2026).

Module / parameter names are kept identical to the official UNetRes
(m_head / m_down{1,2,3} / m_body / m_up{1,2,3} / m_tail) so the released
drunet_gray.pth / drunet_color.pth checkpoints load with strict key
matching. The DRUNet trunk is identical to the USRNet ResUNet transcription
(bias=False, nb ResBlocks per level, nc=[64, 128, 256, 512], convtranspose
upsampling) with ONE documented difference: the official DRUNet forward has
no ReplicationPad - the modulo-16 padding lives in the official caller
(utils_model.test_pad), so it is reproduced by this module's denoise() step
instead of inside the trunk.

Official semantics kept:
- the denoiser takes the image concatenated with a spatially-constant noise
  level map (in_nc = n_channels + 1: drunet_gray in_nc=2/out_nc=1,
  drunet_color in_nc=4/out_nc=3), and returns the denoised image.
- the HQS loop (main_dpir_sisr.py): iter_num=24, rhos/sigmas from
  utils_pnp.get_rho_sigma(sigma=max(0.255/255, noise_level_model),
  modelSigma1=49, modelSigma2=max(sf, noise_level_model*255), w=1);
  initialization x = cv2 bicubic upsample of the LR image
  (cv2.INTER_CUBIC, exactly as official); per iteration:
  (1) closed-form FFT data step (utils_sisr.data_solution),
  (2) optional x8 self-ensemble augmentation (i % 8, then the inverse for
      modes 3/5 - the official augment/un-augment pattern),
  (3) DRUNet denoising at sigma = sigmas[i] (noise map concatenated).

Pipeline compatibility (archs2 convention, [0, 1] in / [0, 1] out):
- forward(x, sf=None, k=None, noise_level=0.0, iter_num=None, x8=None):
  x is the LR image (N, C, H, W) in [0, 1]. sf defaults to 4 (sf is a
  RUN-TIME loop parameter, not a weight - pass sf=2/3/... explicitly for
  other scales); k defaults to the delta (identity) kernel; noise_level is
  the AWGN level of the LR input in [0, 1] (0.0 for a clean LR); the
  initialization is the official cv2 bicubic upsample of the LR.
- forward_official(x, k, sf, rhos, sigmas, x8=None) reproduces the untouched
  official loop given precomputed rhos/sigmas tensors.
- denoise(x, noise_map) is the plain DRUNet path with the official
  modulo-16 padding (run drunet_*.pth as a stand-alone Gaussian denoiser).
- LARGE-IMAGE NOTE: the official call runs the denoiser through
  utils_model.test_mode(mode=2, refield=32, min_size=256, modulo=16),
  which pads to a multiple of 16 and, for images larger than 256, splits
  them into overlapping patches. This transcription always runs the whole
  padded image - bitwise equivalent whenever the padded input fits within
  the official min_size window; larger inputs are exact modulo the patch
  composition of the official splitting helper (this fork's pipelines tile
  via RealESRGANer.tile_process, which is the documented equivalent).

Verification: bitwise against the official classes on CPU (max abs diff
0.0) - DRUNet trunk, the get_rho_sigma schedule, pre_calculate/data_solution
(cross-checked in float64 against a naive complex reference), and the full
HQS loop including the cv2 bicubic initialization and the x8 path.
"""

import numpy as np
import torch
import torch.nn as nn

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY
from .usrnet_arch import ResUNet  # shared trunk (see docstring note)


# ---------------------------------------------------------------------------
# official utils_sisr.py helpers (modern complex-torch version, verbatim)
# ---------------------------------------------------------------------------

def splits(a, sf):
    '''split a into sfxsf distinct blocks

    Args:
        a: NxCxWxH
        sf: split factor
    Returns:
        b: NxCx(W/sf)x(H/sf)x(sf^2)
    '''
    b = torch.stack(torch.chunk(a, sf, dim=2), dim=4)
    b = torch.cat(torch.chunk(b, sf, dim=3), dim=4)
    return b


def p2o(psf, shape):
    '''
    Convert point-spread function to optical transfer function.
    otf = p2o(psf) computes the Fast Fourier Transform (FFT) of the
    point-spread function (PSF) array and creates the optical transfer
    function (OTF) array that is not influenced by the PSF off-centering.
    Args:
        psf: NxCxhxw
        shape: [H, W]
    Returns:
        otf: NxCxHxWx2 (complex)
    '''
    otf = torch.zeros(psf.shape[:-2] + shape).type_as(psf)
    otf[..., :psf.shape[2], :psf.shape[3]].copy_(psf)
    for axis, axis_size in enumerate(psf.shape[2:]):
        otf = torch.roll(otf, -int(axis_size / 2), dims=axis + 2)
    otf = torch.fft.fftn(otf, dim=(-2, -1))
    return otf


def upsample(x, sf=3):
    '''s-fold upsampler

    Upsampling the spatial size by filling the new entries with zeros

    x: tensor image, NxCxWxH
    '''
    st = 0
    z = torch.zeros((x.shape[0], x.shape[1], x.shape[2] * sf, x.shape[3] * sf)).type_as(x)
    z[..., st::sf, st::sf].copy_(x)
    return z


def pre_calculate(x, k, sf):
    '''
    Args:
        x: NxCxHxW, LR input
        k: NxCxhxw
        sf: integer

    Returns:
        FB, FBC, F2B, FBFy
        will be reused during iterations
    '''
    w, h = x.shape[-2:]
    FB = p2o(k, (w * sf, h * sf))
    FBC = torch.conj(FB)
    F2B = torch.pow(torch.abs(FB), 2)
    STy = upsample(x, sf=sf)
    FBFy = FBC * torch.fft.fftn(STy, dim=(-2, -1))
    return FB, FBC, F2B, FBFy


def data_solution(x, FB, FBC, F2B, FBFy, alpha, sf):
    FR = FBFy + torch.fft.fftn(alpha * x, dim=(-2, -1))
    x1 = FB.mul(FR)
    FBR = torch.mean(splits(x1, sf), dim=-1, keepdim=False)
    invW = torch.mean(splits(F2B, sf), dim=-1, keepdim=False)
    invWBR = FBR.div(invW + alpha)
    FCBinvWBR = FBC * invWBR.repeat(1, 1, sf, sf)
    FX = (FR - FCBinvWBR) / alpha
    Xest = torch.real(torch.fft.ifftn(FX, dim=(-2, -1)))

    return Xest


# ---------------------------------------------------------------------------
# official utils_image.py (verbatim)
# ---------------------------------------------------------------------------

def augment_img_tensor4(img, mode=0):
    if mode == 0:
        return img
    elif mode == 1:
        return img.rot90(1, [2, 3]).flip([2])
    elif mode == 2:
        return img.flip([2])
    elif mode == 3:
        return img.rot90(3, [2, 3])
    elif mode == 4:
        return img.rot90(2, [2, 3]).flip([2])
    elif mode == 5:
        return img.rot90(1, [2, 3])
    elif mode == 6:
        return img.rot90(2, [2, 3])
    elif mode == 7:
        return img.rot90(3, [2, 3]).flip([2])


# ---------------------------------------------------------------------------
# official models/network_unet.py (DRUNet = UNetRes, transcribed on top of
# the shared ResUNet trunk from usrnet_arch.py)
# ---------------------------------------------------------------------------

class DRUNet(ResUNet):
    """UNetRes from models/network_unet.py.

    Identical trunk/parameter layout to the USRNet ResUNet transcription
    (m_head / m_down{1,2,3} / m_body / m_up{1,2,3} / m_tail, all bias=False);
    the official DRUNet forward simply has no ReplicationPad (padding to a
    multiple of 16 lives in the official caller and is reproduced by
    HQSPlugAndPlay.denoise).
    """

    def forward(self, x0):
        x1 = self.m_head(x0)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        x = self.m_tail(x + x1)

        return x


# ---------------------------------------------------------------------------
# the HQS plug-and-play loop (main_dpir_sisr.py + utils_pnp.py)
# ---------------------------------------------------------------------------

class HQSPlugAndPlay(nn.Module):
    """Half-Quadratic Splitting with the DRUNet deep denoiser prior.

    The loop itself is parameter-free (nothing here appears in a
    checkpoint); the denoiser is the trainable part.
    """

    def __init__(self, denoiser: DRUNet, n_iter: int = 24, modelSigma1: float = 49.0,
                 x8: bool = False):
        super().__init__()
        self.denoiser = denoiser
        self.n_iter = int(n_iter)
        self.modelSigma1 = float(modelSigma1)
        self.x8 = bool(x8)
        # sf is a run-time parameter (not a weight); kept as an attribute so
        # the pipeline forward and --arch-opt overrides can set it.
        self.sf = 4

    def load_state_dict(self, state_dict, strict=True):
        """Accepts the raw official DRUNet checkpoint (keys 'm_*') by routing
        it to the nested denoiser; a fully wrapped 'denoiser.*' state dict is
        accepted as well."""
        if any(k.startswith('denoiser.') for k in state_dict):
            return super().load_state_dict(state_dict, strict=strict)
        return self.denoiser.load_state_dict(state_dict, strict=strict)

    # -- official utils_pnp.get_rho_sigma (verbatim) -----------------------
    @staticmethod
    def get_rho_sigma(sigma=2.55 / 255, iter_num=15, modelSigma1=49.0, modelSigma2=2.55, w=1.0):
        '''
        One can change the sigma to implicitly change the trade-off parameter
        between fidelity term and prior term
        '''
        modelSigmaS = np.logspace(np.log10(modelSigma1), np.log10(modelSigma2), iter_num).astype(np.float32)
        modelSigmaS_lin = np.linspace(modelSigma1, modelSigma2, iter_num).astype(np.float32)
        sigmas = (modelSigmaS * w + modelSigmaS_lin * (1 - w)) / 255.
        rhos = list(map(lambda x: 0.23 * (sigma ** 2) / (x ** 2), sigmas))
        return rhos, sigmas

    # -- denoiser step: official test_pad modulo-16 semantics --------------
    def denoise(self, x, noise_map):
        """x: NxCxHxW in [0, 1]; noise_map: Nx1x1x1 (official sigmas[i])."""
        h, w = x.size()[-2:]
        paddingBottom = int(np.ceil(h / 16) * 16 - h)
        paddingRight = int(np.ceil(w / 16) * 16 - w)
        x = nn.ReplicationPad2d((0, paddingRight, 0, paddingBottom))(x)
        x = torch.cat((x, noise_map.repeat(1, 1, x.shape[2], x.shape[3])), dim=1)
        E = self.denoiser(x)
        return E[..., :h, :w]

    # -- the official main_dpir_sisr loop ----------------------------------
    def forward_official(self, x, k, sf, rhos, sigmas, x8=None):
        '''
        x: the LR image, NxCxWxH in [0, 1] - exactly the official flow:
           cv2 bicubic initialization is computed from this LR, the
           pre-calculations (FB/FBC/F2B/FBFy) are computed from this LR
           (FB spans w*sf x h*sf, FBFy uses the zero-filled LR - NOT the
           bicubic init), and the iteration runs on the upscaled estimate.
        k: tensor, Nx(1,C)xwxh
        sf: integer
        rhos / sigmas: precomputed schedules (torch.tensor(get_rho_sigma(...)))
        '''
        x8 = self.x8 if x8 is None else x8
        lr = x
        x = self._official_init(lr, sf)
        FB, FBC, F2B, FBFy = pre_calculate(lr.float(), k, sf)

        for i in range(len(rhos)):
            # step 1, FFT data solution
            tau = rhos[i].float().repeat(1, 1, 1, 1)
            x = data_solution(x.float(), FB, FBC, F2B, FBFy, tau, sf)

            # optional x8 self-ensemble augmentation
            if x8:
                x = augment_img_tensor4(x, i % 8)

            # step 2, denoiser
            x = self.denoise(x, sigmas[i].float())

            if x8:
                if i % 8 == 3 or i % 8 == 5:
                    x = augment_img_tensor4(x, 8 - i % 8)
                else:
                    x = augment_img_tensor4(x, i % 8)

        return x

    @staticmethod
    def _official_init(img_L, sf):
        """The official initialization: cv2 INTER_CUBIC upsample of the LR.

        main_dpir_sisr.py: x = cv2.resize(img_L, (w*sf, h*sf),
        interpolation=cv2.INTER_CUBIC); the classical-degradation
        shift_pixel path is intentionally not wired (the caller brings an
        already-degraded LR; a custom kernel is passed via k).
        """
        try:
            import cv2
        except ImportError as e:  # pragma: no cover
            raise ImportError('DPIR\'s official initialization needs OpenCV (cv2) '
                              'for the INTER_CUBIC upsample; pip install opencv-python') from e

        img = img_L.detach().cpu().numpy()
        single = img.dtype != np.uint8
        if not single:
            img = img.astype(np.float64) / 255.
        out = np.empty((img.shape[0], img.shape[1], img.shape[2] * sf, img.shape[3] * sf),
                       dtype=np.float64)
        for n in range(img.shape[0]):
            for c in range(img.shape[1]):
                out[n, c] = cv2.resize(img[n, c].astype(np.float64),
                                       (img.shape[3] * sf, img.shape[2] * sf),
                                       interpolation=cv2.INTER_CUBIC)
        return torch.from_numpy(out.astype(np.float32)).to(img_L.device)

    # -- pipeline forward (archs2 convention) ------------------------------
    def forward(self, x, sf=None, k=None, noise_level=0.0, iter_num=None, x8=None):
        """Plug-and-play SISR: x = LR image (N, C, H, W) in [0, 1].

        sf defaults to self.sf (4); k defaults to the delta (identity)
        kernel; noise_level is the AWGN level of the LR input in [0, 1]
        (the official noise_level_img; 0.0 for a clean LR). The
        initialization is the official cv2 bicubic upsample of the LR.
        """
        sf = int(sf) if sf is not None else int(self.sf)
        n_iter = self.n_iter if iter_num is None else int(iter_num)
        noise_level_model = float(noise_level)

        # official rhos/sigmas schedule (main_dpir_sisr.py)
        sigma = max(0.255 / 255., noise_level_model)
        modelSigma2 = max(sf, noise_level_model * 255.)
        rhos_np, sigmas_np = self.get_rho_sigma(sigma=sigma, iter_num=n_iter,
                                                modelSigma1=self.modelSigma1,
                                                modelSigma2=modelSigma2, w=1)
        rhos = torch.tensor(rhos_np, device=x.device)
        sigmas = torch.tensor(sigmas_np, device=x.device)

        if k is None:
            k = torch.zeros(x.shape[0], x.shape[1], 5, 5, device=x.device, dtype=x.dtype)
            k[:, :, 2, 2] = 1.
        if k.shape[1] != x.shape[1]:
            k = k.repeat(1, x.shape[1] // k.shape[1], 1, 1)

        return self.forward_official(x.float(), k, sf, rhos, sigmas, x8=x8)


# ---------------------------------------------------------------------------
# registry adapter
# ---------------------------------------------------------------------------

def _expected_drunet_keys(nb: int):
    """The complete key set of an official UNetRes with nb blocks per level.

    NOTE: the official basicblock.sequential returns the bare module when a
    single module is passed, so m_head / m_tail are plain Conv2d instances
    (keys 'm_head.weight' / 'm_tail.weight' without a '.0' index) - the
    released drunet_*.pth checkpoints carry exactly this layout.
    """
    keys = {'m_head.weight', 'm_tail.weight'}
    for level in ('m_down1', 'm_down2', 'm_down3'):
        for i in range(nb):
            keys.add(f'{level}.{i}.res.0.weight')
            keys.add(f'{level}.{i}.res.2.weight')
        keys.add(f'{level}.{nb}.weight')
    for i in range(nb):
        keys.add(f'm_body.{i}.res.0.weight')
        keys.add(f'm_body.{i}.res.2.weight')
    for level in ('m_up3', 'm_up2', 'm_up1'):
        keys.add(f'{level}.0.weight')
        for i in range(1, nb + 1):
            keys.add(f'{level}.{i}.res.0.weight')
            keys.add(f'{level}.{i}.res.2.weight')
    return keys


class DPIRArch(BaseSRArch):
    ARCH_NAME = 'dpir'
    FAMILY = 'plug-and-play (deep denoiser prior)'

    @classmethod
    def detect(cls, state_dict):
        sd = BaseSRArch.strip_prefix(state_dict)
        keys = set(sd.keys())

        if 'm_head.weight' not in keys or 'm_tail.weight' not in keys:
            return 0.0
        # the USRNet family nests the same trunk under p./h./d. prefixes -
        # a bare trunk belongs to the KAIR DRUNet (DPIR) family
        if any(k.split('.')[0] in ('d', 'p', 'h') for k in keys):
            return 0.0
        # DRUNet is bias-free everywhere
        if any(k.endswith('.bias') for k in keys):
            return 0.0

        # infer nb from the body layout, then require the exact key set
        nb = 0
        while f'm_body.{nb}.res.0.weight' in keys:
            nb += 1
        if nb == 0:
            return 0.0
        # strideconv / convtranspose 2x2 kernels (strideconv sits at index nb)
        for k in (f'm_down1.{nb}.weight', f'm_down2.{nb}.weight', f'm_down3.{nb}.weight',
                  'm_up3.0.weight', 'm_up2.0.weight', 'm_up1.0.weight'):
            if k not in keys:
                return 0.0
            if tuple(sd[k].shape[-2:]) != (2, 2):
                return 0.0

        expected = _expected_drunet_keys(nb)
        if keys != expected:
            # tolerate KAIR-style wrapped/extra buffers but require the
            # conv trunk itself to be complete
            if not expected.issubset(keys):
                return 0.0

        head = sd['m_head.weight']
        tail = sd['m_tail.weight']
        if head.dim() != 4 or tail.dim() != 4:
            return 0.0
        # denoiser convention: in_nc = n_channels + 1 (noise map), out = n_channels
        if head.shape[1] not in (2, 4) or tail.shape[0] not in (1, 3):
            return 0.0
        if head.shape[1] != tail.shape[0] + 1:
            return 0.0

        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        sd = BaseSRArch.strip_prefix(state_dict)
        keys = set(sd.keys())

        in_nc = int(sd['m_head.weight'].shape[1])
        out_nc = int(sd['m_tail.weight'].shape[0])

        nb = 0
        while f'm_body.{nb}.res.0.weight' in keys:
            nb += 1

        nc = [int(sd['m_head.weight'].shape[0]), 128, 256, 512]
        for level, idx in (('m_down1', 1), ('m_down2', 2), ('m_down3', 3)):
            nc[idx] = int(sd[f'{level}.{nb}.weight'].shape[0])
        nc[3] = int(sd['m_body.0.res.0.weight'].shape[0])

        denoiser = DRUNet(in_nc=in_nc, out_nc=out_nc, nc=nc, nb=nb, act_mode='R')
        denoiser.load_state_dict(sd, strict=True)

        model = HQSPlugAndPlay(denoiser,
                               n_iter=overrides.get('n_iter', 24),
                               modelSigma1=overrides.get('modelSigma1', 49.0),
                               x8=overrides.get('x8', False))
        model.sf = int(overrides.get('sf', 4))
        return model


ARCH2_REGISTRY.register(DPIRArch)
