"""
USRNet (deep unfolding network for image super-resolution), self-contained.

Transcribed from the MIT-licensed official implementation:
https://github.com/cszn/USRNet (models/network_usrnet.py + models/basicblock.py)
- Zhang, Kai, Van Gool, Luc, Timofte, Radu. "Deep Unfolding Network for
  Image Super-Resolution." CVPR 2020.

License: MIT License (the LICENSE file of cszn/USRNet).

Module / parameter names are kept identical to the official code
(USRNet -> d / p (ResUNet) / h (HyPaNet)) so the released checkpoints
(usrnet.pth, usrnet_tiny.pth, usrgan*.pth generators) load with strict key
matching:
  h.mlp.{0,2,4}.{weight,bias}      (HyPaNet: 1x1 convs + Softplus; out =
                                   n_iter*2 hyper-parameters)
  p.m_head.weight                  (bias=False everywhere in the ResUNet)
  p.m_down{1,2,3}.{0,1}.res.{0,2}.weight + p.m_down{1,2,3}.2.weight
  p.m_body.{0,1}.res.{0,2}.weight
  p.m_up3.0.weight + p.m_up{3,2,1}.{1,2}.res.{0,2}.weight
  p.m_tail.weight
(the data module d is parameter-free and never appears in a checkpoint)

Official semantics kept:
- inputs in [0, 1]; the forward is the classical degradation model:
  x = D^T( (k (*) x) downarrow_s + n )  unfolded over n_iter=8 data/prior
  steps with hyper-parameters (alpha_k, beta_k) predicted by HyPaNet from
  (sigma, scale factor).
- the prior module p is a 4-in ResUNet (x + beta noise map).
- the data module d is a closed-form FFT solution - parameter-free.

MODERN-TORCH PORT NOTE: the official code (written for torch <= 1.7) uses
the removed torch.rfft / torch.irfft pair. This transcription replaces
them with the documented modern equivalent: torch.fft.fft2
(norm='backward', unnormalized forward) and torch.fft.ifft2(...,
norm='backward') - the modern ifft2 with the default 'backward'
normalization divides by n exactly like the legacy torch.irfft did
(the legacy pair is an identity roundtrip; an unnormalized inverse would
multiply every data step by the FFT size n and diverge - covered by a
regression test).

Pipeline compatibility (archs2 convention, [0, 1] in / [0, 1] out):
- USRNet is a NON-BLIND arch: the official forward takes the LR image, a
  blur kernel k, the scale factor sf and the noise level sigma. The
  pipeline forward(x, k=None, sigma=None) defaults to the delta (identity)
  kernel and sigma=0, and to the checkpoint's release scale factor 4 (sf
  is NOT recoverable from the weights - every official release is x4;
  override with sf=... for other scales). Pass a real kernel via k
  (N x 1(3) x h x w) and a noise level via sigma (N x 1 x 1 x 1) for the
  full non-blind behavior. The official convention is an LR that was
  produced by blur + s-fold decimation; strongly inconsistent inputs can
  excite the closed-form data step's 1/alpha amplification at the first
  iterations (the hyper-parameters grow over iterations to damp it).
- the untouched official forward is exposed as forward_official(x, k, sf,
  sigma).

Verification: strict key matching against the official usrnet.pth and
usrnet_tiny.pth checkpoints (42 / 24 keys), bounded outputs on the official
blur+decimate degradation model, and a numerical cross-check of the
parameter-free FFT data module against a float64 reference.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


# ---------------------------------------------------------------------------
# legacy-torch FFT helpers (modern port, see docstring note)
# ---------------------------------------------------------------------------

def _rfft(t):
    """torch.rfft(t, 2, onesided=False) - unnormalized full 2D DFT."""
    return torch.view_as_real(torch.fft.fft2(t, dim=(-2, -1), norm='backward'))


def _irfft(t):
    """torch.irfft(t, 2, onesided=False) - inverse DFT normalized by 1/n.

    The legacy torch.irfft divided by n (so rfft -> irfft is an identity
    roundtrip); the modern equivalent is ifft2 with norm='backward'."""
    return torch.fft.ifft2(torch.view_as_complex(t.contiguous()), dim=(-2, -1), norm='backward').real


# ---------------------------------------------------------------------------
# basicblock.py helpers (official, transcribed)
# ---------------------------------------------------------------------------

def sequential(*args):
    if len(args) == 1:
        if isinstance(args[0], dict):
            raise NotImplementedError('sequential does not support OrderedDict input.')
        return args[0]  # No sequential is needed.
    modules = []
    for module in args:
        if isinstance(module, nn.Sequential):
            for submodule in module.children():
                modules.append(submodule)
        elif isinstance(module, nn.Module):
            modules.append(module)
    return nn.Sequential(*modules)


def conv(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1, bias=True, mode='CBR'):
    L = []
    for t in mode:
        if t == 'C':
            L.append(nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                               kernel_size=kernel_size, stride=stride, padding=padding, bias=bias))
        elif t == 'T':
            L.append(nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels,
                                        kernel_size=kernel_size, stride=stride, padding=padding, bias=bias))
        elif t == 'B':
            L.append(nn.BatchNorm2d(out_channels, momentum=0.9, eps=1e-04, affine=True))
        elif t == 'I':
            L.append(nn.InstanceNorm2d(out_channels, affine=True))
        elif t == 'R':
            L.append(nn.ReLU(inplace=True))
        elif t == 'r':
            L.append(nn.ReLU(inplace=False))
        elif t == 'L':
            L.append(nn.LeakyReLU(negative_slope=1e-1, inplace=True))
        elif t == 'l':
            L.append(nn.LeakyReLU(negative_slope=1e-1, inplace=False))
        elif t == '2':
            L.append(nn.PixelShuffle(upscale_factor=2))
        elif t == '3':
            L.append(nn.PixelShuffle(upscale_factor=3))
        elif t == '4':
            L.append(nn.PixelShuffle(upscale_factor=4))
        elif t == 'U':
            L.append(nn.Upsample(scale_factor=2, mode='nearest'))
        elif t == 'u':
            L.append(nn.Upsample(scale_factor=3, mode='nearest'))
        elif t == 'M':
            L.append(nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=0))
        elif t == 'A':
            L.append(nn.AvgPool2d(kernel_size=kernel_size, stride=stride, padding=0))
        else:
            raise NotImplementedError('Undefined type: {}'.format(t))
    return sequential(*L)


class ResBlock(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1, bias=True, mode='CRC'):
        super(ResBlock, self).__init__()

        assert in_channels == out_channels, 'Only support in_channels==out_channels.'
        if mode[0] in ['R', 'L']:
            mode = mode[0].lower() + mode[1:]

        self.res = conv(in_channels, out_channels, kernel_size, stride, padding, bias, mode)

    def forward(self, x):
        res = self.res(x)
        return x + res


def upsample_convtranspose(in_channels=64, out_channels=3, kernel_size=2, stride=2, padding=0, bias=True,
                           mode='2R'):
    assert len(mode) < 4 and mode[0] in ['2', '3', '4'], 'mode examples: 2, 2R, 2BR, 3, ..., 4BR.'
    kernel_size = int(mode[0])
    stride = int(mode[0])
    mode = mode.replace(mode[0], 'T')
    up1 = conv(in_channels, out_channels, kernel_size, stride, padding, bias, mode)
    return up1


def downsample_strideconv(in_channels=64, out_channels=64, kernel_size=2, stride=2, padding=0, bias=True,
                          mode='2R'):
    assert len(mode) < 4 and mode[0] in ['2', '3', '4'], 'mode examples: 2, 2R, 2BR, 3, ..., 4BR.'
    kernel_size = int(mode[0])
    stride = int(mode[0])
    mode = mode.replace(mode[0], 'C')
    down1 = conv(in_channels, out_channels, kernel_size, stride, padding, bias, mode)
    return down1


# ---------------------------------------------------------------------------
# complex / FFT helpers (official network_usrnet.py, transcribed)
# ---------------------------------------------------------------------------

def splits(a, sf):
    '''split a into sfxsf distinct blocks

    Args:
        a: NxCxWxHx2
        sf: split factor

    Returns:
        b: NxCx(W/sf)x(H/sf)x2x(sf^2)
    '''
    b = torch.stack(torch.chunk(a, sf, dim=2), dim=5)
    b = torch.cat(torch.chunk(b, sf, dim=3), dim=5)
    return b


def r2c(x):
    # convert real to complex
    return torch.stack([x, torch.zeros_like(x)], -1)


def cdiv(x, y):
    # complex division
    a, b = x[..., 0], x[..., 1]
    c, d = y[..., 0], y[..., 1]
    cd2 = c**2 + d**2
    return torch.stack([(a * c + b * d) / cd2, (b * c - a * d) / cd2], -1)


def csum(x, y):
    # complex + real
    return torch.stack([x[..., 0] + y, x[..., 1]], -1)


def cabs2(x):
    return x[..., 0]**2 + x[..., 1]**2


def cmul(t1, t2):
    '''complex multiplication

    Args:
        t1: NxCxHxWx2, complex tensor
        t2: NxCxHxWx2

    Returns:
        output: NxCxHxWx2
    '''
    real1, imag1 = t1[..., 0], t1[..., 1]
    real2, imag2 = t2[..., 0], t2[..., 1]
    return torch.stack([real1 * real2 - imag1 * imag2, real1 * imag2 + imag1 * real2], dim=-1)


def cconj(t, inplace=False):
    '''complex's conjugation

    Args:
        t: NxCxHxWx2

    Returns:
        output: NxCxHxWx2
    '''
    c = t.clone() if not inplace else t
    c[..., 1] *= -1
    return c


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
        otf: NxCxHxWx2
    '''
    otf = torch.zeros(psf.shape[:-2] + shape).type_as(psf)
    otf[..., :psf.shape[2], :psf.shape[3]].copy_(psf)
    for axis, axis_size in enumerate(psf.shape[2:]):
        otf = torch.roll(otf, -int(axis_size / 2), dims=axis + 2)
    otf = _rfft(otf)
    n_ops = torch.sum(torch.tensor(psf.shape).type_as(psf) * torch.log2(torch.tensor(psf.shape).type_as(psf)))
    otf[..., 1][torch.abs(otf[..., 1]) < n_ops * 2.22e-16] = torch.tensor(0).type_as(psf)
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


# ---------------------------------------------------------------------------
# official network_usrnet.py modules (transcribed)
# ---------------------------------------------------------------------------


class ResUNet(nn.Module):
    def __init__(self, in_nc=4, out_nc=3, nc=[64, 128, 256, 512], nb=2, act_mode='R',
                 downsample_mode='strideconv', upsample_mode='convtranspose'):
        super(ResUNet, self).__init__()

        self.m_head = conv(in_nc, nc[0], bias=False, mode='C')

        # downsample
        if downsample_mode == 'strideconv':
            downsample_block = downsample_strideconv
        elif downsample_mode in ('avgpool', 'maxpool'):
            raise NotImplementedError('downsample mode [{:s}] is not wired in this transcription '
                                      '(no released checkpoint uses it)'.format(downsample_mode))
        else:
            raise NotImplementedError('downsample mode [{:s}] is not found'.format(downsample_mode))

        self.m_down1 = sequential(*[ResBlock(nc[0], nc[0], bias=False, mode='C' + act_mode + 'C')
                                    for _ in range(nb)], downsample_block(nc[0], nc[1], bias=False, mode='2'))
        self.m_down2 = sequential(*[ResBlock(nc[1], nc[1], bias=False, mode='C' + act_mode + 'C')
                                    for _ in range(nb)], downsample_block(nc[1], nc[2], bias=False, mode='2'))
        self.m_down3 = sequential(*[ResBlock(nc[2], nc[2], bias=False, mode='C' + act_mode + 'C')
                                    for _ in range(nb)], downsample_block(nc[2], nc[3], bias=False, mode='2'))

        self.m_body = sequential(*[ResBlock(nc[3], nc[3], bias=False, mode='C' + act_mode + 'C')
                                   for _ in range(nb)])

        # upsample
        if upsample_mode == 'convtranspose':
            upsample_block = upsample_convtranspose
        elif upsample_mode in ('upconv', 'pixelshuffle'):
            raise NotImplementedError('upsample mode [{:s}] is not wired in this transcription '
                                      '(no released checkpoint uses it)'.format(upsample_mode))
        else:
            raise NotImplementedError('upsample mode [{:s}] is not found'.format(upsample_mode))

        self.m_up3 = sequential(upsample_block(nc[3], nc[2], bias=False, mode='2'),
                                *[ResBlock(nc[2], nc[2], bias=False, mode='C' + act_mode + 'C') for _ in range(nb)])
        self.m_up2 = sequential(upsample_block(nc[2], nc[1], bias=False, mode='2'),
                                *[ResBlock(nc[1], nc[1], bias=False, mode='C' + act_mode + 'C') for _ in range(nb)])
        self.m_up1 = sequential(upsample_block(nc[1], nc[0], bias=False, mode='2'),
                                *[ResBlock(nc[0], nc[0], bias=False, mode='C' + act_mode + 'C') for _ in range(nb)])

        self.m_tail = conv(nc[0], out_nc, bias=False, mode='C')

    def forward(self, x):

        h, w = x.size()[-2:]
        paddingBottom = int(np.ceil(h / 8) * 8 - h)
        paddingRight = int(np.ceil(w / 8) * 8 - w)
        x = nn.ReplicationPad2d((0, paddingRight, 0, paddingBottom))(x)

        x1 = self.m_head(x)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        x = self.m_tail(x + x1)

        x = x[..., :h, :w]

        return x


class DataNet(nn.Module):
    def __init__(self):
        super(DataNet, self).__init__()

    def forward(self, x, FB, FBC, F2B, FBFy, alpha, sf):
        FR = FBFy + _rfft(alpha * x)
        x1 = cmul(FB, FR)
        FBR = torch.mean(splits(x1, sf), dim=-1, keepdim=False)
        invW = torch.mean(splits(F2B, sf), dim=-1, keepdim=False)
        invWBR = cdiv(FBR, csum(invW, alpha))
        FCBinvWBR = cmul(FBC, invWBR.repeat(1, 1, sf, sf, 1))
        FX = (FR - FCBinvWBR) / alpha.unsqueeze(-1)
        Xest = _irfft(FX)

        return Xest


class HyPaNet(nn.Module):
    def __init__(self, in_nc=2, out_nc=8, channel=64):
        super(HyPaNet, self).__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(in_nc, channel, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, channel, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, out_nc, 1, padding=0, bias=True),
            nn.Softplus())

    def forward(self, x):
        x = self.mlp(x) + 1e-6
        return x


class USRNet(nn.Module):
    def __init__(self, n_iter=8, h_nc=64, in_nc=4, out_nc=3, nc=[64, 128, 256, 512], nb=2, act_mode='R',
                 downsample_mode='strideconv', upsample_mode='convtranspose'):
        super(USRNet, self).__init__()

        self.d = DataNet()
        self.p = ResUNet(in_nc=in_nc, out_nc=out_nc, nc=nc, nb=nb, act_mode=act_mode,
                         downsample_mode=downsample_mode, upsample_mode=upsample_mode)
        self.h = HyPaNet(in_nc=2, out_nc=n_iter * 2, channel=h_nc)
        self.n = n_iter

    def forward(self, x, k=None, sigma=None):
        """Pipeline forward (archs2 convention): x in [0, 1] (N, 3, H, W).

        k: optional blur kernel (N, 1 or 3, h, w); default = identity
        (delta) kernel. sigma: optional noise level (N, 1, 1, 1); default 0.
        The scale factor is fixed at build time (default 4).
        """
        sf = self.sf if hasattr(self, 'sf') else 4
        if k is None:
            k = torch.zeros(x.shape[0], 1, 5, 5, device=x.device, dtype=x.dtype)
            k[:, 0, 2, 2] = 1.
        if k.shape[1] == 1 and x.shape[1] == 3:
            k = k.repeat(1, 3, 1, 1)
        if sigma is None:
            sigma = torch.zeros(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype)
        return self.forward_official(x, k, sf, sigma)

    def forward_official(self, x, k, sf, sigma):
        '''
        x: tensor, NxCxWxH
        k: tensor, Nx(1,3)xwxh
        sf: integer, 1
        sigma: tensor, Nx1x1x1
        '''

        # initialization & pre-calculation
        w, h = x.shape[-2:]
        FB = p2o(k, (w * sf, h * sf))
        FBC = cconj(FB, inplace=False)
        F2B = r2c(cabs2(FB))
        STy = upsample(x, sf=sf)
        FBFy = cmul(FBC, _rfft(STy))
        x = nn.functional.interpolate(x, scale_factor=sf, mode='nearest')

        # hyper-parameter, alpha & beta
        ab = self.h(torch.cat((sigma, torch.tensor(sf).type_as(sigma).expand_as(sigma)), dim=1))

        # unfolding
        for i in range(self.n):

            x = self.d(x, FB, FBC, F2B, FBFy, ab[:, i:i + 1, ...], sf)
            x = self.p(torch.cat((x, ab[:, i + self.n:i + self.n + 1, ...]
                                  .repeat(1, 1, x.size(2), x.size(3))), dim=1))

        return x


class USRNetArch(BaseSRArch):
    ARCH_NAME = 'usrnet'
    FAMILY = 'deep unfolding (model-based, non-blind)'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'h.mlp.0.weight',
            'h.mlp.4.weight',
            'p.m_head.weight',
            'p.m_down1.2.weight',
            'p.m_up3.0.weight',
            'p.m_tail.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        # HyPaNet out = n_iter * 2, always even
        if state_dict['h.mlp.4.weight'].shape[0] % 2 != 0:
            return 0.0
        # ResUNet head takes x + noise map (4 channels on released models)
        if state_dict['p.m_head.weight'].shape[1] < 2:
            return 0.0
        # the data module is parameter-free: reject "d." weights (different arch)
        if any(k.startswith('d.') for k in keys):
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        sd = state_dict

        n_iter = sd['h.mlp.4.weight'].shape[0] // 2
        h_nc = sd['h.mlp.0.weight'].shape[0]
        in_nc = sd['p.m_head.weight'].shape[1]
        out_nc = sd['p.m_tail.weight'].shape[0]
        nc = [
            sd['p.m_head.weight'].shape[0],
            sd['p.m_down1.2.weight'].shape[0],
            sd['p.m_down2.2.weight'].shape[0],
            sd['p.m_down3.2.weight'].shape[0],
        ]
        nb = len({int(k.split('.')[2]) for k in sd.keys()
                  if k.startswith('p.m_body.') and k.split('.')[2].isdigit()})
        # sf is a run-time input to the official model, not a weight - the
        # released checkpoints are all x4; override for anything else.
        sf = overrides.pop('sf', 4)

        cfg = dict(n_iter=n_iter, h_nc=h_nc, in_nc=in_nc, out_nc=out_nc, nc=nc, nb=nb)
        cfg.update(overrides)

        model = USRNet(**cfg)
        model.sf = sf
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model


ARCH2_REGISTRY.register(USRNetArch)
