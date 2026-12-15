"""
FSR 1 (AMD FidelityFX Super Resolution 1 - EASU + RCAS), self-contained.

Transcribed from the official implementation:
https://github.com/GPUOpen-Effects/FidelityFX-FSR (ffx-fsr/ffx_fsr1.h,
v1.20210629, float paths FSR_EASU_F / FSR_RCAS_F)
- AMD FidelityFX Super Resolution Sample
  "Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved."
  LICENSE: MIT (verified verbatim, December 2026) - "Permission is hereby
  granted, free of charge, to any person obtaining a copy ... to use, copy,
  modify, merge, publish, distribute, sublicense, and / or sell copies".

This is the model-free, real-time game-upscaling family (Addendum #35):
unlike DLSS 4 / FSR 4 / XeSS whose ML weights are proprietary, FSR 1 is a
pure algorithm (no weights, no state_dict), so it ports cleanly to the
archs2 registry as a non-checkpoint arch:

- EASU (Edge-Adaptive Spatial Upsampling): the official 12-tap kernel
    b c
  e f g h
  i j k l
    n o
  with the gradient direction (dir) / anisotropic length (len) shaping of
  FsrEasuSetF, the lanczos-like window of FsrEasuTapF, and the min/max-of-
  4-nearest dering clamp - every constant and formula kept identical to
  FsrEasuCon / FsrEasuF (inputViewport == inputSize, no offset shift).
- RCAS (Robust Contrast Adaptive Sharpening): the official 5-tap cross
  with the clip-limiting lobe solver (hitMin/hitMax, FSR_RCAS_LIMIT =
  0.25 - 1/16), the luma*2 approximation, and the optional noise-detection
  factor (FSR_RCAS_DENOISE exposed as `denoise=True`). The lobe is the
  official shared cross-channel AMax3F1(lobeR, lobeG, lobeB). Sharpness
  follows FsrRcasCon: `sharpness_stops` stops halving, 0.0 = maximum
  sharpness.

Documented deviation (like the USRNet rfft replacement): the shader's
fast-approximate reciprocals / reciprocal-sqrt (APrxLoRcpF1, APrxLoRsqF1,
APrxMedRcpF1, ARcpF1) are replaced by exact 1/x and 1/sqrt(x) - the GPU
approximations are precision shortcuts, not part of the algorithm's
math; the port is cross-checked in float64 against an independent naive
scalar reference (tests/test_fsr1_arch.py). The gather4 texture-sampling
of the shader is expressed as explicit clamped texel indexing.

There is no checkpoint for this family: detect() returns 0.0 for every
state_dict (it never claims weights), and the arch is used explicitly via
`--arch fsr1` / registry.get('fsr1').build(...) - the same convention the
loader uses for non-checkpoint helpers. Inputs/outputs are [0, 1] RGB
like every other archs2 entry (FSR expects perceptual/tonemapped input).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY

FSR_RCAS_LIMIT = 0.25 - (1.0 / 16.0)

# 12-tap offsets relative to fp, in shader tap order:
#   b (0,-1)  c (1,-1)
#   e (-1,0)  f (0,0)  g (1,0)  h (2,0)
#   i (-1,1)  j (0,1)  k (1,1)  l (2,1)
#   n (0,2)   o (1,2)
_EASU_TAPS = [(0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (2, 0),
              (-1, 1), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2)]
_TAP_NAMES = ['b', 'c', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'n', 'o']


def _gather_texels(img, xs, ys):
    """Clamped texel lookup: img (B,3,H,W); xs/ys integer (B,P) grids.
    Returns (B,3,P)."""
    B, C, H, W = img.shape
    xs = xs.clamp(0, W - 1).long()
    ys = ys.clamp(0, H - 1).long()
    idx = (ys * W + xs).view(B, -1)
    flat = img.reshape(B, C, H * W)
    return flat.gather(2, idx.unsqueeze(1).expand(B, C, -1))


def _easu_tap(aC, aW, off_x, off_y, dir_x, dir_y, len_x, len_y, lob, clp, c):
    """Official FsrEasuTapF: rotate offset by direction, anisotropy-scale,
    lanczos-window weight, accumulate."""
    v_x = off_x * dir_x + off_y * dir_y
    v_y = off_x * (-dir_y) + off_y * dir_x
    v_x = v_x * len_x
    v_y = v_y * len_y
    d2 = v_x * v_x + v_y * v_y
    d2 = torch.minimum(d2, clp)
    wB = (2.0 / 5.0) * d2 + (-1.0)
    wA = lob * d2 + (-1.0)
    wB = wB * wB
    wA = wA * wA
    wB = (25.0 / 16.0) * wB + (-(25.0 / 16.0 - 1.0))
    w = wB * wA
    return aC + c * w.unsqueeze(1), aW + w


def fsr_easu(img, out_w, out_h):
    """Official FsrEasuF, vectorized over every output pixel.

    img: (B, 3, H, W) in [0, 1]; returns (B, 3, out_h, out_w).
    """
    B, C, H, W = img.shape
    device = img.device
    in_w, in_h = float(W), float(H)
    outW, outH = float(out_w), float(out_h)

    # FsrEasuCon (inputViewport == inputSize, no offset): con0.xy = in/out,
    # con0.zw = 0.5*in/out - 0.5; con1.xy = rcp(inputSize);
    # con1.zw = (+1,-1)*rcp; con2 = (-1,+1)*rcp, (0,-2)*rcp;
    # con3 = (+1,+1)*rcp, (0,-1)*rcp (only used for the gather pattern -
    # the explicit 12-tap layout below replaces the gather quad math).
    out_x = torch.arange(out_w, device=device, dtype=img.dtype).view(1, out_w)
    out_y = torch.arange(out_h, device=device, dtype=img.dtype).view(out_h, 1)
    pp_x = out_x * (in_w / outW) + (0.5 * in_w / outW - 0.5)      # (1, out_w)
    pp_y = out_y * (in_h / outH) + (0.5 * in_h / outH - 0.5)      # (out_h, 1)
    pp_xc = pp_x.view(B, 1, out_w).expand(B, out_h, out_w)        # (B, out_h, out_w)
    pp_yc = pp_y.view(out_h).view(1, out_h, 1).expand(B, out_h, out_w)
    fp_x = torch.floor(pp_xc)
    fp_y = torch.floor(pp_yc)
    pp_x = (pp_xc - fp_x).reshape(B, -1)
    pp_y = (pp_yc - fp_y).reshape(B, -1)
    fp_x = fp_x.reshape(B, -1)
    fp_y = fp_y.reshape(B, -1)

    # Gather the 12 taps: integer texel coords fp + offset, clamped.
    taps = []
    for dx, dy in _EASU_TAPS:
        xs = (fp_x + dx)
        ys = (fp_y + dy)
        taps.append(_gather_texels(img, xs, ys))                   # (B,3,P)
    t = {name: taps[i] for i, name in enumerate(_TAP_NAMES)}

    # Simplest multi-channel approximate luma (luma times 2).
    def luma(c):
        return c[:, 2] * 0.5 + (c[:, 0] * 0.5 + c[:, 1])

    bL, cL = luma(t['b']), luma(t['c'])
    iL, jL, fL, eL = luma(t['i']), luma(t['j']), luma(t['f']), luma(t['e'])
    kL, lL, hL, gL = luma(t['k']), luma(t['l']), luma(t['h']), luma(t['g'])
    oL, nL = luma(t['o']), luma(t['n'])

    # FsrEasuSetF: accumulate dir/len with the four bilinear quadrant weights.
    P = out_h * out_w
    dirX = torch.zeros(B, P, device=device, dtype=img.dtype)
    dirY = torch.zeros_like(dirX)
    len_ = torch.zeros_like(dirX)

    def set_f(bi, w, lA, lB, lC, lD, lE):
        nonlocal dirX, dirY, len_
        if not bi:
            return
        dc = lD - lC
        cb = lC - lB
        lenX = torch.maximum(dc.abs(), cb.abs())
        lenX = 1.0 / lenX.clamp(min=1e-12)  # exact rcp (documented deviation)
        dirX_ = lD - lB
        dirX = dirX + dirX_ * w
        lenX = (dirX_.abs() * lenX).clamp(0, 1)
        lenX = lenX * lenX
        len_ = len_ + lenX * w
        ec = lE - lC
        ca = lC - lA
        lenY = torch.maximum(ec.abs(), ca.abs())
        lenY = 1.0 / lenY.clamp(min=1e-12)
        dirY_ = lE - lA
        dirY = dirY + dirY_ * w
        lenY = (dirY_.abs() * lenY).clamp(0, 1)
        lenY = lenY * lenY
        len_ = len_ + lenY * w

    one = 1.0
    set_f(True, (one - pp_x) * (one - pp_y), bL, eL, fL, gL, jL)
    set_f(True, pp_x * (one - pp_y), cL, fL, gL, hL, kL)
    set_f(True, (one - pp_x) * pp_y, fL, iL, jL, kL, nL)
    set_f(True, pp_x * pp_y, gL, jL, kL, lL, oL)

    # Normalize direction; cleanup close to zero.
    dir2 = dirX * dirX + dirY * dirY
    zro = dir2 < (1.0 / 32768.0)
    dirR = 1.0 / torch.sqrt(dir2)
    dirR = torch.where(zro, torch.ones_like(dirR), dirR)
    dirX = torch.where(zro, torch.ones_like(dirX), dirX)
    dirX = dirX * dirR
    dirY = dirY * dirR
    # Transform {0..2} to {0..1} range, shape with square.
    len_ = len_ * 0.5
    len_ = len_ * len_
    # Stretch kernel {1.0 vert|horz -> sqrt(2) diagonal}.
    stretch = (dirX * dirX + dirY * dirY) * (1.0 / torch.maximum(dirX.abs(), dirY.abs()))
    len2_x = 1.0 + (stretch - 1.0) * len_
    len2_y = 1.0 + (-0.5) * len_
    # Window shift: +-{sqrt(2) -> slightly beyond 2.0}.
    lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len_
    clp = 1.0 / lob

    # Min/max of the 4 nearest texels (f, g, j, k) for dering.
    min4 = torch.minimum(torch.minimum(t['f'], t['g']),
                         torch.minimum(t['j'], t['k']))
    max4 = torch.maximum(torch.maximum(t['f'], t['g']),
                         torch.maximum(t['j'], t['k']))

    # Accumulate the 12 taps (shader order).
    aC = torch.zeros(B, 3, out_h * out_w, device=device, dtype=img.dtype)
    aW = torch.zeros(B, out_h * out_w, device=device, dtype=img.dtype)
    pp_xf = pp_x.reshape(B, 1, out_h * out_w)
    pp_yf = pp_y.reshape(B, 1, out_h * out_w)
    len2_xf = len2_x.reshape(B, 1, out_h * out_w)
    len2_yf = len2_y.reshape(B, 1, out_h * out_w)
    lobf = lob.reshape(B, 1, out_h * out_w)
    clpf = clp.reshape(B, 1, out_h * out_w)
    dirXf = dirX.reshape(B, 1, out_h * out_w)
    dirYf = dirY.reshape(B, 1, out_h * out_w)
    for (dx, dy), name in zip(_EASU_TAPS, _TAP_NAMES):
        aC, aW = _easu_tap(aC, aW,
                           float(dx) - pp_xf, float(dy) - pp_yf,
                           dirXf, dirYf, len2_xf, len2_yf, lobf, clpf,
                           t[name].reshape(B, 3, -1))

    pix = aC * (1.0 / aW).unsqueeze(1)
    pix = torch.minimum(max4, torch.maximum(min4, pix))
    return pix.view(B, 3, out_h, out_w)


def fsr_rcas(img, sharpness_stops=0.0, denoise=False):
    """Official FsrRcasF, vectorized. img: (B,3,H,W) in [0,1];
    sharpness_stops: 0.0 = maximum sharpness, N > 0 halves per stop
    (FsrRcasCon: sharpness = exp2(-stops))."""
    B, C, H, W = img.shape
    sharpness = 2.0 ** (-sharpness_stops)

    def load(dx, dy):
        xs = (torch.arange(W, device=img.device) + dx).clamp(0, W - 1)
        ys = (torch.arange(H, device=img.device) + dy).clamp(0, H - 1)
        return img.index_select(2, ys).index_select(3, xs)

    b = load(0, -1)
    d = load(-1, 0)
    e = img
    f = load(1, 0)
    h = load(0, 1)

    def luma(c):
        return c[:, 2] * 0.5 + (c[:, 0] * 0.5 + c[:, 1])

    bL, dL, eL, fL, hL = luma(b), luma(d), luma(e), luma(f), luma(h)

    # Noise detection (highpass normalized by local contrast).
    nz = 0.25 * bL + 0.25 * dL + 0.25 * fL + 0.25 * hL - eL
    contrast = (1.0 / torch.maximum(
        torch.maximum(torch.max(torch.max(bL, dL), eL), torch.max(fL, hL)) -
        torch.minimum(torch.minimum(torch.min(bL, dL), eL), torch.min(fL, hL)),
        torch.full_like(nz, 1e-30)))
    nz = (nz.abs() * contrast).clamp(0, 1)
    nz = -0.5 * nz + 1.0

    # Per-channel lobes, then the official shared cross-channel lobe
    # (AMax3F1(lobeR, lobeG, lobeB)) - one lobe for all channels.
    lobes_ch = []
    for ch in range(3):
        mn4 = torch.minimum(torch.minimum(
            torch.minimum(b[:, ch], d[:, ch]), f[:, ch]), h[:, ch])
        mx4 = torch.maximum(torch.maximum(
            torch.maximum(b[:, ch], d[:, ch]), f[:, ch]), h[:, ch])
        hitMin = torch.minimum(mn4, e[:, ch]) * (1.0 / (4.0 * mx4))
        hitMax = (1.0 - torch.maximum(mx4, e[:, ch])) * (1.0 / (4.0 * mn4 + (-1.0 * 4.0)))
        lobes_ch.append(torch.maximum(-hitMin, hitMax))
    lobe = torch.maximum(torch.maximum(lobes_ch[0], lobes_ch[1]), lobes_ch[2])
    lobe = torch.maximum(torch.full_like(lobe, -FSR_RCAS_LIMIT),
                         torch.minimum(lobe, torch.zeros_like(lobe))) * sharpness
    if denoise:
        lobe = lobe * nz
    rcpL = 1.0 / (4.0 * lobe + 1.0)

    out = (lobe.unsqueeze(1) * (b + d + h + f) + e) * rcpL.unsqueeze(1)
    return out


class FSR1(nn.Module):
    """EASU + RCAS pipeline ([0, 1] in/out). Scale is a run-time input like
    USRNet's sf / ZSSR's out_scale - FSR 1 supports 1x-4x per dimension."""

    def __init__(self, sharpness_stops=0.2, denoise=False):
        super(FSR1, self).__init__()
        self.sharpness_stops = float(sharpness_stops)
        self.denoise = bool(denoise)

    def forward(self, x, out_scale=2.0):
        if isinstance(out_scale, (tuple, list)):
            out_h = int(round(x.shape[-2] * out_scale[0]))
            out_w = int(round(x.shape[-1] * out_scale[1]))
        else:
            out_h = int(round(x.shape[-2] * out_scale))
            out_w = int(round(x.shape[-1] * out_scale))
        up = fsr_easu(x, out_w, out_h)
        return fsr_rcas(up, self.sharpness_stops, self.denoise)

    # The official RCAS pass-through for already-upscaled frames.
    def sharpen(self, x):
        return fsr_rcas(x, self.sharpness_stops, self.denoise)


class FSR1Arch(BaseSRArch):
    """Model-free arch (no weights): detect() never claims a state_dict."""

    ARCH_NAME = 'fsr1'
    FAMILY = 'real-time game upscaling (model-free algorithm)'

    @classmethod
    def detect(cls, state_dict: dict) -> float:
        # FSR 1 has no weights - there is nothing to auto-detect.
        return 0.0

    @classmethod
    def build(cls, state_dict: dict = None, **overrides):
        model = FSR1(**overrides)
        model.eval()
        return model


ARCH2_REGISTRY.register(FSR1Arch)
