"""Regression tests for the FSR 1 arch (archs2 fallback registry).

Model-free family (AMD FidelityFX Super Resolution 1, MIT): EASU spatial
upsampling + RCAS sharpening. No checkpoints exist, so verification is
numeric: a scalar-loop reference of the official shader semantics (float64)
cross-checks both operators, plus the official invariants (constant image
invariance, dering clamp, clip-safe RCAS lobe, sharpness-stops behavior,
determinism).
"""

import pytest
import torch

from realesrgan.archs2.registry import ARCH2_REGISTRY
from realesrgan.archs2.fsr1_arch import FSR1, FSR1Arch, fsr_easu, fsr_rcas, FSR_RCAS_LIMIT

_EASU_TAPS = [(0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (2, 0),
              (-1, 1), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2)]


def _ref_easu(img, out_w, out_h):
    """Independent scalar reference of FsrEasuF (float64), transcribed
    directly from ffx_fsr1.h semantics with exact reciprocals."""
    img = img.double()
    B, C, H, W = img.shape
    in_w, in_h, outW, outH = float(W), float(H), float(out_w), float(out_h)
    ref = torch.zeros(B, 3, out_h, out_w, dtype=torch.float64)
    for b in range(B):
        for oy in range(out_h):
            for ox in range(out_w):
                pp_x = ox * (in_w / outW) + (0.5 * in_w / outW - 0.5)
                pp_y = oy * (in_h / outH) + (0.5 * in_h / outH - 0.5)
                fp_x, fp_y = int(torch.floor(torch.tensor(pp_x))), int(torch.floor(torch.tensor(pp_y)))
                pp_x, pp_y = pp_x - fp_x, pp_y - fp_y

                def tex(dx, dy, ch):
                    x, y = fp_x + dx, fp_y + dy
                    x, y = min(max(x, 0), W - 1), min(max(y, 0), H - 1)
                    return float(img[b, ch, y, x])

                def tap_col(dx, dy):
                    return [tex(dx, dy, ch) for ch in range(3)]

                cols = [tap_col(dx, dy) for dx, dy in _EASU_TAPS]
                (bC, cC, eC, fC, gC, hC, iC, jC, kC, lC, nC, oC) = cols
                lum = lambda c: c[2] * 0.5 + (c[0] * 0.5 + c[1])
                bL, cL, eL, fL, gL = lum(bC), lum(cC), lum(eC), lum(fC), lum(gC)
                iL, jL, kL, lL = lum(iC), lum(jC), lum(kC), lum(lC)
                hL, oL, nL = lum(hC), lum(oC), lum(nC)

                dirX = dirY = ln = 0.0

                def setf(w, lA, lB, lCv, lD, lE):
                    nonlocal dirX, dirY, ln
                    lenX = max(abs(lD - lCv), abs(lCv - lB))
                    lenX = 1.0 / max(lenX, 1e-12)
                    dX = lD - lB
                    dirX += dX * w
                    lenX = min(abs(dX) * lenX, 1.0) ** 2
                    ln += lenX * w
                    lenY = max(abs(lE - lCv), abs(lCv - lA))
                    lenY = 1.0 / max(lenY, 1e-12)
                    dY = lE - lA
                    dirY += dY * w
                    lenY = min(abs(dY) * lenY, 1.0) ** 2
                    ln += lenY * w

                setf((1 - pp_x) * (1 - pp_y), bL, eL, fL, gL, jL)
                setf(pp_x * (1 - pp_y), cL, fL, gL, hL, kL)
                setf((1 - pp_x) * pp_y, fL, iL, jL, kL, nL)
                setf(pp_x * pp_y, gL, jL, kL, lL, oL)

                dir2 = dirX * dirX + dirY * dirY
                if dir2 < 1.0 / 32768.0:
                    dirX, dirY = 1.0, 0.0
                else:
                    r = 1.0 / dir2 ** 0.5
                    dirX *= r
                    dirY *= r
                ln = ln * 0.5
                ln = ln * ln
                stretch = (dirX * dirX + dirY * dirY) * (1.0 / max(abs(dirX), abs(dirY)))
                len2x = 1.0 + (stretch - 1.0) * ln
                len2y = 1.0 + (-0.5) * ln
                lob = 0.5 + ((0.25 - 0.04) - 0.5) * ln
                clp = 1.0 / lob

                aC = [0.0, 0.0, 0.0]
                aW = 0.0
                for (dx, dy), c in zip(_EASU_TAPS, cols):
                    ox_ = float(dx) - pp_x
                    oy_ = float(dy) - pp_y
                    vx = ox_ * dirX + oy_ * dirY
                    vy = ox_ * (-dirY) + oy_ * dirX
                    vx *= len2x
                    vy *= len2y
                    d2 = vx * vx + vy * vy
                    d2 = min(d2, clp)
                    wB = (2.0 / 5.0) * d2 - 1.0
                    wA = lob * d2 - 1.0
                    wB *= wB
                    wA *= wA
                    wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0)
                    w = wB * wA
                    for ch in range(3):
                        aC[ch] += c[ch] * w
                    aW += w

                min4 = [min(fC[ch], gC[ch], jC[ch], kC[ch]) for ch in range(3)]
                max4 = [max(fC[ch], gC[ch], jC[ch], kC[ch]) for ch in range(3)]
                for ch in range(3):
                    v = aC[ch] * (1.0 / aW)
                    ref[b, ch, oy, ox] = max(min4[ch], min(max4[ch], v))
    return ref


def _ref_rcas(img, sharpness_stops, denoise):
    """Independent scalar reference of FsrRcasF (float64). The luma of a
    tap is the official cross-channel luma*2; the lobe is the shared
    cross-channel max of the per-channel lobes (AMax3F1)."""
    img = img.double()
    B, C, H, W = img.shape
    sharp = 2.0 ** (-sharpness_stops)
    limit = FSR_RCAS_LIMIT
    ref = torch.zeros_like(img)
    for b in range(B):
        for y in range(H):
            for x in range(W):
                def tex(dx, dy, ch):
                    xx, yy = min(max(x + dx, 0), W - 1), min(max(y + dy, 0), H - 1)
                    return float(img[b, ch, yy, xx])

                # per channel, 5-tap cross: (up, left, center, right, down)
                lum = {ch: (tex(0, -1, ch), tex(-1, 0, ch), tex(0, 0, ch),
                            tex(1, 0, ch), tex(0, 1, ch)) for ch in range(3)}

                def rluma(idx):
                    return lum[2][idx] * 0.5 + (lum[0][idx] * 0.5 + lum[1][idx])

                bL, dL, eL, fL, hL = rluma(0), rluma(1), rluma(2), rluma(3), rluma(4)
                nz = 0.25 * bL + 0.25 * dL + 0.25 * fL + 0.25 * hL - eL
                mx = max(max(bL, dL, eL), fL, hL)
                mn = min(min(bL, dL, eL), fL, hL)
                nz = min(max(abs(nz) * (1.0 / max(mx - mn, 1e-30)), 0.0), 1.0)
                nz = -0.5 * nz + 1.0

                lobes_ch = []
                for ch in range(3):
                    b_, d_, e_, f_, h_ = lum[ch]
                    mn4 = min(min(b_, d_, f_), h_)
                    mx4 = max(max(b_, d_, f_), h_)
                    hitMin = min(mn4, e_) * (1.0 / (4.0 * mx4))
                    hitMax = (1.0 - max(mx4, e_)) * (1.0 / (4.0 * mn4 - 4.0))
                    lobes_ch.append(max(-hitMin, hitMax))
                lobe = max(max(lobes_ch[0], lobes_ch[1]), lobes_ch[2])
                lobe = max(-limit, min(lobe, 0.0)) * sharp
                if denoise:
                    lobe *= nz
                rcpL = 1.0 / (4.0 * lobe + 1.0)
                for ch in range(3):
                    b_, d_, e_, f_, h_ = lum[ch]
                    ref[b, ch, y, x] = (lobe * b_ + lobe * d_ + lobe * h_ + lobe * f_ + e_) * rcpL
    return ref


# ---------------------------------------------------------------- registry
def test_registered():
    assert 'fsr1' in ARCH2_REGISTRY.names()


def test_detect_never_claims():
    """FSR 1 is model-free: it must never auto-claim any checkpoint."""
    torch.manual_seed(0)
    x = torch.rand(1, 3, 16, 16)
    assert FSR1Arch.detect({'anything': x}) == 0.0
    assert FSR1Arch.detect({}) == 0.0


def test_build_and_scale():
    model = ARCH2_REGISTRY.get('fsr1').build(None, sharpness_stops=0.0)
    x = torch.rand(1, 3, 16, 16)
    y = model(x, out_scale=2.0)
    assert y.shape == (1, 3, 32, 32)
    # RCAS's clip-limiting lobe keeps the pipeline inside {0..1}
    assert y.min() >= 0.0 and y.max() <= 1.0


# ------------------------------------------------------------------- EASU
def test_easu_constant_invariance():
    for const in (0.0, 0.5, 1.0):
        c = torch.full((1, 3, 8, 8), const)
        out = fsr_easu(c, 16, 16)
        assert (out - const).abs().max().item() == 0.0


def test_easu_matches_scalar_reference_float64():
    torch.manual_seed(3)
    img = torch.rand(1, 3, 4, 6)
    # run the port itself in float64 so the comparison isolates the math,
    # not float32 accumulation error
    out = fsr_easu(img.double(), 8, 10)
    ref = _ref_easu(img, 8, 10)
    # 1e-6: same math, different summation order (vectorized vs scalar)
    assert (out - ref).abs().max().item() < 1e-6


def test_easu_dering_clamp():
    """The dering clamp bounds every output by the min/max of the 4
    nearest texels - no overshoot beyond the local window."""
    torch.manual_seed(5)
    img = torch.rand(1, 3, 10, 10)
    out = fsr_easu(img, 20, 20).double()
    imgd = img.double()
    for oy in range(0, 20, 4):
        for ox in range(0, 20, 4):
            pp_x = ox * (10 / 20) + (0.5 * 10 / 20 - 0.5)
            pp_y = oy * (10 / 20) + (0.5 * 10 / 20 - 0.5)
            fx, fy = int(pp_x // 1), int(pp_y // 1)
            fy0, fx0 = min(max(fy, 0), 9), min(max(fx, 0), 9)
            nb = imgd[0, :, fy0:fy0 + 2, fx0:fx0 + 2]
            assert out[0, :, oy, ox].min() >= nb.min() - 1e-6
            assert out[0, :, oy, ox].max() <= nb.max() + 1e-6


# ------------------------------------------------------------------- RCAS
def test_rcas_matches_scalar_reference_float64():
    torch.manual_seed(7)
    img = torch.rand(1, 3, 6, 6)
    out = fsr_rcas(img.double(), 0.0, denoise=False)
    ref = _ref_rcas(img, 0.0, denoise=False)
    assert (out - ref).abs().max().item() < 1e-6


def test_rcas_clip_safety():
    """The official lobe solver guarantees no clipping outside {0..1}."""
    torch.manual_seed(9)
    img = torch.rand(2, 3, 12, 12)
    out = fsr_rcas(img, 0.0, denoise=True)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_rcas_sharpness_stops_reduce_gain():
    torch.manual_seed(11)
    img = torch.rand(1, 3, 8, 8)
    max_sharp = fsr_rcas(img, 0.0).abs().max()
    mild = fsr_rcas(img, 8.0).abs().max()
    assert mild < max_sharp  # more stops = less sharpening gain


def test_pipeline_deterministic():
    torch.manual_seed(13)
    x = torch.rand(1, 3, 16, 16)
    m = FSR1().eval()
    assert torch.equal(m(x, out_scale=2.0), m(x, out_scale=2.0))
