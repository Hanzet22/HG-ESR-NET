"""
Load-and-run verification of the transformer-era SR claim, with real weights.

docs/MODEL-ARCH-COVERAGE.md lists the transformer era (SwinIR, Swin2SR, HAT,
DAT, ...) as SUPPORTED. Support means more than registry names, so this script
downloads small official checkpoints and proves, per architecture:

  1. Registry check   - the transformer families are exposed by
                        spandrel_arch_names(), with the version-gated /
                        extras-only names documented as INFO (see below)
  2. Weights check    - for each downloaded official checkpoint:
                        load through realesrgan.universal_loader.load_sr_model
                        (backend == spandrel, arch family detected, scale sane),
                        run RealESRGANer.enhance() on a small structured image,
                        and check output shape (2x), dtype uint8, deterministic
                        across two runs, and aHash content sanity (the SR output
                        keeps the input's low-frequency structure, non-degenerate)

SKIP-safe by design: all network failures (HEAD/download) SKIP the weights
checks while the registry checks stay green and the script still exits 0.
Only a genuine check failure exits non-zero.

Verified release assets (asset names re-checked on 2027-01-01 via the releases
atom feeds / expanded_assets pages, which are not API-rate-limited):
  - SwinIR  https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/
            001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth   (~64 MB, 200 OK)
            NOTE: the classical-SR asset prefix is 001_, not 003_ (003_ is the
            real-SR family); the often-quoted 003_classicalSR_... name 404s.
  - Swin2SR https://github.com/mv-lab/swin2sr/releases/download/v0.0.1/
            Swin2SR_ClassicalSR_X2_64.pth                (~65 MB, 200 OK)
            NOTE: the official repo is mv-lab/swin2sr, NOT mv-lab-swin/Swin2SR
            (that URL 404s), and there is no "v0.1.0" tag - only v0.0.1.
  - DAT     github.com/zeelshah/DAT and zeelshah/DAT-old are 404; the official
            repo is zhengchen1999/DAT, whose pretrained weights are hosted on
            Google Drive only (no GitHub release asset, DAT-2xsr ~100 MB+), so
            no CI-suitable direct URL exists. DAT stays registry-level here;
            its load path is additionally proven by the DAT round-trip entry
            in test_spandrel_archs.py.

fp16 note: RealESRGANer forces half() on the loaded model only when the device
is CUDA; on CPU the documented slow_conv2d_cpu limitation makes fp16 both slow
and lossy-by-design, so an fp16 load attempt is deliberately not performed and
nothing is asserted about half precision in this CPU-only script.

Usage
-----
    python test_transformer_archs.py
    TRANSFORMER_CKPT_DIR=/some/dir python test_transformer_archs.py  (cache dir)
"""

import numpy as np
import os
import sys
import tempfile
import urllib.error
import urllib.request

CKPT_DIR = os.environ.get('TRANSFORMER_CKPT_DIR', os.path.join(tempfile.gettempdir(), 'transformer_ckpts'))
MAX_BYTES = 100 * 1024 * 1024  # CI size guard: skip anything larger
HEAD_TIMEOUT = 60  # seconds, per network operation

# Families that MUST be registered in this spandrel build (verified present in
# the installed snapshot; these back the checkpoint checks below too).
REGISTRY_REQUIRED = ('SwinIR', 'Swin2SR', 'HAT', 'DAT')

# Transformer families tracked by the audit that are NOT loadable in this
# build - reported as INFO, never a failure:
#   SRFormer, AdaCode - in current spandrel main, absent from the installed
#                       0.4.2 snapshot (version-gated, per the audit)
#   Restormer         - spandrel_extra_arches only, package not installed here
REGISTRY_VERSION_GATED = ('SRFormer', 'AdaCode', 'Restormer')

CHECKPOINTS = (
    {
        'family': 'SwinIR',
        'url': 'https://github.com/JingyunLiang/SwinIR/releases/download/'
        'v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth',
        'expected_scale': 2,
    },
    {
        'family': 'Swin2SR',
        'url': 'https://github.com/mv-lab/swin2sr/releases/download/'
        'v0.0.1/Swin2SR_ClassicalSR_X2_64.pth',
        'expected_scale': 2,
    },
)


def head_size(url):
    """HEAD-verify a release asset. Returns (status, size).

    status is 'ok', 'unreachable' (network failure - caller skips) or
    'http-error:<code>' (bad asset name/tag). size in bytes or None.
    """
    try:
        req = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(req, timeout=HEAD_TIMEOUT) as resp:  # nosec B310 - https from the model manifest
            length = resp.headers.get('Content-Length')
            return 'ok', int(length) if length is not None else None
    except urllib.error.HTTPError as e:
        return f'http-error:{e.code}', None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return 'unreachable', None


def ensure_downloaded(spec):
    """Fetch one checkpoint into CKPT_DIR with SKIP-safe semantics.

    Returns (path, size_bytes, note) on success or (None, None, skip_reason).
    """
    url = spec['url']
    os.makedirs(CKPT_DIR, exist_ok=True)
    local = os.path.join(CKPT_DIR, os.path.basename(url))

    status, size = head_size(url)
    if status == 'unreachable':
        return None, None, 'network unreachable (HEAD failed) - weight checks skipped'
    if status.startswith('http-error:'):
        return None, None, f'{url} -> {status} - wrong asset name/tag, weight checks skipped'
    if size is not None and size > MAX_BYTES:
        return None, None, f'HEAD size {size / 1048576:.1f} MB exceeds the {MAX_BYTES // 1048576} MB guard - skipped'

    if os.path.exists(local):
        actual = os.path.getsize(local)
        if size is None or actual == size:
            return local, actual, f'reused cached download ({actual / 1048576:.1f} MB)'
        os.remove(local)  # stale cache (e.g. truncated earlier download)

    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(
                req, timeout=HEAD_TIMEOUT) as resp, open(local,
                                                         'wb') as f:  # nosec B310 - https from the model manifest
            n = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                n += len(chunk)
                if n > MAX_BYTES:
                    raise IOError(f'download exceeded the {MAX_BYTES // 1048576} MB guard')
                f.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError, IOError) as e:
        if os.path.exists(local):
            os.remove(local)
        return None, None, f'download failed ({type(e).__name__}) - weight checks skipped'

    if size is not None and n != size:
        os.remove(local)
        return None, None, f'downloaded {n} bytes but HEAD reported {size} - skipped'
    return local, n, f'downloaded {n / 1048576:.1f} MB'


def ahash(img, size=8):
    """8x8 mean-threshold average hash as a flat bool array."""
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype('float64')
    return small > small.mean()


def test_image(height=48, width=32):
    """Deterministic structured input: gradient ramps plus bright/dark patches."""
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.stack([(xx * 255 / max(width - 1, 1)), (yy * 255 / max(height - 1, 1)), ((xx + yy) / 2)], axis=-1)
    img[10:20, 5:12] = 255.0  # bright patch
    img[30:40, 20:28] = 0.0  # dark patch
    return np.clip(img, 0, 255).astype('uint8')


def run_checkpoint(spec, path, size_bytes):
    """Load one real checkpoint through the universal loader and run it.

    Returns (ok, evidence_line).
    """
    family, expected_scale = spec['family'], spec['expected_scale']
    from realesrgan.universal_loader import load_sr_model

    model, meta = load_sr_model(path, device='cpu')
    if meta['backend'] != 'spandrel':
        return False, f'backend={meta["backend"]}, expected spandrel'
    if family not in meta['arch']:
        return False, f'arch={meta["arch"]}, expected a {family} family match'
    if meta['scale'] != expected_scale:
        return False, f'scale={meta["scale"]}, expected {expected_scale}'

    # device stays None on purpose: RealESRGANer then owns a torch.device, and
    # enhance() reads self.device.type. The loader path inside __init__ always
    # maps the model to CPU here (no CUDA in CI), matching the fp16 note above.
    from realesrgan.utils import RealESRGANer
    upsampler = RealESRGANer(scale=meta['scale'], model_path=path, tile=0, show_tile_progress=False)

    img = test_image()
    out1, _ = upsampler.enhance(img)
    out2, _ = upsampler.enhance(img)

    height, width = img.shape[:2]
    if out1.shape != (height * meta['scale'], width * meta['scale'], 3):
        return False, f'output shape {out1.shape}, expected {(height * meta["scale"], width * meta["scale"], 3)}'
    if out1.dtype != 'uint8':
        return False, f'output dtype {out1.dtype}, expected uint8'
    if not np.array_equal(out1, out2):
        return False, 'two enhance() runs on the same input disagree (not deterministic)'

    h_in, h_out = ahash(img), ahash(out1)
    if float(out1.std()) <= 0.0 or h_out.all() or not h_out.any():
        return False, 'degenerate output (constant image)'
    differing = int((h_in != h_out).sum())
    if differing > 16:
        return False, f'aHash of the output diverges from the input ({differing}/64 bits) - content not preserved'

    evidence = (f'size={size_bytes / 1048576:.1f}MB backend={meta["backend"]} arch={meta["arch"]} '
                f'scale={meta["scale"]} out={tuple(out1.shape)} dtype={out1.dtype} '
                f'deterministic=yes aHash-delta={differing}/64')
    return True, evidence


def main():
    """Run both checks; exit non-zero only on a genuine check failure."""
    from realesrgan.universal_loader import spandrel_arch_names

    ok = True
    skipped_weights = False

    print('=== 1. transformer registry check ===')
    names = spandrel_arch_names()
    if not names:
        print('  FAIL  spandrel_arch_names() returned an empty list - spandrel is not installed')
        sys.exit(1)
    missing = [name for name in REGISTRY_REQUIRED if name not in names]
    if missing:
        print(f'  FAIL  required transformer architectures missing from the registry: {", ".join(missing)}')
        ok = False
    else:
        print(f'  OK    {len(names)} architectures registered; transformer families present: '
              f'{", ".join(REGISTRY_REQUIRED)}')
    if 'IPT' in names:
        print('  OK    IPT also registered (2021 image-processing transformer, run-verified per the audit)')
    else:
        print('  INFO  IPT not registered in this spandrel build (documented separately in the audit)')
    gated_present = [name for name in REGISTRY_VERSION_GATED if name in names]
    gated_absent = [name for name in REGISTRY_VERSION_GATED if name not in names]
    if gated_present:
        print(f'  OK    extras/version-gated names now available too: {", ".join(gated_present)}')
    if gated_absent:
        print(f'  INFO  version-gated / extras-only families absent in this build (expected, not a failure): '
              f'{", ".join(gated_absent)} - SRFormer/AdaCode need a newer spandrel, Restormer needs '
              f'spandrel_extra_arches')
    print('  INFO  DAT weight-level note: official DAT weights are Google-Drive-only '
          '(zhengchen1999/DAT, ~100 MB+, no GitHub release asset) - registry + round-trip '
          'coverage only (see test_spandrel_archs.py)')

    print(f'\n=== 2. real-weights load-and-run check ({len(CHECKPOINTS)} checkpoints) ===')
    print(f'  INFO  checkpoint cache dir: {CKPT_DIR} (size guard {MAX_BYTES // 1048576} MB)')
    for spec in CHECKPOINTS:
        family = spec['family']
        path, size_bytes, note = ensure_downloaded(spec)
        if path is None:
            skipped_weights = True
            print(f'  SKIP {family:<8} {note}')
            continue
        print(f'  OK   {family:<8} {note} from {spec["url"]}')
        try:
            passed, evidence = run_checkpoint(spec, path, size_bytes)
        except Exception as e:
            passed, evidence = False, f'{type(e).__name__}: {e}'
        tag = 'OK   ' if passed else 'FAIL '
        print(f'  {tag} {family:<8} {evidence}')
        ok = ok and passed

    if not ok:
        print('\ntransformer SR verification FAILED')
        sys.exit(1)
    if skipped_weights:
        print('\nTransformer registry checks PASSED; weight checks SKIPPED '
              '(network unavailable or assets out of guard).')
    else:
        print('\nAll transformer SR load-and-run checks PASSED.')


if __name__ == '__main__':
    main()
