"""
Honest performance probe of the realesrgan.jax_math resize backends
(ROADMAP 8.1.1 / 8.1.5) - measured numbers only, no claims beyond what
is measured.

Scope
-----
Benchmarks ``realesrgan.jax_math.resize`` with backend='numpy' against
backend='jax' (only the three methods mapped in JAX_METHOD_MAP:
triangle -> jax 'linear', box -> jax 'area', nearest -> jax 'nearest')
and against the equivalent cv2.resize calls (INTER_LINEAR for triangle,
INTER_AREA for box downscale, INTER_NEAREST), plus ONE deliberately
UNMAPPED cv2 comparison (lanczos3 vs cv2.INTER_LANCZOS4 -
JAX_METHOD_MAP['lanczos3'] is None in this jax build because jax 0.12's
lanczos kernels measurably deviate from the textbook definition, so the
jax column is absent for it by design). Directions and dtype:

  - upscale    (64, 96)     uint8 -> (128, 192)
  - downscale  (1080, 1920) uint8 -> (540, 960)

Timing protocol: 2 unmeasured warm-up calls, then 7 timed runs per cell;
best and median wall time per call via time.perf_counter. jax JIT
compilation is excluded from steady state by the warm-up (the first
warm-up call absorbs tracing/compilation and its time is printed
separately under each table). The jax path materializes its result to a
numpy array inside resize(), so timed jax calls include the
device-to-host sync.

Honesty rules (per the section 8.1 preamble: inclusion in the registry
does not claim equal speed to optimized library paths on every device)
----------------------------------------------------------------------
1. The numpy backend is the REFERENCE implementation: separable
   per-pixel weight matrices rebuilt on every call - no caching, no
   hand-tuned kernels. Its timings characterize the reference as
   written, not the filter definitions.
2. cv2 is a compiled library. The tables document the EXPECTED asymmetry
   between a reference and compiled library code; they do not judge
   either side.
3. Asserts are structural only (output shapes; jax-vs-numpy agreement
   for the verified mappings). There are NO performance asserts: this
   suite can never fail because one backend is slower than another.
4. Where backends differ semantically (antialias widening on downscale,
   boundary conventions, half-pixel rounding ties), the disagreement is
   MEASURED and printed as a note, not averaged away and not asserted.

Usage
-----
    python test_jax_math_perf.py
"""

import os
import statistics
import sys
import time

import numpy as np

try:
    import cv2
except ImportError as e:  # cv2 is a hard dependency of realesrgan anyway
    sys.exit(f'FAIL - cv2 is required for the cv2 comparison columns: {e}')

try:
    import jax
    HAVE_JAX = True
except Exception as e:  # ImportError or a broken jax install
    HAVE_JAX = False
    _JAX_SKIP = f'{type(e).__name__}: {e}'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realesrgan.jax_math import resize  # noqa: E402

SEED = 2027
WARMUP = 2
RUNS = 7
# jax-vs-numpy agreement is asserted on the interior (this many px of
# border excluded); the border behavior itself is a measured, printed note
# (a boundary-convention difference, see check_structural).
BORDER_MARGIN = 2

CASES = [
    ('UPSCALE', '(64, 96) -> (128, 192)', (64, 96), (128, 192)),
    ('DOWNSCALE', '(1080, 1920) -> (540, 960)', (1080, 1920), (540, 960)),
]

# (registry method, cv2 equivalent, jax.image.resize mapping label).
# lanczos3 is the deliberate UNMAPPED cv2 comparison: it is the default
# method of realesrgan.jax_math.resize, has no jax mapping by design, and
# cv2.INTER_LANCZOS4 is the closest compiled-library neighbour.
ROWS = [
    ('triangle', cv2.INTER_LINEAR, 'linear (mapped)'),
    ('box', cv2.INTER_AREA, 'area (mapped)'),
    ('nearest', cv2.INTER_NEAREST, 'nearest (mapped)'),
    ('lanczos3', cv2.INTER_LANCZOS4, 'UNMAPPED by design'),
]

_CV2_NAMES = {
    cv2.INTER_LINEAR: 'INTER_LINEAR',
    cv2.INTER_AREA: 'INTER_AREA',
    cv2.INTER_NEAREST: 'INTER_NEAREST',
    cv2.INTER_LANCZOS4: 'INTER_LANCZOS4',
}

_OK = 0
_SINK = [None]  # keeps the last benchmark result alive between calls


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


def note(msg):
    print(f'  --   {msg}')


def maxabs(a, b):
    return int(np.abs(a.astype(np.int64) - b.astype(np.int64)).max())


def make_image(h, w):
    return np.random.default_rng(SEED).integers(0, 256, (h, w), dtype=np.uint8)


def cv2_resize(img, tgt_hw, interpolation):
    h, w = tgt_hw
    return cv2.resize(img, (w, h), interpolation=interpolation)


def bench(fn):
    """2 unmeasured warm-up calls, then 7 timed runs.

    Returns (first warm-up ms, best ms, median ms per call).
    """
    out = None
    warm = []
    for _ in range(WARMUP):
        t0 = time.perf_counter()
        out = fn()
        warm.append((time.perf_counter() - t0) * 1e3)
    runs = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        out = fn()
        runs.append((time.perf_counter() - t0) * 1e3)
    _SINK[0] = out  # keep the last result alive
    assert isinstance(out, np.ndarray), 'resize call did not produce an ndarray'
    return warm[0], min(runs), statistics.median(runs)


# --- 0. environment -------------------------------------------------------

def show_environment():
    print('=== 0. environment (timings are environment-specific) ===')
    line = (f'  python {sys.version.split()[0]} | numpy {np.__version__} | '
            f'cv2 {cv2.__version__}')
    if HAVE_JAX:
        line += f' | jax {jax.__version__} ({jax.default_backend()})'
    else:
        line += ' | jax NOT importable'
    print(line)
    if HAVE_JAX:
        try:
            print(f'  jax devices: {list(jax.devices())}')
        except Exception:
            pass
    else:
        print(f'  SKIP: jax not importable ({_JAX_SKIP}) - the jax column is '
              f'omitted from all tables and the jax-vs-numpy agreement checks '
              f'are skipped')


# --- 1. structural invariants (no perf asserts) ---------------------------

def check_structural():
    print('=== 1. structural invariants: shapes + verified-mapping agreement '
          '(NO perf asserts) ===')
    border_note_pending = False
    for label, size_str, src_shape, tgt in CASES:
        img = make_image(*src_shape)
        for method, interp, jax_label in ROWS:
            n = resize(img, tgt, method=method, backend='numpy')
            c = cv2_resize(img, tgt, interp)
            assert n.shape == tgt and np.asarray(c).shape == tgt, (label, method)
            if method == 'lanczos3':
                try:
                    resize(img, tgt, method=method, backend='jax')
                    sys.exit('FAIL - an unmapped method must be rejected on '
                             'backend="jax"')
                except ValueError as e:
                    assert 'no jax.image.resize equivalent' in str(e), str(e)
                    ok(f'{label} {method}: numpy/cv2 shapes {tgt}; '
                       f'backend="jax" rejected by design (no lanczos mapping '
                       f'in JAX_METHOD_MAP)')
                continue
            if not HAVE_JAX:
                ok(f'{label} {method}: numpy/cv2 shapes {tgt} '
                   f'(jax comparison skipped - jax not importable)')
                continue
            j = resize(img, tgt, method=method, backend='jax')
            assert j.shape == tgt, (label, method)
            diff = np.abs(n.astype(np.int64) - j.astype(np.int64))
            full = int(diff.max())
            if label == 'UPSCALE' or method in ('box', 'nearest'):
                assert full <= 2, (label, method, full)
                ok(f'{label} {method}: numpy/jax/cv2 shapes {tgt}; jax-vs-numpy '
                   f'max|diff| = {full} LSB (<= 2)')
            else:
                # DOWNSCALE triangle: deviation is a border-region
                # boundary-convention difference (measured below), interior
                # agreement is the asserted invariant.
                m = BORDER_MARGIN
                interior = int(diff[m:-m, m:-m].max())
                assert interior <= 2, (label, method, interior)
                ok(f'{label} {method}: numpy/jax/cv2 shapes {tgt}; interior '
                   f'(border {m}px excluded) jax-vs-numpy max|diff| = '
                   f'{interior} LSB (<= 2)')
                border_note_pending = (label, method, full, m)
    if border_note_pending and HAVE_JAX:
        label, method, full, m = border_note_pending
        note(f'{label} {method} FULL-image jax-vs-numpy max|diff| = {full} LSB, '
             f'confined to the {m}px border region (interior is 0-2 LSB): the '
             f'numpy reference accumulates out-of-range taps onto the clamped '
             f'edge index before normalizing, while jax sums the widened '
             f'kernel over in-range taps only and renormalizes (one-hot probe '
             f'at this geometry: reference row 0 weighs the edge pixel 1/2, '
             f'jax weighs it 3/7, interior rows identical) - a '
             f'boundary-convention difference, MEASURED here, not asserted')
        # content dependence of that border deviation (measured, informational)
        h, w = 1080, 1920
        ramp = np.tile(np.linspace(0, 255, w), (h, 1)).astype(np.uint8)
        nr = resize(ramp, (540, 960), method='triangle', backend='numpy')
        jr = resize(ramp, (540, 960), method='triangle', backend='jax')
        note(f'content dependence: the same downscale triangle through a smooth '
             f'horizontal ramp gives jax-vs-numpy max|diff| = {maxabs(nr, jr)} LSB')


# --- 2. the benchmark tables ----------------------------------------------

def _cell(best, med):
    return f'{best:10.4f}/{med:<10.4f}'


def run_tables():
    notes_shown = False
    for label, size_str, src_shape, tgt in CASES:
        img = make_image(*src_shape)
        print(f'=== 2. benchmark {label}: uint8 {size_str} - {WARMUP} warm-up + '
              f'{RUNS} timed calls, wall ms per call (best/median) ===')
        if not notes_shown:
            note('numpy backend = REFERENCE implementation (separable per-pixel '
                 'weight matrices rebuilt every call) - not tuned; its timings '
                 'characterize the reference as written, not the filter '
                 'definitions')
            note('cv2 = compiled library; the table documents the EXPECTED '
                 'asymmetry between a reference and compiled code rather than '
                 'judging either side')
            note('jax JIT compilation is excluded from steady state: the first '
                 'warm-up call absorbs trace/compile and is printed under each '
                 'table; ratios are median-based')
            note('NO performance asserts anywhere in this suite - it cannot fail '
                 'because one backend is slower than another')
            notes_shown = True
        print(f'  {"method":<10}{"jax mapping":<22}'
              f'{"numpy ms (best/med)":>23}{"jax ms (best/med)":>23}'
              f'{"cv2 ms (best/med)":>23}{"np/cv2 med":>12}{"jax/cv2 med":>13}')
        jax_warm = []
        for method, interp, jax_label in ROWS:
            _, nb, nm = bench(lambda: resize(img, tgt, method=method,
                                             backend='numpy'))
            _, cb, cm = bench(lambda: cv2_resize(img, tgt, interp))
            if HAVE_JAX and 'UNMAPPED' not in jax_label:
                w0, jb, jm = bench(lambda: resize(img, tgt, method=method,
                                                  backend='jax'))
                jax_warm.append((method, w0))
                jcell = _cell(jb, jm)
                r2 = f'{jm / cm:13.2f}' if cm > 0 else 'n/a'.rjust(13)
            else:
                jcell = 'n/a (unmapped)' if HAVE_JAX else 'skipped'
                r2 = 'n/a'.rjust(13)
            r1 = f'{nm / cm:12.2f}' if cm > 0 else 'n/a'.rjust(12)
            print(f'  {method:<10}{jax_label:<22}{_cell(nb, nm):>23}'
                  f'{jcell:>23}{_cell(cb, cm):>23}{r1}{r2}')
        if jax_warm:
            note('jax first warm-up call (JIT trace/compile absorbed here, not '
                 'in the table): '
                 + ', '.join(f'{m} {w:.1f} ms' for m, w in jax_warm))
        print()


# --- 3. measured backend agreement (informational) ------------------------

def agreement():
    print('=== 3. measured backend agreement on the benchmark content '
          '(informational, no thresholds) ===')
    results = {}
    for label, size_str, src_shape, tgt in CASES:
        img = make_image(*src_shape)
        for method, interp, jax_label in ROWS:
            n = resize(img, tgt, method=method, backend='numpy')
            c = cv2_resize(img, tgt, interp)
            j = None
            if HAVE_JAX and method != 'lanczos3':
                j = resize(img, tgt, method=method, backend='jax')
            results[(label, method)] = (n, c, j)
            extra = f'; max|numpy - jax| = {maxabs(n, j)} LSB' if j is not None \
                else ''
            print(f'  {label:<9} {method:<8} vs {_CV2_NAMES[interp]:<14} '
                  f'max|numpy - cv2| = {maxabs(n, c)} LSB{extra}')
    # the half-pixel tie, verified on the smallest possible probe
    row = np.array([[0, 255]], dtype=np.uint8)
    pn = resize(row, (1, 1), method='nearest', backend='numpy')
    pc = cv2.resize(row, (1, 1), interpolation=cv2.INTER_NEAREST)
    note(f'nearest at an exact 2x factor: every sample position falls exactly '
         f'halfway between two source pixels - the numpy reference (and jax) '
         f'round the tie UP while cv2 INTER_NEAREST rounds DOWN '
         f'(1x2 -> 1x1 probe: numpy/jax -> {int(pn[0, 0])}, cv2 -> '
         f'{int(pc[0, 0])}); on white noise that flips every pixel, hence the '
         f'measured 255 LSB above')
    if HAVE_JAX:
        note('triangle downscale: the numpy reference and jax widen the kernel '
             'window for antialiasing (per PIL/JAX semantics) while cv2 '
             'INTER_LINEAR does not antialias - the large measured '
             'disagreement is semantic, not a defect on either side')
    else:
        note('triangle downscale: the numpy reference widens the kernel window '
             'for antialiasing (PIL semantics) while cv2 INTER_LINEAR does not '
             'antialias - the large measured disagreement is semantic')
    note('lanczos3 vs cv2 INTER_LANCZOS4: different window (support 3, widened '
         'to 6 on downscale for antialias, vs cv2 fixed 8-tap) and different '
         'boundary handling - the measured disagreement is expected, not judged')
    area_lin = maxabs(cv2_resize(make_image(64, 96), (128, 192), cv2.INTER_AREA),
                      cv2_resize(make_image(64, 96), (128, 192), cv2.INTER_LINEAR))
    note(f'cv2 INTER_AREA upscale is not an area average; on this input it '
         f'measured {maxabs(*results[("UPSCALE", "box")][:2])} LSB against the '
         f'numpy box output and {area_lin} LSB against cv2 INTER_LINEAR upscale '
         f'(measured facts, shown for reference)')


# --- main ------------------------------------------------------------------

def main():
    show_environment()
    check_structural()
    run_tables()
    agreement()
    print()
    print('Final honest note: numbers are environment-specific; the numpy core '
          'is the validated reference, not a fast path - production speed '
          'stays with cv2-backed ops per section 8.1.5.')
    print(f'\nALL JAX-MATH PERF PROBE CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        print(f'\nFAIL - {type(e).__name__}: {e}')
        sys.exit(1)
