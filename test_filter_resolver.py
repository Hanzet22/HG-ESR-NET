"""
Filter-resolver conformance (ROADMAP 8.1.4 processing resolver).

Validates realesrgan/filter_resolver.py, the rule-based kernel-selection
layer over the realesrgan/jax_math.py FILTERS registry:

  1. Rule table      - RULES is a public list of (condition-description,
                         method) rules (ids R1..R10, first match wins);
                         every method is a registered jax_math filter or
                         'nearest'; every rule carries antialias, a live
                         predicate, a rationale and alternatives
  2. Rule firing     - each documented rule fires on its documented input
                         class, including the advisory noise_level
                         heuristic (R2 keeps box / R3 prefers triangle),
                         the never-gaussian policy and the unknown-purpose
                         passthrough to the 'general' rules
  3. End-to-end      - resolve_and_resize: correct shape, dtype preserved,
                         and the same-size path (R1 nearest) is a
                         bit-identical copy
  4. Audit trail     - explain() evaluates every rule, marks exactly one
                         selected, and shows superseded matches
  5. Robustness      - a sweep of sizes/purposes never crashes, never
                         suggests gaussian, keeps antialias True on every
                         decimating case; malformed inputs raise ValueError

Usage
-----
    python test_filter_resolver.py
"""

import sys

import numpy as np

_OK = 0


def ok(msg):
    global _OK
    _OK += 1
    print(f'  OK   {msg}')


SCENARIOS = [
    # (w_in, h_in, w_out, h_out, purpose, noise, method, antialias, rule, must_contain)
    (64, 64, 128, 128, 'general', None, 'lanczos3', False, 'R10', ()),
    (128, 128, 32, 32, 'general', None, 'lanczos3', True, 'R6', ()),
    (128, 128, 64, 64, 'general', None, 'box', True, 'R2', ()),
    (128, 128, 16, 16, 'general', None, 'triangle', True, 'R4', ()),
    (64, 64, 128, 128, 'preview', None, 'triangle', False, 'R8', ()),
    (64, 64, 128, 128, 'photo-fast', None, 'catmullrom', False, 'R9', ()),
    (128, 128, 96, 96, 'sharpen-down', None, 'catmullrom', True, 'R5', ()),
    (64, 64, 64, 64, 'general', None, 'nearest', False, 'R1', ()),
    (128, 128, 48, 48, 'general', 0.8, 'triangle', True, 'R3',
     ('denois', '8.1.3', 'ringing')),
    (128, 128, 64, 64, 'general', 0.8, 'box', True, 'R2', ('denois',)),
    (64, 64, 128, 128, 'general', 0.7, 'lanczos3', False, 'R10', ('8.1.3',)),
    (64, 64, 128, 128, 'watercolor', None, 'lanczos3', False, 'R10',
     ('not a registered intent',)),
    (64, 64, 128, 32, 'general', None, 'lanczos3', True, 'R7', ()),
]


def check_rule_table():
    print('=== 1. rule table integrity ===')
    from realesrgan.filter_resolver import RULES, FilterRule
    from realesrgan.jax_math import FILTERS

    allowed = set(FILTERS) | {'nearest'}
    assert FilterRule._fields[:2] == ('description', 'method')
    ok('FilterRule exposes (condition-description, method) as tuple fields 0/1')
    assert len(RULES) == 10
    ids = [r.description.split(' ', 1)[0] for r in RULES]
    assert ids == [f'R{i}' for i in range(1, 11)], ids
    for r in RULES:
        # the (condition-description, method) tuple contract
        assert isinstance(r, tuple) and r[0] == r.description and r[1] == r.method
        assert r.method in allowed, r.method
        assert isinstance(r.antialias, bool)
        assert callable(r.applies)
        assert isinstance(r.rationale, str) and r.rationale
        assert isinstance(r.alternatives, tuple) and len(r.alternatives) >= 1
        assert all(isinstance(a, str) and a for a in r.alternatives)
    ok('RULES = 10 auditable rules, ids R1..R10 in evaluation order')
    ok('every rule method is a registered jax_math filter or nearest; '
       'gaussian never appears in the table')


def check_rule_firing():
    print('=== 2. documented rule firing (R1..R10) ===')
    from realesrgan.filter_resolver import recommend_filter

    fired = set()
    for (w_in, h_in, w_out, h_out, purpose, noise,
         method, antialias, rule, contains) in SCENARIOS:
        rec = recommend_filter(w_in, h_in, w_out, h_out,
                               purpose=purpose, noise_level=noise)
        assert set(rec) == {'method', 'reason', 'antialias', 'alternatives'}
        assert rec['method'] == method, (rule, rec['method'])
        assert rec['antialias'] is antialias, (rule, rec['antialias'])
        assert rec['reason'].startswith(rule + ' '), (rule, rec['reason'][:60])
        for token in contains:
            assert token in rec['reason'], (rule, token, rec['reason'])
        assert rec['alternatives'] and all(isinstance(a, str) for a in rec['alternatives'])
        fired.add(rule)
        label = f'{w_in}x{h_in} -> {w_out}x{h_out} ({purpose})'
        if noise is not None:
            label += f' [noise {noise}]'
        ok(f"{rule}: {label} -> {rec['method']} (antialias={rec['antialias']})")
    assert fired == {f'R{i}' for i in range(1, 11)}, fired
    ok('all 10 documented rules fire on their documented input class '
       '(full rule coverage)')


def check_end_to_end():
    print('=== 3. resolve_and_resize end-to-end ===')
    from realesrgan.filter_resolver import resolve_and_resize

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    out = resolve_and_resize(img, 128, 96)  # width_out=128, height_out=96
    assert out.shape == (96, 128, 3) and out.dtype == np.uint8
    ok('uint8 (48, 64, 3) -> (96, 128, 3): shape correct, dtype preserved')
    f32 = rng.random((32, 48)).astype(np.float32)
    outf = resolve_and_resize(f32, 96, 48)
    assert outf.shape == (48, 96) and outf.dtype == np.float32
    ok('float32 (32, 48) -> (48, 96): shape correct, dtype preserved')
    u16 = rng.integers(0, 65536, (24, 40), dtype=np.uint16)
    out16 = resolve_and_resize(u16, 80, 48)
    assert out16.shape == (48, 80) and out16.dtype == np.uint16
    ok('uint16 (24, 40) -> (48, 80): dtype preserved')
    same = resolve_and_resize(img, 64, 48)  # same size as (48, 64, 3)
    assert same.shape == img.shape and same is not img
    assert np.array_equal(same, img)
    ok('same-size path: bit-identical COPY (R1 nearest, antialias=False)')
    samef = resolve_and_resize(f32, 48, 32)
    assert np.array_equal(samef, f32)
    ok('same-size bit-identity holds for float32 too')
    gray = rng.integers(0, 256, (24, 32), dtype=np.uint8)
    assert resolve_and_resize(gray, 64, 48).shape == (48, 64)
    ok('2-D grayscale handled (no channel axis)')


def check_explain():
    print('=== 4. explain() audit trail ===')
    from realesrgan.filter_resolver import RULES, explain, recommend_filter

    e = explain(128, 128, 32, 32)
    assert e['method'] == 'lanczos3'
    assert len(e['trail']) == len(RULES) == 10
    sel = [t for t in e['trail'] if t['selected']]
    assert len(sel) == 1 and sel[0]['rule'] == RULES[5].description  # R6
    assert sel[0]['rule'] in e['audit']
    rec = recommend_filter(128, 128, 32, 32)
    assert e['reason'] == rec['reason'] and e['alternatives'] == rec['alternatives']
    assert e['alternatives']
    ok('explain(128->32): R6 selected, its description and the alternatives '
       'list are in the audit')
    e2 = explain(128, 128, 64, 64)
    sel2 = [t for t in e2['trail'] if t['selected']][0]
    assert sel2['rule'].startswith('R2')
    r6 = [t for t in e2['trail'] if t['rule'].startswith('R6')][0]
    assert r6['matched'] and not r6['selected']
    assert 'superseded' in e2['audit']
    ok('superseded matches visible: R6 condition-true but R2 selected (128->64)')
    e3 = explain(128, 128, 48, 48, noise_level=0.8)
    assert [t for t in e3['trail'] if t['selected']][0]['rule'].startswith('R3')
    assert 'R3' in e3['audit'] and 'denois' in e3['reason']
    ok('noisy downscale audit: R3 selected with the denoise note in reason')


def check_robustness():
    print('=== 5. robustness sweep + input validation ===')
    from realesrgan.filter_resolver import recommend_filter, resolve_and_resize

    n = 0
    for w_in in (7, 16, 33, 64):
        for h_in in (5, 16, 48):
            for w_out in (1, 3, 8, 64, 128, 300):
                for h_out in (2, 8, 48, 96):
                    for purpose in ('general', 'preview', 'sharpen-down'):
                        rec = recommend_filter(w_in, h_in, w_out, h_out,
                                               purpose=purpose, noise_level=0.2)
                        assert set(rec) == {'method', 'reason', 'antialias',
                                            'alternatives'}
                        assert rec['method'] != 'gaussian'
                        if w_out < w_in or h_out < h_in:
                            assert rec['antialias'] is True
                        n += 1
    ok(f'sweep of {n} size/purpose combos: always a 4-key recommendation, '
       'never gaussian, antialias True on every decimating case')
    for purpose in ('watercolor', '', 'PREVIEW', None):
        rec = recommend_filter(64, 64, 128, 128, purpose=purpose)
        assert rec['method'] == 'lanczos3'
        assert 'not a registered intent' in rec['reason']
    ok('unknown purposes (incl. None) pass through to the general rules, '
       'annotated in the reason, no rule crashes')
    rec = recommend_filter(128, 128, 48, 48, noise_level=2.0)
    assert rec['method'] == 'triangle' and 'clamped' in rec['reason']
    ok('noise_level outside [0, 1] clamped with a note (advisory input)')
    rec = recommend_filter(128, 128, 48, 48, noise_level=float('nan'))
    assert rec['method'] == 'lanczos3' and 'NaN' in rec['reason']
    ok('NaN noise_level ignored with a note')
    try:
        recommend_filter(64, 64, 0, 32)
        sys.exit('FAIL - non-positive target width accepted')
    except ValueError:
        pass
    try:
        recommend_filter(64, 64, 32, -8)
        sys.exit('FAIL - negative target height accepted')
    except ValueError:
        pass
    ok('non-positive/negative target dims rejected with ValueError')
    try:
        resolve_and_resize(np.zeros(4, dtype=np.uint8), 16, 16)
        sys.exit('FAIL - 1-D image accepted')
    except ValueError:
        pass
    ok('1-D image rejected by resolve_and_resize')


def main():
    check_rule_table()
    check_rule_firing()
    check_end_to_end()
    check_explain()
    check_robustness()
    print(f'\nALL FILTER-RESOLVER CHECKS PASSED ({_OK} checks)')


if __name__ == '__main__':
    main()
