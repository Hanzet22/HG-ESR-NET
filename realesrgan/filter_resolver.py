"""
Section 8.1.4 processing resolver - rule-based kernel selection over the
realesrgan.jax_math FILTERS registry.

ROADMAP 8.1.4 asks for "a processing resolver that can select or combine
methods based on scale direction, image characteristics, requested quality,
and available hardware". This module is the rule-based SELECT layer, and it
states its own limits up front:

  - The rules below are a documented POLICY, not a learned model. Every
    recommendation names the rule that fired (R1..R10), carries its
    rationale in the returned 'reason' string, and ``explain()`` dumps the
    full audit trail (all rules evaluated, matched/not, which one was
    selected). A user can audit WHY without reading the code.
  - User-selected filters (8.1.4) stay available by calling
    ``realesrgan.jax_math.resize`` directly with any registered FILTERS key
    (or 'nearest'); this resolver is the automatic-selection layer on top of
    that registry, not a replacement for it.
  - ONE filter per call. 8.1.4's "prefer continuous masks or weighted
    blending when combining local methods to avoid visible seams from hard
    per-pixel switching" applies to per-pixel / per-region switching; that
    combining layer is future work and is deliberately NOT claimed here.
  - ``noise_level`` (optional, advisory, clamped to [0, 1]) is the only
    image characteristic consulted. Measured characteristics (edge/texture
    statistics from the 8.1.2 gradient operators) are future work.
  - Hardware awareness is future work: ``backend`` is passed through to
    realesrgan.jax_math.resize unchanged.

Rule base (evaluation order, FIRST match wins; each rule also repeats its
condition and rationale inside its own 'reason' string so the recommendation
is self-auditing):

  R1  same-size passthrough                    -> nearest,    antialias=False
  R2  integer-box downscale, max factor <= 3x  -> box,        antialias=True
  R3  noisy downscale (noise_level >= 0.5)     -> triangle,   antialias=True
  R4  aggressive decimation (factor > 4x)      -> triangle,   antialias=True
  R5  purpose='sharpen-down' (pure downscale)  -> catmullrom, antialias=True
  R6  downscale general (both axes shrink)     -> lanczos3,   antialias=True
  R7  mixed-direction resize                   -> lanczos3,   antialias=True
  R8  purpose='preview' (pure upscale)         -> triangle,   antialias=False
  R9  purpose='photo-fast' (pure upscale)      -> catmullrom, antialias=False
  R10 upscale general (both axes grow)         -> lanczos3,   antialias=False

Threshold notes (written policy choices, documented so they can be argued
with and changed deliberately rather than discovered by accident):

  - box is capped at 3x: an exact per-axis integer average is cheapest and
    exact, but from 4x up the antialiased lanczos3 window retains more
    detail for a modest cost.
  - 'aggressive' starts ABOVE 4x: exactly 4x (e.g. 128 -> 32) stays with
    R6/lanczos3 (common and well-behaved on the integer grid); beyond 4x a
    windowed sinc's negative lobes start ringing on hard edges and the
    non-negative triangle kernel is preferred.
  - antialias=True is MANDATORY whenever an axis actually decimates
    (sections 8.1.1/8.1.5); on upscale the widening never engages in
    realesrgan.jax_math.resize and the documented value False is reported.
  - gaussian is NEVER recommended, for any direction: it is a blurring
    prefilter (section 8.1.3), not a reconstruction kernel.
  - noise_level >= 0.5 on a decimating axis prefers the ringing-free
    kernels (triangle, or box when R2 already fired - an exact average
    already suppresses noise); on upscale it only appends a note:
    denoising belongs to a model/pre-filter stage (8.1.3), not the resize.
  - unregistered purpose values fall through to the 'general' rules
    (documented passthrough, noted in the reason, never an error); purpose
    matching is exact, and purpose preferences are honored only for the
    pure direction they name.
"""

import collections
import math
import numpy as np

from realesrgan.jax_math import resize

_KNOWN_PURPOSES = ('general', 'preview', 'photo-fast', 'sharpen-down')

# One rule of the selection policy. RULES[i][0] is the condition description
# and RULES[i][1] the method - the (condition-description, method) tuple
# contract tests assert on - with the execution fields carried alongside so
# description and method can never drift apart from the live predicate.
FilterRule = collections.namedtuple(
    'FilterRule',
    [
        'description',  # condition text; starts with the rule id 'Rn ...'
        'method',  # recommended filter: a jax_math FILTERS key or 'nearest'
        'antialias',  # antialias value to hand to realesrgan.jax_math.resize
        'applies',  # predicate: ctx dict (built by _analyze) -> bool
        'rationale',  # why THIS method for THIS condition (the honest why)
        'alternatives',  # tuple of alternative strings, shown for audit
    ])


def _rule_id(rule):
    """'R6 downscale ...' -> 'R6' (the id is the description's first token)."""
    return rule.description.split(' ', 1)[0]


# --- the rule table itself (section 8.1.4; first match wins) ----------------

RULES = [
    FilterRule(
        'R1 same-size passthrough: out size == in size on both axes -> nearest', 'nearest', False,
        lambda c: c['same_size'], 'a same-size call with ANY interpolating filter is also an exact '
        'identity (the kernels reproduce their sample points), but nearest is '
        'the honest zero-cost answer: a one-hot gather with no kernel '
        'arithmetic; realesrgan.jax_math.resize at equal size with nearest is '
        'bit-identical to the input', ('any interpolating filter (e.g. lanczos3) is also an exact identity '
                                       'at same size, at nonzero cost', )),
    FilterRule(
        'R2 integer-box downscale: pure downscale with per-axis integer '
        'factors and max factor <= 3x -> box', 'box', True,
        lambda c: c['pure_down'] and c['integer_axes'] and c['max_decimation'] <= 3.0,
        'with an integer factor per axis, box + antialias is an EXACT per-axis '
        'area average (verified in test_jax_math.py) and the cheapest filter; '
        'policy caps box at 3x - from 4x up the antialiased lanczos3 window '
        'retains more detail for a modest cost (a written policy choice, not '
        'a law of nature)', (
            'triangle (softer, still ringing-free)',
            'lanczos3 (more retained detail, negligible ringing with antialias)',
        )),
    FilterRule(
        'R3 noisy downscale: any decimating axis with noise_level >= 0.5 -> triangle', 'triangle', True,
        lambda c: c['decimating'] and c['noise'] is not None and c['noise'] >= 0.5,
        'the advisory noise_level heuristic: windowed-sinc and cubic negative '
        'lobes amplify noise into visible ringing on the way down (ringing '
        'amplifies noise); triangle is non-negative with 1-px support so it '
        'averages noise instead of ringing it up; the actual denoising '
        'belongs to a model/pre-filter stage (section 8.1.3), not the resize', (
            'box (exact average, cheapest, when the per-axis factors are small integers)',
            'mitchell (smoothing-cubic compromise between detail and noise)',
        )),
    FilterRule(
        'R4 aggressive decimation: any decimating axis beyond 4x (factor > 4) -> triangle', 'triangle', True,
        lambda c: c['decimating'] and c['max_decimation'] > 4.0,
        'deep decimation squeezes a windowed sinc until its negative lobes '
        'ring on hard edges (fences, text, grids); triangle cannot overshoot; '
        'policy boundary: exactly 4x stays with R6/lanczos3 (common and '
        'well-behaved on the integer grid), beyond 4x ringing risk dominates '
        '(written policy choice)', (
            'box (exact average only for integer factors)',
            'lanczos3 (more detail, accepts the ringing risk)',
        )),
    FilterRule(
        "R5 sharpen-down: pure downscale with purpose='sharpen-down' -> catmullrom", 'catmullrom', True,
        lambda c: c['pure_down'] and c['purpose'] == 'sharpen-down',
        'the requested-quality compromise for crisp downscales: an '
        'interpolating support-2 cubic keeps edge contrast while ringing less '
        'than lanczos3 under antialias widening; fires only when no earlier '
        'rule matched (integer <=3x stays box, noisy goes triangle, >4x goes '
        'triangle) - requested quality ranks below the geometric constraints, '
        'by policy', (
            'lanczos3 (sharper still, needs more ringing headroom)',
            'mitchell (smoother, hides aliasing)',
        )),
    FilterRule(
        'R6 downscale general: pure downscale (both axes shrink) -> lanczos3', 'lanczos3', True,
        lambda c: c['pure_down'], 'default-quality downscale: windowed sinc (a=3) with the MANDATORY '
        'antialias widening (sections 8.1.1/8.1.5) retains the most detail '
        'among the registered filters at moderate factors; PIL parity '
        '(LANCZOS) verified in test_jax_math.py', (
            'catmullrom (support-2 cubic, cheaper, slightly less ringing headroom)',
            'triangle (fastest, softest)',
        )),
    FilterRule(
        'R7 mixed-direction resize: the axes do not move in the same direction '
        '(one up + one down, or one axis changes while the other holds) -> lanczos3', 'lanczos3', True,
        lambda c: not (c['same_size'] or c['pure_up'] or c['pure_down']),
        'a decimating axis governs aliasing risk, so antialias=True is set '
        '(mandatory when an axis decimates; harmless widening-free default '
        'when none does) and the downscale-safe lanczos3 is applied to BOTH '
        'axes; this resolver selects ONE filter per call by design - '
        'per-axis selection and 8.1.4 mask-guided blending are future work',
        ('triangle (when speed matters and the decimating factor is deep)', )),
    FilterRule(
        "R8 upscale preview: pure upscale with purpose='preview' -> triangle", 'triangle', False,
        lambda c: c['pure_up'] and c['purpose'] == 'preview',
        'previews only need speed: bilinear (support 1) is the cheapest '
        'smooth reconstruction; rerun with purpose=general for final output', (
            'nearest (fastest possible, blocky)',
            'catmullrom (crisper preview at support-2 cost)',
        )),
    FilterRule(
        "R9 upscale photo-fast: pure upscale with purpose='photo-fast' -> catmullrom", 'catmullrom', False,
        lambda c: c['pure_up'] and c['purpose'] == 'photo-fast',
        'photo-fast trades a little quality for cost: catmullrom is an '
        'interpolating support-2 cubic (a 2-support window is cheaper than '
        "lanczos3's support-3 sinc) and stays ringing-mild on natural images", (
            'lanczos3 (sharper, support-3 sinc cost)',
            'triangle (softest, fastest)',
        )),
    FilterRule(
        'R10 upscale general: pure upscale (both axes grow) -> lanczos3', 'lanczos3', False, lambda c: c['pure_up'],
        'default-quality upscale: windowed sinc (a=3) reconstructs the '
        'smoothest high-frequency content; antialias=False is the documented '
        'value (antialias widening only engages on decimation); gaussian is '
        'NEVER recommended for upscale or anywhere in this resolver - it is '
        'a blurring prefilter (section 8.1.3), not a reconstruction kernel', (
            'catmullrom (support-2 cubic, cheaper)',
            'lanczos2 (support-2 sinc)',
            'triangle (fastest, softest)',
        )),
]

# --- context analysis (one dict consumed by every predicate) ----------------


def _analyze(width_in, height_in, width_out, height_out, purpose, noise_level):
    """Build the shared context dict: directions, factors, advisory notes.

    Validation of the advisory inputs lives here so no rule ever sees a
    malformed noise_level or an unregistered purpose unannotated.
    """
    for name, value in (('width_in', width_in), ('height_in', height_in), ('width_out', width_out), ('height_out',
                                                                                                     height_out)):
        if value <= 0:
            raise ValueError(f'{name} must be positive, got {value!r}')
    notes = []
    noise = None
    if noise_level is not None:
        noise = float(noise_level)
        if math.isnan(noise):
            notes.append('noise_level is NaN - advisory input ignored')
            noise = None
        else:
            clamped = min(1.0, max(0.0, noise))
            if clamped != noise:
                notes.append(f'noise_level {noise:g} outside [0, 1] - '
                             f'clamped to {clamped:g} (advisory input)')
            noise = clamped
    if purpose not in _KNOWN_PURPOSES:
        notes.append(f'purpose {purpose!r} is not a registered intent '
                     f"(registered: {', '.join(_KNOWN_PURPOSES)}) - "
                     f"the 'general' rules apply (documented passthrough)")
    dir_w = 'up' if width_out > width_in else ('down' if width_out < width_in else 'same')
    dir_h = 'up' if height_out > height_in else ('down' if height_out < height_in else 'same')
    pure_up = dir_w == 'up' and dir_h == 'up'
    pure_down = dir_w == 'down' and dir_h == 'down'
    same_size = dir_w == 'same' and dir_h == 'same'
    factor_w = width_in / width_out if dir_w == 'down' else None
    factor_h = height_in / height_out if dir_h == 'down' else None
    decimating = factor_w is not None or factor_h is not None
    max_decimation = max(f for f in (factor_w, factor_h) if f is not None) if decimating else None
    integer_axes = (pure_down and width_in % width_out == 0 and height_in % height_out == 0)
    parts = [f'{width_in}x{height_in} -> {width_out}x{height_out} px', f"purpose '{purpose}'"]
    if noise is not None:
        parts.append(f'noise_level {noise:.2f}')
    for axis, d, f in (('width', dir_w, factor_w), ('height', dir_h, factor_h)):
        parts.append(f'{axis} axis {d}' + (f' (decimation {f:.2f}x)' if f is not None else ''))
    return {
        'purpose': purpose,
        'noise': noise,
        'input_notes': notes,
        'dir_w': dir_w,
        'dir_h': dir_h,
        'pure_up': pure_up,
        'pure_down': pure_down,
        'same_size': same_size,
        'decimating': decimating,
        'max_decimation': max_decimation,
        'integer_axes': integer_axes,
        'desc': '; '.join(parts),
    }


def _rule_notes(rule, ctx):
    """Dynamic advisory notes appended to the matched rule's reason."""
    notes = list(ctx['input_notes'])
    noise = ctx['noise']
    rid = _rule_id(rule)
    if rid == 'R2' and noise is not None and noise >= 0.5:
        notes.append('noise_level >= 0.5: box stays recommended - the exact '
                     'per-axis average already suppresses noise and box has '
                     'no ringing lobes; dedicated denoising belongs to a '
                     'model/pre-filter stage (section 8.1.3), not the resize')
    if rid == 'R1' and noise is not None:
        notes.append('noise_level given but the size is unchanged - a resize '
                     'cannot denoise; see section 8.1.3 for pre-filter stages')
    if rid in ('R8', 'R9', 'R10') and noise is not None:
        notes.append(f'noise_level {noise:.2f} noted on upscale: a resize '
                     'cannot remove noise; denoising belongs to a model/'
                     'pre-filter stage (section 8.1.3), not the resize')
    return notes


def _compose_reason(rule, ctx):
    reason = (f"{rule.description} | why: {rule.rationale} "
              f"| context: {ctx['desc']}")
    notes = _rule_notes(rule, ctx)
    if notes:
        reason += ' | notes: ' + '; '.join(notes)
    return reason


def _select(ctx):
    for rule in RULES:
        if rule.applies(ctx):
            return rule
    raise RuntimeError('RULES did not cover a size relation - resolver bug '
                       '(R6/R7/R10 are catch-alls)')


# --- public API --------------------------------------------------------------


def recommend_filter(width_in, height_in, width_out, height_out, purpose='general', noise_level=None):
    """Recommend one reconstruction filter for a single resize (8.1.4).

    Args:
        width_in, height_in: input size in pixels.
        width_out, height_out: target size in pixels.
        purpose: 'general' | 'preview' | 'photo-fast' | 'sharpen-down'.
            Unknown values fall through to the 'general' rules and say so in
            the reason (documented passthrough, never an error).
        noise_level: optional ADVISORY float in [0, 1]. >= 0.5 on a
            decimating axis prefers the ringing-free kernels (R3); on
            upscale it only appends a note - denoising belongs to a
            model/pre-filter stage (8.1.3), not the resize.

    Returns:
        {'method': str, 'reason': str, 'antialias': bool,
         'alternatives': list} - method/antialias are ready to pass to
        realesrgan.jax_math.resize; 'reason' names the fired rule (R1..R10),
        its rationale and the measured context so the choice is auditable;
        'alternatives' lists the next-best documented choices.

    Raises:
        ValueError: any dimension is not positive.

    Honest scope: this is a documented POLICY (see the module docstring for
    the full table and every threshold), not a learned model; it selects
    exactly ONE filter per call - no per-pixel switching, no blending.
    """
    ctx = _analyze(width_in, height_in, width_out, height_out, purpose, noise_level)
    rule = _select(ctx)
    return {
        'method': rule.method,
        'reason': _compose_reason(rule, ctx),
        'antialias': rule.antialias,
        'alternatives': list(rule.alternatives)
    }


def resolve_and_resize(img, width_out, height_out, purpose='general', noise_level=None, backend='numpy'):
    """recommend_filter + realesrgan.jax_math.resize in one call (8.1.4).

    Args:
        img: (H, W) or (H, W, C) ndarray, any numeric dtype (dtype is
            preserved by realesrgan.jax_math.resize).
        width_out, height_out: target size in pixels.
        purpose, noise_level: forwarded to recommend_filter (see there).
        backend: 'numpy' (reference implementation) or 'jax' - passed
            through to realesrgan.jax_math.resize; the 'jax' backend raises
            for methods without a numerically verified mapping, by design
            (see JAX_METHOD_MAP - e.g. the recommended lanczos3/catmullrom
            have none in jax 0.12).

    Returns:
        A new ndarray of (height_out, width_out) with the input's dtype.
    """
    arr = np.asarray(img)
    if arr.ndim not in (2, 3):
        raise ValueError(f'expected a 2-D or 3-D image, got shape {arr.shape}')
    rec = recommend_filter(arr.shape[1], arr.shape[0], width_out, height_out, purpose=purpose, noise_level=noise_level)
    return resize(arr, (height_out, width_out), method=rec['method'], antialias=rec['antialias'], backend=backend)


def explain(width_in, height_in, width_out, height_out, purpose='general', noise_level=None):
    """Full audit trail behind recommend_filter's 'reason' string (8.1.4).

    Returns a dict with the same method/antialias/reason/alternatives as
    recommend_filter plus:

        trail: one entry per rule IN EVALUATION ORDER -
            {'rule': condition description, 'matched': the rule's condition
             is true, 'selected': this rule won (first match wins)}. Later
             rules can be matched-but-superseded; exactly one is selected.
        audit: multiline human-readable dump - context line, per-rule
            matched/selected marks, the selected rule's rationale, advisory
            notes and its alternatives.
    """
    ctx = _analyze(width_in, height_in, width_out, height_out, purpose, noise_level)
    rule = _select(ctx)
    trail = []
    for candidate in RULES:
        matched = bool(candidate.applies(ctx))
        trail.append({'rule': candidate.description, 'matched': matched, 'selected': matched and candidate is rule})
    lines = [f"context: {ctx['desc']}"]
    for entry in trail:
        if entry['selected']:
            mark = '[x] SELECTED'
        elif entry['matched']:
            mark = '[~] matched (superseded by an earlier rule - first match wins)'
        else:
            mark = '[ ] not matched'
        lines.append(mark + ' ' + entry['rule'])
    lines.append('why: ' + rule.rationale)
    notes = _rule_notes(rule, ctx)
    lines.append('notes: ' + ('; '.join(notes) if notes else 'none'))
    lines.append('alternatives:')
    lines += ['  - ' + a for a in rule.alternatives]
    return {
        'method': rule.method,
        'antialias': rule.antialias,
        'reason': _compose_reason(rule, ctx),
        'alternatives': list(rule.alternatives),
        'trail': trail,
        'audit': '\n'.join(lines)
    }
