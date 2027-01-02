"""
Checks for the V5 space-time reconstruction (STRE) contract and its honest
deterministic baseline (realesrgan/video_stre.py).

  1. STRERequest           - field validation: whole-number scales, overlap
                             < window_size, policy vocabularies, source pair
                             structure, uniform source shape/dtype
  2. ChainedSTREBaseline   - the contract surface (name/is_joint/paradigm/
                             window_size/supports_arbitrary_timestamps) and
                             the 12-frame 64x48 end-to-end run: temporal_scale
                             2 + a 2x SR callable -> exactly (N-1)*T+1 = 23
                             frames, all W*2 x H*2 (128x96), strictly
                             increasing interpolated pts, endpoints and a
                             midpoint bit-exact vs the composed VFI+SR math,
                             validate_stre_output all-green, bit-identical
                             rerun (determinism), scene cut replicated not
                             blended, and the honest contract errors
                             (output_scale != spatial_scale, a bad enhancer)
  3. timestamp_policy      - 'source': interpolated pts, None propagates
                             (and the validator flags missing timestamps);
                             'monotonic': a uniform grid synthesized at
                             output_fps when the source side cannot provide
                             a strictly increasing sequence
  4. validate_stre_output  - a wrong-shaped / wrong-count engine output is
                             flagged (frame_geometry, frame_count), NaN,
                             all-zero, None frames and missing timestamps
                             each fail their check with an actionable detail
  5. section 15.12 rule 7  - audit_joint_claim: the chained baseline's own
                             docstring stays clean despite mentioning 'joint'
                             (disclaimers are negated), a chain that CLAIMS
                             joint in its docstring is flagged, a chain that
                             pins is_joint = True is flagged structurally,
                             and an honest non-chained is_joint = True class
                             passes; the ABC refuses to instantiate a
                             subclass that skips contract members
  6. docstring citations   - the module docstring names the section 15.6.2
                             candidates (STARnet, VideoINR, MoTIF, BF-STVSR,
                             V3/Video Fourier Fields, GS-STVSR) as future
                             engines behind the same interface and carries
                             the honest no-real-STVSR-model statement

Usage
-----
    python test_video_stre.py
"""

import sys

import cv2
import numpy as np

W, H, FPS, N_SRC = 64, 48, 24, 12
BG, SQ, SQ_SIZE = 40, 200, 8
SQUARE_Y = 20


def _moving_square_clip(n, w=W, h=H):
    """n frames, one square advancing +2 px per frame (no scene cuts)."""
    frames = []
    for k in range(n):
        frame = np.full((h, w, 3), BG, dtype=np.uint8)
        x = 8 + 2 * k
        frame[SQUARE_Y:SQUARE_Y + SQ_SIZE, x:x + SQ_SIZE] = SQ
        frames.append(frame)
    return frames


def _sr2x(frame):
    """The '2x SR callable': deterministic cubic resize, fresh allocation."""
    return cv2.resize(frame, (frame.shape[1] * 2, frame.shape[0] * 2),
                      interpolation=cv2.INTER_CUBIC)


def _identity(frame):
    return frame.copy()


def _expect_value_error(callable_, what):
    try:
        callable_()
    except ValueError as e:
        print(f'  OK   {what} -> ValueError: {str(e)[:80]}')
    else:
        sys.exit(f'FAIL - {what} did not raise ValueError')


def check_request():
    print('=== 1. STRERequest: defaults, coercion, validation errors ===')
    from realesrgan.video_stre import STRERequest

    frames = _moving_square_clip(4)
    req = STRERequest(source_frames=[(f, k / FPS) for k, f in enumerate(frames)],
                      output_fps=FPS * 2, output_scale=2, spatial_scale=2,
                      temporal_scale=2)
    assert req.window_size == 2 and req.overlap == 0, 'unexpected defaults'
    assert req.boundary_policy == 'replicate', 'unexpected boundary default'
    assert req.timestamp_policy == 'monotonic', 'unexpected ts default'
    assert req.output_scale == 2 and req.spatial_scale == req.temporal_scale == 2
    print('  OK   defaults: window_size=2, overlap=0, replicate, monotonic; '
          'integral floats accepted')

    req = STRERequest(source_frames=[(f, None) for f in frames], temporal_scale=2.0)
    assert req.temporal_scale == 2, 'temporal_scale=2.0 must coerce to 2'
    print('  OK   temporal_scale=2.0 coerced to the whole number 2')

    _expect_value_error(lambda: STRERequest(source_frames=[(frames[0], 0.0)],
                                            temporal_scale=1.5),
                        'temporal_scale=1.5')
    _expect_value_error(lambda: STRERequest(source_frames=[(frames[0], 0.0)],
                                            temporal_scale=0),
                        'temporal_scale=0')
    _expect_value_error(lambda: STRERequest(source_frames=[(frames[0], 0.0)],
                                            spatial_scale='2'),
                        "spatial_scale='2'")
    _expect_value_error(lambda: STRERequest(source_frames=[(frames[0], 0.0)],
                                            output_scale=0),
                        'output_scale=0')
    _expect_value_error(lambda: STRERequest(source_frames=[(frames[0], 0.0)],
                                            window_size=1, overlap=1),
                        'overlap=1 >= window_size=1')
    _expect_value_error(lambda: STRERequest(source_frames=[(frames[0], 0.0)],
                                            boundary_policy='mirror'),
                        "boundary_policy='mirror'")
    _expect_value_error(lambda: STRERequest(source_frames=[(frames[0], 0.0)],
                                            timestamp_policy='source-monotonic'),
                        "timestamp_policy='source-monotonic'")
    _expect_value_error(lambda: STRERequest(source_frames=[(frames[0], 0.0)],
                                            output_fps=-4.0),
                        'output_fps=-4.0')
    _expect_value_error(lambda: STRERequest(source_frames=[]), 'empty source_frames')
    _expect_value_error(lambda: STRERequest(source_frames=[(frames[0], 0.0, 7)]),
                        'a 3-tuple source pair')
    _expect_value_error(lambda: STRERequest(source_frames=[('frame', 0.0)]),
                        'a non-ndarray source frame')
    _expect_value_error(lambda: STRERequest(source_frames=[(frames[0], 'pts')]),
                        'a non-numeric pts')
    _expect_value_error(
        lambda: STRERequest(source_frames=[(frames[0], 0.0),
                                           (np.zeros((9, 9, 3), np.uint8), 0.1)]),
        'mismatched source shapes')


def check_baseline_end_to_end():
    print('=== 2. ChainedSTREBaseline: contract surface + 12-frame 64x48 run ===')
    from realesrgan.video_stre import (STRERequest, STREngine,
                                       ChainedSTREBaseline,
                                       expected_frame_count, validate_stre_output)
    from realesrgan.video_vfi import LinearBlendVFI

    engine = ChainedSTREBaseline(enhancer=_sr2x)
    assert isinstance(engine, STREngine), 'not an STREngine'
    assert engine.name == 'chained-vfi-sr', f'unexpected name {engine.name!r}'
    assert engine.is_joint is False, 'a chain must declare is_joint False'
    assert engine.paradigm == 'pipeline', f'unexpected paradigm {engine.paradigm!r}'
    assert engine.window_size == 2, f'unexpected window_size {engine.window_size}'
    assert engine.supports_arbitrary_timestamps is False, \
        'the fixed-grid chain must declare supports_arbitrary_timestamps False'
    print('  OK   contract surface: name, is_joint=False, paradigm=pipeline, '
          'window_size=2, supports_arbitrary_timestamps=False')

    frames = _moving_square_clip(N_SRC)
    pairs = [(f, k / FPS) for k, f in enumerate(frames)]
    request = STRERequest(source_frames=pairs, output_fps=FPS * 2,
                          output_scale=2, spatial_scale=2, temporal_scale=2,
                          timestamp_policy='source')
    out = engine.reconstruct(request)

    expected = expected_frame_count(N_SRC, 2)
    assert expected == (N_SRC - 1) * 2 + 1 == 23, f'formula: {expected}'
    assert len(out) == 23, f'expected (N-1)*T+1 = 23 frames, got {len(out)}'
    print(f'  OK   {N_SRC} sources x temporal_scale 2 -> {len(out)} frames '
          f'((N-1)*T+1 = {N_SRC} sources + {N_SRC - 1} midpoints; spatial '
          'scale never multiplies count)')

    assert all(isinstance(o[0], np.ndarray) and o[0].shape == (H * 2, W * 2, 3)
               and o[0].dtype == np.uint8 for o in out), \
        'every frame must be 128x96 (H*2 x W*2) uint8 BGR'
    assert all(not np.isnan(o[0]).any() for o in out), 'NaN frame'
    assert all(o[0].any() for o in out), 'degenerate (all-zero) frame'
    print('  OK   all 23 frames are fresh 128x96 uint8 arrays, no NaN, no '
          'all-zero (degenerate) content')

    pts = [o[1] for o in out]
    assert all(p is not None for p in pts), 'pts must be present'
    assert all(pts[i + 1] > pts[i] for i in range(len(pts) - 1)), \
        'pts not strictly increasing'
    assert abs(pts[0] - 0.0) < 1e-12 and abs(pts[-1] - (N_SRC - 1) / FPS) < 1e-9, \
        f'endpoint pts: {pts[0]}, {pts[-1]}'
    deltas = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
    assert all(abs(d - 1.0 / (FPS * 2)) < 1e-12 for d in deltas), \
        f'uniform 1/{FPS * 2} s steps expected, got {deltas[:3]}...'
    print(f'  OK   pts strictly increasing from 0 to {(N_SRC - 1) / FPS:.4f} s '
          f'in uniform 1/{FPS * 2} s steps (the frame RATE doubles)')

    # endpoints: VFI returns the exact source at t=0/1, then the SR stage runs
    assert np.array_equal(out[0][0], _sr2x(frames[0])), 'first output frame'
    assert np.array_equal(out[-1][0], _sr2x(frames[-1])), 'last output frame'
    # midpoint: exactly the composed VFI-then-SR math (the chain's declared order)
    vfi_mid = LinearBlendVFI().interpolate(frames[0], frames[1], 0.5)
    assert np.array_equal(out[1][0], _sr2x(vfi_mid)), \
        'midpoint must be SR(VFI-blend) bit-exact'
    print('  OK   endpoints = SR(source) bit-exact; midpoint = SR(LinearBlend '
          't=0.5) bit-exact (the declared VFI-first, SR-second order)')

    verdict = validate_stre_output(request, out)
    assert verdict['passed'] is True, f'validator: {verdict["detail"]}'
    assert verdict['severity'] == 'info', f'severity {verdict["severity"]!r}'
    assert verdict['metrics']['frames_expected'] == verdict['metrics']['frames_got'] == 23
    assert verdict['metrics']['got_shape'] == [H * 2, W * 2, 3]
    assert all(c['passed'] for c in verdict['checks'])
    print(f'  OK   validate_stre_output: all {len(verdict["checks"])} checks '
          'passed (frame_count / frame_geometry / frame_content / timestamps)')

    out2 = engine.reconstruct(request)
    assert len(out2) == len(out)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(out, out2)), \
        'frames must be bit-identical across runs'
    assert all(a[1] == b[1] for a, b in zip(out, out2)), 'pts must repeat exactly'
    print('  OK   determinism: a second reconstruct() is bit-identical '
          '(frames and pts)')

    _expect_value_error(
        lambda: engine.reconstruct(STRERequest(
            source_frames=pairs, output_scale=4, spatial_scale=2,
            temporal_scale=2)),
        'output_scale=4 vs spatial_scale=2 (the chain cannot reconcile)')
    _expect_value_error(
        lambda: engine.reconstruct('not a request'), 'a non-STRERequest input')
    _expect_value_error(
        lambda: ChainedSTREBaseline(enhancer='not-callable'),
        'a non-callable enhancer')
    _expect_value_error(
        lambda: ChainedSTREBaseline(enhancer=_sr2x, vfi_engine='not-an-engine'),
        'a vfi_engine without interpolate()')

    def _bad_enhancer(frame):
        return cv2.resize(frame, (frame.shape[1] * 3, frame.shape[0] * 3),
                          interpolation=cv2.INTER_CUBIC)
    bad = ChainedSTREBaseline(enhancer=_bad_enhancer)
    _expect_value_error(lambda: bad.reconstruct(request),
                        'a 3x enhancer against spatial_scale=2')
    print('  OK   contract errors fail loudly: scale mismatch, non-request '
          'input, non-callable enhancer, wrong-shape SR output')

    # scene cut: the V3 detector replicates the source instead of blending
    cut = ChainedSTREBaseline(enhancer=_identity, vfi_engine=LinearBlendVFI())
    cut_frames = [np.full((16, 16, 3), 0, np.uint8),
                  np.full((16, 16, 3), 20, np.uint8),
                  np.full((16, 16, 3), 0, np.uint8),
                  np.full((16, 16, 3), 255, np.uint8)]
    cut_req = STRERequest(source_frames=[(f, k / 8) for k, f in enumerate(cut_frames)],
                          temporal_scale=2, timestamp_policy='source')
    cut_out = cut.reconstruct(cut_req)
    values = [int(o[0][0, 0, 0]) for o in cut_out]
    assert len(values) == 7, f'4 sources x 2 -> 7, got {len(values)}'
    assert values == [0, 10, 20, 10, 0, 0, 255], \
        f'unexpected emit sequence: {values}'
    assert values[1] == 10 and values[3] == 10, \
        f'in-scene gaps blend normally, got {values}'
    # gap 2->3 is the hard cut (0 vs 255): values[4] is the t=1.0 endpoint
    # (source 2) and values[5] replicates source 2 instead of blending
    assert values[5] == 0, \
        f'across the cut the source must be replicated, got {values}'
    print(f'  OK   scene cut honored through the chain: values {values} - the '
          '0->255 gap replicates its source (no blend), in-scene gaps blend (10s)')


def check_timestamp_policies():
    print('=== 3. timestamp_policy: source passthrough vs monotonic grid ===')
    from realesrgan.video_stre import STRERequest, validate_stre_output, \
        ChainedSTREBaseline

    engine = ChainedSTREBaseline(enhancer=_identity)
    frames = _moving_square_clip(5, w=16, h=16)

    # 'source': present pts are linearly interpolated, None stays None
    req = STRERequest(source_frames=[(f, k / 10) for k, f in enumerate(frames)],
                      temporal_scale=2, timestamp_policy='source')
    out = engine.reconstruct(req)
    pts = [o[1] for o in out]
    assert len(pts) == 9
    assert all(pts[i + 1] > pts[i] for i in range(8)), 'interpolated pts order'
    assert abs(pts[1] - 0.05) < 1e-12, f'first midpoint pts {pts[1]}'
    print('  OK   policy=source with present pts: 9 frames interpolated at '
          'half-steps (0.05 s first midpoint), strictly increasing')

    req = STRERequest(source_frames=[(f, None) for f in frames],
                      temporal_scale=2, timestamp_policy='source')
    out = engine.reconstruct(req)
    assert all(o[1] is None for o in out), 'None source pts must stay None'
    verdict = validate_stre_output(req, out)
    ts = [c for c in verdict['checks'] if c['name'] == 'timestamps'][0]
    assert verdict['passed'] is False and not ts['passed'], \
        'missing timestamps must fail validation, not pass silently'
    assert 'no timestamp' in ts['detail']
    print('  OK   policy=source with None pts: None propagates (nothing is '
          'invented) and the validator flags it - unvalidatable timing fails')

    # 'monotonic': missing pts -> a disclosed uniform grid at output_fps
    req = STRERequest(source_frames=[(f, None) for f in frames],
                      temporal_scale=2, timestamp_policy='monotonic',
                      output_fps=12)
    out = engine.reconstruct(req)
    pts = [o[1] for o in out]
    assert all(pts[i + 1] > pts[i] for i in range(len(pts) - 1)), 'grid order'
    assert all(abs(pts[k] - k / 12) < 1e-12 for k in range(len(pts))), \
        f'uniform 1/12 s grid expected, got {pts}'
    verdict = validate_stre_output(req, out)
    assert verdict['passed'] is True, f'grid output must validate: {verdict["detail"]}'
    print('  OK   policy=monotonic with None pts: uniform 1/12 s grid '
          '(substitution disclosed via the module logger), validator green')

    # 'monotonic': a duplicated source timestamp is repaired to the grid too
    req = STRERequest(source_frames=[(f, 0.0) for f in frames],
                      temporal_scale=2, timestamp_policy='monotonic',
                      output_fps=12)
    out = engine.reconstruct(req)
    pts = [o[1] for o in out]
    assert all(pts[i + 1] > pts[i] for i in range(len(pts) - 1)), \
        'duplicated source pts must be repaired to a strictly increasing grid'
    print('  OK   policy=monotonic with duplicated source pts: repaired to '
          'the strictly increasing grid (a source-pts passthrough would be '
          'non-monotonic)')

    # 'monotonic' keeps valid source-derived timing untouched
    req = STRERequest(source_frames=[(f, k / 10) for k, f in enumerate(frames)],
                      temporal_scale=2, timestamp_policy='monotonic',
                      output_fps=12)
    out = engine.reconstruct(req)
    pts = [o[1] for o in out]
    assert abs(pts[1] - 0.05) < 1e-12, \
        f'valid source timing must pass through, got {pts[1]}'
    print('  OK   policy=monotonic with valid pts: the interpolated source '
          'timing is kept, no grid substitution')


def _rogue_stre():
    """A contract-violating engine: half-width frames, wrong count."""
    from realesrgan.video_stre import STRERequest, STREngine

    class RogueSTRE(STREngine):
        """Deliberately violates the geometry and count contract."""

        @property
        def name(self):
            return 'rogue'

        @property
        def is_joint(self):
            return False

        @property
        def paradigm(self):
            return 'pipeline'

        @property
        def window_size(self):
            return 2

        @property
        def supports_arbitrary_timestamps(self):
            return False

        def reconstruct(self, request):
            src = request.source_frames[0][0]
            bad = np.zeros((src.shape[0] * request.output_scale,
                            src.shape[1] * request.output_scale // 2, 3),
                           src.dtype)
            return [(bad, k / FPS) for k in range(len(request.source_frames))]

    return RogueSTRE()


def check_validator_catches():
    print('=== 4. validate_stre_output: broken engine outputs are flagged ===')
    from realesrgan.video_stre import STRERequest, validate_stre_output

    frames = _moving_square_clip(4, w=16, h=16)
    req = STRERequest(source_frames=[(f, k / FPS) for k, f in enumerate(frames)],
                      temporal_scale=2, output_scale=2)

    def _failed_names(verdict):
        return [c['name'] for c in verdict['checks'] if not c['passed']]

    rogue = _rogue_stre()
    verdict = validate_stre_output(req, rogue.reconstruct(req))
    assert verdict['passed'] is False and verdict['severity'] == 'error'
    names = _failed_names(verdict)
    assert 'frame_count' in names, f'wrong count not flagged: {names}'
    assert 'frame_geometry' in names, f'wrong shape not flagged: {names}'
    assert '= 7 frames, got 4' in verdict['checks'][0]['detail']
    print(f'  OK   rogue engine (half-width frames, {len(rogue.reconstruct(req))} '
          'frames): frame_count and frame_geometry flagged, severity error')

    # the correct output for this request, composed the declared way
    # (VFI stream at factor 2, then the 2x SR callable): 7 frames of 32x32
    from realesrgan.video_vfi import LinearBlendVFI, interpolate_stream
    temporal = list(interpolate_stream(LinearBlendVFI(),
                                       iter([(f, k / FPS) for k, f in enumerate(frames)]),
                                       factor=2))
    good = [(_sr2x(f), p) for f, p in temporal]
    verdict = validate_stre_output(req, good)
    assert verdict['passed'] is True, f'sanity: {verdict["detail"]}'

    def _with_bad(frame_maker, index=1):
        broken = list(good)
        broken[index] = (frame_maker(broken[index][0]), broken[index][1])
        return broken

    nan_frames = _with_bad(lambda f: np.where(
        np.arange(f.size).reshape(f.shape) == 0, np.nan, f).astype(np.float32))
    verdict = validate_stre_output(req, nan_frames)
    names = _failed_names(verdict)
    assert 'frame_geometry' in names, 'dtype change must fail geometry'
    assert 'frame_content' in names, 'NaN must fail content'
    assert 'NaN' in [c for c in verdict['checks']
                     if c['name'] == 'frame_content'][0]['detail']
    print('  OK   a NaN float frame: frame_content fails with a NaN detail, '
          'the dtype change fails frame_geometry')

    zero_frames = _with_bad(lambda f: np.zeros_like(f))
    verdict = validate_stre_output(req, zero_frames)
    names = _failed_names(verdict)
    assert 'frame_content' in names, 'all-zero frame must fail content'
    assert 'all-zero' in [c for c in verdict['checks']
                          if c['name'] == 'frame_content'][0]['detail']
    print('  OK   an all-zero (degenerate) frame: frame_content fails')

    none_frames = list(good)
    none_frames[2] = (None, none_frames[2][1])
    verdict = validate_stre_output(req, none_frames)
    names = _failed_names(verdict)
    assert 'frame_content' in names and 'frame_geometry' in names, \
        f'a None frame must fail: {names}'
    print('  OK   a None frame: frame_content and frame_geometry both fail')

    no_pts = [(f, None) for f, _ in good]
    verdict = validate_stre_output(req, no_pts)
    assert 'timestamps' in _failed_names(verdict)
    dup_pts = [(f, 0.5) for f, _ in good]
    verdict = validate_stre_output(req, dup_pts)
    assert 'timestamps' in _failed_names(verdict)
    print('  OK   missing and duplicated timestamps: the timestamps check '
          'fails (section 15.8: detect missing/duplicated/reordered frames)')


def check_rule7_audit():
    print('=== 5. section 15.12 rule 7: chains can never claim joint ===')
    from realesrgan.video_stre import STREngine, ChainedSTREBaseline, \
        audit_joint_claim

    engine = ChainedSTREBaseline(enhancer=_identity)
    assert engine.is_joint is False, 'baseline flag'
    audit = audit_joint_claim(engine)
    assert audit['chained_structure'] is True
    assert audit['is_joint'] is False
    assert audit['rule7_violation'] is False, audit['detail']
    assert audit['claim_sentences'] == [], audit['claim_sentences']
    print('  OK   ChainedSTREBaseline: is_joint False, chained structure '
          'True, audit clean - every "joint" mention in its docstring sits '
          'in a negated disclaimer (the rule-7 sentence itself)')

    class DishonestChain(ChainedSTREBaseline):
        """An engine that performs joint space-time reconstruction."""

    audit = audit_joint_claim(DishonestChain)
    assert audit['chained_structure'] is True and audit['is_joint'] is False
    assert audit['rule7_violation'] is True, audit['detail']
    assert audit['claim_sentences'], 'the claim sentence must be reported'
    print(f'  OK   DishonestChain (chain + claiming docstring): rule-7 '
          f'violation DETECTED - {audit["claim_sentences"][0][:60]}')

    class OverclaimingChain(ChainedSTREBaseline):
        """Docstring stays quiet, but the flag lies."""

        is_joint = True

    audit = audit_joint_claim(OverclaimingChain)
    assert audit['rule7_violation'] is True, audit['detail']
    assert audit['chained_structure'] is True and audit['is_joint'] is True
    print('  OK   OverclaimingChain (chain pinning is_joint=True): the '
          'class hierarchy wins - structural rule-7 violation flagged')

    class HonestJoint(STREngine):
        """A true joint engine claims it and is not a chain."""

        @property
        def name(self):
            return 'honest-joint'

        @property
        def is_joint(self):
            return True

        @property
        def paradigm(self):
            return 'supervised'

        @property
        def window_size(self):
            return 5

        @property
        def supports_arbitrary_timestamps(self):
            return True

        def reconstruct(self, request):
            raise NotImplementedError('future section 15.6.2 engine')

    audit = audit_joint_claim(HonestJoint)
    assert audit['rule7_violation'] is False, audit['detail']
    assert audit['chained_structure'] is False and audit['is_joint'] is True
    print('  OK   HonestJoint (not a chain, flag True, claiming docstring): '
          'audit clean - the audit polices chains, not every claim')

    class PartialJoint(STREngine):
        """Skips required contract members."""

        @property
        def name(self):
            return 'partial'

    try:
        PartialJoint()
    except TypeError:
        print('  OK   ABC enforcement: a subclass skipping is_joint/paradigm/'
              'window_size/supports_arbitrary_timestamps cannot instantiate')
    else:
        sys.exit('FAIL - PartialJoint instantiated despite missing members')


def check_docstring_citations():
    print('=== 6. docstring citations: candidates and honest limitations ===')
    import realesrgan.video_stre as stre_mod
    from realesrgan.video_stre import ChainedSTREBaseline

    module_doc = stre_mod.__doc__ or ''
    for token in ('STARnet', 'VideoINR', 'MoTIF', 'BF-STVSR', 'V3',
                  'Video Fourier Fields', 'GS-STVSR'):
        assert token in module_doc, f'section 15.6.2 candidate missing: {token}'
    assert 'section 15.6.2' in module_doc and 'section 15.9' in module_doc
    print('  OK   module docstring cites the section 15.6.2 candidates '
          '(STARnet, VideoINR, MoTIF, BF-STVSR, V3/Video Fourier Fields, '
          'GS-STVSR) as future engines behind the same interface')

    assert 'no real stvsr model exists here' in module_doc.lower(), \
        'the honest no-real-STVSR-model statement is required'
    assert 'section 15.9 benchmark' in module_doc
    print('  OK   honest limitation stated: no real STVSR model exists here '
          '- the baseline validates the contract and the section 15.9 '
          'benchmark plumbing, quality is future work')

    baseline_doc = ChainedSTREBaseline.__doc__ or ''
    assert 'NOT joint reconstruction' in baseline_doc, \
        'the rule-7 disclaimer is required in the baseline docstring'
    assert '15.12 rule 7' in baseline_doc, 'the rule citation is required'
    assert 'sequential VFI + ImageSR pipeline' in baseline_doc
    audit = stre_mod.audit_joint_claim(ChainedSTREBaseline)
    assert audit['rule7_violation'] is False
    print('  OK   baseline docstring carries the exact rule-7 statement '
          '("this is NOT joint reconstruction - it is a sequential VFI + '
          'ImageSR pipeline") and stays audit-clean')


def main():
    check_request()
    check_baseline_end_to_end()
    check_timestamp_policies()
    check_validator_catches()
    check_rule7_audit()
    check_docstring_citations()
    print('\nALL VIDEO-STRE CHECKS PASSED')


if __name__ == '__main__':
    main()
