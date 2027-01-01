"""Video benchmark harness for ROADMAP section 15.9 (SR track + temporal
stability proxies).

Two modes:

  1. Compare two clips and report honest, source-aware metrics:

        python3 scripts/video_benchmark.py --ref gt.mp4 --test out.mp4 --max-frames 240

     When the two streams have different frame counts, the comparison
     skips nothing silently: `frames_ref` / `frames_test` /
     `frames_compared` are reported as metrics (section 15.9 "record the
     source ... and report"), and surplus frames feed only the temporal
     proxies, never the PSNR/SSIM aggregates. Different geometries are
     refused unless --resample-ref is given, and then recorded.

  2. --selftest PATH: run THREE DIFFERENT pipeline configurations over
     the SAME decoded input frames of a clip, with a tiny deterministic
     2x ONNX model (nearest-2x + identity conv, same pattern as
     test_video_engine.py), and print a comparison table:

        (a) framewise SR only          - video_engine.process_video baseline
        (b) vfi-then-sr                - LinearBlendVFI factor=2, then framewise SR
        (c) sr-then-vfi                - framewise SR, then LinearBlendVFI factor=2

     --vfi_engine rife --vfi_model PATH_OR_URL adds TWO more rows that run
     the SAME two VFI/SR orderings with the neural RifeOnnxVFI adapter
     (ROADMAP 15.9: the RIFE adapter's quality was deferred to this
     measurement):

        (d) vfi-rife-then-sr           - RIFE factor-fold interpolation, then framewise SR
        (e) sr-then-vfi-rife           - framewise SR, then RIFE factor-fold interpolation

     The LinearBlendVFI rows STAY in the table whenever the RIFE rows are
     active - the point is the A/B against the deterministic baseline on
     the same decoded pixels. RIFE synthesis quality is the model's own:
     the harness MEASURES pipeline behavior on THIS clip and makes no
     general quality claim.

     Per section 15.2 / section 15.12 rule 7 the rows are DIFFERENT
     pipelines, not equivalent orderings of one pipeline: sequential
     VFI + ImageSR chains are two independent stages, not joint
     space-time reconstruction, and the table labels them as such.

Honest scope (every mode, printed with every table and written to JSON):

  - No neural perceptual metrics (LPIPS/DISTS) and no VMAF: out of
    scope, the deps are not shipped, nothing here pretends to compute
    them (section 15.9 lists them; this harness does not).
  - --selftest rows have NO PSNR/SSIM: they would require a ground-truth
    source this mode does not have, and no quality number is fabricated.
  - SSIM is a single-scale global-average implementation (not MS-SSIM);
    PSNR caps at 100.0 dB for identical frames.
  - temporal_stability and motion_intensity are MAD proxies - reported
    as a pair, never alone.

Every printed number comes from computed metrics; nothing is
hardcoded. Protocol data recorded per run: source paths, resolution,
container fps, codec fourcc, container frame-count metadata (flagged as
metadata, not ground truth), frames actually decoded, and the
--max-frames bound (section 15.9 "record source ... and report").
"""

import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402  (path shim must run first)
import numpy as np  # noqa: E402

from realesrgan.video_metrics import (  # noqa: E402
    PSNR_CAP,
    benchmark_clip,
    motion_intensity,
    ssim_frames,
    temporal_stability,
)

SCOPE_NOTES = [
    'OUT OF SCOPE, not measured here: LPIPS, DISTS, VMAF, and any other neural/external '
    'metric (section 15.9 lists them; this harness ships no extra weights or binaries).',
    'SSIM here = single-scale global-average SSIM (gaussian 11x11 sigma 1.5, C1=6.5025, '
    'C2=58.5225, luminance) - NOT the MS-SSIM standard; not comparable across implementations.',
    'PSNR caps at {:.1f} dB for pixel-identical frames (true value +inf) so aggregates stay finite.'.format(PSNR_CAP),
    'temporal_stability = mean abs diff of consecutive OUTPUT frames; motion_intensity = the '
    'same measure on the INPUT stream. High MAD can be real motion - judge stability RELATIVE '
    'to motion, never one alone (section 15.5.3-style proxy).',
    'All metrics run on decoded uint8 frames; codec/encode loss is inside every number shown.',
]

SELFTEST_NOTES = [
    'Every table row is a DIFFERENT pipeline, not an equivalent re-ordering of one '
    'pipeline: sequential VFI + ImageSR chains are two independent stages, NOT joint '
    'space-time reconstruction (section 15.12 rule 7). Do not read the table as one '
    'pipeline measured several ways.',
    'PSNR/SSIM are omitted: they require a ground-truth source this mode does not have - '
    'no fabricated quality numbers (section 15.9: do not compare scores across '
    'incompatible protocols).',
    'Row (a) wall time includes decode + SR + encode (measured by process_video); rows '
    '(b)/(c) run SR + VFI + encode on pre-decoded frames - throughput is NOT directly '
    'comparable across rows.',
    'The VFI engine in rows (b)/(c) is LinearBlendVFI, a deterministic cross-fade '
    'baseline: ghosting on real motion is expected and no neural-VFI quality claim is '
    'made (realesrgan/video_vfi.py).',
]


def _fail(message):
    raise SystemExit(f'video_benchmark: {message}')


def _fourcc_str(cap):
    """Decode CAP_PROP_FOURCC into its 4-character tag (or a placeholder)."""
    value = int(cap.get(cv2.CAP_PROP_FOURCC))
    chars = [chr((value >> (8 * k)) & 0xFF) for k in range(4)]
    tag = ''.join(c if 32 <= ord(c) < 127 else '?' for c in chars)
    return tag if tag.strip() else 'unknown'


def _video_meta(path):
    """Source inventory per section 15.9: everything cv2 exposes, with
    container frame count flagged as metadata, never ground truth."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        _fail(f'cannot open {path} (missing, unreadable, or no decodable video stream).')
    meta = {
        'path': path,
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': float(cap.get(cv2.CAP_PROP_FPS)),
        'fourcc': _fourcc_str(cap),
        'container_frames_metadata': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return meta


def iter_video_frames(path, max_frames, state):
    """Lazily yield at most `max_frames` frames from `path`.

    `state` is a dict updated as the generator is consumed:
    'decoded' (frames yielded so far) and 'truncated' (True when the
    stream contained MORE frames than the bound - i.e. the bound, not
    the stream, stopped the decode; reported per source so a truncated
    comparison is never mistaken for a full one).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        _fail(f'cannot open {path} for frame decode.')
    try:
        count = 0
        exhausted = False
        while count < max_frames:
            ok, frame = cap.read()
            if not ok:
                exhausted = True
                break
            count += 1
            state['decoded'] = count
            yield frame
        if not exhausted and count == max_frames:
            ok, _ = cap.read()  # peek: is there content beyond the bound?
            state['truncated'] = bool(ok)
    finally:
        cap.release()


def _decode_list(path, max_frames):
    """Decode up to `max_frames` frames into a list. Used only where the
    SAME decoded frames must be re-consumed several times (--selftest);
    the bound keeps the memory cost explicit and finite."""
    frames = []
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        _fail(f'cannot open {path} for frame decode.')
    try:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        truncated = False
        if len(frames) == max_frames:
            ok, _ = cap.read()
            truncated = bool(ok)
    finally:
        cap.release()
    if not frames:
        _fail(f'no frames could be decoded from {path}.')
    return frames, truncated


def _fmt(value, spec):
    return format(value, spec) if value is not None else 'n/a'


def _print_table(title, headers, rows):
    """Aligned markdown-ish table; column widths fitted to the content."""
    print(title)
    widths = [max(len(h), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    print('| ' + ' | '.join(h.ljust(w) for h, w in zip(headers, widths)) + ' |')
    print('| ' + ' | '.join('-' * w for w in widths) + ' |')
    for row in rows:
        print('| ' + ' | '.join(str(v).ljust(w) for v, w in zip(row, widths)) + ' |')


def run_compare(args):
    """--ref/--test mode: one bounded comparison, source-aware reporting."""
    ref_meta = _video_meta(args.ref)
    test_meta = _video_meta(args.test)
    ref_state = {'decoded': 0, 'truncated': False}
    test_state = {'decoded': 0, 'truncated': False}
    ref_iter = iter_video_frames(args.ref, args.max_frames, ref_state)
    test_iter = iter_video_frames(args.test, args.max_frames, test_state)
    try:
        metrics = benchmark_clip(ref_iter, test_iter, resample_ref=args.resample_ref)
    except ValueError as e:
        # honest library contract (geometry mismatches raise) surfaced as a
        # one-line CLI error instead of a traceback
        _fail(str(e))

    if metrics['frames_compared'] == 0:
        _fail('no aligned frame pairs to compare '
              f"(frames_ref={metrics['frames_ref']}, frames_test={metrics['frames_test']}).")

    extra_notes = []
    if not metrics['frame_count_match']:
        extra_notes.append(
            "FRAME COUNT MISMATCH reported, not averaged away: compared only "
            f"{metrics['frames_compared']} aligned pairs of ref={metrics['frames_ref']} / "
            f"test={metrics['frames_test']} decoded frames (surplus frames fed only the "
            'temporal proxies).')
    if ref_state['truncated'] and test_state['truncated']:
        extra_notes.append(
            'Both streams were truncated by --max-frames '
            f'({args.max_frames}); unbounded stream lengths were NOT measured - '
            'container metadata counts below are metadata, not ground truth.')
    if metrics['ref_resampled']:
        extra_notes.append(
            f"Reference was RESAMPLED to the test geometry {metrics['ref_size']} -> "
            f"{metrics['test_size']} (recorded preprocessing per section 15.9; "
            'PSNR/SSIM numbers include that resample).')

    _print_table(
        '## Source inventory (section 15.9: record the source)',
        ['field', 'ref', 'test'],
        [
            ['path', ref_meta['path'], test_meta['path']],
            ['resolution', f"{ref_meta['width']}x{ref_meta['height']}",
             f"{test_meta['width']}x{test_meta['height']}"],
            ['fps (container avg)', f"{ref_meta['fps']:g}", f"{test_meta['fps']:g}"],
            ['codec fourcc', ref_meta['fourcc'], test_meta['fourcc']],
            ['container frame count (metadata, not ground truth)',
             ref_meta['container_frames_metadata'], test_meta['container_frames_metadata']],
            [f'frames decoded (bounded to {args.max_frames})',
             ref_state['decoded'], test_state['decoded']],
            ['truncated by --max-frames',
             'yes' if ref_state['truncated'] else 'no',
             'yes' if test_state['truncated'] else 'no'],
        ])
    print()

    _print_table(
        f"## Metrics: {args.ref} (ref) vs {args.test} (test)",
        ['metric', 'value'],
        [
            ['frames_ref (decoded)', metrics['frames_ref']],
            ['frames_test (decoded)', metrics['frames_test']],
            ['frames_compared (aligned pairs)', metrics['frames_compared']],
            ['frame_count_match', 'yes' if metrics['frame_count_match'] else 'NO - reported, not averaged'],
            ['psnr_mean (dB, cap {:.0f})'.format(PSNR_CAP), _fmt(metrics['psnr_mean'], '.4f')],
            ['psnr_min (dB)', _fmt(metrics['psnr_min'], '.4f')],
            ['ssim_mean (single-scale, not MS-SSIM)', _fmt(metrics['ssim_mean'], '.6f')],
            ['ssim_min', _fmt(metrics['ssim_min'], '.6f')],
            ['temporal_stability (test stream, 0-255 MAD)', _fmt(metrics['temporal_stability'], '.4f')],
            ['motion_intensity (ref stream, 0-255 MAD)', _fmt(metrics['motion_intensity'], '.4f')],
            ['ref_resampled', 'yes' if metrics['ref_resampled'] else 'no'],
        ])

    _print_notes(SCOPE_NOTES + extra_notes)

    return {
        'mode': 'compare',
        'max_frames': args.max_frames,
        'sources': {
            'ref': ref_meta,
            'test': test_meta,
            'ref_decoded': ref_state['decoded'],
            'test_decoded': test_state['decoded'],
            'ref_truncated': ref_state['truncated'],
            'test_truncated': test_state['truncated'],
        },
        'metrics': metrics,
        'extra_notes': extra_notes,
    }


def _print_notes(notes):
    print()
    print('Scope notes (honest - read before quoting any number above):')
    for note in notes:
        print(f'- {note}')


def _framewise_sr(frames_iter, upsampler, outscale):
    """Framewise image SR over an iterator: the same per-frame enhance()
    call video_engine.process_video makes, as a lazy generator so it
    composes with interpolate_stream for configs (b)/(c)."""
    for frame in frames_iter:
        out, _ = upsampler.enhance(frame, outscale=outscale)
        yield out


def _consume_to_file(frames_iter, out_path, fps):
    """Drive a pipeline generator into an mp4 via cv2.VideoWriter
    (lazily opened on the first frame, like video_engine does). Returns
    (frames_written, wall_seconds) - the wall time covers the full
    pipeline stage (SR + VFI + encode) from first pull to last write."""
    writer = None
    count = 0
    started = time.perf_counter()
    for frame in frames_iter:
        if not (isinstance(frame, np.ndarray) and frame.ndim == 3
                and frame.shape[2] == 3 and frame.dtype == np.uint8):
            _fail(f'pipeline produced a non-uint8 HxWx3 frame: {type(frame).__name__} '
                  f'dtype {getattr(frame, "dtype", None)} shape {getattr(frame, "shape", None)}.')
        if writer is None:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                     (frame.shape[1], frame.shape[0]))
            if not writer.isOpened():
                _fail(f'cv2.VideoWriter could not open {out_path}.')
        writer.write(frame)
        count += 1
    if writer is not None:
        writer.release()
    wall = time.perf_counter() - started
    if count == 0:
        _fail(f'pipeline produced zero frames for {out_path}.')
    return count, wall


def _tiny_sr_torch():
    """Deterministic 2x SR model: nearest-2x then an identity conv
    (zeroed weights, unit center tap per channel) - the exact pattern
    test_video_engine.py uses, copied so selftest needs no real weights."""
    import torch

    upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')
    conv = torch.nn.Conv2d(3, 3, 3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, :, 1, 1] = torch.eye(3)  # per-channel identity, not all-ones
    return torch.nn.Sequential(upsample, conv)


def _export_tiny_onnx(path):
    """Export the tiny 2x model to ONNX (dynamic spatial axes, opset 17)."""
    import torch

    try:
        torch.onnx.export(
            _tiny_sr_torch().eval(),
            torch.rand(1, 3, 16, 16),
            path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch', 2: 'height', 3: 'width'},
                          'output': {0: 'batch', 2: 'height', 3: 'width'}},
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        # older torch builds without the dynamo kwarg
        torch.onnx.export(
            _tiny_sr_torch().eval(),
            torch.rand(1, 3, 16, 16),
            path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch', 2: 'height', 3: 'width'},
                          'output': {0: 'batch', 2: 'height', 3: 'width'}},
            opset_version=17,
        )


def _resolve_vfi_model(path_or_url):
    """--vfi_model accepts a local path or a URL: URLs resolve+cache through
    realesrgan.model_url.resolve_model_url exactly like --model_url (the
    RIFE adapter itself validates the export signature once the path is
    local)."""
    if path_or_url.startswith(('http://', 'https://')):
        from realesrgan.model_url import ModelURLError, resolve_model_url
        from realesrgan.utils import ROOT_DIR

        try:
            return resolve_model_url(path_or_url, ROOT_DIR)
        except ModelURLError as e:
            _fail(f'--vfi_model: {e}')
    return path_or_url


def run_selftest(args):
    """--selftest mode: three DIFFERENT pipelines over the same decoded
    input frames (five when --vfi_engine rife adds the neural RIFE rows),
    compared on frame count, wall time, throughput, and the
    temporal-stability proxy pair. No PSNR/SSIM - no GT here."""
    from realesrgan.utils import RealESRGANer
    from realesrgan.video_engine import process_video
    from realesrgan.video_vfi import LinearBlendVFI, interpolate_stream

    src = args.selftest
    if not os.path.isfile(src):
        _fail(f'--selftest: file not found: {src}')
    if args.vfi_engine != 'rife' and args.vfi_model:
        print('note: --vfi_model is only used with --vfi_engine rife; ignoring it.')
    src_meta = _video_meta(src)
    outscale = 2
    factor = int(args.vfi_factor)
    fps_eff = src_meta['fps'] if src_meta['fps'] > 0 else 24.0
    if src_meta['fps'] <= 0:
        print(f"note: source reports fps {src_meta['fps']:g}; using {fps_eff:g} fps for "
              'the trimmed input (container metadata unusable, flagged per section 15.9)')

    work_dir = tempfile.mkdtemp(prefix='video_benchmark_selftest_')

    # Bound the run: decode up to max_frames, write a trimmed clip, and
    # re-decode THAT clip - so every configuration below consumes exactly
    # the same decoded pixels, not "same source file decoded separately".
    source_frames, _ = _decode_list(src, args.max_frames)
    trimmed_path = os.path.join(work_dir, 'input_trimmed.mp4')
    writer = cv2.VideoWriter(trimmed_path, cv2.VideoWriter_fourcc(*'mp4v'), fps_eff,
                             (source_frames[0].shape[1], source_frames[0].shape[0]))
    if not writer.isOpened():
        _fail(f'could not write the bounded input clip {trimmed_path}.')
    for frame in source_frames:
        writer.write(frame)
    writer.release()
    input_frames, _ = _decode_list(trimmed_path, args.max_frames)
    if len(input_frames) < 2:
        _fail('selftest needs at least 2 decodable input frames.')
    # The motion context is a property of the shared input, identical for
    # every row - computed once, reported on every row.
    input_motion = motion_intensity(input_frames)

    _export_tiny_onnx(os.path.join(work_dir, 'tiny_2x.onnx'))
    upsampler = RealESRGANer(scale=2, model_path=os.path.join(work_dir, 'tiny_2x.onnx'),
                             tile=0, pre_pad=0)

    rows = []

    # (a) baseline: framewise SR through the engine's process_video
    # contract (decode -> enhance per frame -> encode), output to /tmp.
    out_a = os.path.join(work_dir, 'config_a_framewise_sr.mp4')
    result_a = process_video(upsampler, trimmed_path, out_a, outscale=outscale,
                             progress_every=0)
    if result_a['status'] != 'completed':
        _fail(f"config (a) failed: {result_a.get('error', result_a['status'])}")
    frames_a, _ = _decode_list(out_a, args.max_frames * factor)  # bounded decode-verify
    rows.append({
        'config': '(a) framewise SR only - process_video baseline',
        'frames_out': result_a['frames_written'],
        'wall_s': result_a['elapsed'],
        'throughput_fps': result_a['throughput_fps'],
        'temporal_stability': temporal_stability(frames_a),
        'motion_intensity': input_motion,
        'output_path': out_a,
    })

    # (b) vfi-then-sr: LinearBlendVFI factor=2 over the source frames,
    # then framewise SR on the doubled stream (SR runs on 2N-1 frames).
    vfi_b = interpolate_stream(LinearBlendVFI(),
                               ((f, None) for f in iter(input_frames)),
                               factor=factor)
    sr_b = _framewise_sr((f for f, _ in vfi_b), upsampler, outscale)
    out_b = os.path.join(work_dir, 'config_b_vfi_then_sr.mp4')
    count_b, wall_b = _consume_to_file(sr_b, out_b, fps=fps_eff * factor)
    frames_b, _ = _decode_list(out_b, args.max_frames * factor)
    rows.append({
        'config': f'(b) vfi-then-sr (LinearBlendVFI factor={factor} -> framewise SR)',
        'frames_out': count_b,
        'wall_s': wall_b,
        'throughput_fps': count_b / wall_b if wall_b > 0 else 0.0,
        'temporal_stability': temporal_stability(frames_b),
        'motion_intensity': input_motion,
        'output_path': out_b,
    })

    # (c) sr-then-vfi: framewise SR on the source frames first (SR runs
    # on N frames), then LinearBlendVFI factor=2 on the SR stream.
    sr_c = _framewise_sr(iter(input_frames), upsampler, outscale)
    vfi_c = interpolate_stream(LinearBlendVFI(),
                               ((f, None) for f in sr_c),
                               factor=factor)
    out_c = os.path.join(work_dir, 'config_c_sr_then_vfi.mp4')
    count_c, wall_c = _consume_to_file((f for f, _ in vfi_c), out_c, fps=fps_eff * factor)
    frames_c, _ = _decode_list(out_c, args.max_frames * factor)
    rows.append({
        'config': f'(c) sr-then-vfi (framewise SR -> LinearBlendVFI factor={factor})',
        'frames_out': count_c,
        'wall_s': wall_c,
        'throughput_fps': count_c / wall_c if wall_c > 0 else 0.0,
        'temporal_stability': temporal_stability(frames_c),
        'motion_intensity': input_motion,
        'output_path': out_c,
    })

    # (d)/(e) - the neural RIFE rows, added ONLY when --vfi_engine rife
    # --vfi_model is given. The blend rows above STAY in the table on
    # purpose: the point is the A/B against the deterministic baseline on
    # the same decoded pixels. The stream semantics are IDENTICAL to rows
    # (b)/(c) - interpolate_stream enforces the (N-1)*factor+1 frame
    # contract for any engine - only the interpolate() implementation
    # changes (network synthesis instead of a fixed cross-fade).
    rife = None
    rife_model_path = None
    extra_notes = []
    if args.vfi_engine == 'rife':
        from realesrgan.video_vfi import RifeOnnxVFI

        rife_model_path = _resolve_vfi_model(args.vfi_model)
        if rife_model_path != args.vfi_model:
            print(f'note: --vfi_model URL resolved to {rife_model_path} '
                  '(cached like --model_url)')
        try:
            # a local path is validated eagerly: wrong export signature fails
            # here, not at the first synthesized frame
            rife = RifeOnnxVFI(rife_model_path)
        except (FileNotFoundError, ValueError) as e:
            _fail(f'--vfi_model: {e}')

        # (d) vfi-rife-then-sr: the neural engine interpolates the source
        # frames factor-fold BEFORE SR (SR runs on (N-1)*factor+1 frames) -
        # the exact mirror of row (b) with RifeOnnxVFI.
        vfi_d = interpolate_stream(rife, ((f, None) for f in iter(input_frames)),
                                   factor=factor)
        sr_d = _framewise_sr((f for f, _ in vfi_d), upsampler, outscale)
        out_d = os.path.join(work_dir, 'config_d_vfi_rife_then_sr.mp4')
        count_d, wall_d = _consume_to_file(sr_d, out_d, fps=fps_eff * factor)
        frames_d, _ = _decode_list(out_d, args.max_frames * factor)  # bounded decode-verify
        rows.append({
            'config': f'(d) vfi-rife-then-sr (RifeOnnxVFI factor={factor} -> framewise SR)',
            'frames_out': count_d,
            'wall_s': wall_d,
            'throughput_fps': count_d / wall_d if wall_d > 0 else 0.0,
            'temporal_stability': temporal_stability(frames_d),
            'motion_intensity': input_motion,
            'output_path': out_d,
        })

        # (e) sr-then-vfi-rife: framewise SR on the source frames first (SR
        # runs on N frames), then the neural engine factor-folds the SR
        # stream - the exact mirror of row (c) with RifeOnnxVFI.
        sr_e = _framewise_sr(iter(input_frames), upsampler, outscale)
        vfi_e = interpolate_stream(rife, ((f, None) for f in sr_e), factor=factor)
        out_e = os.path.join(work_dir, 'config_e_sr_then_vfi_rife.mp4')
        count_e, wall_e = _consume_to_file((f for f, _ in vfi_e), out_e, fps=fps_eff * factor)
        frames_e, _ = _decode_list(out_e, args.max_frames * factor)  # bounded decode-verify
        rows.append({
            'config': f'(e) sr-then-vfi-rife (framewise SR -> RifeOnnxVFI factor={factor})',
            'frames_out': count_e,
            'wall_s': wall_e,
            'throughput_fps': count_e / wall_e if wall_e > 0 else 0.0,
            'temporal_stability': temporal_stability(frames_e),
            'motion_intensity': input_motion,
            'output_path': out_e,
        })
        # honest scope for the neural rows: MEASURED behavior on this clip,
        # the quality itself is the model's own (ROADMAP 15.9 / 15.4.2)
        extra_notes.append(
            f'Rows (d)/(e) use the neural RifeOnnxVFI engine ({rife_model_path}): the '
            "synthesis QUALITY is the model's own - this table MEASURES pipeline behavior "
            '(frame counts, wall time, throughput, the temporal_stability/motion_intensity '
            'MAD pair) on THIS synthetic clip and makes NO general quality claim '
            "(ROADMAP 15.9: measuring RIFE quality is this benchmark's job, not a claim).")
        extra_notes.append(
            'Rows (b)/(c) (LinearBlendVFI) are kept alongside (d)/(e) deliberately - same '
            'decoded pixels, same factor, only the VFI engine differs; that is the A/B. '
            'RIFE wall time includes per-frame network inference (inputs padded to /32 '
            'internally), so throughput stays NOT directly comparable across rows.')

    engine_desc = f'LinearBlendVFI factor={factor}'
    if rife is not None:
        engine_desc = (f'LinearBlendVFI (rows b/c) + RifeOnnxVFI [{rife_model_path}] '
                       f'(rows d/e), factor={factor}')
    print(f'## Selftest: {"three" if rife is None else "five"} DIFFERENT pipelines over '
          f'the same decoded input ({src})')
    print(f'model: tiny 2x ONNX (nearest-2x + identity conv, opset 17), outscale={outscale}, '
          f'VFI engine: {engine_desc}')
    print(f'input: {len(input_frames)} decoded frames from a bounded trim of the source '
          f'(bound --max-frames {args.max_frames}); work dir {work_dir}')
    print()
    _print_table(
        '## Pipeline comparison (temporal proxies only - see notes)',
        ['config', 'frames_out', 'wall_s', 'throughput_fps', 'temporal_stability',
         'motion_intensity'],
        [[
            r['config'],
            r['frames_out'],
            f"{r['wall_s']:.3f}",
            f"{r['throughput_fps']:.1f}",
            f"{r['temporal_stability']:.4f}",
            f"{r['motion_intensity']:.4f}",
        ] for r in rows])
    _print_notes(SCOPE_NOTES + list(SELFTEST_NOTES) + extra_notes)

    return {
        'mode': 'selftest',
        'max_frames': args.max_frames,
        'source': src_meta,
        'input_frames': len(input_frames),
        'work_dir': work_dir,
        'input_motion_intensity': input_motion,
        'vfi_engine': args.vfi_engine,
        'vfi_factor': factor,
        'vfi_model': rife_model_path,
        'configs': rows,
        'extra_notes': extra_notes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Video benchmark harness for ROADMAP section 15.9 '
                    '(PSNR/SSIM + temporal-stability proxies; honest scope, '
                    'no neural metrics).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='examples:\n'
               '  python3 scripts/video_benchmark.py --ref gt.mp4 --test out.mp4 '
               '--max-frames 240 --json bench.json\n'
               '  python3 scripts/video_benchmark.py --selftest clip.mp4 --max-frames 48\n'
               '  python3 scripts/video_benchmark.py --selftest clip.mp4 --max-frames 48 '
               '--vfi_engine rife --vfi_model /path/rife-v4.17-lite.onnx\n')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--selftest', metavar='PATH',
                      help='run the three pipeline configurations over this clip '
                           '(tiny built-in 2x ONNX model; no GT-based scores)')
    mode.add_argument('--ref', metavar='PATH', help='reference video (with --test)')
    parser.add_argument('--test', metavar='PATH', help='candidate video (with --ref)')
    parser.add_argument('--max-frames', type=int, default=240,
                        help='bound on frames decoded per stream (default 240; '
                             'bounded runs are a section 15.9 protocol requirement)')
    parser.add_argument('--json', metavar='OUT.json', help='write the full result dict as JSON')
    parser.add_argument('--table', dest='table', action='store_true', default=True,
                        help='print the metric table (default: on)')
    parser.add_argument('--no-table', dest='table', action='store_false',
                        help='suppress the printed tables (e.g. for --json-only runs)')
    parser.add_argument('--resample-ref', action='store_true',
                        help='resize reference frames to the test geometry when they '
                             'differ (recorded in the output; refused otherwise)')
    parser.add_argument('--vfi_engine', choices=['linear-blend', 'rife'],
                        default='linear-blend',
                        help='VFI engine for the --selftest interpolation rows '
                             '(default: linear-blend). rife adds rows (d)/(e) with the '
                             'neural RifeOnnxVFI adapter next to the blend rows and '
                             'requires --vfi_model')
    parser.add_argument('--vfi_model', metavar='PATH_OR_URL', default=None,
                        help='RIFE ONNX export for --vfi_engine rife (local path, or a '
                             'URL resolved+cached like --model_url); --selftest only')
    parser.add_argument('--vfi_factor', type=int, default=2,
                        help='interpolation factor used by the --selftest VFI rows '
                             '(default 2: N source frames -> (N-1)*FACTOR+1 outputs)')
    args = parser.parse_args(argv)

    if args.selftest is None and (args.ref is None or args.test is None):
        parser.error('--ref and --test must be given together (or use --selftest PATH).')
    if args.max_frames < 2:
        parser.error('--max-frames must be >= 2 (a benchmark needs at least one '
                     'consecutive-frame pair).')
    if args.vfi_factor < 1:
        parser.error('--vfi_factor must be >= 1 (N source frames become '
                     '(N-1)*FACTOR+1 outputs).')
    if args.selftest is not None and args.vfi_engine == 'rife' and not args.vfi_model:
        parser.error('--selftest --vfi_engine rife requires --vfi_model PATH_OR_URL '
                     '(a RIFE ONNX export).')

    if args.selftest is not None:
        result = run_selftest(args)
    else:
        result = run_compare(args)

    result['scope_notes'] = SCOPE_NOTES + (SELFTEST_NOTES if args.selftest else [])
    if args.selftest:
        # keep the JSON scope notes in sync with what was actually printed
        # (the RIFE rows carry engine-specific honest-scope notes)
        result['scope_notes'] = result['scope_notes'] + result.get('extra_notes', [])
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(result, fh, indent=2)
            fh.write('\n')
        print(f'\nJSON written: {args.json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
