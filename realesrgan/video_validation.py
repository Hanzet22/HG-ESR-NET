"""
Media fidelity and output validation - the ROADMAP section 15.8 layer.

Section 15.8 requires the media pipeline to "validate more than whether an
output file was produced". realesrgan/video_engine.py answers the coarse part
of that on its own result dict (reopen the just-encoded output, compare the
container's reported frame count against frames_written); this module is the
standalone, importable validator layer for the rest of the bullet list. It is
pure Python over cv2 + numpy with NO torch dependency; PyAV (`pip install av`)
is imported with a fallback and is strictly optional - it is needed only where
cv2 cannot see the answer (packet PTS, container/stream durations, pix_fmt,
audio streams), and every check that wants it degrades to an explicit skip
('av-missing') info result instead of failing when it is absent.

CheckResult contract (consumed by the C-wave integration test and by callers
of the engine's result dict): a dataclass with exactly these fields -

    name     str          check identifier, e.g. 'monotonic_timestamps'
    passed   bool | None  False = failed, True = passed, None = skipped /
                          not applicable (e.g. no audio stream, no output to
                          compare, av missing)
    severity str          'error' | 'warning' | 'info'; 'error' is used for
                          every passed=False result, 'warning' for advisory
                          results that are still passes, 'info' otherwise
    detail   str          human-readable explanation (key phrases such as
                          'VFR source', 'av-missing', 'no audio stream',
                          'DUPLICATED', 'MISSING' appear here on purpose so
                          callers can assert on them)
    metrics  dict         machine-readable measurements per check

validate_video(input_path, checks=None, expected=None) runs the default
checklist (checks=None -> all of DEFAULT_CHECKS in order) and wires the
optional `expected` dict keys into the matching checks:

    frame_count       -> check_frame_count(path, expected=...)
    duration_seconds  -> check_duration(path, expected_seconds=...)
    wh                -> check_dimensions(path, expected_wh=...)
    has_audio         -> check_av_sync(path, expected_has_audio=...)

Checks and the section 15.8 bullets each implements
----------------------------------------------------
check_opens               'Validate output container and codec compatibility';
                          a file with no decodable video stream is an error,
                          never a silent pass ('Report unsupported streams or
                          metadata rather than silently dropping them').
check_frame_count         'Detect missing, duplicated, reordered frames' at
                          count level, with the section's inventory rule:
                          container metadata that disagrees with the decoded
                          count is reported as info ('container/frame-count
                          metadata is inventory only'), an error only against
                          a caller-supplied expectation.
check_monotonic_timestamps 'Preserve or intentionally transform frame
                          timestamps, time base, frame rate mode, and
                          duration' + 'Validate VFR behavior and avoid
                          silently forcing CFR' + 'Detect ... incorrectly
                          timestamped frames' (gaps, duplicates, backward
                          PTS, VFR pattern).
check_duration            'Check audio/video synchronization and output
                          duration' (the duration half: decoded last_pts +
                          median delta vs container duration vs expected).
check_dimensions          'Detect missing, duplicated, reordered, or
                          incorrectly timestamped frames' (mid-stream
                          geometry corruption) + container compatibility.
check_pixel_format        'Preserve or correctly convert color range, matrix,
                          primaries, transfer characteristics, bit depth,
                          chroma subsampling, rotation, and pixel format'
                          (the cv2-scoped engine sees only pix_fmt today;
                          a chroma-subsampled input is disclosed as a warning
                          because framewise SR upsamples luma detail while
                          chroma stays bounded by the subsampled grid).
check_scene_integrity     'Detect missing, duplicated, reordered, or
                          incorrectly timestamped frames' at content level
                          (mean-hash order comparison output-vs-input) and
                          the scene-boundary half of 'Verify scene-cut
                          handling and interpolation boundaries'.
check_av_sync             'Check audio/video synchronization and output
                          duration' (the sync half) + 'Preserve audio and
                          subtitle streams when requested and supported' /
                          'Report ... rather than silently dropping them'
                          (a missing audio stream is reported as info, not
                          dropped silently).

Design rules inherited from section 15.8 and the engine's world
----------------------------------------------------------------
- Container metadata is inventory only: metadata-vs-decoded disagreement is
  an info result (the engine's result dict logs the same caveat for frame
  counts), an error only when a caller-supplied expectation mismatches.
- VFR sources are measured, not forced: a VFR pattern is an info result
  ('VFR source', passed=True) - never an error - because silently forcing
  CFR on VFR input is what sections 15.3/15.8 forbid, and the current
  cv2-scoped engine documents VFR retiming as a known gap. Gap detection
  widens its threshold on sources classified as VFR so legitimate variable
  deltas are not flagged as missing frames; true duplicates (a delta far
  below even the smallest legitimate interval) still are.
- Skip semantics: a check that cannot see the answer (file does not open,
  av missing, no audio stream, no output path to compare) returns
  passed=None with severity 'info' rather than guessing.

Known limitation: every ground-truth check decodes the whole file into
memory (frames or a PTS list). That is the honest price of decode-verified
validation and is fine for the clip-scale files the engine QA path feeds
it; do not point it at a feature film.
"""

import cv2
import dataclasses
import os
import statistics
from collections import Counter
from typing import Optional

try:  # PyAV is optional; every dependent check degrades to a skip without it
    import av as _av
except ImportError:  # pragma: no cover - exercised only on av-less installs
    _av = None

SEVERITY_ERROR = 'error'
SEVERITY_WARNING = 'warning'
SEVERITY_INFO = 'info'

#: Order of the default validate_video() checklist.
DEFAULT_CHECKS = (
    'opens',
    'frame_count',
    'monotonic_timestamps',
    'duration',
    'dimensions',
    'pixel_format',
    'scene_integrity',
    'av_sync',
)

#: 8x8 gray mean-threshold hash (aHash): 64 content bits per frame.
HASH_SIZE = 8
#: Hamming bits a re-encoded output frame may differ from its input frame
#: and still count as the same content (mp4v/h264 keep large flat regions
#: within a couple of bits; a genuinely different frame diverges by tens).
HASH_MATCH_MAX_BITS = 16
#: A/V duration mismatch beyond this many seconds is a sync error.
AV_SYNC_TOLERANCE_S = 0.25
#: Duplicate timestamp signature: delta < 0.25x the median frame delta.
DUPLICATE_RATIO = 0.25
#: Missing-frame signature on a CFR source: gap > 1.5x the median delta.
MISSING_RATIO = 1.5
#: Missing-frame threshold on a source classified VFR (legitimate variable
#: deltas must not be flagged; a real dropout is far larger than this).
MISSING_RATIO_VFR = 3.0
#: VFR classification: more than 20% of deltas deviating more than 20% from
#: the median delta ('deltas non-uniform beyond 20%').
IRREGULAR_DEVIATION = 0.2
IRREGULAR_FRACTION = 0.2

#: Pix formats whose name implies chroma subsampling (4:2:0/4:2:2/4:1:1 and
#: packed/planar variants). Framewise SR on such inputs upsamples luma
#: detail while chroma stays bounded by the subsampled grid.
CHROMA_SUBSAMPLED_PIX_FMTS = frozenset((
    'yuv420p',
    'yuvj420p',
    'yuv411p',
    'yuv410p',
    'yuv422p',
    'yuvj422p',
    'nv12',
    'nv21',
    'nv16',
    'nv24',
    'p010le',
    'p010be',
    'p016le',
    'p016be',
    'yuyv422',
    'uyvy422',
    'yvyu422',
    'gray',
))


@dataclasses.dataclass
class CheckResult:
    """Outcome of one validation check (see the module docstring for the
    field contract consumed by the C-wave integration test)."""

    name: str
    passed: Optional[bool]
    severity: str
    detail: str
    metrics: dict = dataclasses.field(default_factory=dict)

    def as_dict(self) -> dict:
        """Plain-dict view for manifests and JSON reporting."""
        return dataclasses.asdict(self)


def failed(results) -> list:
    """The CheckResults with passed is False (the ones that block a release)."""
    return [r for r in results if r.passed is False]


def _open_capture(path):
    """cv2.VideoCapture that returns None instead of a dead handle."""
    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        return cap
    cap.release()
    return None


def _decode_cv(path):
    """Decode every frame with cv2.

    Returns (frames, meta) where meta carries the container metadata cv2
    exposes (fps, width, height, frame_count - inventory only, never ground
    truth). Returns (None, {}) when the file does not open.
    """
    cap = _open_capture(path)
    if cap is None:
        return None, {}
    meta = {
        'fps': float(cap.get(cv2.CAP_PROP_FPS)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, meta


def _probe_av(path):
    """One-pass PyAV probe: video PTS list, pix_fmt inventory, durations.

    Returns None when PyAV is missing or the file cannot be opened. The PTS
    list is in presentation order (the decoder reorders B-frame packets), in
    seconds. Audio duration prefers the stream duration and falls back to
    decoding the audio frames' end time.
    """
    if _av is None:
        return None
    try:
        with _av.open(path) as container:
            video_streams = list(container.streams.video)
            audio_streams = list(container.streams.audio)
            vstream = video_streams[0] if video_streams else None
            pts = []
            pix_fmts = Counter()
            audio_end = None
            if video_streams and audio_streams:
                decoded = container.decode(video=0, audio=0)
            elif video_streams:
                decoded = container.decode(video=0)
            else:
                decoded = iter(())
            for frame in decoded:
                if isinstance(frame, _av.VideoFrame):
                    if frame.pts is not None:
                        tb = frame.time_base or vstream.time_base
                        pts.append(float(frame.pts * tb))
                    fmt = frame.format
                    name = fmt.name if hasattr(fmt, 'name') else _av.VideoFormat(fmt).name
                    pix_fmts[name] += 1
                elif isinstance(frame, _av.AudioFrame) and frame.pts is not None and frame.samples:
                    astream = audio_streams[0]
                    tb = frame.time_base or astream.time_base
                    rate = float(frame.sample_rate) or 1.0
                    end = float(frame.pts * tb) + frame.samples / rate
                    audio_end = end if audio_end is None else max(audio_end, end)

            def _stream_duration_s(stream):
                if stream is None or stream.duration is None or stream.time_base is None:
                    return None
                return float(stream.duration * stream.time_base)

            audio_duration = _stream_duration_s(audio_streams[0] if audio_streams else None)
            if audio_duration is None:
                audio_duration = audio_end
            return {
                'pts': pts,
                'pix_fmts': dict(pix_fmts),
                'container_duration':
                (float(container.duration) / float(_av.time_base) if container.duration else None),
                'video_stream_duration': _stream_duration_s(vstream),
                'audio_duration': audio_duration,
                'has_audio': bool(audio_streams),
            }
    except Exception:  # noqa: BLE001 - probe failures become skip/info results
        return None


def _median_delta_s(pts):
    """Median of consecutive PTS deltas in seconds, or None if undefined."""
    if len(pts) < 2:
        return None
    return statistics.median([b - a for a, b in zip(pts, pts[1:])])


def check_opens(path) -> CheckResult:
    """Container opens and a decodable video stream exists (error otherwise).

    Implements the section 15.8 'validate output container and codec
    compatibility' bullet; cv2-scoped, no av required.
    """
    cap = _open_capture(path)
    if cap is None:
        return CheckResult(
            'opens', False, SEVERITY_ERROR,
            f'cv2.VideoCapture could not open {path} - the file is missing, unreadable, '
            f'or has no decodable video stream.', {
                'path': str(path),
                'container': os.path.splitext(path)[1]
            })
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    meta_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if width <= 0 or height <= 0:
        return CheckResult('opens', False, SEVERITY_ERROR, f'{path} opens but exposes no decodable video stream '
                           f'(width={width}, height={height}).', {
                               'path': str(path),
                               'container': os.path.splitext(path)[1],
                               'width': width,
                               'height': height,
                               'fps': fps
                           })
    return CheckResult(
        'opens', True, SEVERITY_INFO, f'{path} opens with a decodable video stream: {width}x{height} @ {fps:g} fps, '
        f'~{meta_frames} frames per container metadata (inventory only).', {
            'path': str(path),
            'container': os.path.splitext(path)[1],
            'width': width,
            'height': height,
            'fps': fps,
            'frame_count_metadata': meta_frames
        })


def check_frame_count(path, expected=None) -> CheckResult:
    """Decoded frame count vs container metadata vs caller expectation.

    Container metadata that disagrees with the decoded count is reported as
    info - container/frame-count metadata is inventory only (section 15.8);
    only a mismatch against `expected` is an error. This is the count-level
    half of the 'detect missing, duplicated, reordered frames' bullet.
    """
    frames, meta = _decode_cv(path)
    if frames is None:
        return CheckResult(
            'frame_count', None, SEVERITY_INFO, f'skipped: {path} does not open in cv2.VideoCapture - see the '
            f'check_opens result for the error detail.', {'path': str(path)})
    decoded = len(frames)
    meta_frames = meta.get('frame_count', 0)
    metrics = {'decoded': decoded, 'container_metadata': meta_frames, 'expected': expected}
    if expected is not None and decoded != expected:
        return CheckResult(
            'frame_count', False, SEVERITY_ERROR,
            f'decoded frame count {decoded} != expected {expected}: frames are missing or '
            f'duplicated relative to what the pipeline was asked to produce.', metrics)
    if meta_frames <= 0:
        return CheckResult(
            'frame_count', True, SEVERITY_INFO,
            f'container metadata reports {meta_frames} frames (unavailable or unreliable); '
            f'decoded ground truth: {decoded} frames.', metrics)
    if meta_frames != decoded:
        return CheckResult(
            'frame_count', True, SEVERITY_INFO,
            f'container metadata reports {meta_frames} frames but {decoded} decode - '
            f'container/frame-count metadata is inventory only (section 15.8); '
            f'the decoded count is ground truth.', metrics)
    return CheckResult('frame_count', True, SEVERITY_INFO,
                       f'decoded {decoded} frames; container metadata agrees ({meta_frames}).', metrics)


def check_monotonic_timestamps(path, use_av=True) -> CheckResult:
    """Decode PTS and classify gaps, duplicates, backward stamps, and VFR.

    Signatures (deltas between consecutive presentation timestamps):
      DUPLICATED  - delta < 0.25x the median delta (a frame sharing its
                    predecessor's timestamp)
      MISSING     - gap > 1.5x the median delta on a CFR source; widened to
                    3x on a source classified VFR so legitimate variable
                    deltas are not flagged
      IRREGULAR   - more than 20% of deltas deviating more than 20% from the
                    median -> VFR source, reported as info ('VFR source',
                    passed=True), never an error: section 15.8 requires
                    validating VFR behavior without silently forcing CFR
      backward    - negative delta -> non-monotonic PTS, an error

    Uses PyAV when importable (and use_av=True); falls back to cv2 frame
    indices with an 'av-missing' info result - those are monotonic by
    construction, so PTS-level anomalies are then simply invisible.
    """
    if not use_av or _av is None:
        frames, meta = _decode_cv(path)
        if frames is None:
            return CheckResult('monotonic_timestamps', None, SEVERITY_INFO,
                               f'skipped: {path} does not open in cv2.VideoCapture.', {
                                   'path': str(path),
                                   'mode': 'cv2-frame-indices'
                               })
        return CheckResult(
            'monotonic_timestamps', True, SEVERITY_INFO,
            f'av-missing: only cv2 frame indices validated (monotonic by construction, '
            f'{len(frames)} frames); PTS-level gap/duplicate/VFR detection was NOT '
            f'performed. Install PyAV (pip install av) for full coverage.', {
                'path': str(path),
                'mode': 'cv2-frame-indices',
                'frames': len(frames)
            })

    probe = _probe_av(path)
    if probe is None:
        return CheckResult('monotonic_timestamps', None, SEVERITY_INFO,
                           f'skipped: timestamps of {path} could not be decoded via PyAV.', {
                               'path': str(path),
                               'mode': 'av-pts'
                           })
    pts = probe['pts']
    metrics = {'path': str(path), 'mode': 'av-pts', 'frames': len(pts)}
    if len(pts) < 3:
        metrics.update({'median_delta_s': None, 'vfr': False})
        return CheckResult(
            'monotonic_timestamps', True, SEVERITY_INFO,
            f'{len(pts)} decodable frame(s) - too few to profile timestamps; '
            f'nothing anomalous found.', metrics)

    deltas = [b - a for a, b in zip(pts, pts[1:])]
    median = statistics.median(deltas)
    deviations = [abs(d - median) for d in deltas]
    irregular_fraction = (sum(1 for dev in deviations if dev > IRREGULAR_DEVIATION * median) / len(deltas))
    irregular = irregular_fraction > IRREGULAR_FRACTION

    backward = [i + 1 for i, d in enumerate(deltas) if d < 0]
    dup_threshold = DUPLICATE_RATIO * median
    if irregular:
        positive = [d for d in deltas if d > 0]
        if positive:
            # On a VFR source a small delta is legitimate; only a delta far
            # below even the smallest legitimate interval is a duplicate.
            dup_threshold = min(dup_threshold, 0.5 * min(positive))
    duplicated = [i + 1 for i, d in enumerate(deltas) if 0 <= d < dup_threshold]
    missing_ratio = MISSING_RATIO_VFR if irregular else MISSING_RATIO
    missing = [i + 1 for i, d in enumerate(deltas) if d > missing_ratio * median]

    metrics.update({
        'median_delta_s': median,
        'vfr': irregular,
        'irregular_fraction': irregular_fraction,
        'duplicate_frame_indices': duplicated,
        'missing_frame_indices': missing,
        'backward_frame_indices': backward,
        'duplicate_ratio': DUPLICATE_RATIO,
        'missing_ratio': missing_ratio,
    })

    problems = []
    if duplicated:
        problems.append(f"DUPLICATED at output frames {duplicated} (delta < {dup_threshold:.6f}s, "
                        f"< {DUPLICATE_RATIO:g}x the median delta)")
    if missing:
        problems.append(f"MISSING at output frames {missing} (gap > {missing_ratio:g}x the median "
                        f"delta {median:.6f}s)")
    if backward:
        problems.append(f'NON-MONOTONIC (backward PTS) at output frames {backward}')
    if problems:
        note = (' source classified VFR, VFR-tolerant thresholds applied' if irregular else '')
        return CheckResult('monotonic_timestamps', False, SEVERITY_ERROR,
                           f'timestamp anomalies in {path}{note}: ' + '; '.join(problems) + '.', metrics)
    if irregular:
        return CheckResult(
            'monotonic_timestamps', True, SEVERITY_INFO,
            f'VFR source: {irregular_fraction:.0%} of frame deltas deviate more than '
            f'{IRREGULAR_DEVIATION:.0%} from the median - timestamps are non-uniform, '
            f'but no gaps or duplicates were detected. Reported as info, not error: '
            f'section 15.8 requires validating VFR behavior without silently forcing CFR.', metrics)
    max_dev = max(deviations) / median if median else 0.0
    return CheckResult(
        'monotonic_timestamps', True, SEVERITY_INFO,
        f'CFR: {len(deltas)} frame deltas uniform (median {median:.6f}s, max deviation '
        f'{max_dev:.1%}); no gaps, duplicates, or backward PTS.', metrics)


def check_duration(path, expected_seconds=None, tolerance=0.1) -> CheckResult:
    """Decoded duration (last_pts + median delta) vs container vs expected.

    The duration half of the section 15.8 'check audio/video synchronization
    and output duration' bullet. `tolerance` is relative to the expectation
    (0.1 = +/-10%). Container/stream durations that disagree with the decoded
    duration are noted as info (inventory only), never an error. Without
    PyAV the decoded duration falls back to frames/fps via cv2.
    """
    decoded = None
    method = None
    container_dur = None
    stream_dur = None
    probe = _probe_av(path) if _av is not None else None
    if probe is not None:
        pts = probe['pts']
        median = _median_delta_s(pts) if pts else None
        if pts and median is not None:
            decoded = pts[-1] + median
            method = 'av: last_pts + median delta'
        elif probe['video_stream_duration'] is not None:
            decoded = probe['video_stream_duration']
            method = 'av: video stream duration (too few PTS to profile deltas)'
        container_dur = probe['container_duration']
        stream_dur = probe['video_stream_duration']
    else:
        frames, meta = _decode_cv(path)
        if frames is None:
            return CheckResult('duration', None, SEVERITY_INFO, f'skipped: {path} does not open in cv2.VideoCapture.', {
                'path': str(path),
                'method': 'cv2-fallback'
            })
        fps = meta.get('fps', 0.0)
        if fps <= 0:
            return CheckResult('duration', None, SEVERITY_INFO,
                               f'skipped: no usable container fps for {path} - duration undeterminable.', {
                                   'path': str(path),
                                   'method': 'cv2-fallback'
                               })
        decoded = len(frames) / fps
        method = f'cv2 fallback: {len(frames)} frames / {fps:g} fps'

    metrics = {
        'decoded_duration_s': decoded,
        'container_duration_s': container_dur,
        'video_stream_duration_s': stream_dur,
        'expected_seconds': expected_seconds,
        'tolerance': tolerance,
        'method': method,
    }
    notes = []
    if expected_seconds is not None and expected_seconds > 0 and decoded is not None:
        rel_err = abs(decoded - expected_seconds) / expected_seconds
        metrics['relative_error'] = rel_err
        if rel_err > tolerance:
            return CheckResult(
                'duration', False, SEVERITY_ERROR, f'decoded duration {decoded:.3f}s differs from expected '
                f'{expected_seconds:.3f}s by {rel_err:.1%} > tolerance {tolerance:.0%} '
                f'({method}).', metrics)
        notes.append(f'decoded duration matches expectation within {tolerance:.0%}')
    if container_dur is not None and decoded is not None:
        drift = abs(container_dur - decoded)
        if drift > max(tolerance * max(decoded, 0.1), 0.05):
            notes.append(f'container duration {container_dur:.3f}s disagrees with decoded '
                         f'{decoded:.3f}s - container metadata is inventory only (section 15.8)')
    detail = f'duration {decoded:.3f}s ({method})'
    if container_dur is not None:
        detail += f', container {container_dur:.3f}s'
    if stream_dur is not None:
        detail += f', video stream {stream_dur:.3f}s'
    if expected_seconds is not None:
        detail += f', expected {expected_seconds:.3f}s +/- {tolerance:.0%}'
    if notes:
        detail += ' - ' + '; '.join(notes)
    return CheckResult('duration', True, SEVERITY_INFO, detail, metrics)


def check_dimensions(path, expected_wh=None) -> CheckResult:
    """All decoded frames share one size; frame 0 optionally vs expectation.

    Guards the 'detect missing, duplicated, reordered, or incorrectly
    timestamped frames' bullet against mid-stream geometry corruption and
    validates the container geometry against a caller expectation.
    """
    frames, meta = _decode_cv(path)
    if frames is None:
        return CheckResult('dimensions', None, SEVERITY_INFO, f'skipped: {path} does not open in cv2.VideoCapture.',
                           {'path': str(path)})
    sizes = [(f.shape[1], f.shape[0]) for f in frames]
    first = sizes[0]
    changed_at = next((i for i, s in enumerate(sizes) if s != first), None)
    metrics = {
        'width': first[0],
        'height': first[1],
        'frames': len(frames),
        'n_distinct_sizes': len(set(sizes)),
        'first_change_index': changed_at,
    }
    if changed_at is not None:
        return CheckResult(
            'dimensions', False, SEVERITY_ERROR,
            f'frames are not all the same size: frame 0 is {first[0]}x{first[1]} but '
            f'frame {changed_at} is {sizes[changed_at][0]}x{sizes[changed_at][1]} - '
            f'mid-stream geometry change or corrupted stream.', metrics)
    if expected_wh is not None and first != tuple(expected_wh):
        return CheckResult('dimensions', False, SEVERITY_ERROR, f'frame 0 is {first[0]}x{first[1]}, expected '
                           f'{expected_wh[0]}x{expected_wh[1]}.', metrics)
    detail = f'all {len(frames)} frames are {first[0]}x{first[1]}'
    if expected_wh is not None:
        detail += f', matching the expected {expected_wh[0]}x{expected_wh[1]}'
    return CheckResult('dimensions', True, SEVERITY_INFO, detail + '.', metrics)


def check_pixel_format(path) -> CheckResult:
    """Pix_fmt inventory; warning on chroma-subsampled input pix_fmt.

    Implements the 'preserve or correctly convert ... chroma subsampling ...
    pixel format' bullet as far as the cv2-scoped engine can see it: a 4:2:0
    style input means the framewise SR pipeline (decode to BGR, enhance,
    re-encode) upsamples luma detail while chroma stays bounded by the
    subsampled grid - disclosed as a warning, not judged as an error.
    Requires PyAV; degrades to an 'av-missing' skip without it.
    """
    if _av is None:
        return CheckResult('pixel_format', None, SEVERITY_INFO,
                           "av-missing: pixel format inventory needs PyAV ('pip install av'); skipped.", {
                               'path': str(path),
                               'mode': 'av'
                           })
    probe = _probe_av(path)
    if probe is None:
        return CheckResult('pixel_format', None, SEVERITY_INFO,
                           f'skipped: pixel formats of {path} could not be decoded via PyAV.', {
                               'path': str(path),
                               'mode': 'av'
                           })
    inventory = probe['pix_fmts']
    metrics = {'path': str(path), 'mode': 'av', 'pix_fmts': inventory, 'chroma_subsampled': None}
    if not inventory:
        return CheckResult('pixel_format', None, SEVERITY_INFO, f'skipped: no decodable video frames in {path}.',
                           metrics)
    names = sorted(inventory)
    subsampled = all(name in CHROMA_SUBSAMPLED_PIX_FMTS for name in names)
    metrics['chroma_subsampled'] = subsampled
    if subsampled:
        return CheckResult(
            'pixel_format', True, SEVERITY_WARNING,
            f"input decodes as {', '.join(names)} - chroma-subsampled pix_fmt: chroma is "
            f'stored at reduced resolution, so the framewise SR pipeline (decode to BGR, '
            f'enhance, re-encode) upsamples luma detail while chroma detail stays bounded '
            f'by the subsampled grid. Section 15.8 requires this transformation to be '
            f'intentional and documented, hence a warning rather than an error.', metrics)
    return CheckResult(
        'pixel_format', True, SEVERITY_INFO, f"input decodes as {', '.join(names)} - full-resolution or RGB chroma; "
        f'no chroma-subsampling caveat.', metrics)


def _mean_hash(frame, size_wh=None) -> int:
    """8x8 gray mean-threshold hash (aHash) of a BGR frame, packed as an int.

    When `size_wh` is given (SR outputs are larger than their input), the
    frame is first downscaled to that size with INTER_AREA so output and
    input frames hash comparably.
    """
    if size_wh is not None and (frame.shape[1], frame.shape[0]) != tuple(size_wh):
        frame = cv2.resize(frame, tuple(size_wh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (HASH_SIZE, HASH_SIZE), interpolation=cv2.INTER_AREA)
    bits = (small > small.mean()).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count('1')


def check_scene_integrity(path_a, path_b=None, max_hamming_bits=HASH_MATCH_MAX_BITS) -> CheckResult:
    """Output frames must match input frames in ORDER (1:1 mean-hash compare).

    The content-level half of the section 15.8 'detect missing, duplicated,
    reordered, or incorrectly timestamped frames' bullet (and the boundary
    half of the scene-cut bullet): per-frame 8x8 mean hashes are compared
    input vs output in sequence order, so reordering, duplication, and loss
    all surface as errors with the first bad frame index in metrics. For SR
    outputs (larger frames), the output frame is downscaled to the input
    frame size before hashing. A pure 1:1 compare cannot tell WHICH of the
    three happened from one result alone - the metrics carry the evidence
    (count mismatch vs first divergent index).
    """
    if path_b is None:
        return CheckResult(
            'scene_integrity', None, SEVERITY_INFO,
            f'skipped: no output path given - nothing to compare {path_a} against '
            f'(pass the enhanced output as path_b).', {'path_a': str(path_a)})
    frames_a, _ = _decode_cv(path_a)
    frames_b, _ = _decode_cv(path_b)
    if frames_a is None or frames_b is None:
        missing = path_a if frames_a is None else path_b
        return CheckResult('scene_integrity', None, SEVERITY_INFO,
                           f'skipped: {missing} does not open in cv2.VideoCapture.', {
                               'path_a': str(path_a),
                               'path_b': str(path_b)
                           })
    if not frames_a or not frames_b:
        return CheckResult(
            'scene_integrity', False, SEVERITY_ERROR,
            f'no frames decoded from {"path_a" if not frames_a else "path_b"} - '
            f'cannot verify content order.', {
                'path_a': str(path_a),
                'path_b': str(path_b),
                'frames_input': len(frames_a),
                'frames_output': len(frames_b)
            })

    in_wh = (frames_a[0].shape[1], frames_a[0].shape[0])
    downscaled = (frames_b[0].shape[1], frames_b[0].shape[0]) != in_wh
    hashes_a = [_mean_hash(f) for f in frames_a]
    hashes_b = [_mean_hash(f, size_wh=in_wh) for f in frames_b]

    metrics = {
        'path_a': str(path_a),
        'path_b': str(path_b),
        'frames_input': len(frames_a),
        'frames_output': len(frames_b),
        'hash': f'{HASH_SIZE}x{HASH_SIZE} mean-threshold (aHash), {HASH_SIZE * HASH_SIZE} bits',
        'max_hamming_bits': max_hamming_bits,
        'downscaled_to_wh': list(in_wh) if downscaled else None,
    }
    if len(frames_a) != len(frames_b):
        return CheckResult(
            'scene_integrity', False, SEVERITY_ERROR,
            f'frame count differs: input has {len(frames_a)} frames, output has '
            f'{len(frames_b)} - missing or duplicated frames in the output '
            f'(content-order comparison impossible 1:1).', metrics)
    first_bad = next((i for i, (a, b) in enumerate(zip(hashes_a, hashes_b)) if _hamming(a, b) > max_hamming_bits), None)
    max_hamming = max(_hamming(a, b) for a, b in zip(hashes_a, hashes_b))
    metrics['max_hamming_bits_seen'] = max_hamming
    if first_bad is not None:
        metrics['first_bad_frame_index'] = first_bad
        metrics['hamming_bits_at_first_bad'] = _hamming(hashes_a[first_bad], hashes_b[first_bad])
        return CheckResult(
            'scene_integrity', False, SEVERITY_ERROR,
            f'output frame {first_bad} does not match input frame {first_bad} '
            f'(hamming {metrics["hamming_bits_at_first_bad"]}/{HASH_SIZE * HASH_SIZE} bits '
            f'> {max_hamming_bits}) - reordered, duplicated, or altered content; '
            f'all earlier frames match in order.', metrics)
    return CheckResult(
        'scene_integrity', True, SEVERITY_INFO, f'all {len(frames_a)} output frames match input frames in order '
        f'(max hamming {max_hamming}/{HASH_SIZE * HASH_SIZE} bits, threshold '
        f'{max_hamming_bits}' + (f'; output downscaled to {in_wh[0]}x{in_wh[1]} before hashing' if downscaled else '') +
        ').', metrics)


def check_av_sync(path, expected_has_audio=None) -> CheckResult:
    """Audio duration vs video duration within 0.25s (error otherwise).

    The sync half of the section 15.8 'check audio/video synchronization and
    output duration' bullet, plus the 'preserve audio ... when requested'
    bullet: with no audio stream the result is passed=None info ('no audio
    stream') - reported, never silently dropped - and a caller expectation
    of has_audio=True/False that contradicts the stream list is an error.
    Requires PyAV; degrades to an 'av-missing' skip without it.
    """
    if _av is None:
        return CheckResult('av_sync', None, SEVERITY_INFO,
                           "av-missing: A/V sync needs PyAV ('pip install av'); skipped.", {
                               'path': str(path),
                               'mode': 'av'
                           })
    probe = _probe_av(path)
    if probe is None:
        return CheckResult('av_sync', None, SEVERITY_INFO, f'skipped: {path} could not be probed via PyAV.', {
            'path': str(path),
            'mode': 'av'
        })
    has_audio = probe['has_audio']
    metrics = {'path': str(path), 'mode': 'av', 'has_audio': has_audio, 'tolerance_s': AV_SYNC_TOLERANCE_S}
    if expected_has_audio is not None and expected_has_audio != has_audio:
        audio_state = 'an audio stream' if has_audio else 'no audio stream'
        return CheckResult(
            'av_sync', False, SEVERITY_ERROR, f'audio stream expectation mismatch: expected has_audio='
            f'{expected_has_audio}, found {audio_state} - section 15.8 requires '
            'audio streams to be preserved when requested, and reports of '
            'unsupported streams to be explicit.', metrics)
    if not has_audio:
        return CheckResult(
            'av_sync', None, SEVERITY_INFO, f'no audio stream in {path} - A/V sync not applicable; the absence is '
            f'reported here rather than silently dropped (section 15.8).', metrics)
    video_dur = None
    pts = probe['pts']
    median = _median_delta_s(pts) if pts else None
    if pts and median is not None:
        video_dur = pts[-1] + median
    elif probe['video_stream_duration'] is not None:
        video_dur = probe['video_stream_duration']
    audio_dur = probe['audio_duration']
    metrics['video_duration_s'] = video_dur
    metrics['audio_duration_s'] = audio_dur
    if video_dur is None or audio_dur is None:
        return CheckResult(
            'av_sync', None, SEVERITY_INFO, f'audio stream present in {path} but its duration or the video duration '
            f'is undeterminable - sync not verified.', metrics)
    drift = abs(audio_dur - video_dur)
    metrics['drift_s'] = drift
    if drift > AV_SYNC_TOLERANCE_S:
        return CheckResult(
            'av_sync', False, SEVERITY_ERROR, f'A/V desync in {path}: audio {audio_dur:.3f}s vs video {video_dur:.3f}s '
            f'(drift {drift:.3f}s > {AV_SYNC_TOLERANCE_S}s tolerance) - the audio '
            f'stream was not preserved at its original alignment.', metrics)
    return CheckResult(
        'av_sync', True, SEVERITY_INFO, f'audio {audio_dur:.3f}s vs video {video_dur:.3f}s (drift {drift:.3f}s within '
        f'{AV_SYNC_TOLERANCE_S}s) - A/V alignment preserved.', metrics)


def validate_video(input_path, checks=None, expected=None) -> list:
    """Run the section 15.8 checklist on one media file.

    Args:
        input_path: media file to validate.
        checks: check names to run, a subset of DEFAULT_CHECKS; None runs all
            of them in order. An unknown name is a caller-facing
            configuration error and raises ValueError.
        expected: optional expectations wired into the matching checks, with
            keys 'frame_count', 'duration_seconds', 'wh', 'has_audio'.

    Returns:
        list of CheckResult, one per requested check, in request order.
        Failed checks are exactly `failed(results)` (passed is False); skips
        are passed=None; advisories (pix_fmt warning, VFR note) keep
        passed=True with severity 'warning'/'info'.
    """
    expected = dict(expected or {})
    checks = list(DEFAULT_CHECKS) if checks is None else list(checks)
    unknown = [c for c in checks if c not in DEFAULT_CHECKS]
    if unknown:
        raise ValueError(f'Unknown check name(s) {unknown} - valid checks are {list(DEFAULT_CHECKS)}.')
    runners = {
        'opens': lambda: check_opens(input_path),
        'frame_count': lambda: check_frame_count(input_path, expected.get('frame_count')),
        'monotonic_timestamps': lambda: check_monotonic_timestamps(input_path),
        'duration': lambda: check_duration(input_path, expected.get('duration_seconds')),
        'dimensions': lambda: check_dimensions(input_path, expected_wh=expected.get('wh')),
        'pixel_format': lambda: check_pixel_format(input_path),
        'scene_integrity': lambda: check_scene_integrity(input_path),
        'av_sync': lambda: check_av_sync(input_path, expected.get('has_audio')),
    }
    return [runners[name]() for name in checks]
