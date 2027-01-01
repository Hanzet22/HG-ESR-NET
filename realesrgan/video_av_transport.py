"""
PyAV transport for the native video path - the timestamp and container
correctness slice of ROADMAP section 15.3, layered over the cv2 baseline.

The cv2-scoped engine (realesrgan/video_engine.py) is a constant-frame-rate
baseline: cv2 exposes no PTS access, so VFR sources are silently re-timed at
the source's average fps, and audio, rotation, and color metadata are
dropped. This module is the deeper media-API integration section 15.3 calls
for: it keeps a per-frame timestamp side channel through decode -> inference
-> encode instead of inventing constant frame timing, and it carries the
container-level metadata cv2 cannot express.

PyAV is an OPTIONAL transport. The module imports fine without the `av`
package (lazy import inside the functions); every public entry point raises
a clear RuntimeError naming `pip install av` when it is missing, and
cv2-based video_engine.process_video() remains the fallback path.

Memory design (same shape as video_engine, ROADMAP section 15.3 / 15.12)
------------------------------------------------------------------------
Sequential single-frame pipeline: decode one frame -> enhance it -> encode
it -> drop both references before the next decode. Audio is muxed lazily
from a separate read-only handle on the source: audio packets whose
presentation time is behind the current video frame are pulled and muxed on
the fly, so only a one-packet audio lookahead is ever buffered. No unbounded
queues, no whole-video materialization, no per-frame image files.

Frame color convention
----------------------
FramePacket.frame is uint8 HxWx3 BGR - the cv2 convention that
RealESRGANer.enhance() already expects (video_engine feeds it cv2 BGR
frames). Decode uses to_ndarray(format='bgr24'); encode uses
VideoFrame.from_ndarray(format='bgr24'). Note this forces 8-bit color: a
10/12-bit source is converted to 8-bit at decode (the source pix_fmt is
still reported by probe_media).

What is preserved (verified against PyAV 19.1.0 / FFmpeg 7.1)
-------------------------------------------------------------
  - per-frame presentation timestamps: each encoded frame's pts is set from
    its pts_seconds in a 1/90000 time_base. VFR delta patterns survive the
    round trip exactly; the mux stage never invents constant timing - the
    specific thing section 15.3 forbids cv2 from doing.
  - duration: follows the preserved timestamps.
  - audio: stream-copied packet-level (no re-encode) when the source audio
    codec is in the output muxer's supported set; otherwise re-encoded to
    aac with a logged warning. Stream copy follows the SOURCE audio
    timeline, so callers that deliberately re-time video must re-time audio
    themselves (process_video_av passes source timestamps through, so its
    output stays in sync).
  - rotation: the display-matrix rotation read from the first decoded frame
    is re-written on the output stream via set_display_rotation.
  - color primaries / transfer characteristics / matrix coefficients /
    color range: copied from the source codec context when the source
    reports non-unspecified values.

What stays dropped (honest list for PyAV 19.1.0 + FFmpeg 7.1)
-------------------------------------------------------------
  - subtitle streams: inventoried by probe_media(), counted in
    side_data_dropped, never written.
  - frame-level side data beyond the display matrix (SEI_UNREGISTERED user
    data, closed captions, ...): observed during decode, reported by name
    in side_data_seen / side_data_dropped, not carried into the output.
  - chapters, attachments, and container-level metadata (handler names,
    encoder tags) are not propagated.
  - 10/12-bit sources are converted to 8-bit bgr24 (see color convention).
  - audio stream copy keeps source priming samples and timing verbatim; no
    edit-list-level alignment between re-timed video and copied audio.

Result contract
---------------
process_video_av() returns the same dict shape as
video_engine.process_video() (status 'completed' | 'partial' | 'failed',
frames_read, frames_written, elapsed, fps_in, fps_out, encoder,
throughput_fps, plus 'error' on failure) plus the timing fields duration_in,
duration_out, vfr_preserved (output pts deltas match the input within
tolerance), audio_copied (bool), side_data_carried, side_data_dropped.
A KeyboardInterrupt inside the stream is caught: the encoder is flushed and
the container trailer written so the partial file stays decodable, and the
result reports status 'partial' with the frames written so far.
"""

import logging
import numpy as np
import os
import time
from dataclasses import dataclass
from fractions import Fraction

logger = logging.getLogger('realesrgan.video_av_transport')

#: Encoding time base denominator for variable-timestamp sources. 90000 is
#: divisible by all common frame rates (12, 24, 25, 30, 30000/1001 ...), so
#: rounding a pts_seconds onto it costs at most 1/180000 s.
TIMESTAMP_TIMEBASE = 90000

#: ffmpeg color enums: 2 is 'unspecified' for primaries/transfer/matrix and
#: 0 is 'unspecified' for range; anything else is worth carrying.
_COLOR_UNSPECIFIED = (0, 2)


def _ensure_av():
    """Import av lazily; raise a clear RuntimeError when it is missing.

    The module must stay importable without PyAV - only these transport
    entry points need it.
    """
    try:
        import av
    except ImportError as e:
        raise RuntimeError('PyAV (av) is not installed - install it with `pip install av` to '
                           'use the AV transport (probe_media / decode_frames / encode_frames / '
                           'process_video_av). The cv2-based realesrgan.video_engine remains '
                           'available without it.') from e
    return av


@dataclass
class FramePacket:
    """One decoded video frame plus its timestamp side channel.

    frame: uint8 HxWx3 BGR array (cv2 convention, matches
        RealESRGANer.enhance() input).
    pts: presentation timestamp in the source stream time_base units
        (None when the container carries none).
    pts_seconds: pts converted through the stream time_base, in seconds.
    duration: this frame's presentation duration in seconds when the
        container provides it, else None.
    is_keyframe: whether the frame is an intra/key frame.
    rotation: display rotation in degrees carried on the frame (None when
        the source has none); encode_frames() re-applies the first seen.
    """

    frame: np.ndarray
    pts: int | None = None
    pts_seconds: float | None = None
    duration: float | None = None
    is_keyframe: bool = False
    rotation: float | None = None


def _stream_seconds(stream):
    """Stream duration converted to seconds, or None when not reported."""
    if stream.duration is None or not stream.time_base:
        return None
    return float(stream.duration) * float(stream.time_base)


def _first_frame_rotation(container, stream):
    """Rotation in degrees from the first decoded frame, else None.

    PyAV 19 exposes the display matrix at frame level only (no stream-level
    side data in this build), so this decodes one frame.
    """
    try:
        for frame in container.decode(stream):
            return float(getattr(frame, 'rotation', 0) or 0)
    except Exception:  # noqa: BLE001 - rotation is best-effort inventory
        return None
    return None


def probe_media(input_path):
    """Inventory a media file: container format, streams, timing metadata.

    This is the section 15.3 'media metadata inventory' - read-only. It
    decodes at most one frame (to read the display rotation; PyAV 19 only
    exposes rotation on frames).

    Returns a dict with:
      format_name, format_long_name, duration (seconds or None), start_time
      (seconds), bit_rate, size, container_metadata, and streams (list of
      per-stream dicts, in stream order), plus n_video_streams /
      n_audio_streams / n_subtitle_streams conveniences.

    Video stream keys: index, type, codec, profile, pix_fmt, width, height,
    fps_avg (stream average rate or None), frame_count_estimate (container
    metadata, NOT ground truth - streams commonly report 0 or a lie),
    time_base, duration, start_time, bit_rate, rotation (degrees), color
    (dict primaries/transfer/matrix/range as raw ffmpeg enum ints; 2 ==
    unspecified for the first three, 0 for range).

    Audio stream keys: index, type, codec, sample_rate, channels, layout,
    sample_fmt, time_base, duration, bit_rate.

    Any other stream (subtitle, data, attachment): index, type, codec.
    """
    av = _ensure_av()
    container = av.open(input_path)
    try:
        streams = []
        for s in container.streams:
            cc = s.codec_context
            entry = {'index': int(s.index), 'type': s.type, 'codec': cc.name}
            if s.type == 'video':
                avg = s.average_rate
                start_time = None
                if s.start_time is not None and s.time_base:
                    start_time = float(s.start_time) * float(s.time_base)
                entry.update({
                    'profile': cc.profile,
                    'pix_fmt': str(cc.pix_fmt),
                    'width': int(cc.width),
                    'height': int(cc.height),
                    'fps_avg': float(avg) if avg else None,
                    'frame_count_estimate': int(s.frames) if s.frames else None,
                    'time_base': str(s.time_base) if s.time_base else None,
                    'duration': _stream_seconds(s),
                    'start_time': start_time,
                    'bit_rate': getattr(cc, 'bit_rate', None),
                    'rotation': _first_frame_rotation(container, s),
                    'color': {
                        'primaries': cc.color_primaries,
                        'transfer': cc.color_trc,
                        'matrix': cc.colorspace,
                        'range': cc.color_range,
                    },
                })
            elif s.type == 'audio':
                entry.update({
                    'sample_rate': int(cc.rate),
                    'channels': int(cc.channels),
                    'layout': cc.layout.name,
                    'sample_fmt': str(cc.format.name),
                    'time_base': str(s.time_base) if s.time_base else None,
                    'duration': _stream_seconds(s),
                    'bit_rate': getattr(cc, 'bit_rate', None),
                })
            streams.append(entry)
        duration = container.duration
        start_time = container.start_time
        return {
            'format_name': container.format.name,
            'format_long_name': container.format.long_name,
            'duration': duration / 1e6 if duration else None,
            'start_time': start_time / 1e6 if start_time is not None else None,
            'bit_rate': container.bit_rate,
            'size': os.path.getsize(input_path) if os.path.isfile(input_path) else None,
            'container_metadata': dict(container.metadata),
            'streams': streams,
            'n_video_streams': sum(1 for s in streams if s['type'] == 'video'),
            'n_audio_streams': sum(1 for s in streams if s['type'] == 'audio'),
            'n_subtitle_streams': sum(1 for s in streams if s['type'] == 'subtitle'),
        }
    finally:
        container.close()


class _FrameDecoder:
    """Iterator of FramePacket with the accumulated timestamp side channel.

    Built by decode_frames(); not part of the public surface. The iterator
    object carries live state a consumer can inspect mid-stream:
    timestamps_seconds (every pts_seconds yielded so far - check
    monotonicity / VFR on it), frames_read, rotation (once the first
    rotated frame passes), side_data_seen (names of frame-level side data).
    """

    def __init__(self, input_path):
        av = _ensure_av()
        self._container = av.open(input_path)
        videos = self._container.streams.video
        if not videos:
            self._container.close()
            raise ValueError(f'No video stream in {input_path} - nothing for decode_frames to yield.')
        self._stream = videos[0]
        cc = self._stream.codec_context
        self.codec = cc.name
        self.width = int(cc.width)
        self.height = int(cc.height)
        self.pix_fmt = str(cc.pix_fmt)
        self.time_base = float(self._stream.time_base) if self._stream.time_base else None
        avg = self._stream.average_rate
        self.fps_avg = float(avg) if avg else None
        self.rotation = None
        self.side_data_seen = set()
        self.timestamps_seconds = []
        self.frames_read = 0
        self._frames = self._container.decode(self._stream)
        self._closed = False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            frame = next(self._frames)
        except BaseException:
            self.close()
            raise
        self.frames_read += 1
        pts_seconds = float(frame.time) if frame.time is not None else None
        duration = None
        if frame.duration is not None and self.time_base:
            duration = float(frame.duration) * self.time_base
        for sd_type in frame.side_data.keys():
            self.side_data_seen.add(getattr(sd_type, 'name', str(sd_type)))
        rot = getattr(frame, 'rotation', 0)
        if self.rotation is None and rot:
            self.rotation = float(rot)
        self.timestamps_seconds.append(pts_seconds)
        return FramePacket(
            frame=frame.to_ndarray(format='bgr24'),
            pts=frame.pts,
            pts_seconds=pts_seconds,
            duration=duration,
            is_keyframe=bool(frame.key_frame),
            rotation=float(rot) if rot else None,
        )

    def close(self):
        """Release the source container (idempotent)."""
        if getattr(self, '_closed', True):
            return  # __init__ never finished - nothing to release
        self._closed = True
        try:
            self._container.close()
        except Exception:  # noqa: BLE001 - best-effort release  # nosec B110 - close must never raise during cleanup
            pass

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - never raise from __del__  # nosec B110 - destructors must not raise
            pass


def decode_frames(input_path):
    """Open input_path for incremental video decode.

    Returns an iterator of FramePacket (uint8 HxWx3 BGR frames with pts,
    pts_seconds, duration, is_keyframe). The returned object also exposes:

      - timestamps_seconds: list of every pts_seconds yielded so far - the
        consumer can check monotonicity / VFR on it mid-stream;
      - rotation (degrees, once a rotated frame passes), frames_read;
      - codec, width, height, pix_fmt, time_base, fps_avg;
      - side_data_seen: names of frame-level side data encountered
        (DISPLAYMATRIX, SEI_UNREGISTERED, ...);
      - close() to release the source container early.

    Only the first video stream is decoded. Audio is not decoded here - it
    is stream-copied (or aac-re-encoded) by encode_frames() from the source
    file. Colors are converted to 8-bit BGR (cv2 convention).
    """
    return _FrameDecoder(input_path)


def _layout_name(channels, layout_name):
    """A layout string the aac encoder accepts.

    av 19 names the mono layout '1 channels', which av.AudioLayout rejects;
    map the common channel counts to canonical names.
    """
    if channels == 1:
        return 'mono'
    if channels == 2:
        return 'stereo'
    return layout_name or 'stereo'


def _as_frame_packet(item):
    """Accept FramePacket or a raw ndarray; validate the array shape/dtype."""
    if isinstance(item, FramePacket):
        arr = item.frame
    else:
        arr = item
        item = None
    if not (isinstance(arr, np.ndarray) and arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8):
        raise ValueError(f'frame_iter must yield FramePacket or uint8 HxWx3 (BGR) arrays, got '
                         f'{type(arr).__name__} with dtype {getattr(arr, "dtype", None)}. '
                         f'Frames are BGR to match the cv2 convention RealESRGANer.enhance uses.')
    return item if item is not None else FramePacket(frame=arr)


def encode_frames(output_path,
                  frame_iter,
                  fps=None,
                  pts_seconds_iter=None,
                  audio_source=None,
                  vcodec='libx264',
                  pix_fmt='yuv420p',
                  audio_codec='aac',
                  rotation=None,
                  color=None,
                  progress_every=0,
                  log=None):
    """Encode frames to output_path while preserving their timing.

    Timing precedence: pts_seconds_iter > FramePacket.pts_seconds > fps
    (constant rate). When a per-frame timing source is used, every frame's
    pts is written from its seconds value in a 1/90000 time_base -
    packet-level, no invented constant timing (the section 15.3 requirement
    cv2 cannot meet). Timestamps must be non-decreasing; a decrease raises
    ValueError. frame_iter items may be FramePacket (from decode_frames) or
    plain uint8 HxWx3 BGR arrays (then fps or pts_seconds_iter is required).

    audio_source (usually the input path) muxes the source audio stream:
    packet-level stream copy when the codec is listed in the output
    container's supported codecs, else a re-encode to audio_codec with a
    logged warning. Stream copy follows the source audio timeline - video
    re-timed by the caller would desync against it.

    rotation (degrees, from probe_media / decode_frames) re-writes the
    display matrix on the output stream. color (dict with primaries /
    transfer / matrix / range as raw ffmpeg enum ints, as probe_media
    reports them) is copied onto the output codec context when non-default.

    Returns a dict with frames_encoded, interrupted (bool), timing_mode
    ('explicit_pts' | 'packet_pts' | 'constant_fps'), video_time_base,
    fps_out (None when not derivable), duration_written, timestamps_written
    (seconds, one per frame), audio_mode ('copy' | 'reencode' | 'none'),
    audio_packets, side_data_carried (list), container_format.

    KeyboardInterrupt during the stream is caught: the encoder is flushed
    and the container trailer written so the partial file stays decodable,
    'interrupted' is True - the exception does not propagate.
    """
    av = _ensure_av()
    log = log or logger
    frames = iter(frame_iter)
    first_item = next(frames, None)
    if first_item is None:
        raise ValueError('frame_iter produced no frames - nothing to encode.')
    first = _as_frame_packet(first_item)
    h, w = first.frame.shape[:2]

    if pts_seconds_iter is not None:
        timing_mode = 'explicit_pts'
        pts_iter = iter(pts_seconds_iter)
        fps_frac = None
    elif first.pts_seconds is not None:
        timing_mode = 'packet_pts'
        pts_iter = None
        fps_frac = None
    elif fps is not None:
        timing_mode = 'constant_fps'
        pts_iter = None
        fps_frac = Fraction(fps).limit_denominator(TIMESTAMP_TIMEBASE)
    else:
        raise ValueError('No timing source for the output: pass fps, pts_seconds_iter, or '
                         'FramePackets carrying pts_seconds. Section 15.3 forbids inventing '
                         'constant timing for VFR sources - pick the timing deliberately.')

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)  # av.open(path, 'w') will not create parents
    out = av.open(output_path, 'w')
    v_stream = out.add_stream(vcodec)
    vcc = v_stream.codec_context
    vcc.width = int(w)
    vcc.height = int(h)
    vcc.pix_fmt = pix_fmt
    vcc.time_base = (Fraction(1, fps_frac) if timing_mode == 'constant_fps' else Fraction(1, TIMESTAMP_TIMEBASE))
    side_data_carried = []
    if color:
        carried = []
        for key, attr in (('primaries', 'color_primaries'), ('transfer', 'color_trc'), ('matrix', 'colorspace'),
                          ('range', 'color_range')):
            value = color.get(key)
            if value is not None and value not in _COLOR_UNSPECIFIED:
                try:
                    setattr(vcc, attr, int(value))
                    carried.append(key)
                except Exception as e:  # noqa: BLE001 - carry is best-effort
                    log.warning(f'could not carry color {key}={value} to the output '
                                f'codec context: {type(e).__name__}: {e}')
        if carried:
            side_data_carried.append('color ' + '/'.join(carried) + ' (copied from source codec context)')
    effective_rotation = rotation if rotation is not None else first.rotation
    if effective_rotation:
        try:
            v_stream.set_display_rotation(float(effective_rotation))
            side_data_carried.append(f'rotation (display matrix, {float(effective_rotation):g} deg)')
        except Exception as e:  # noqa: BLE001 - carry is best-effort
            log.warning(f'could not carry rotation {effective_rotation}: '
                        f'{type(e).__name__}: {e}')

    # Audio: stream copy when the muxer lists the codec, else aac re-encode.
    audio_src = None
    audio_in = None
    a_stream = None
    resampler = None
    audio_mode = 'none'
    reenc_rate = None
    reenc_layout = None
    if audio_source is not None:
        audio_src = av.open(audio_source)
        audios = audio_src.streams.audio
        if not audios:
            log.warning(f'audio_source {audio_source} carries no audio stream - '
                        f'output will be video only')
            audio_src.close()
            audio_src = None
        else:
            audio_in = audios[0]
            in_name = audio_in.codec_context.name
            supported = getattr(out, 'supported_codecs', None)
            if supported is not None and in_name not in supported:
                log.warning(f'output container {out.format.name} does not list audio '
                            f'codec {in_name!r} - re-encoding audio to {audio_codec} '
                            f'instead of stream copy')
                audio_mode = 'reencode'
                a_stream = out.add_stream(audio_codec)
                reenc_rate = int(audio_in.codec_context.rate)
                reenc_layout = _layout_name(int(audio_in.codec_context.channels), audio_in.codec_context.layout.name)
                acc = a_stream.codec_context
                acc.time_base = Fraction(1, reenc_rate)
                acc.rate = reenc_rate
                try:
                    acc.layout = av.AudioLayout(reenc_layout)
                except Exception as e:  # noqa: BLE001
                    log.warning(f'could not set output audio layout ({e}) - encoder '
                                f'default applies')
                try:
                    acc.format = 'fltp'
                except Exception as e:  # noqa: BLE001
                    log.warning(f'could not set output audio sample format ({e})')
                resampler = av.AudioResampler(format='fltp', layout=reenc_layout, rate=reenc_rate)
            else:
                audio_mode = 'copy'
                a_stream = out.add_stream_from_template(audio_in)
    container_format = out.format.name
    out.start_encoding()
    audio_packets = iter(audio_src.demux(audio_in)) if audio_in is not None else iter(())
    audio_pending = None
    audio_count = 0

    def _mux_audio(packet):
        nonlocal audio_pending, audio_count
        if audio_mode == 'copy':
            packet.stream = a_stream
            out.mux(packet)
            audio_count += 1
        else:
            for fr in packet.decode():
                for rf in resampler.resample(fr):
                    if rf.pts is not None:
                        rf.pts = None  # encoder assigns sequential pts
                    for pk in a_stream.encode(rf):
                        pk.stream = a_stream
                        out.mux(pk)
                        audio_count += 1
        audio_pending = None

    def _pull_audio(upto_seconds):
        """Mux source-audio packets whose pts is behind upto_seconds.

        Keeps exactly one audio packet of lookahead - bounded memory.
        """
        nonlocal audio_pending
        if audio_mode == 'none' or upto_seconds is None:
            return
        while True:
            if audio_pending is None:
                audio_pending = next(audio_packets, None)
                if audio_pending is None:
                    return
                if audio_pending.pts is None and audio_pending.dts is None:
                    audio_pending = None  # end-of-stream marker, nothing to mux
                    continue
            apt = (
                float(audio_pending.pts) *
                float(audio_in.time_base) if audio_pending.pts is not None and audio_in.time_base else None)
            if apt is None or apt <= upto_seconds:
                _mux_audio(audio_pending)
            else:
                return

    def _drain_audio():
        """Mux everything still buffered / left in the source audio stream."""
        nonlocal audio_pending, audio_count
        if audio_mode == 'none':
            return
        while True:
            if audio_pending is None:
                got = next(audio_packets, None)
                if got is None:
                    break
                if got.pts is None and got.dts is None:
                    continue  # end-of-stream marker
                audio_pending = got
            _mux_audio(audio_pending)
        if audio_mode == 'reencode':
            for pk in a_stream.encode(None):
                pk.stream = a_stream
                out.mux(pk)
                audio_count += 1

    written = 0
    pts_written = []
    prev_pts_val = None
    interrupted = False

    def _encode_one(pkt):
        nonlocal written, prev_pts_val
        arr = pkt.frame
        if (arr.shape[1], arr.shape[0]) != (w, h):
            raise ValueError(f'upsampler output size changed mid-stream: first frame was '
                             f'{w}x{h}, frame {written + 1} is {arr.shape[1]}x{arr.shape[0]}.')
        if timing_mode == 'explicit_pts':
            raw = next(pts_iter, None)
            if raw is None:
                raise ValueError(f'pts_seconds_iter ran out of values at frame {written + 1} '
                                 f'({written} frames encoded so far).')
            seconds = float(raw)
        elif timing_mode == 'packet_pts':
            if pkt.pts_seconds is None:
                raise ValueError(f'frame {written + 1} carries no pts_seconds and neither fps nor '
                                 f'pts_seconds_iter was given - it cannot be placed in time.')
            seconds = float(pkt.pts_seconds)
        else:
            seconds = None
        pts_val = (int(round(seconds * TIMESTAMP_TIMEBASE)) if seconds is not None else written)
        if prev_pts_val is not None and pts_val < prev_pts_val:
            raise ValueError(f'frame {written + 1} timestamps went backwards (pts {pts_val} after '
                             f'{prev_pts_val} in codec time_base units) - output timestamps must '
                             f'be non-decreasing.')
        prev_pts_val = pts_val
        upto = seconds if seconds is not None else (pts_val /
                                                    float(fps_frac) if timing_mode == 'constant_fps' else None)
        _pull_audio(upto)
        frame = av.VideoFrame.from_ndarray(arr, format='bgr24')
        frame.pts = pts_val
        out.mux(v_stream.encode(frame))
        written += 1
        pts_written.append(seconds if seconds is not None else pts_val / float(fps_frac))
        if progress_every > 0 and written % progress_every == 0:
            log.info(f'progress: {written} frames encoded to {output_path}')

    try:
        _encode_one(first)
        while True:
            item = next(frames, None)
            if item is None:
                break
            _encode_one(_as_frame_packet(item))
    except KeyboardInterrupt:
        interrupted = True
        log.warning(f'interrupted after {written} encoded frames - flushing the '
                    f'encoder and writing the container trailer so the partial '
                    f'output at {output_path} stays decodable')
    finally:
        try:
            out.mux(v_stream.encode(None))
        except Exception as e:  # noqa: BLE001 - keep closing the container
            log.warning(f'final video encoder flush failed: {type(e).__name__}: {e}')
        try:
            _drain_audio()
        except Exception as e:  # noqa: BLE001 - keep closing the container
            log.warning(f'audio drain after end-of-stream failed: {type(e).__name__}: {e}')
        out.close()
        if audio_src is not None:
            audio_src.close()

    fps_out = None
    duration_written = None
    if written >= 2:
        deltas = [pts_written[i + 1] - pts_written[i] for i in range(written - 1)]
        span = pts_written[-1] - pts_written[0]
        if all(d > 0 and abs(d - deltas[0]) < 1e-6 for d in deltas):
            fps_out = 1.0 / deltas[0]
        elif span > 0:
            fps_out = (written - 1) / span
        last_dur = (1.0 / float(fps_frac) if timing_mode == 'constant_fps' else deltas[-1] if deltas else 0.0)
        duration_written = pts_written[-1] + last_dur
    elif written == 1:
        duration_written = pts_written[0] + (1.0 / float(fps_frac) if timing_mode == 'constant_fps' else 0.0)
        fps_out = float(fps_frac) if timing_mode == 'constant_fps' else None

    log.info(f'encoded {written} frames to {output_path} ({timing_mode}, time_base '
             f'1/{TIMESTAMP_TIMEBASE if fps_frac is None else fps_frac.denominator}, '
             f'audio {audio_mode} with {audio_count} packets'
             f'{", interrupted" if interrupted else ""})')
    return {
        'frames_encoded': written,
        'interrupted': interrupted,
        'timing_mode': timing_mode,
        'video_time_base': str(vcc.time_base),
        'fps_out': fps_out,
        'duration_written': duration_written,
        'timestamps_written': pts_written,
        'audio_mode': audio_mode,
        'audio_packets': audio_count,
        'side_data_carried': side_data_carried,
        'container_format': container_format,
    }


def _output_video_timestamps(av, path):
    """Presentation-order pts in seconds for the output's first video stream.

    Demux only - no frame decode - so this stays cheap on long videos.
    """
    with av.open(path) as container:
        videos = container.streams.video
        if not videos or not videos[0].time_base:
            return []
        stream = videos[0]
        tb = float(stream.time_base)
        pts_list = sorted(float(p.pts) * tb for p in container.demux(stream) if p.pts is not None)
    return pts_list


def process_video_av(upsampler,
                     input_path,
                     output_path,
                     outscale=None,
                     progress_every=30,
                     log=None,
                     vcodec='libx264',
                     pix_fmt='yuv420p',
                     audio_codec='aac'):
    """AV-transport equivalent of video_engine.process_video - timestamps,
    audio, rotation, and color metadata carried through.

    Stream: decode_frames (one FramePacket alive at a time, uint8 HxWx3 BGR)
    -> upsampler.enhance(frame, outscale) (duck-typed, same contract
    video_engine uses; no torch import here) -> encode_frames with each
    packet's pts_seconds preserved and the source audio stream muxed from
    input_path. VFR sources keep their per-frame deltas; the mux stage does
    not invent constant timing.

    Args mirror video_engine.process_video: upsampler (duck-typed
    RealESRGANer.enhance), input_path, output_path (container from the
    extension - anything this av build can mux), outscale, progress_every,
    log; plus vcodec / pix_fmt / audio_codec for the encode settings.

    Returns the video_engine.process_video result contract (status
    'completed' | 'partial' | 'failed', frames_read, frames_written, elapsed,
    fps_in, fps_out, encoder, throughput_fps, 'error' on failure) plus:

      - duration_in / duration_out: container durations in seconds
      - vfr_preserved: output pts deltas match the input within tolerance
        (True also for CFR sources whose timestamps survive)
      - audio_copied: source audio stream-copied into the output and
        verified present with matching duration
      - side_data_carried / side_data_dropped: honest lists of what made it
        into the output container and what did not

    KeyboardInterrupt inside the stream -> status 'partial' with the frames
    written so far (encoder flushed, trailer written, partial file
    decodable). Pre-flight and configuration errors raise (ValueError), like
    video_engine.
    """
    av = _ensure_av()
    log = log or logger
    if os.path.abspath(input_path) == os.path.abspath(output_path):
        raise ValueError('input_path and output_path must differ - the source is '
                         'decoded while the output is written.')

    probe_in = probe_media(input_path)
    videos = [s for s in probe_in['streams'] if s['type'] == 'video']
    if not videos:
        raise ValueError(f'No video stream in {input_path} - process_video_av needs one.')
    v_in = videos[0]
    fps_in = v_in['fps_avg'] or 0.0
    duration_in = probe_in['duration'] or 0.0
    log.info(f'media inventory: {input_path}: {v_in["width"]}x{v_in["height"]} @ '
             f'{fps_in:g} fps avg, ~{v_in["frame_count_estimate"]} frames per container '
             f'metadata (not ground truth), {probe_in["format_name"]}, duration '
             f'{duration_in:.3f}s, {probe_in["n_audio_streams"]} audio / '
             f'{probe_in["n_subtitle_streams"]} subtitle streams')

    decoder = decode_frames(input_path)
    started = time.monotonic()
    frames_read = 0
    frames_written = 0
    enc = None
    probe_out = None
    error = None
    status = 'failed'
    try:

        def _enhanced_packets():
            for pkt in decoder:
                out, _ = upsampler.enhance(pkt.frame, outscale=outscale)
                yield FramePacket(
                    frame=out,
                    pts=pkt.pts,
                    pts_seconds=pkt.pts_seconds,
                    duration=pkt.duration,
                    is_keyframe=pkt.is_keyframe,
                    rotation=pkt.rotation)

        enc = encode_frames(
            output_path,
            _enhanced_packets(),
            fps=fps_in if fps_in > 0 else None,
            audio_source=input_path,
            vcodec=vcodec,
            pix_fmt=pix_fmt,
            audio_codec=audio_codec,
            rotation=decoder.rotation,
            color=v_in.get('color'),
            progress_every=progress_every,
            log=log)
        frames_read = decoder.frames_read
        frames_written = enc['frames_encoded']
        if enc['interrupted']:
            status = 'partial'
            log.warning(f'interrupted after {frames_written} written / {frames_read} '
                        f'read frames - partial output kept at {output_path}')
        else:
            status = 'completed'
    except KeyboardInterrupt:
        status = 'partial'
        frames_read = decoder.frames_read
        log.warning(f'interrupted after {frames_written} written / {frames_read} read '
                    f'frames - partial output kept at {output_path}')
    except ValueError:
        decoder.close()
        raise  # caller-facing configuration error, like video_engine
    except Exception as e:  # noqa: BLE001 - reported in the result, not raised
        error = f'{type(e).__name__}: {e}'
        log.error(f'video processing failed after {frames_written} written / '
                  f'{frames_read} read frames: {error}')
    finally:
        decoder.close()
    elapsed = time.monotonic() - started

    vfr_preserved = False
    audio_copied = False
    duration_out = enc['duration_written'] if enc else None

    if status == 'completed':
        if frames_written != frames_read:
            status = 'failed'
            error = (f'internal inconsistency: {frames_read} frames read but '
                     f'{frames_written} written')
        else:
            # Baseline validation: the just-encoded file must at least reopen,
            # and its timestamps must match what was read (packet-level check,
            # no frame decode - the section 15.3 timestamp gate).
            try:
                probe_out = probe_media(output_path)
                out_ts = _output_video_timestamps(av, output_path)
            except Exception as e:  # noqa: BLE001
                probe_out = None
                status = 'failed'
                error = f'just-encoded output {output_path} cannot be reopened by av: {e}'
            if probe_out is not None:
                duration_out = probe_out['duration'] or duration_out
                in_ts = list(decoder.timestamps_seconds)
                tol = max(0.02, (0.25 / fps_in) if fps_in > 0 else 0.02)
                vfr_preserved = (len(out_ts) == len(in_ts) and all(abs(o - i) <= tol for o, i in zip(out_ts, in_ts)))
                if not vfr_preserved:
                    status = 'failed'
                    error = (f'output timestamps do not match the input within '
                             f'{tol:.4f}s (in: {len(in_ts)} pts, out: {len(out_ts)} pts) '
                             f'- the mux stage must not re-time frames (section 15.3)')
                else:
                    reported = next((s['frame_count_estimate'] for s in probe_out['streams'] if s['type'] == 'video'),
                                    None)
                    if reported is not None and reported != frames_written:
                        log.warning(f'output container reports {reported} frames for '
                                    f'{frames_written} written - container metadata can '
                                    f'disagree with the stream; decode-verify for '
                                    f'ground truth')

    if enc is not None and enc['audio_mode'] == 'copy' and enc['audio_packets'] > 0:
        audio_copied = True
        if probe_out is not None:
            # completed runs get the full verification; on partial/failed the
            # output was never re-probed, so the mux fact stands on its own
            out_audio = next((s for s in probe_out['streams'] if s['type'] == 'audio'), None)
            if out_audio is None:
                audio_copied = False
                log.warning('audio packets were stream-copied but the output has no '
                            'audio stream - muxer dropped it')
            else:
                in_audio = next((s for s in probe_in['streams'] if s['type'] == 'audio'), None)
                in_adur = in_audio['duration'] if in_audio else None
                out_adur = out_audio['duration']
                if in_adur is not None and out_adur is not None and abs(out_adur - in_adur) > 0.2:
                    audio_copied = False
                    log.warning(f'copied audio duration drifted: in {in_adur:.3f}s vs out '
                                f'{out_adur:.3f}s - marking audio_copied False')

    side_data_carried = list(enc['side_data_carried']) if enc else []
    side_data_dropped = []
    if probe_in['n_subtitle_streams']:
        side_data_dropped.append(f'{probe_in["n_subtitle_streams"]} subtitle stream(s) (inventoried, '
                                 f'never written by this transport)')
    if enc is not None:
        for name in sorted(decoder.side_data_seen - {'DISPLAYMATRIX'}):
            side_data_dropped.append(f'frame side data {name} (observed in decode, not carried)')

    throughput = (frames_written / elapsed) if elapsed > 0 else 0.0
    result = {
        'status': status,
        'frames_read': frames_read,
        'frames_written': frames_written,
        'elapsed': elapsed,
        'fps_in': fps_in,
        'fps_out': enc['fps_out'] if (enc and enc['fps_out']) else fps_in,
        'encoder': vcodec,
        'throughput_fps': throughput,
        'duration_in': duration_in,
        'duration_out': duration_out,
        'vfr_preserved': vfr_preserved,
        'audio_copied': audio_copied,
        'side_data_carried': side_data_carried,
        'side_data_dropped': side_data_dropped,
    }
    if error is not None:
        result['error'] = error
    log.info(f'video {status}: in={frames_read} out={frames_written} frames, '
             f'{elapsed:.2f}s wall, throughput {throughput:.1f} fps, '
             f'duration {duration_in:.3f}s -> {duration_out if duration_out else 0:.3f}s, '
             f'vfr_preserved={vfr_preserved}, audio_copied={audio_copied}, '
             f'encoder {vcodec}')
    return result
