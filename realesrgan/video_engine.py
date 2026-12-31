"""
Native video processing engine - the first tested slice of ROADMAP section 15.

This module is the cv2-scoped successor to the legacy route
(inference_realesrgan_video.py, which shells out to ffmpeg-python): a
sequential decode -> inference -> encode stream built only on
cv2.VideoCapture / cv2.VideoWriter, running the existing image SR model
(RealESRGANer.enhance) framewise on in-memory frames. It corresponds to the
V0 "media foundation" and V1 "ImageSR integration" phases of ROADMAP
section 15.11.

Memory design (V0, ROADMAP section 15.3 / section 15.12 rules 3-4)
-----------------------------------------------------------------
The transport is a sequential read -> enhance -> write loop. At most two
frames are alive in Python at any moment: the frame just decoded and its
enhanced result awaiting the write call (both references are dropped as soon
as the write returns). No whole-video tensor is ever materialized and no
per-frame PNG/JPEG files are written - decoded frames go straight from the
capture buffer through inference into the encoder. The loop is inherently
backpressured: frame N+1 is not decoded until frame N has been written, so
the in-flight window stays bounded regardless of video length.

What this satisfies vs. what it does not (honest limitations)
-------------------------------------------------------------
Satisfied ROADMAP section 15.11 V0/V1 gate items:

  - bounded in-memory buffers (in-flight window <= 2 frames, no unbounded
    queue, no whole-video tensor materialization)
  - no per-frame image-file dependency (section 15.12 rules 3 and 4: frames
    are transported in memory, never as individual PNG/JPEG files)
  - baseline validation: written-vs-read frame-count check and a reopen
    check on the encoded output
  - V1 framewise ImageSR on in-memory frames, reusing RealESRGANer.enhance()
    unchanged, as the preserved baseline mode section 15.5.1 requires

NOT satisfied - explicit gaps, do not treat them as done:

  - Timestamp side channel (section 15.3): cv2 exposes no PTS access, so
    this is a constant-frame-rate (CFR) baseline. Variable-frame-rate
    sources are silently re-timed at the source's average fps, and the mux
    stage does invent constant frame timing - exactly what section 15.3
    forbids for VFR input.
  - Media metadata preservation: audio, subtitles, rotation/display
    metadata, color primaries/transfer/matrix coefficients, and other
    container side data are dropped - cv2.VideoCapture exposes none of them
    and cv2.VideoWriter writes none.
  - A/V sync: there is no audio to keep in sync (audio is dropped above).
  - Temporal consistency (section 15.5.3): each frame is enhanced
    independently by an image SR model, so expect flicker, texture boiling,
    and edge instability on fine detail. Framewise ImageSR does NOT provide
    temporal consistency (section 15.12 rule 6); temporal methods are V4+.

Result contract: process_video() returns a dict with keys status
('completed' | 'partial' | 'failed'), frames_read, frames_written, elapsed,
fps_in, fps_out, encoder, throughput_fps - plus 'error' on failure. A
KeyboardInterrupt never propagates: the writer is closed cleanly and the
result reports status 'partial' with the frames written so far.
"""

import logging
import os
import time

import cv2
import numpy as np

logger = logging.getLogger('realesrgan.video_engine')

#: Containers this cv2-scoped engine has been validated to write.
SUPPORTED_CONTAINERS = ('.mp4', '.avi')

#: Fourcc tags tried in order; the first whose VideoWriter opens wins.
#: 'mp4v' first because avc1 encoding has no usable device on many Linux
#: OpenCV builds (this box included) - decoding avc1 is broader than
#: encoding it.
DEFAULT_ENCODER_CHAIN = ('mp4v', 'avc1', 'XVID')


class VideoEncodeError(ValueError):
    """No codec in the chain could open the output for writing."""


def _open_writer(output_path, frame_size, fps, encoder_chain):
    """Try each fourcc tag in order; the first VideoWriter that opens wins."""
    tried = []
    for tag in encoder_chain:
        if len(tag) != 4:
            raise VideoEncodeError(
                f'fourcc tags must be exactly 4 characters, got {tag!r}.')
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*tag), fps, frame_size)
        if writer.isOpened():
            return writer, tag
        tried.append(tag)
    ext = os.path.splitext(output_path)[1] or 'no extension'
    raise VideoEncodeError(
        f'OpenCV VideoWriter could not open {output_path} for writing: no usable codec. '
        f'Tried codecs: {tried if tried else "none - encoder_chain is empty"} '
        f'(container {ext}, frame size {frame_size[0]}x{frame_size[1]} @ {fps:g} fps). '
        f'The container, codec, or frame geometry may be unsupported by this OpenCV build.')


def process_video(upsampler, input_path, output_path, outscale=None,
                  encoder_chain=DEFAULT_ENCODER_CHAIN, progress_every=30, log=None):
    """Stream-decode a video, run framewise image SR per frame, and encode.

    V0/V1 baseline of the native video roadmap (see the module docstring for
    the memory design and the honest limitations - read them before
    relying on this for anything with audio, VFR sources, or metadata).

    Args:
        upsampler: any object with the RealESRGANer.enhance(img, outscale=...)
            interface, returning (uint8 HxWx3 BGR array, img_mode). No torch
            or RealESRGANer import happens here - only that duck-typed call.
        input_path: source media file for cv2.VideoCapture.
        output_path: destination file; container comes from the extension
            (.mp4 or .avi). An existing file is overwritten.
        outscale: passed through to enhance(); None means the model's own
            scale factor.
        encoder_chain: fourcc tags tried in order with cv2.VideoWriter; the
            first that opens wins. Empty or all-failing chains raise
            VideoEncodeError listing the tried codecs.
        progress_every: log one progress line every N decoded frames
            (0 disables). Log lines go to the 'realesrgan.video_engine'
            logger at info - nothing prints by default unless that logger
            is configured.
        log: optional logging.Logger; defaults to the module logger.

    Returns:
        dict with status ('completed' | 'partial' | 'failed'), frames_read,
        frames_written, elapsed (wall seconds), fps_in, fps_out, encoder,
        throughput_fps, and 'error' when status is 'failed'. 'partial' is
        returned on KeyboardInterrupt (writer closed, partial output kept);
        pre-flight and codec errors raise.
    """
    log = log or logger

    ext = os.path.splitext(output_path)[1].lower()
    if ext not in SUPPORTED_CONTAINERS:
        raise ValueError(
            f'Unsupported output container {ext!r} for {output_path}. '
            f'This cv2-scoped engine writes {list(SUPPORTED_CONTAINERS)} only.')
    if os.path.abspath(input_path) == os.path.abspath(output_path):
        raise ValueError('input_path and output_path must differ - the source is '
                         'decoded while the output is written.')
    if not encoder_chain:
        raise VideoEncodeError(
            'No codecs to try: encoder_chain is empty (tried codecs: none). '
            'Pass fourcc tags such as ' + repr(DEFAULT_ENCODER_CHAIN) + '.')

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(
            f'cv2.VideoCapture could not open {input_path} - the file is missing, '
            f'unreadable, or has no decodable video stream.')

    # Metadata inventory: everything cv2 exposes. Frame count is container
    # metadata, not ground truth (streams commonly report 0 or a lie), so it
    # is logged for the inventory and never trusted for control flow.
    fps_in = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    meta_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    log.info(f'media inventory: {input_path}: {width}x{height} @ {fps_in:g} fps, '
             f'~{meta_frames} frames per container metadata (not ground truth)')

    if not (0.0 < fps_in < float('inf')):
        cap.release()
        raise ValueError(
            f'Could not determine a valid frame rate for {input_path} '
            f'(CAP_PROP_FPS={fps_in}). The stream is corrupted or VFR with unusable '
            f'average-fps metadata; this CFR baseline cannot proceed.')
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError(
            f'Could not determine frame dimensions for {input_path} ({width}x{height}).')

    started = time.monotonic()
    frames_read = 0
    frames_written = 0
    writer = None
    encoder = None
    frame_size = None
    status = 'failed'
    error = None
    frame = None
    out = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_read += 1

            # Framewise ImageSR on the in-memory frame (section 15.5.1): the
            # model sees this frame alone - no temporal context, no
            # per-frame files. Frames read and written one at a time keep
            # the in-flight window at <= 2 frames.
            out, _ = upsampler.enhance(frame, outscale=outscale)

            if writer is None:
                if not (isinstance(out, np.ndarray) and out.ndim == 3
                        and out.shape[2] == 3 and out.dtype == np.uint8):
                    raise ValueError(
                        f'The upsampler returned {type(out).__name__} with dtype '
                        f'{getattr(out, "dtype", None)} - cv2.VideoWriter needs a '
                        f'uint8 HxWx3 (BGR) array; RealESRGANer.enhance() on 8-bit '
                        f'BGR frames satisfies this.')
                frame_size = (out.shape[1], out.shape[0])
                writer, encoder = _open_writer(output_path, frame_size, fps_in, encoder_chain)
            elif (out.shape[1], out.shape[0]) != frame_size:
                raise ValueError(
                    f'upsampler output size changed mid-stream: first frame was '
                    f'{frame_size[0]}x{frame_size[1]}, frame {frames_read} is '
                    f'{out.shape[1]}x{out.shape[0]}.')

            writer.write(out)
            frames_written += 1
            if progress_every > 0 and frames_read % progress_every == 0:
                log.info(f'progress: {frames_read} frames decoded / {frames_written} '
                         f'written, {time.monotonic() - started:.1f}s elapsed')
            frame = None
            out = None  # drop the in-flight window before reading the next frame

        if frames_written == 0:
            raise ValueError(
                f'No frames could be decoded from {input_path} '
                f'(container metadata claimed ~{meta_frames}).')
        status = 'completed'
    except KeyboardInterrupt:
        status = 'partial'
        log.warning(f'interrupted after {frames_written} written / {frames_read} read '
                    f'frames - writer closed cleanly, partial output kept at {output_path}')
    except VideoEncodeError:
        raise  # codec selection failure is a caller-facing configuration error
    except Exception as e:  # noqa: BLE001 - reported in the result, not raised
        status = 'failed'
        error = f'{type(e).__name__}: {e}'
        log.error(f'video processing failed after {frames_written} written / '
                  f'{frames_read} read frames: {error}')
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        frame = None
        out = None  # release the in-flight window whatever happened
    elapsed = time.monotonic() - started

    if status == 'completed':
        if frames_written != frames_read:
            status = 'failed'
            error = (f'internal inconsistency: {frames_read} frames read but '
                     f'{frames_written} written')
        else:
            # Baseline validation: the just-encoded file must at least reopen.
            check = cv2.VideoCapture(output_path)
            if not check.isOpened():
                status = 'failed'
                error = f'just-encoded output {output_path} cannot be reopened by cv2.VideoCapture'
            else:
                reported = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
                check.release()
                if reported > 0 and reported != frames_written:
                    log.warning(f'output container reports {reported} frames for '
                                f'{frames_written} written - container metadata can '
                                f'disagree with the stream; decode-verify the output '
                                f'for ground truth')

    throughput = (frames_written / elapsed) if elapsed > 0 else 0.0
    result = {
        'status': status,
        'frames_read': frames_read,
        'frames_written': frames_written,
        'elapsed': elapsed,
        'fps_in': fps_in,
        'fps_out': fps_in,  # CFR baseline: output timing = source average fps
        'encoder': encoder,
        'throughput_fps': throughput,
    }
    if error is not None:
        result['error'] = error
    log.info(f'video {status}: in={frames_read} out={frames_written} frames, '
             f'{elapsed:.2f}s wall, throughput {throughput:.1f} fps, '
             f'container fps {fps_in:g}, encoder {encoder}')
    return result
