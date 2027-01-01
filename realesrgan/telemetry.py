"""Lightweight workload estimation and stage timing telemetry (ROADMAP 16.1 / 16.2).

A small, dependency-free subset of the inference-lifecycle roadmap:

  - estimate_workload() / log_preflight(): advisory memory estimates derived
    from the input image's shape and dtype alone, logged before inference
    (ROADMAP 16.1). The formulas are documented in estimate_workload()'s
    docstring and are ESTIMATES, not measurements - "estimates are advisory
    until calibrated against real workloads and devices".
  - StageTimer() / log_summary(): wall-clock seconds per pipeline stage,
    accumulated across a whole batch and reported as one final line
    (ROADMAP 16.2, per-stage duration / total wall-clock time).

No torch import at module import time - the module only reads numpy-array
ATTRIBUTES (shape/ndim/dtype), so it can be imported anywhere, including by
tooling that never loads a model.
"""

import logging
import time

logger = logging.getLogger('realesrgan.telemetry')

# Advisory threshold for the estimated output canvas, mirroring
# _CPU_NO_TILE_WARN_BYTES in realesrgan/utils.py (1 GiB).
_PREFLIGHT_WARN_BYTES = 1 << 30


def _fmt_bytes(n):
    """Human-readable byte count with binary units (1 MB = 1 << 20), like the
    GB math already used in realesrgan/utils.py."""
    n = int(n)
    if n >= (1 << 30):
        return f'{n / (1 << 30):.1f} GB'
    if n >= (1 << 20):
        return f'{n / (1 << 20):.1f} MB'
    return f'{n} B'


def estimate_workload(img, scale, out_dtype_size=1, tile=0):
    """Estimate the memory footprint of upscaling ``img`` at ``scale``.

    Every number here is a FORMULA-BASED ESTIMATE for preflight guidance, not
    a measurement (ROADMAP 16.1: "Estimates are advisory until calibrated
    against real workloads and devices"). The formulas:

      output canvas   out_h * out_w * out_channels * out_dtype_size bytes,
                      with out_h/out_w = input dims * scale and
                      out_channels following the pipeline's final image: 1
                      for grayscale input (stays 2-D), 4 for RGBA input (3
                      color channels plus the merged alpha), 3 otherwise.
                      This is the same quantity the CPU no-tile warning in
                      realesrgan/utils.py already estimates
                      (h * scale * w * scale * 3 * itemsize) - the pipeline
                      writes tiles straight into an out_dtype canvas, so it
                      is the dominant full-image allocation.

      per-tile bound  4 * (3 * tile**2 + 9 * (tile * scale)**2) bytes for a
                      tile of ``tile`` input pixels: 3 float32 values per
                      input-tile pixel (the 3 color channels the model always
                      sees) plus 9 float32 values per output-tile pixel (3
                      channels held in roughly three simultaneous copies -
                      model output, host copy, denormalize pass). Deliberately
                      excludes the shared full-image float32 input tensor and
                      the output canvas, which are covered by the canvas
                      estimate above. Grayscale runs the same 3-channel model
                      internally, so the bound holds for it too.

    Args:
        img (numpy.ndarray): input image (H, W) or (H, W, C). Only its
            shape/ndim/dtype attributes are read.
        scale (int): network upsampling scale (2, 4, ...).
        out_dtype_size (int): bytes per sample of the FINAL output dtype
            (uint8=1, uint16=2, float32=4). Default 1.
        tile (int): tile size for the per-tile estimate; 0 (default) means no
            tiling and per_tile_bytes comes back None.

    Returns:
        dict with input_height, input_width, channels, dtype, pixels,
        megapixels, scale, output_height, output_width, output_channels,
        out_dtype_size, output_canvas_bytes, tile, per_tile_bytes.
    """
    h, w = int(img.shape[0]), int(img.shape[1])
    channels = 1 if img.ndim == 2 else int(img.shape[2])
    pixels = h * w
    out_h, out_w = h * scale, w * scale
    out_channels = 1 if channels == 1 else (4 if channels == 4 else 3)
    canvas_bytes = out_h * out_w * out_channels * out_dtype_size
    per_tile_bytes = None
    if tile is not None and tile > 0:
        per_tile_bytes = 4 * (3 * tile * tile + 9 * (tile * scale) * (tile * scale))
    return {
        'input_height': h,
        'input_width': w,
        'channels': channels,
        'dtype': str(getattr(img, 'dtype', '?')),
        'pixels': pixels,
        'megapixels': pixels / 1e6,
        'scale': scale,
        'output_height': out_h,
        'output_width': out_w,
        'output_channels': out_channels,
        'out_dtype_size': out_dtype_size,
        'output_canvas_bytes': canvas_bytes,
        'tile': tile,
        'per_tile_bytes': per_tile_bytes,
    }


def log_preflight(img, scale, tile, logger=None, warn_bytes=_PREFLIGHT_WARN_BYTES):
    """Log one concise INFO line describing the upcoming workload.

    Emits exactly one INFO line, e.g.::

        [preflight] 1920x1080x3 uint8, 2.1 MP, scale 4 -> ~94.9 MB output canvas (tile=256: ~36.7 MB/tile)

    and additionally a WARNING when the estimated output canvas exceeds
    ``warn_bytes`` (default 1 GiB, mirroring _CPU_NO_TILE_WARN_BYTES in
    realesrgan/utils.py). The output dtype size is taken from the input
    dtype's itemsize - the pipeline keeps the input dtype for the final image
    (uint8=1 B, uint16=2 B, float32=4 B per sample).

    Returns the dict from estimate_workload() so callers can reuse it.
    """
    if logger is None:
        logger = logging.getLogger('realesrgan.telemetry')
    est = estimate_workload(img, scale, out_dtype_size=getattr(img.dtype, 'itemsize', 1), tile=tile)
    dims = f'{est["input_height"]}x{est["input_width"]}x{est["channels"]}'
    line = (f'[preflight] {dims} {est["dtype"]}, {est["megapixels"]:.1f} MP, scale {scale} -> '
            f'~{_fmt_bytes(est["output_canvas_bytes"])} output canvas')
    if est['per_tile_bytes'] is not None:
        line += f' (tile={tile}: ~{_fmt_bytes(est["per_tile_bytes"])}/tile)'
    else:
        line += ' (no tiling)'
    logger.info(line)
    if est['output_canvas_bytes'] > warn_bytes:
        logger.warning(f'[preflight] estimated output canvas ~{_fmt_bytes(est["output_canvas_bytes"])} exceeds the '
                       f'{_fmt_bytes(warn_bytes)} advisory threshold - this run may exhaust host memory. Pass '
                       '--tile (e.g. 256) to bound per-tile memory, or verify the machine has enough free RAM. '
                       'Estimates are advisory (ROADMAP 16.1), not measurements.')
    return est


class StageTimer:
    """Accumulate wall-clock seconds per pipeline stage (ROADMAP 16.2).

    Two equivalent usage patterns:

      1. Standalone context managers (each `with` block records into the
         instance's own timings):

             with StageTimer(logger, 'inference'):
                 output = upsampler.enhance(img)

      2. A persistent recorder shared across a whole batch - pass a dict, or
         reuse one instance via .stage():

             timer = StageTimer(logger, timings=timings)
             for path in paths:
                 with timer.stage('load'):
                     img = read(path)
                 with timer.stage('infer'):
                     output = upsampler.enhance(img)
             log_summary(logger, timer.summary(), n_ok)

    Times ACCUMULATE: repeating a stage adds to its total instead of
    overwriting. Timing uses time.perf_counter and only logs each completed
    stage at DEBUG level (silent unless --verbose); the batch-level roll-up
    belongs to log_summary().
    """

    def __init__(self, logger=None, stage=None, timings=None):
        self.logger = logger
        # NOTE: the attribute is stage_name, NOT stage - a self.stage attribute
        # would shadow the stage() method below.
        self.stage_name = stage
        self.timings = {} if timings is None else timings
        self._t0 = None

    def stage(self, name):
        """Return a one-shot context manager for ``name`` that accumulates
        into this timer's timings, so one instance can time a stage that
        runs once per image in a batch."""
        return StageTimer(self.logger, name, timings=self.timings)

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        elapsed = time.perf_counter() - self._t0
        if self.stage_name is not None:
            self.timings[self.stage_name] = self.timings.get(self.stage_name, 0.0) + elapsed
            if self.logger is not None:
                self.logger.debug(f'[timing] {self.stage_name}: {elapsed:.3f}s')
        return False  # never swallow exceptions from the timed block

    def summary(self):
        """Return a copy of the stage -> accumulated-seconds dict."""
        return dict(self.timings)


def log_summary(logger, timings, n_images, per_image_stages=('infer', )):
    """Log one final INFO line summarizing wall-clock timings, e.g.::

        [timing] load 1.2s | 45 images: infer 120.3s (2.67s/img), save 3.1s

    ``timings`` is typically a StageTimer.summary() dict. Stages named in
    ``per_image_stages`` (default: 'infer') are reported with a per-image
    average; every other stage is a plain total. The '|' separator is placed
    before the FIRST per-image stage, so stages recorded earlier read as
    run-setup totals and everything from there on reads as the per-image
    section (e.g. save is per-image work too, but it is rarely worth a rate).
    With ``n_images`` <= 0 there is no separator and no averages - all stages
    are plain totals.
    """
    if not timings:
        logger.info('[timing] no stages recorded')
        return
    stages = list(timings.items())
    split = next((i for i, (stage, _) in enumerate(stages) if stage in per_image_stages), len(stages))
    show_avg = bool(n_images and n_images > 0)

    def _fmt(stage, seconds, avg):
        if avg:
            return f'{stage} {seconds:.1f}s ({seconds / n_images:.2f}s/img)'
        return f'{stage} {seconds:.1f}s'

    before = [_fmt(stage, seconds, False) for stage, seconds in stages[:split]]
    after = [_fmt(stage, seconds, show_avg and stage in per_image_stages) for stage, seconds in stages[split:]]
    if after and show_avg and split < len(stages):
        tail = f'{n_images} images: {", ".join(after)}'
        logger.info(f'[timing] {", ".join(before)} | {tail}' if before else f'[timing] {tail}')
    else:
        logger.info(f'[timing] {", ".join(before + after)}')
