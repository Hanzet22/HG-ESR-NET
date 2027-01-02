"""
Telemetry helpers smoke test: workload estimates, preflight logging and stage
timing (the ROADMAP 16.1 / 16.2 subset implemented in realesrgan/telemetry.py).

What it checks:

  1. estimate_workload - exact formula results on a known 64x64x3 uint8 image
     at scale 4, plus gray / RGBA / 16-bit / no-tile variants
  2. log_preflight     - exactly one INFO line carrying the expected fields,
     and a WARNING only above the (parametrized) canvas threshold
  3. StageTimer        - measures > 0 seconds, accumulates across repeated
     with-blocks, summary() is an isolated copy, one-shot form works
  4. log_summary       - the exact final-line format, with and without
     per-image averages

Usage
-----
    python test_telemetry.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import numpy as np
import time


class _CaptureHandler(logging.Handler):
    """Collect log records so tests can assert on level and message."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def messages(self, level=None):
        return [r.getMessage() for r in self.records if level is None or r.levelno == level]


def _capture_logger(name):
    test_logger = logging.getLogger(name)
    handler = _CaptureHandler()
    test_logger.addHandler(handler)
    test_logger.setLevel(logging.DEBUG)
    test_logger.propagate = False
    return test_logger, handler


def check_estimate_math():
    print('=== 1. estimate_workload formula results ===')
    from realesrgan.telemetry import estimate_workload

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    est = estimate_workload(img, 4)
    assert est['input_height'] == 64 and est['input_width'] == 64, est
    assert est['channels'] == 3 and est['dtype'] == 'uint8', est
    assert est['pixels'] == 64 * 64, est
    assert est['output_height'] == 256 and est['output_width'] == 256, est
    assert est['output_channels'] == 3, est
    # 256 * 256 output pixels * 3 channels * 1 byte per uint8 sample
    assert est['output_canvas_bytes'] == 256 * 256 * 3, est['output_canvas_bytes']
    assert est['per_tile_bytes'] is None, est['per_tile_bytes']  # tile=0 -> no tiling estimate
    print(f'  OK   64x64x3 uint8 scale 4 -> canvas {est["output_canvas_bytes"]} B '
          f'({est["megapixels"]:.2f} MP input)')

    est = estimate_workload(img, 4, tile=32)
    # 4 bytes * (3 float32 per input-tile pixel + 9 float32 per output-tile pixel)
    assert est['per_tile_bytes'] == 4 * (3 * 32 * 32 + 9 * (32 * 4)**2), est['per_tile_bytes']
    print(f'  OK   tile=32 -> per-tile bound {est["per_tile_bytes"]} B')

    gray = np.zeros((64, 64), dtype=np.uint8)
    est = estimate_workload(gray, 4)
    assert est['channels'] == 1 and est['output_channels'] == 1, est
    assert est['output_canvas_bytes'] == 256 * 256, est['output_canvas_bytes']
    print('  OK   2-D gray input -> 1-channel output canvas')

    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    est = estimate_workload(rgba, 4)
    assert est['output_channels'] == 4, est
    assert est['output_canvas_bytes'] == 256 * 256 * 4, est['output_canvas_bytes']
    print('  OK   RGBA input -> 4-channel output canvas (alpha merged)')

    est = estimate_workload(img.astype(np.uint16), 4, out_dtype_size=2)
    assert est['dtype'] == 'uint16', est
    assert est['output_canvas_bytes'] == 256 * 256 * 3 * 2, est['output_canvas_bytes']
    print('  OK   uint16 input with out_dtype_size=2 -> canvas doubles')


def check_preflight_log():
    print('=== 2. log_preflight: one INFO line, conditional WARNING ===')
    from realesrgan.telemetry import log_preflight

    test_logger, handler = _capture_logger('telemetry-test.preflight')
    try:
        img = np.zeros((1920, 1080, 3), dtype=np.uint8)
        est = log_preflight(img, 4, 256, test_logger)
        assert est['output_canvas_bytes'] == 7680 * 4320 * 3, est['output_canvas_bytes']
        info = handler.messages(logging.INFO)
        assert len(info) == 1, f'expected exactly one INFO line, got {len(info)}: {info}'
        line = info[0]
        for expected in ('[preflight]', '1920x1080x3', 'uint8', '2.1 MP', 'scale 4', 'output canvas', 'tile=256'):
            assert expected in line, f'"{expected}" missing from: {line}'
        assert handler.messages(logging.WARNING) == [], handler.messages(logging.WARNING)
        print(f'  OK   single INFO line: {line}')

        handler.records.clear()
        small = np.zeros((512, 512, 3), dtype=np.uint8)  # canvas = 2048*2048*3 = 12.6 MB
        log_preflight(small, 4, 256, test_logger, warn_bytes=1 << 20)
        assert len(handler.messages(logging.INFO)) == 1, 'WARNING path must not add a second INFO line'
        warnings = handler.messages(logging.WARNING)
        assert len(warnings) == 1, f'expected exactly one WARNING, got {len(warnings)}: {warnings}'
        assert 'exceeds' in warnings[0] and 'advisory threshold' in warnings[0], warnings[0]
        print(f'  OK   WARNING above lowered threshold: {warnings[0]}')

        handler.records.clear()
        log_preflight(small, 4, 0, test_logger)
        line = handler.messages(logging.INFO)[0]
        assert 'no tiling' in line, line
        assert 'tile=' not in line, line
        print('  OK   tile=0 line notes "no tiling"')
    finally:
        test_logger.removeHandler(handler)


def check_stage_timer():
    print('=== 3. StageTimer accumulation and summary ===')
    from realesrgan.telemetry import StageTimer

    test_logger, handler = _capture_logger('telemetry-test.timer')
    try:
        timer = StageTimer(test_logger)
        with timer.stage('load'):
            time.sleep(0.02)
        with timer.stage('infer'):
            time.sleep(0.05)
        summary = timer.summary()
        assert summary['load'] > 0, summary
        assert summary['infer'] >= 0.05, summary  # time.sleep bounds it from below
        print(f'  OK   stage() contexts: load {summary["load"]:.3f}s, infer {summary["infer"]:.3f}s')

        # accumulation: recording the same stage again adds to the total
        with timer.stage('infer'):
            time.sleep(0.01)
        accumulated = timer.summary()
        assert accumulated['infer'] > summary['infer'], (summary, accumulated)
        assert accumulated['load'] == summary['load'], (summary, accumulated)
        print(f'  OK   repeated stage accumulates: infer {accumulated["infer"]:.3f}s total')

        # summary() returns an isolated copy, not the live dict
        snapshot = timer.summary()
        snapshot['infer'] = -1.0
        assert timer.summary()['infer'] > 0, timer.summary()
        print('  OK   summary() returns an isolated copy')

        # per-stage records stay at DEBUG level, so INFO output stays clean
        assert handler.messages(logging.INFO) == [], handler.messages(logging.INFO)
        assert len(handler.messages(logging.DEBUG)) == 3, handler.messages(logging.DEBUG)
        print('  OK   per-stage records are DEBUG-only')

        # the literal one-shot form from the spec also works standalone
        with StageTimer(test_logger, 'inference') as one_shot:
            time.sleep(0.01)
        assert one_shot.summary()['inference'] > 0, one_shot.summary()
        assert set(one_shot.summary()) == {'inference'}, one_shot.summary()
        print('  OK   StageTimer(logger, "inference") one-shot form records its own stage')
    finally:
        test_logger.removeHandler(handler)


def check_log_summary():
    print('=== 4. log_summary line format ===')
    from realesrgan.telemetry import log_summary

    test_logger, handler = _capture_logger('telemetry-test.summary')
    try:
        timings = {'load': 1.2, 'infer': 120.3, 'save': 3.1}
        log_summary(test_logger, timings, 45)
        info = handler.messages(logging.INFO)
        assert len(info) == 1, info
        expected = '[timing] load 1.2s | 45 images: infer 120.3s (2.67s/img), save 3.1s'
        assert info[0] == expected, f'{info[0]!r} != {expected!r}'
        print(f'  OK   {info[0]}')

        handler.records.clear()
        log_summary(test_logger, {'load': 1.2, 'infer': 120.3, 'save': 3.1}, 0)
        line = handler.messages(logging.INFO)[0]
        assert line == '[timing] load 1.2s, infer 120.3s, save 3.1s', line
        print(f'  OK   n_images=0 -> plain totals: {line}')

        handler.records.clear()
        log_summary(test_logger, {}, 3)
        assert handler.messages(logging.INFO) == ['[timing] no stages recorded'], handler.messages(logging.INFO)
        print('  OK   empty timings -> "no stages recorded"')
    finally:
        test_logger.removeHandler(handler)


def main():
    checks = [check_estimate_math, check_preflight_log, check_stage_timer, check_log_summary]
    failed = False
    for check in checks:
        try:
            check()
        except AssertionError as error:
            print(f'  FAIL {check.__name__}: {error}')
            failed = True
        except Exception as error:  # report every other failure and exit 1 below
            print(f'  FAIL {check.__name__}: {type(error).__name__}: {error}')
            failed = True
    if failed:
        sys.exit(1)
    print('\nALL TELEMETRY CHECKS PASSED')


if __name__ == '__main__':
    main()
