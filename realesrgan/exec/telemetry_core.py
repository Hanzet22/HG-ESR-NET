"""Rust-core telemetry aggregation with a pure-Python fallback (V1.6.7).

ROADMAP 18.7 assigns "runtime telemetry aggregation and structured execution
status" to the Rust coordination layer. This module exposes that half: a
`TelemetryCore` protocol with two implementations -

  - `RustTelemetryCore`   : counts live in the Rust core over an integer-only
    coarse-grained FFI (hg_tel_*); per-tile drift crosses as a caller-scaled
    fixed-point integer, tensors never cross at all.
  - `PythonTelemetryCore` : the identical protocol in pure Python, used when
    the shared library is absent or predates V1.6.7.

`build_telemetry_core()` picks Rust when available and reports which backend
is live in every snapshot (`backend`), never substituting silently. A Rust
FFI failure mid-run degrades to no-op recording with `degraded: True` in the
snapshot - recorded evidence, not an exception inside a worker.
"""
from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path

DRIFT_SCALE = 1_000_000_000

# Same target the RustBridge resolves (coordinator.py DEFAULT_COORDINATOR_LIB);
# computed locally so this module never imports the coordinator (it is the
# one that imports us - an import here would be circular).
_DEFAULT_LIB = Path(
    __file__).resolve().parents[2] / 'rust' / 'coordinator' / 'target' / 'release' / 'libhg_coordinator.so'


def _resolve_lib(lib_path=None):
    """Load the shared library, or return None when absent/unloadable."""
    path = Path(lib_path or os.environ.get('HG_COORDINATOR_LIB') or _DEFAULT_LIB)
    if not path.is_file():
        return None
    try:
        return ctypes.CDLL(str(path))
    except OSError:
        return None


class PythonTelemetryCore:
    """Pure-Python telemetry aggregator with the identical protocol (18.7)."""

    backend = 'python-fallback'

    def __init__(self):
        import time

        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._tiles_completed = 0
        self._path_counts = {}
        self._error_counts = {}
        self._region_counts = {}
        self._drift_max = 0.0
        self._drift_samples = 0

    def record_tile(self, path, error_kind=None, drift=None):
        with self._lock:
            self._path_counts[path] = self._path_counts.get(path, 0) + 1
            self._tiles_completed += 1
            if error_kind is not None:
                self._error_counts[error_kind] = self._error_counts.get(error_kind, 0) + 1
            if drift is not None and drift > 0:
                self._drift_samples += 1
                self._drift_max = max(self._drift_max, drift)

    def record_region(self, effective_path):
        with self._lock:
            self._region_counts[effective_path] = self._region_counts.get(effective_path, 0) + 1

    def snapshot(self):
        with self._lock:
            return {
                'backend': self.backend,
                'degraded': False,
                'tiles_completed': self._tiles_completed,
                'path_counts': dict(self._path_counts),
                'error_counts': dict(self._error_counts),
                'region_counts': dict(self._region_counts),
                'drift_max': self._drift_max,
                'drift_samples': self._drift_samples,
            }

    def close(self):
        """No-op for the pure-Python core; protocol parity with the Rust one."""
        return None


class RustTelemetryCore:
    """Telemetry aggregation inside the Rust core over the hg_tel_* FFI (18.7)."""

    backend = 'rust-prototype'

    def __init__(self, lib=None):
        import time

        self._lib = lib if lib is not None else _resolve_lib()
        if self._lib is None or not hasattr(self._lib, 'hg_tel_new'):
            raise RuntimeError('Rust telemetry core unavailable (library missing or predates V1.6.7)')
        self._started = time.monotonic()
        self._degraded = False
        self._lib.hg_tel_new.argtypes = []
        self._lib.hg_tel_new.restype = ctypes.c_void_p
        self._handle = self._lib.hg_tel_new()
        self._lib.hg_tel_record_tile.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulonglong]
        self._lib.hg_tel_record_tile.restype = ctypes.c_int
        self._lib.hg_tel_record_region.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.hg_tel_record_region.restype = ctypes.c_int
        self._lib.hg_tel_path_count.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.hg_tel_path_count.restype = ctypes.c_ulonglong
        self._lib.hg_tel_error_count.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.hg_tel_error_count.restype = ctypes.c_ulonglong
        self._lib.hg_tel_region_count.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.hg_tel_region_count.restype = ctypes.c_ulonglong
        self._lib.hg_tel_tiles_completed.argtypes = [ctypes.c_void_p]
        self._lib.hg_tel_tiles_completed.restype = ctypes.c_ulonglong
        self._lib.hg_tel_drift_max_nano.argtypes = [ctypes.c_void_p]
        self._lib.hg_tel_drift_max_nano.restype = ctypes.c_ulonglong
        self._lib.hg_tel_elapsed_nano.argtypes = [ctypes.c_void_p]
        self._lib.hg_tel_elapsed_nano.restype = ctypes.c_ulonglong
        self._lib.hg_tel_free.argtypes = [ctypes.c_void_p]
        self._lib.hg_tel_free.restype = None

    @property
    def available(self):
        """True while the handle is live and no FFI call has degraded."""
        return self._handle is not None and not self._degraded

    def record_tile(self, path, error_kind=None, drift=None):
        if self._handle is None:
            return
        drift_nano = int(drift * DRIFT_SCALE) if drift else 0
        try:
            self._lib.hg_tel_record_tile(
                ctypes.c_void_p(self._handle), path.encode(), None if error_kind is None else error_kind.encode(),
                ctypes.c_ulonglong(drift_nano))
        except Exception:
            self._degraded = True

    def record_region(self, effective_path):
        if self._handle is None:
            return
        try:
            self._lib.hg_tel_record_region(ctypes.c_void_p(self._handle), effective_path.encode())
        except Exception:
            self._degraded = True

    def snapshot(self):
        import time

        if self._handle is None:
            return {'backend': self.backend, 'degraded': True}
        try:
            drift_nano = int(self._lib.hg_tel_drift_max_nano(ctypes.c_void_p(self._handle)))
            return {
                'backend': self.backend,
                'degraded': self._degraded,
                'tiles_completed': int(self._lib.hg_tel_tiles_completed(ctypes.c_void_p(self._handle))),
                'drift_max': drift_nano / DRIFT_SCALE,
                'elapsed_seconds': (time.monotonic() - self._started),
                'rust_elapsed_nano': int(self._lib.hg_tel_elapsed_nano(ctypes.c_void_p(self._handle))),
            }
        except Exception:
            self._degraded = True
            return {'backend': self.backend, 'degraded': True}

    def close(self):
        """Free the Rust handle; idempotent, safe when already degraded."""
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            self._lib.hg_tel_free(ctypes.c_void_p(handle))
        except Exception:
            self._degraded = True


def build_telemetry_core(lib_path=None):
    """Rust core when the library is present and knows the V1.6.7 symbols.

    Falls back to the identical pure-Python protocol otherwise; the chosen
    backend is always reported in snapshots - never a silent substitution.
    """
    lib = _resolve_lib(lib_path)
    if lib is not None and hasattr(lib, 'hg_tel_new'):
        try:
            return RustTelemetryCore(lib=lib)
        except Exception:
            pass
    return PythonTelemetryCore()
