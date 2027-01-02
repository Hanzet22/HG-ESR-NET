"""Compilation artifact registry with full compatibility keys (ROADMAP 18.8).

Cache safety rule: a lookup validates the *entire* key - graph identity,
architecture, weights hash, compiler and version, precision, shape mode, and
device class - plus the artifact file's integrity hash. A filename or model
name is never a sufficient cache key, and a tampered or missing artifact is
quarantined instead of silently reused.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from .contracts import POLICY_VERSION

REGISTRY_SCHEMA_VERSION = '18.8-v1'

_integrity_memo = {}
_integrity_stats = {'hits': 0, 'misses': 0, 'invalidations': 0}


def sha256_of_file(path):
    """Content hash used as the artifact integrity hash (18.8)."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_of_file_cached(path):
    """sha256_of_file with a stat-validated memo (B7).

    Re-hashing an unchanged artifact on every lookup costs about as much as
    the verified computation itself (measured, BOTTLENECK-ANALYSIS B7). The
    memo keys on (mtime_ns, size); a changed file is re-hashed and the old
    entry invalidated, so tampering that changes either is still caught.
    A same-mtime same-size content swap is the documented residual risk,
    recorded here instead of hidden.
    """
    stat = os.stat(path)
    stamp = (stat.st_mtime_ns, stat.st_size)
    cached = _integrity_memo.get(str(path))
    if cached is not None:
        if cached[0] == stamp:
            _integrity_stats['hits'] += 1
            return cached[1]
        _integrity_stats['invalidations'] += 1
    _integrity_stats['misses'] += 1
    digest = sha256_of_file(path)
    _integrity_memo[str(path)] = (stamp, digest)
    return digest


def integrity_memo_stats():
    """Hit/miss/invalidation counters of the integrity memo (18.10)."""
    return dict(_integrity_stats)


def reset_integrity_memo():
    """Clear the memo and its counters (tests and policy resets)."""
    _integrity_memo.clear()
    _integrity_stats.update(hits=0, misses=0, invalidations=0)


@dataclass(frozen=True)
class ArtifactKey:
    """The full compatibility key for one reusable artifact (18.8)."""

    graph_id: str
    arch_name: str
    weights_hash: str
    compiler: str
    compiler_version: str
    dtype_key: str
    shape_mode: str
    device_class: str
    shape_signature: str = ''

    def problems(self):
        """Return key problems; empty means the key is lookup-safe."""
        issues = []
        required = {
            'graph_id': self.graph_id,
            'arch_name': self.arch_name,
            'weights_hash': self.weights_hash,
            'compiler': self.compiler,
            'compiler_version': self.compiler_version,
            'dtype_key': self.dtype_key,
            'shape_mode': self.shape_mode,
            'device_class': self.device_class,
        }
        for field_name, value in required.items():
            if not value:
                issues.append(f'compatibility key field {field_name!r} must be set')
        if self.shape_mode not in ('static', 'dynamic'):
            issues.append(f'shape_mode must be static or dynamic, got {self.shape_mode!r}')
        return issues


@dataclass
class ArtifactRecord:
    """One registered artifact: its key, file, integrity hash, and status."""

    key: ArtifactKey
    artifact_path: str
    integrity_hash: str
    artifact_kind: str = 'binary'
    status: str = 'valid'
    quarantine_reason: str = ''
    policy_version: str = POLICY_VERSION
    schema_version: str = REGISTRY_SCHEMA_VERSION

    def problems(self):
        """Return record problems; empty means the record is registrable."""
        issues = list(self.key.problems())
        if self.artifact_kind not in ('binary', 'metadata'):
            issues.append(f'artifact_kind must be binary or metadata, got {self.artifact_kind!r}')
        if self.artifact_kind == 'binary':
            if not self.artifact_path:
                issues.append('binary artifacts must record artifact_path')
            if not self.integrity_hash:
                issues.append('binary artifacts must record integrity_hash')
        if self.status not in ('valid', 'quarantined'):
            issues.append(f'status must be valid or quarantined, got {self.status!r}')
        return issues

    def to_json(self):
        """JSON form for on-disk registry persistence."""
        return json.dumps(asdict(self), indent=1, sort_keys=True)


class ArtifactRegistry:
    """In-memory registry with on-disk persistence and quarantine on mismatch."""

    def __init__(self, cache_dir=None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._records = {}

    def register(self, record):
        """Register a validated record; returns the list of problems (if any)."""
        issues = record.problems()
        if issues:
            return issues
        if record.key in self._records:
            return [f'artifact already registered for key {record.key}']
        if (record.artifact_kind == 'binary' and self.cache_dir is not None
                and not Path(record.artifact_path).is_file()):
            return [f'artifact file missing: {record.artifact_path}']
        self._records[record.key] = record
        return []

    def lookup(self, key, verify_integrity=True):
        """Full-key lookup with integrity verification (18.8).

        Returns the record only when every key field matches, the status is
        valid, the file exists, and the content hash still matches. Any
        mismatch quarantines the record and returns None.
        """
        record = self._records.get(key)
        if record is None or record.status != 'valid':
            return None
        if record.artifact_kind == 'metadata':
            return record
        path = Path(record.artifact_path)
        if not path.is_file():
            self.quarantine(key, 'artifact file disappeared')
            return None
        if verify_integrity:
            actual = sha256_of_file_cached(path)
            if actual != record.integrity_hash:
                self.quarantine(key, f'integrity mismatch: expected {record.integrity_hash}, got {actual}')
                return None
        return record

    def quarantine(self, key, reason):
        """Mark a record unusable with a recorded reason (18.9 retry rule)."""
        record = self._records.get(key)
        if record is None:
            return False
        record.status = 'quarantined'
        record.quarantine_reason = reason
        return True

    def valid_records(self):
        """All currently valid records, for telemetry (18.10)."""
        return [record for record in self._records.values() if record.status == 'valid']

    def save(self, path):
        """Persist every record (including quarantined ones) to disk."""
        payload = {
            'schema_version': REGISTRY_SCHEMA_VERSION,
            'policy_version': POLICY_VERSION,
            'records': [record.to_json() for record in self._records.values()],
        }
        Path(path).write_text(json.dumps(payload, indent=1))

    def __len__(self):
        return len(self._records)


def report_artifact_cache(cache_dir):
    """Report the on-disk AOT artifact cache for observability (V1.5.2).

    Returns the artifact count, total bytes, and a per-file breakdown so
    cache hygiene (growth, duplicates across dtype keys, quarantine orphans)
    is measurable instead of invisible. Missing directories report zero
    rather than raising.
    """
    path = Path(cache_dir)
    files = []
    total_bytes = 0
    if path.exists():
        for artifact in sorted(path.glob('*.onnx')):
            size = artifact.stat().st_size
            total_bytes += size
            files.append({'file': artifact.name, 'bytes': size})
    return {
        'cache_dir': str(path),
        'artifacts': len(files),
        'total_bytes': total_bytes,
        'files': files,
    }
