"""Reference tests for Phase 4: JIT path with metadata registry records (18.5, 18.8)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import time
import torch

from realesrgan.archs2.rrdbnet_arch import RRDBNet
from realesrgan.exec.artifacts import ArtifactRegistry
from realesrgan.exec.contracts import ExecutionPath
from realesrgan.exec.jit_path import JIT_COMPILER_NAME, prepare_jit_region, warm_jit_async

pytest.importorskip('torch', reason='torch is required for the JIT path tests')


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=16, num_block=1, num_grow_ch=16, scale=4)
    return net.eval()


def test_cold_jit_compile_registers_metadata_record(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    compiled, record, decision, seconds = prepare_jit_region(model, example, 'tiny_rrdb', 'rrdbnet', registry)
    assert compiled is not None
    assert record is not None
    assert record.artifact_kind == 'metadata'
    assert record.key.compiler == JIT_COMPILER_NAME
    assert record.key.shape_mode == 'static'
    assert record.key.weights_hash
    assert decision.path == ExecutionPath.JIT
    assert seconds >= 0.0


def test_warm_jit_hit_reports_cache_reuse(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    example = torch.rand(1, 3, 64, 64)
    prepare_jit_region(model, example, 'tiny_rrdb', 'rrdbnet', registry)
    _, record, decision, _ = prepare_jit_region(model, example, 'tiny_rrdb', 'rrdbnet', registry)
    assert record is None
    assert decision.path == ExecutionPath.JIT
    assert 'warm metadata hit' in decision.reason


def test_new_shape_is_a_new_static_key(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    prepare_jit_region(model, torch.rand(1, 3, 64, 64), 'tiny_rrdb', 'rrdbnet', registry)
    compiled, record, decision, _ = prepare_jit_region(model, torch.rand(1, 3, 96, 96), 'tiny_rrdb', 'rrdbnet',
                                                       registry)
    assert compiled is not None
    assert record is not None
    assert decision.path == ExecutionPath.JIT


def test_failed_warm_forward_is_compilation_failure(tmp_path):

    class Broken(torch.nn.Module):

        def forward(self, x):
            raise RuntimeError('boom')

    registry = ArtifactRegistry(cache_dir=tmp_path)
    compiled, record, decision, seconds = prepare_jit_region(Broken(), torch.rand(1, 3, 32, 32), 'broken', 'broken',
                                                             registry)
    assert compiled is None
    assert record is None
    assert decision.path == ExecutionPath.FALLBACK
    assert 'compilation_failure' in decision.reason
    assert seconds >= 0.0


def test_async_warmup_overlaps_caller_work(model, tmp_path):
    registry = ArtifactRegistry(cache_dir=tmp_path)
    telemetry = {}
    thread = warm_jit_async(model, torch.rand(1, 3, 64, 64), telemetry, 'tiny_rrdb', 'rrdbnet', registry)
    caller_started = time.perf_counter()
    while time.perf_counter() - caller_started < 0.05:
        pass
    assert thread.is_alive() or 'finished_at' in telemetry.get('jit_warmup', {})
    thread.join(timeout=120.0)
    slot = telemetry['jit_warmup']
    assert slot['started_at'] <= slot['finished_at']
    assert slot['decision'].path == ExecutionPath.JIT
    assert slot['record_registered'] is True


def test_async_warmup_signals_ready_event_and_holder(model, tmp_path):
    import threading

    registry = ArtifactRegistry(cache_dir=tmp_path)
    telemetry = {}
    holder = {}
    ready = threading.Event()
    thread = warm_jit_async(
        model, torch.rand(1, 3, 64, 64), telemetry, 'tiny_rrdb', 'rrdbnet', registry, ready_event=ready, holder=holder)
    assert thread.join(timeout=120.0) is None
    assert ready.is_set()
    assert holder['model'] is not None
    assert holder['shape'] == (1, 3, 64, 64)
    assert telemetry['jit_warmup']['compiled'] is not None
