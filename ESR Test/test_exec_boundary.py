"""Reference tests for V1.5.7: event-driven dispatch + zero-copy buffer contract at the Rust boundary."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import threading
import time
import torch

from realesrgan.exec.coordinator import SUBMIT_OK, PythonTaskQueue, RustBridge

pytest.importorskip('torch')


@pytest.fixture()
def bridge():
    """A fresh Rust bridge per test; skipped cleanly when the library is absent."""
    instance = RustBridge(8, 10_000_000)
    if not instance.available:
        pytest.skip('Rust coordinator shared library not built (scripts/build_coordinator.sh)')
    if not getattr(instance, 'supports_buffers', False):
        pytest.skip('Rust shared library predates the V1.5.7 boundary extensions')
    yield instance
    instance.free()


def test_bridge_registers_buffer_with_real_byte_cost(bridge):
    """Budget admission charges the tensor's real bytes, not an estimate."""
    tensor = torch.rand(1, 3, 64, 64)
    real_bytes = tensor.numel() * tensor.element_size()
    task_id = bridge.add_task_with_buffer('tile-0', [], tensor)
    assert task_id > 0
    assert bridge.submit(task_id) == SUBMIT_OK
    assert bridge.committed_bytes() == real_bytes
    dispatched = bridge.dispatch()
    assert dispatched == task_id
    assert bridge.complete(task_id)
    assert bridge.committed_bytes() == 0


def test_bridge_buffer_budget_rejects_when_real_bytes_exceed(bridge):
    """A tile whose real byte size exceeds the remaining budget is rejected."""
    small = RustBridge(8, 1000)
    assert small.available
    tensor = torch.rand(1, 3, 32, 32)
    task_id = small.add_task_with_buffer('tile-big', [], tensor)
    assert small.submit(task_id) != SUBMIT_OK
    small.free()


def test_bridge_wait_dispatch_wakes_on_submit(bridge):
    """The boundary wait is event-driven: it wakes on submit, not by polling."""
    holder = {}

    def feeder():
        time.sleep(0.05)
        task_id = bridge.add_task_with_buffer('late', [], torch.rand(1, 3, 8, 8))
        bridge.submit(task_id)
        holder['id'] = task_id

    thread = threading.Thread(target=feeder)
    thread.start()
    started = time.perf_counter()
    dispatched = bridge.wait_dispatch(2.0)
    elapsed = time.perf_counter() - started
    thread.join()
    assert dispatched == holder['id']
    assert elapsed < 1.0


def test_bridge_wait_dispatch_returns_promptly_after_feed_done(bridge):
    bridge.set_feed_done()
    started = time.perf_counter()
    assert bridge.wait_dispatch(0.5) is None
    assert time.perf_counter() - started < 0.4


def test_fallback_queue_matches_the_boundary_protocol():
    """The Python fallback implements the identical event + buffer contract."""
    queue = PythonTaskQueue(8, 10_000_000)
    tensor = torch.rand(1, 3, 64, 64)
    real_bytes = tensor.numel() * tensor.element_size()
    task_id = queue.add_task_with_buffer('tile-0', [], tensor)
    assert queue.submit(task_id) == SUBMIT_OK
    assert queue.committed_bytes() == real_bytes
    assert queue.dispatch() == task_id
    assert queue.complete(task_id)
    holder = {}

    def feeder():
        time.sleep(0.05)
        late = queue.add_task_with_buffer('late', [], torch.rand(1, 3, 8, 8))
        queue.submit(late)
        holder['id'] = late

    thread = threading.Thread(target=feeder)
    thread.start()
    dispatched = queue.wait_dispatch(2.0)
    thread.join()
    assert dispatched == holder['id']
    queue.set_feed_done()
    assert queue.wait_dispatch(0.5) is None
    assert queue.complete(dispatched)
    assert queue.committed_bytes() == 0
