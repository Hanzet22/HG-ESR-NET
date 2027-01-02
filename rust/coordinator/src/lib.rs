//! HG-ESR-NET Rust coordination core prototype (ROADMAP 18.7, 18.9).
//!
//! Coarse-grained task coordination only: dependency DAG bookkeeping, a
//! bounded work queue with backpressure, completion events, a memory budget
//! for admission control, and cancellation. This crate never touches tensor
//! data - tasks carry an id, a region id, and a caller-supplied cost
//! estimate; tensors stay on the Python/backend side of the FFI boundary.
//!
//! Zero-copy contract (V1.5.7, finding B10): a task may carry a caller
//! buffer as (pointer, byte length). The pointer is recorded for real-cost
//! budget accounting and is NEVER dereferenced, read, or written by this
//! crate - tensor data stays on the caller's side of the FFI boundary, the
//! same contract the Python IOBinding feed follows.
//!
//! Prototype status (18.11 Phase 4): the queue/event/budget machinery is
//! real and tested, but it does not yet own production scheduling. Every use
//! must report that the coordinator is a prototype (no silent substitution).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Lifecycle states for one submitted task (18.9 classification).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskState {
    /// Registered, waiting for dependencies.
    Blocked,
    /// In the bounded queue, waiting for a worker slot.
    Queued,
    /// Admitted: in flight and inside the resource budget.
    Running,
    /// Finished successfully; completion event released.
    Completed,
    /// Explicitly cancelled; never silently retried.
    Cancelled,
}

/// One unit of work. `cost_bytes` is the caller's memory estimate used for
/// budget admission (18.9) - the coordinator never allocates tensors.
/// With `add_task_with_buffer` the cost is the buffer's real byte length and
/// `buffer_ptr` is recorded without ever being dereferenced (V1.5.7).
#[derive(Clone, Debug)]
pub struct Task {
    pub id: u64,
    pub region_id: String,
    pub deps: Vec<u64>,
    pub cost_bytes: u64,
    pub state: TaskState,
    pub buffer_ptr: u64,
    pub buffer_bytes: u64,
}

#[derive(Debug)]
pub enum CoordError {
    QueueFull,
    OverBudget,
    UnknownTask(u64),
    AlreadyCancelled,
}

struct Shared {
    queue: VecDeque<u64>,
    capacity: usize,
    budget_bytes: u64,
    committed_bytes: u64,
    tasks: HashMap<u64, Task>,
    completed: Vec<u64>,
    cancelled: bool,
    feed_done: bool,
}

/// The coordinator: dependency DAG + bounded queue + events + budget.
pub struct Coordinator {
    shared: Mutex<Shared>,
    signal: Condvar,
    next_id: AtomicU64,
}

impl Coordinator {
    /// Create a coordinator with a bounded queue and a memory budget.
    pub fn new(queue_capacity: usize, budget_bytes: u64) -> Self {
        Coordinator {
            shared: Mutex::new(Shared {
                queue: VecDeque::new(),
                capacity: queue_capacity.max(1),
                budget_bytes,
                committed_bytes: 0,
                tasks: HashMap::new(),
                completed: Vec::new(),
                cancelled: false,
                feed_done: false,
            }),
            signal: Condvar::new(),
            next_id: AtomicU64::new(1),
        }
    }

    /// Register a task and its dependencies. Returns the assigned id.
    pub fn add_task(&self, region_id: &str, deps: &[u64], cost_bytes: u64) -> u64 {
        self.add_task_with_buffer(region_id, deps, 0, cost_bytes)
    }

    /// Register a task carrying a caller buffer: the real byte length is the
    /// budget cost and the pointer is recorded without ever being
    /// dereferenced (zero-copy contract, V1.5.7).
    pub fn add_task_with_buffer(
        &self,
        region_id: &str,
        deps: &[u64],
        buffer_ptr: u64,
        buffer_bytes: u64,
    ) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let task = Task {
            id,
            region_id: region_id.to_string(),
            deps: deps.to_vec(),
            cost_bytes: buffer_bytes,
            state: TaskState::Blocked,
            buffer_ptr,
            buffer_bytes,
        };
        self.shared.lock().unwrap().tasks.insert(id, task);
        id
    }

    /// Detect dependency cycles among the given tasks (18.4.3).
    pub fn detect_cycle(&self, ids: &[u64]) -> Option<Vec<u64>> {
        let shared = self.shared.lock().unwrap();
        let mut indegree: HashMap<u64, usize> = HashMap::new();
        let mut dependents: HashMap<u64, Vec<u64>> = HashMap::new();
        for id in ids {
            indegree.entry(*id).or_insert(0);
        }
        for id in ids {
            if let Some(task) = shared.tasks.get(id) {
                for dep in &task.deps {
                    if ids.contains(dep) {
                        *indegree.entry(*id).or_insert(0) += 1;
                        dependents.entry(*dep).or_default().push(*id);
                    }
                }
            }
        }
        let mut ready: Vec<u64> = indegree
            .iter()
            .filter(|(_, degree)| **degree == 0)
            .map(|(id, _)| *id)
            .collect();
        let mut ordered = 0usize;
        while let Some(current) = ready.pop() {
            ordered += 1;
            if let Some(children) = dependents.get(&current) {
                for child in children {
                    if let Some(degree) = indegree.get_mut(child) {
                        *degree -= 1;
                        if *degree == 0 {
                            ready.push(*child);
                        }
                    }
                }
            }
        }
        if ordered != indegree.len() {
            let stuck: Vec<u64> = indegree
                .iter()
                .filter(|(_, degree)| **degree > 0)
                .map(|(id, _)| *id)
                .collect();
            Some(stuck)
        } else {
            None
        }
    }

    /// Submit a task: admission control (budget), then the bounded queue.
    /// Backpressure is explicit - a full queue returns `QueueFull` (18.4.2).
    pub fn submit(&self, id: u64) -> Result<TaskState, CoordError> {
        let mut shared = self.shared.lock().unwrap();
        if shared.cancelled {
            return Err(CoordError::AlreadyCancelled);
        }
        let cost = {
            let task = shared.tasks.get(&id).ok_or(CoordError::UnknownTask(id))?;
            if matches!(task.state, TaskState::Cancelled) {
                return Err(CoordError::AlreadyCancelled);
            }
            task.cost_bytes
        };
        if shared.committed_bytes + cost > shared.budget_bytes {
            return Err(CoordError::OverBudget);
        }
        if shared.queue.len() >= shared.capacity {
            return Err(CoordError::QueueFull);
        }
        shared.committed_bytes += cost;
        if let Some(task) = shared.tasks.get_mut(&id) {
            task.state = TaskState::Queued;
        }
        shared.queue.push_back(id);
        drop(shared);
        self.signal.notify_all();
        Ok(TaskState::Queued)
    }

    /// Take the next queued task whose dependencies are all completed.
    /// Marks it Running and charges its cost against the budget.
    pub fn dispatch(&self) -> Option<u64> {
        let mut shared = self.shared.lock().unwrap();
        take_ready(&mut shared)
    }

    /// Event-driven blocking dispatch (V1.5.7): block on the coordinator's
    /// condition until a dependency-ready task exists, the feed-done flag is
    /// set with an empty queue, or the timeout elapses. Replaces the caller
    /// side poll loop - the core itself wakes on every submit and complete.
    pub fn wait_dispatch(&self, timeout: Duration) -> Option<u64> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.shared.lock().unwrap();
        loop {
            if let Some(id) = take_ready(&mut guard) {
                return Some(id);
            }
            if guard.feed_done {
                return None;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            let (next, _) = self.signal.wait_timeout(guard, remaining).unwrap();
            guard = next;
        }
    }

    /// Mark the producer side done: `wait_dispatch` returns immediately once
    /// the queue holds no more dependency-ready work. Recorded, never silent.
    pub fn set_feed_done(&self) {
        let mut shared = self.shared.lock().unwrap();
        shared.feed_done = true;
        drop(shared);
        self.signal.notify_all();
    }

    pub fn feed_done(&self) -> bool {
        self.shared.lock().unwrap().feed_done
    }

    /// Mark a running task completed: release its cost, record the event,
    /// and wake everything waiting on it (18.4.3 - no global barrier).
    pub fn complete(&self, id: u64) -> Result<(), CoordError> {
        {
            let mut shared = self.shared.lock().unwrap();
            let valid = {
                let task = shared.tasks.get(&id).ok_or(CoordError::UnknownTask(id))?;
                matches!(task.state, TaskState::Running | TaskState::Queued)
            };
            if !valid {
                return Err(CoordError::UnknownTask(id));
            }
            if let Some(task) = shared.tasks.get_mut(&id) {
                task.state = TaskState::Completed;
                let cost = task.cost_bytes;
                shared.committed_bytes = shared.committed_bytes.saturating_sub(cost);
            }
            shared.completed.push(id);
        }
        self.signal.notify_all();
        Ok(())
    }

    /// Wait until `expected` tasks completed or the timeout elapses.
    pub fn wait_for_completed(&self, expected: usize, timeout: Duration) -> usize {
        let deadline = Instant::now() + timeout;
        let mut guard = self.shared.lock().unwrap();
        while guard.completed.len() < expected && Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let (next, _) = self.signal.wait_timeout(guard, remaining).unwrap();
            guard = next;
        }
        guard.completed.len()
    }

    /// Cancel everything: queued work is dropped, costs released (18.9).
    pub fn cancel_all(&self) -> usize {
        let mut shared = self.shared.lock().unwrap();
        shared.cancelled = true;
        let mut cancelled = 0usize;
        for task in shared.tasks.values_mut() {
            if matches!(task.state, TaskState::Blocked | TaskState::Queued) {
                task.state = TaskState::Cancelled;
                cancelled += 1;
            }
        }
        shared.queue.clear();
        shared.committed_bytes = shared
            .tasks
            .values()
            .filter(|task| matches!(task.state, TaskState::Running))
            .map(|task| task.cost_bytes)
            .sum();
        cancelled
    }

    pub fn state_of(&self, id: u64) -> Option<TaskState> {
        self.shared.lock().unwrap().tasks.get(&id).map(|t| t.state)
    }

    pub fn completed_ids(&self) -> Vec<u64> {
        self.shared.lock().unwrap().completed.clone()
    }

    pub fn committed_bytes(&self) -> u64 {
        self.shared.lock().unwrap().committed_bytes
    }
}

/// Remove the first dependency-ready queued task, marking it Running.
/// Tasks already completed (or cancelled) are dropped from the queue and
/// never re-dispatched - completing a queued task is a no-op for dispatch.
fn take_ready(shared: &mut Shared) -> Option<u64> {
    let mut chosen: Option<usize> = None;
    for (index, queued) in shared.queue.iter().enumerate() {
        let ready = shared.tasks.get(queued).map(|task| {
            matches!(task.state, TaskState::Queued)
                && task.deps.iter().all(|dep| shared.completed.contains(dep))
        });
        match ready {
            Some(true) => {
                chosen = Some(index);
                break;
            }
            Some(false) if matches!(shared.tasks.get(queued).map(|t| t.state), Some(TaskState::Completed)) => {
                // Stale entry: completed while still queued. Drop it.
                shared.queue.remove(index);
                return take_ready(shared);
            }
            _ => {}
        }
    }
    let index = chosen?;
    let id = shared.queue.remove(index)?;
    if let Some(task) = shared.tasks.get_mut(&id) {
        task.state = TaskState::Running;
    }
    Some(id)
}

// ---- Coarse-grained C ABI (18.7): dispatch tasks, never tensor ops. ----

use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_ulonglong};

/// `hg_coord_new(queue_capacity, budget_bytes) -> handle`
#[no_mangle]
pub extern "C" fn hg_coord_new(
    queue_capacity: usize,
    budget_bytes: c_ulonglong,
) -> *mut Coordinator {
    Box::into_raw(Box::new(Coordinator::new(queue_capacity, budget_bytes)))
}

/// `hg_coord_add_task(handle, region_id, deps, deps_len, cost) -> id (0 on error)`
#[no_mangle]
pub extern "C" fn hg_coord_add_task(
    handle: *mut Coordinator,
    region_id: *const c_char,
    deps: *const c_ulonglong,
    deps_len: usize,
    cost_bytes: c_ulonglong,
) -> c_ulonglong {
    if region_id.is_null() {
        return 0;
    }
    let coordinator = unsafe { &mut *handle };
    let region = unsafe { CStr::from_ptr(region_id) }
        .to_string_lossy()
        .into_owned();
    let mut dependencies = Vec::with_capacity(deps_len);
    if !deps.is_null() && deps_len > 0 {
        let slice = unsafe { std::slice::from_raw_parts(deps, deps_len) };
        dependencies.extend_from_slice(slice);
    }
    coordinator.add_task(&region, &dependencies, cost_bytes)
}

/// `hg_coord_submit(handle, id) -> 0 ok, 1 queue full, 2 over budget, 3 unknown`
#[no_mangle]
pub extern "C" fn hg_coord_submit(handle: *mut Coordinator, id: c_ulonglong) -> c_int {
    let coordinator = unsafe { &mut *handle };
    match coordinator.submit(id) {
        Ok(_) => 0,
        Err(CoordError::QueueFull) => 1,
        Err(CoordError::OverBudget) => 2,
        Err(_) => 3,
    }
}

/// `hg_coord_dispatch(handle) -> id or 0`
#[no_mangle]
pub extern "C" fn hg_coord_dispatch(handle: *mut Coordinator) -> c_ulonglong {
    let coordinator = unsafe { &mut *handle };
    coordinator.dispatch().unwrap_or(0)
}

/// `hg_coord_add_task_with_buffer(handle, region_id, deps, deps_len, buffer_ptr, buffer_bytes) -> id`
/// The pointer is recorded for real-cost accounting and never dereferenced.
#[no_mangle]
pub extern "C" fn hg_coord_add_task_with_buffer(
    handle: *mut Coordinator,
    region_id: *const c_char,
    deps: *const c_ulonglong,
    deps_len: usize,
    buffer_ptr: c_ulonglong,
    buffer_bytes: c_ulonglong,
) -> c_ulonglong {
    if region_id.is_null() {
        return 0;
    }
    let coordinator = unsafe { &mut *handle };
    let region = unsafe { CStr::from_ptr(region_id) }
        .to_string_lossy()
        .into_owned();
    let mut dependencies = Vec::with_capacity(deps_len);
    if !deps.is_null() && deps_len > 0 {
        let slice = unsafe { std::slice::from_raw_parts(deps, deps_len) };
        dependencies.extend_from_slice(slice);
    }
    coordinator.add_task_with_buffer(&region, &dependencies, buffer_ptr, buffer_bytes)
}

/// `hg_coord_wait_dispatch(handle, timeout_ms) -> id or 0`
#[no_mangle]
pub extern "C" fn hg_coord_wait_dispatch(
    handle: *mut Coordinator,
    timeout_ms: c_ulonglong,
) -> c_ulonglong {
    let coordinator = unsafe { &mut *handle };
    coordinator
        .wait_dispatch(Duration::from_millis(timeout_ms))
        .unwrap_or(0)
}

/// `hg_coord_set_feed_done(handle)`
#[no_mangle]
pub extern "C" fn hg_coord_set_feed_done(handle: *mut Coordinator) {
    let coordinator = unsafe { &mut *handle };
    coordinator.set_feed_done();
}

/// `hg_coord_committed_bytes(handle) -> committed budget bytes`
#[no_mangle]
pub extern "C" fn hg_coord_committed_bytes(handle: *mut Coordinator) -> c_ulonglong {
    let coordinator = unsafe { &mut *handle };
    coordinator.committed_bytes()
}

/// `hg_coord_complete(handle, id) -> 0 ok`
#[no_mangle]
pub extern "C" fn hg_coord_complete(handle: *mut Coordinator, id: c_ulonglong) -> c_int {
    let coordinator = unsafe { &mut *handle };
    match coordinator.complete(id) {
        Ok(_) => 0,
        Err(_) => 1,
    }
}

/// `hg_coord_wait_completed(handle, expected, timeout_ms) -> completed count`
#[no_mangle]
pub extern "C" fn hg_coord_wait_completed(
    handle: *mut Coordinator,
    expected: usize,
    timeout_ms: c_ulonglong,
) -> usize {
    let coordinator = unsafe { &mut *handle };
    coordinator.wait_for_completed(expected, Duration::from_millis(timeout_ms))
}

/// `hg_coord_cancel_all(handle) -> cancelled count`
#[no_mangle]
pub extern "C" fn hg_coord_cancel_all(handle: *mut Coordinator) -> usize {
    let coordinator = unsafe { &mut *handle };
    coordinator.cancel_all()
}

/// `hg_coord_free(handle)`
#[no_mangle]
pub extern "C" fn hg_coord_free(handle: *mut Coordinator) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle)) };
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;

    use super::*;

    #[test]
    fn dependency_order_is_respected() {
        let coordinator = Coordinator::new(8, u64::MAX);
        let first = coordinator.add_task("stem", &[], 10);
        let second = coordinator.add_task("body", &[first], 10);
        let third = coordinator.add_task("coda", &[second], 10);
        for id in [first, second, third] {
            coordinator.submit(id).unwrap();
        }
        assert_eq!(coordinator.dispatch(), Some(first));
        assert_eq!(coordinator.dispatch(), None);
        coordinator.complete(first).unwrap();
        assert_eq!(coordinator.dispatch(), Some(second));
        coordinator.complete(second).unwrap();
        assert_eq!(coordinator.dispatch(), Some(third));
        coordinator.complete(third).unwrap();
        assert_eq!(coordinator.completed_ids(), vec![first, second, third]);
    }

    #[test]
    fn bounded_queue_applies_backpressure() {
        let coordinator = Coordinator::new(1, u64::MAX);
        let a = coordinator.add_task("a", &[], 1);
        let b = coordinator.add_task("b", &[], 1);
        coordinator.submit(a).unwrap();
        assert!(matches!(coordinator.submit(b), Err(CoordError::QueueFull)));
    }

    #[test]
    fn budget_admission_rejects_overcommit() {
        let coordinator = Coordinator::new(8, 100);
        let big = coordinator.add_task("big", &[], 150);
        assert!(matches!(
            coordinator.submit(big),
            Err(CoordError::OverBudget)
        ));
        let small = coordinator.add_task("small", &[], 60);
        coordinator.submit(small).unwrap();
        assert_eq!(coordinator.committed_bytes(), 60);
        coordinator.complete(small).unwrap();
        assert_eq!(coordinator.committed_bytes(), 0);
    }

    #[test]
    fn cycle_detection_reports_stuck_tasks() {
        let coordinator = Coordinator::new(8, u64::MAX);
        let a = coordinator.add_task("a", &[], 0);
        let b = coordinator.add_task("b", &[a], 0);
        // Build the back edge by hand: b's completion would feed a.
        coordinator
            .shared
            .lock()
            .unwrap()
            .tasks
            .get_mut(&a)
            .unwrap()
            .deps
            .push(b);
        assert!(coordinator.detect_cycle(&[a, b]).is_some());
        assert!(coordinator.detect_cycle(&[a]).is_none());
    }

    #[test]
    fn cancellation_releases_queued_work() {
        let coordinator = Coordinator::new(8, u64::MAX);
        let a = coordinator.add_task("a", &[], 40);
        let b = coordinator.add_task("b", &[a], 40);
        coordinator.submit(a).unwrap();
        coordinator.submit(b).unwrap();
        assert_eq!(coordinator.committed_bytes(), 80);
        assert_eq!(coordinator.cancel_all(), 2);
        assert_eq!(coordinator.committed_bytes(), 0);
        assert_eq!(coordinator.state_of(b), Some(TaskState::Cancelled));
        assert!(matches!(
            coordinator.submit(b),
            Err(CoordError::AlreadyCancelled)
        ));
    }

    #[test]
    fn wait_for_completed_respects_events() {
        let coordinator = Arc::new(Coordinator::new(8, u64::MAX));
        let ids: Vec<u64> = (0..4)
            .map(|index| coordinator.add_task(&format!("r{index}"), &[], 1))
            .collect();
        for id in &ids {
            coordinator.submit(*id).unwrap();
        }
        let worker = {
            let coordinator = Arc::clone(&coordinator);
            std::thread::spawn(move || {
                while let Some(id) = coordinator.dispatch() {
                    std::thread::sleep(Duration::from_millis(5));
                    coordinator.complete(id).unwrap();
                }
            })
        };
        let done = coordinator.wait_for_completed(4, Duration::from_secs(2));
        assert_eq!(done, 4);
        worker.join().unwrap();
    }

    #[test]
    fn c_abi_round_trip() {
        let handle = hg_coord_new(4, u64::MAX);
        let region = CString::new("region_a").unwrap();
        let id = hg_coord_add_task(handle, region.as_ptr(), std::ptr::null(), 0, 5);
        assert!(id > 0);
        assert_eq!(hg_coord_submit(handle, id), 0);
        let dispatched = hg_coord_dispatch(handle);
        assert_eq!(dispatched, id);
        assert_eq!(hg_coord_complete(handle, dispatched), 0);
        assert_eq!(hg_coord_wait_completed(handle, 1, 100), 1);
        assert_eq!(hg_coord_cancel_all(handle), 0);
        hg_coord_free(handle);
    }

    #[test]
    fn wait_dispatch_wakes_on_submit_from_another_thread() {
        let coordinator = Arc::new(Coordinator::new(4, u64::MAX));
        let feeder = {
            let coordinator = Arc::clone(&coordinator);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                let id = coordinator.add_task("late", &[], 1);
                coordinator.submit(id).unwrap();
                id
            })
        };
        let started = Instant::now();
        let dispatched = coordinator.wait_dispatch(Duration::from_secs(2));
        assert_eq!(dispatched, Some(feeder.join().unwrap()));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn wait_dispatch_returns_promptly_after_feed_done() {
        let coordinator = Coordinator::new(4, u64::MAX);
        coordinator.set_feed_done();
        assert!(coordinator.feed_done());
        let started = Instant::now();
        assert_eq!(coordinator.wait_dispatch(Duration::from_millis(500)), None);
        assert!(started.elapsed() < Duration::from_millis(400));
    }

    #[test]
    fn wait_dispatch_times_out_when_idle() {
        let coordinator = Coordinator::new(4, u64::MAX);
        let started = Instant::now();
        assert_eq!(coordinator.wait_dispatch(Duration::from_millis(30)), None);
        assert!(started.elapsed() >= Duration::from_millis(25));
    }

    #[test]
    fn buffer_task_charges_real_bytes_against_the_budget() {
        let coordinator = Coordinator::new(8, 100);
        let too_big = coordinator.add_task_with_buffer("big", &[], 0xdead_beef, 150);
        assert!(matches!(
            coordinator.submit(too_big),
            Err(CoordError::OverBudget)
        ));
        let fitting = coordinator.add_task_with_buffer("fits", &[], 0xdead_beef, 60);
        coordinator.submit(fitting).unwrap();
        assert_eq!(coordinator.committed_bytes(), 60);
        coordinator.complete(fitting).unwrap();
        assert_eq!(coordinator.committed_bytes(), 0);
    }

    #[test]
    fn completed_task_still_queued_is_never_redispatched() {
        let coordinator = Coordinator::new(8, u64::MAX);
        let a = coordinator.add_task("a", &[], 1);
        coordinator.submit(a).unwrap();
        // Completing a queued task must not leave it dispatchable.
        coordinator.complete(a).unwrap();
        assert_eq!(coordinator.dispatch(), None);
        assert_eq!(coordinator.wait_dispatch(Duration::from_millis(10)), None);
        let b = coordinator.add_task("b", &[], 1);
        coordinator.submit(b).unwrap();
        assert_eq!(coordinator.dispatch(), Some(b));
    }

    #[test]
    fn c_abi_buffer_and_event_round_trip() {
        let handle = hg_coord_new(4, u64::MAX);
        let region = CString::new("tile").unwrap();
        let fake_ptr: c_ulonglong = 0x1234_5678;
        let id = hg_coord_add_task_with_buffer(handle, region.as_ptr(), std::ptr::null(), 0, fake_ptr, 96);
        assert!(id > 0);
        assert_eq!(hg_coord_committed_bytes(handle), 0);
        assert_eq!(hg_coord_submit(handle, id), 0);
        assert_eq!(hg_coord_committed_bytes(handle), 96);
        assert_eq!(hg_coord_wait_dispatch(handle, 100), id);
        assert_eq!(hg_coord_complete(handle, id), 0);
        assert_eq!(hg_coord_committed_bytes(handle), 0);
        hg_coord_set_feed_done(handle);
        assert_eq!(hg_coord_wait_dispatch(handle, 200), 0);
        hg_coord_free(handle);
    }
}
