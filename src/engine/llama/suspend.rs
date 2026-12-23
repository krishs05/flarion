//! Suspending a reply so another model can use its memory.
//!
//! When model B is requested and only model A's half-finished reply is in the
//! way, A's worker copies its conversation state to RAM at a token boundary,
//! frees context and weights, and waits. B loads and answers. A then loads
//! again and continues the same reply. The request, its sampler and its open
//! stream never leave A's worker thread, so the client only sees a pause.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use llama_cpp_2::model::params::LlamaSplitMode;
use llama_cpp_2::token::LlamaToken;
use tokio::sync::Notify;

use super::inference::NgramPool;

/// How often a suspended worker checks whether its client is still there.
const CLIENT_CHECK_INTERVAL: Duration = Duration::from_millis(100);
const DEFAULT_SAVED_STATE_MB: u64 = 2048;

/// Memory and scheduling settings shared by all local models.
#[derive(Clone)]
pub struct LocalLimits {
    /// RAM for saved conversations, across all models.
    pub saved_state: Arc<StateBudget>,
    /// `Some(min_run)` allows suspending replies of a model that has been
    /// resident for at least `min_run`.
    pub suspend_after: Option<Duration>,
    /// How long a load waits for memory held by busy models before failing.
    pub vram_wait: Duration,
}

impl Default for LocalLimits {
    fn default() -> Self {
        Self {
            saved_state: StateBudget::new(DEFAULT_SAVED_STATE_MB),
            suspend_after: None,
            vram_wait: Duration::ZERO,
        }
    }
}

/// Byte budget for conversation state kept in RAM.
pub struct StateBudget {
    max: u64,
    used: AtomicU64,
}

impl StateBudget {
    pub fn new(max_mb: u64) -> Arc<Self> {
        Arc::new(Self {
            max: max_mb.saturating_mul(1024 * 1024),
            used: AtomicU64::new(0),
        })
    }

    pub(super) fn reserve(self: &Arc<Self>, bytes: usize) -> Option<StatePermit> {
        let bytes = bytes as u64;
        self.used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|&total| total <= self.max)
            })
            .ok()?;
        self.report();
        Some(StatePermit {
            budget: self.clone(),
            bytes,
        })
    }

    fn report(&self) {
        crate::metrics::set_saved_state_bytes(self.used.load(Ordering::Relaxed));
    }
}

/// Share of a [`StateBudget`], returned when dropped.
pub(super) struct StatePermit {
    budget: Arc<StateBudget>,
    bytes: u64,
}

impl Drop for StatePermit {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::AcqRel);
        self.budget.report();
    }
}

/// KV state of one conversation, in RAM.
pub(super) struct SavedSeq {
    pub(super) tokens: Vec<LlamaToken>,
    pub(super) data: Vec<u8>,
    pub(super) _permit: Option<StatePermit>,
}

/// Identifies the file a state was computed with. State from other weights
/// would import without an error and produce garbage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct FileId {
    len: u64,
    modified: Option<SystemTime>,
}

impl FileId {
    pub(super) fn of(path: &Path) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        Some(Self {
            len: meta.len(),
            modified: meta.modified().ok(),
        })
    }
}

/// What a model leaves behind when it is unloaded, for its next load.
pub(super) struct Carried {
    pub(super) file: Option<FileId>,
    /// Least recently used first.
    pub(super) seqs: Vec<SavedSeq>,
    pub(super) ngram_pool: NgramPool,
}

pub(super) type CarrySlot = Arc<Mutex<Option<Carried>>>;

/// Where a model is placed on (re)load.
#[derive(Clone, Debug)]
pub(super) struct LoadArgs {
    pub(super) main_gpu: u32,
    pub(super) devices: Vec<usize>,
    pub(super) split_mode: LlamaSplitMode,
}

enum Phase {
    /// No reply that could be suspended.
    Idle,
    /// A reply is being generated and can stop at the next token.
    Running,
    /// Another model asked for the memory.
    Requested,
    /// Weights and context are gone. The worker waits for `Resume`.
    Suspended,
    /// Memory is reserved again.
    Resume(LoadArgs),
    /// The worker is shutting down or gone.
    Closed,
}

pub(super) enum Wake {
    Resume(LoadArgs),
    ClientGone,
    Closed,
}

/// Hand-over point between one worker thread and the async scheduler.
pub(super) struct SuspendGate {
    phase: Mutex<Phase>,
    worker: Condvar,
    scheduler: Notify,
    /// Mirrors `Phase::Requested`, so the token loop needs no lock.
    requested: AtomicBool,
    resident_since: Mutex<Instant>,
}

impl SuspendGate {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            phase: Mutex::new(Phase::Idle),
            worker: Condvar::new(),
            scheduler: Notify::new(),
            requested: AtomicBool::new(false),
            resident_since: Mutex::new(Instant::now()),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Phase> {
        self.phase.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set(&self, phase: Phase) {
        let mut guard = self.lock();
        if matches!(*guard, Phase::Closed) {
            return;
        }
        self.requested
            .store(matches!(phase, Phase::Requested), Ordering::Release);
        *guard = phase;
        drop(guard);
        self.worker.notify_all();
        self.scheduler.notify_waiters();
    }

    // ---- worker side ----

    pub(super) fn enter_reply(&self) {
        self.set(Phase::Running);
    }

    /// The reply ended, or cannot be suspended after all. Memory that was
    /// already handed over stays handed over.
    pub(super) fn leave_reply(&self) {
        if !self.is_suspended() {
            self.set(Phase::Idle);
        }
    }

    pub(super) fn suspend_requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }

    pub(super) fn confirm_suspended(&self) {
        self.set(Phase::Suspended);
    }

    /// Weights are loaded: start a new minimum residency.
    pub(super) fn mark_resident(&self) {
        *self
            .resident_since
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Instant::now();
    }

    pub(super) fn close(&self) {
        self.set(Phase::Closed);
    }

    pub(super) fn is_closed(&self) -> bool {
        matches!(*self.lock(), Phase::Closed)
    }

    /// Block until the memory is back, the client left or the worker must stop.
    pub(super) fn wait_for_resume(&self, client_gone: &mut dyn FnMut() -> bool) -> Wake {
        let mut guard = self.lock();
        loop {
            match &*guard {
                Phase::Resume(args) => {
                    let args = args.clone();
                    *guard = Phase::Idle;
                    drop(guard);
                    self.scheduler.notify_waiters();
                    return Wake::Resume(args);
                }
                Phase::Closed => return Wake::Closed,
                _ => {}
            }
            guard = self
                .worker
                .wait_timeout(guard, CLIENT_CHECK_INTERVAL)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
            if matches!(*guard, Phase::Suspended) && client_gone() {
                return Wake::ClientGone;
            }
        }
    }

    // ---- scheduler side ----

    pub(super) fn can_suspend(&self, min_resident: Duration) -> bool {
        matches!(*self.lock(), Phase::Running)
            && self
                .resident_since
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .elapsed()
                >= min_resident
    }

    pub(super) fn is_suspended(&self) -> bool {
        matches!(*self.lock(), Phase::Suspended)
    }

    /// Ask the worker to give up its memory. `false` means it did not: the
    /// reply ended first, the state did not fit in RAM, or it took too long.
    pub(super) async fn request_suspend(&self, timeout: Duration) -> bool {
        {
            let mut guard = self.lock();
            if !matches!(*guard, Phase::Running) {
                return false;
            }
            *guard = Phase::Requested;
            self.requested.store(true, Ordering::Release);
        }
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            // Register before looking, so a change in between is not missed.
            let changed = self.scheduler.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            match *self.lock() {
                Phase::Suspended => return true,
                Phase::Requested => {}
                _ => return false,
            }
            if tokio::time::timeout_at(deadline, changed).await.is_err() {
                // Withdraw, unless the worker got there just now.
                let mut guard = self.lock();
                match *guard {
                    Phase::Suspended => return true,
                    Phase::Requested => {
                        *guard = Phase::Running;
                        self.requested.store(false, Ordering::Release);
                    }
                    _ => {}
                }
                return false;
            }
        }
    }

    /// Hand the memory back. `false` if the worker no longer waits for it.
    pub(super) fn resume(&self, args: LoadArgs) -> bool {
        let mut guard = self.lock();
        if !matches!(*guard, Phase::Suspended) {
            return false;
        }
        *guard = Phase::Resume(args);
        drop(guard);
        self.worker.notify_all();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args() -> LoadArgs {
        LoadArgs {
            main_gpu: 1,
            devices: vec![1],
            split_mode: LlamaSplitMode::None,
        }
    }

    const LONG: Duration = Duration::from_secs(10);

    #[test]
    fn budget_limits_and_returns_bytes() {
        let budget = StateBudget::new(1);
        let mb = 1024 * 1024;
        let first = budget.reserve(mb / 2).unwrap();
        assert!(budget.reserve(mb).is_none());
        let second = budget.reserve(mb / 2).unwrap();
        assert!(budget.reserve(1).is_none());
        drop((first, second));
        assert!(budget.reserve(mb).is_some());
        assert!(StateBudget::new(0).reserve(1).is_none());
    }

    #[tokio::test]
    async fn full_cycle_hands_memory_over_and_back() {
        let gate = SuspendGate::new();
        gate.enter_reply();
        assert!(!gate.can_suspend(LONG), "minimum residency not reached");
        assert!(gate.can_suspend(Duration::ZERO));

        let worker = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                while !gate.suspend_requested() {
                    std::thread::yield_now();
                }
                gate.confirm_suspended();
                match gate.wait_for_resume(&mut || false) {
                    Wake::Resume(args) => args.main_gpu,
                    _ => panic!("expected a resume"),
                }
            })
        };
        assert!(gate.request_suspend(LONG).await);
        assert!(gate.is_suspended());
        assert!(!gate.can_suspend(Duration::ZERO));
        assert!(gate.resume(args()));
        assert_eq!(worker.join().unwrap(), 1);
        assert!(!gate.resume(args()), "nobody waits any more");
        assert!(!gate.suspend_requested());
    }

    #[tokio::test]
    async fn request_fails_when_idle_or_when_the_reply_ends_first() {
        let gate = SuspendGate::new();
        assert!(!gate.request_suspend(LONG).await);

        gate.enter_reply();
        let g = gate.clone();
        let worker = std::thread::spawn(move || {
            while !g.suspend_requested() {
                std::thread::yield_now();
            }
            g.leave_reply();
        });
        assert!(!gate.request_suspend(LONG).await);
        worker.join().unwrap();
        assert!(!gate.suspend_requested());
    }

    #[tokio::test]
    async fn timed_out_request_is_withdrawn() {
        let gate = SuspendGate::new();
        gate.enter_reply();
        assert!(!gate.request_suspend(Duration::from_millis(10)).await);
        assert!(!gate.suspend_requested());
        assert!(gate.can_suspend(Duration::ZERO));
    }

    #[test]
    fn suspended_worker_notices_client_and_shutdown() {
        let gate = SuspendGate::new();
        gate.confirm_suspended();
        assert!(matches!(
            gate.wait_for_resume(&mut || true),
            Wake::ClientGone
        ));
        gate.leave_reply();
        assert!(gate.is_suspended(), "memory is still handed over");
        gate.close();
        assert!(matches!(gate.wait_for_resume(&mut || false), Wake::Closed));
        gate.enter_reply();
        assert!(!gate.can_suspend(Duration::ZERO), "closed is final");
    }
}
