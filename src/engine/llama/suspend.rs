//! Suspending a reply so another model can use its memory.
//!
//! When model B is requested and only model A's half-finished reply is in the
//! way, A's worker copies its conversation state to RAM at a token boundary,
//! frees context and weights, and waits. B loads and answers. A then loads
//! again and continues the same reply. The request, its sampler and its open
//! stream never leave A's worker thread, so the client only sees a pause.
//!
//! With parallel slots all replies pause and continue together, and the KV
//! state of all slots moves as one block.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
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
    /// Conversations of models that are not loaded, longest unloaded first.
    parked: Mutex<Vec<Weak<Mutex<Option<Carried>>>>>,
    reject_restores: AtomicBool,
}

impl StateBudget {
    pub fn new(max_mb: u64) -> Arc<Self> {
        Arc::new(Self {
            max: max_mb.saturating_mul(1024 * 1024),
            used: AtomicU64::new(0),
            parked: Mutex::new(Vec::new()),
            reject_restores: AtomicBool::new(false),
        })
    }

    /// For tests: act as if llama.cpp rejected every saved slot state, which
    /// cannot be provoked from outside.
    #[doc(hidden)]
    pub fn reject_restores(&self) {
        self.reject_restores.store(true, Ordering::Relaxed);
    }

    pub(super) fn rejects_restores(&self) -> bool {
        self.reject_restores.load(Ordering::Relaxed)
    }

    /// Leave `carried` in `slot` for the next load. Until then `reclaim` may
    /// drop parts of it.
    pub(super) fn park(&self, slot: &CarrySlot, carried: Carried) {
        *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(carried);
        let mut parked = self.parked.lock().unwrap_or_else(PoisonError::into_inner);
        let this = Arc::downgrade(slot);
        parked.retain(|other| other.strong_count() > 0 && !other.ptr_eq(&this));
        parked.push(this);
    }

    /// Drop the oldest conversation (or the whole slot state) of a model that
    /// is not loaded, so that models nobody uses any more cannot fill the
    /// budget. `false` if there is none.
    pub(super) fn reclaim(&self) -> bool {
        let mut parked = self.parked.lock().unwrap_or_else(PoisonError::into_inner);
        while let Some(slot) = parked.first() {
            if let Some(slot) = slot.upgrade()
                && let Some(carried) = &mut *slot.lock().unwrap_or_else(PoisonError::into_inner)
            {
                if !carried.seqs.is_empty() {
                    carried.seqs.remove(0);
                    return true;
                }
                if carried.pool.take().is_some() {
                    return true;
                }
            }
            parked.remove(0);
        }
        false
    }

    pub(super) fn reserve(self: &Arc<Self>, bytes: usize) -> Option<StatePermit> {
        let bytes = bytes as u64;
        self.used
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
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

/// KV state of all parallel slots, in RAM. One block instead of one per slot,
/// because slots share the cells of a common prefix: those are stored once and
/// are still shared after the restore.
pub(super) struct SavedPool {
    /// Tokens and time of last use, per slot.
    pub(super) slots: Vec<(Vec<LlamaToken>, u64)>,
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
    /// Instead of `seqs`, if the model was unloaded while it was suspended.
    pub(super) pool: Option<SavedPool>,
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
    /// The worker is saving its state. There is no way back for the scheduler.
    Suspending,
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
    /// The worker is inside `wait_for_resume`, so it has something to compute.
    wanted: AtomicBool,
    resident_since: Mutex<Instant>,
}

impl SuspendGate {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            phase: Mutex::new(Phase::Idle),
            worker: Condvar::new(),
            scheduler: Notify::new(),
            requested: AtomicBool::new(false),
            wanted: AtomicBool::new(false),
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
        let mut guard = self.lock();
        if matches!(*guard, Phase::Suspended | Phase::Resume(_) | Phase::Closed) {
            return;
        }
        *guard = Phase::Idle;
        self.requested.store(false, Ordering::Release);
        drop(guard);
        self.scheduler.notify_waiters();
    }

    /// Whether to suspend now. After `true` the scheduler waits until the
    /// worker calls `confirm_suspended` or `leave_reply`.
    pub(super) fn begin_suspend(&self) -> bool {
        if !self.requested.load(Ordering::Acquire) {
            return false;
        }
        let mut guard = self.lock();
        if !matches!(*guard, Phase::Requested) {
            return false; // withdrawn just now
        }
        *guard = Phase::Suspending;
        self.requested.store(false, Ordering::Release);
        true
    }

    /// The worker gave its memory away and must take it from `wait_for_resume`
    /// before it loads again.
    pub(super) fn is_handed_over(&self) -> bool {
        matches!(*self.lock(), Phase::Suspended | Phase::Resume(_))
    }

    /// The scheduler gave the memory back and the worker has not taken it yet.
    pub(super) fn is_returned(&self) -> bool {
        matches!(*self.lock(), Phase::Resume(_))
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
    /// Only meanwhile does the scheduler try to get the memory back.
    pub(super) fn wait_for_resume(&self, client_gone: &mut dyn FnMut() -> bool) -> Wake {
        self.wanted.store(true, Ordering::Release);
        let wake = self.wait_for_wake(client_gone);
        self.wanted.store(false, Ordering::Release);
        wake
    }

    fn wait_for_wake(&self, client_gone: &mut dyn FnMut() -> bool) -> Wake {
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

    /// Whether the suspended worker could go on if it had its memory. It could
    /// not while all that is left waits for clients to read.
    pub(super) fn wants_memory(&self) -> bool {
        self.wanted.load(Ordering::Acquire)
    }

    /// Ask the worker to give up its memory. `false` means it did not: the
    /// reply ended first, the state did not fit in RAM, or the worker did not
    /// react within `timeout`. Once it has begun, this waits for the outcome.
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
                Phase::Requested | Phase::Suspending => {}
                _ => return false,
            }
            if tokio::time::timeout_at(deadline, changed.as_mut())
                .await
                .is_err()
            {
                {
                    let mut guard = self.lock();
                    if matches!(*guard, Phase::Requested) {
                        *guard = Phase::Running;
                        self.requested.store(false, Ordering::Release);
                        return false;
                    }
                }
                // The worker has begun or is done, so the outcome follows.
                if matches!(*self.lock(), Phase::Suspending) {
                    changed.await;
                }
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

/// Tells the gate whether the slots could be suspended, but only when that
/// changes: `enter_reply` would erase a request made since the last call.
pub(super) struct SlotsGate {
    gate: Arc<SuspendGate>,
    open: bool,
}

impl SlotsGate {
    pub(super) fn new(gate: Arc<SuspendGate>) -> Self {
        Self { gate, open: false }
    }

    pub(super) fn set(&mut self, suspendable: bool) {
        if suspendable == self.open {
            return;
        }
        self.open = suspendable;
        if suspendable {
            self.gate.enter_reply();
        } else {
            self.gate.leave_reply();
        }
    }
}

/// Whether all slots can pause together. `busy` has one entry per slot that is
/// not idle: whether it still needs its grammar, which points into the model.
pub(super) fn can_pause_slots(refused: bool, busy: impl IntoIterator<Item = bool>) -> bool {
    let mut any = false;
    for uses_grammar in busy {
        if uses_grammar {
            return false;
        }
        any = true;
    }
    any && !refused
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
                while !gate.begin_suspend() {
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
        assert!(!gate.begin_suspend());
    }

    #[tokio::test]
    async fn request_fails_when_idle_or_when_the_reply_ends_first() {
        let gate = SuspendGate::new();
        assert!(!gate.request_suspend(LONG).await);

        gate.enter_reply();
        let g = gate.clone();
        let worker = std::thread::spawn(move || {
            while !g.begin_suspend() {
                std::thread::yield_now();
            }
            g.leave_reply();
        });
        assert!(!gate.request_suspend(LONG).await);
        worker.join().unwrap();
        assert!(!gate.begin_suspend());
    }

    #[tokio::test]
    async fn timed_out_request_is_withdrawn() {
        let gate = SuspendGate::new();
        gate.enter_reply();
        assert!(!gate.request_suspend(Duration::from_millis(10)).await);
        assert!(!gate.begin_suspend());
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

    #[tokio::test]
    async fn a_begun_suspend_is_not_withdrawn() {
        let gate = SuspendGate::new();
        gate.enter_reply();
        let g = gate.clone();
        let worker = std::thread::spawn(move || {
            while !g.begin_suspend() {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(200));
            g.confirm_suspended();
        });
        assert!(gate.request_suspend(Duration::from_millis(50)).await);
        worker.join().unwrap();
        assert!(gate.is_suspended());
    }

    #[test]
    fn memory_returned_after_the_client_left_is_kept_for_the_next_request() {
        let gate = SuspendGate::new();
        gate.confirm_suspended();
        assert!(gate.resume(args()));
        gate.leave_reply();
        assert!(gate.is_handed_over());
        assert!(matches!(
            gate.wait_for_resume(&mut || false),
            Wake::Resume(LoadArgs { main_gpu: 1, .. })
        ));
        assert!(!gate.is_handed_over());
    }

    #[test]
    fn memory_is_wanted_only_while_the_worker_waits_for_it() {
        let gate = SuspendGate::new();
        gate.confirm_suspended();
        assert!(!gate.wants_memory());
        let mut wanted = false;
        let wake = gate.wait_for_resume(&mut || {
            wanted = gate.wants_memory();
            true
        });
        assert!(matches!(wake, Wake::ClientGone));
        assert!(wanted);
        assert!(!gate.wants_memory(), "nothing left to compute");

        // The memory was on its way when the need ended.
        assert!(!gate.is_returned());
        assert!(gate.resume(args()));
        assert!(gate.is_returned());
        assert!(matches!(
            gate.wait_for_resume(&mut || true),
            Wake::Resume(_)
        ));
        assert!(!gate.is_returned() && !gate.wants_memory());
    }

    #[test]
    fn reclaims_conversations_of_unloaded_models_oldest_first() {
        let budget = StateBudget::new(1);
        let quarter = 256 * 1024;
        let carried = |n: usize| Carried {
            file: None,
            seqs: (0..n)
                .map(|_| SavedSeq {
                    tokens: Vec::new(),
                    data: Vec::new(),
                    _permit: Some(budget.reserve(quarter).unwrap()),
                })
                .collect(),
            pool: None,
            ngram_pool: NgramPool::new(0),
        };
        let left = |slot: &CarrySlot| slot.lock().unwrap().as_ref().map_or(0, |c| c.seqs.len());
        let (a, b) = (CarrySlot::default(), CarrySlot::default());
        budget.park(&a, carried(2));
        budget.park(&b, carried(2));
        assert!(budget.reserve(quarter).is_none());

        assert!(budget.reclaim());
        assert_eq!((left(&a), left(&b)), (1, 2));
        assert!(budget.reserve(quarter).is_some());
        assert!(budget.reclaim() && budget.reclaim() && budget.reclaim());
        assert!(!budget.reclaim());
    }

    #[test]
    fn a_parked_pool_is_reclaimed_after_the_conversations() {
        let budget = StateBudget::new(1);
        let half = 512 * 1024;
        let slot = CarrySlot::default();
        budget.park(
            &slot,
            Carried {
                file: None,
                seqs: vec![SavedSeq {
                    tokens: Vec::new(),
                    data: Vec::new(),
                    _permit: budget.reserve(half),
                }],
                pool: Some(SavedPool {
                    slots: Vec::new(),
                    data: Vec::new(),
                    _permit: budget.reserve(half),
                }),
                ngram_pool: NgramPool::new(0),
            },
        );
        let left = || {
            let slot = slot.lock().unwrap();
            let carried = slot.as_ref().unwrap();
            (carried.seqs.len(), carried.pool.is_some())
        };
        assert!(budget.reserve(1).is_none());
        assert!(budget.reclaim());
        assert_eq!(left(), (0, true));
        assert!(budget.reserve(half + 1).is_none());
        assert!(budget.reclaim());
        assert_eq!(left(), (0, false));
        assert!(budget.reserve(2 * half).is_some(), "both permits are back");
        assert!(!budget.reclaim());
    }

    #[test]
    fn slots_pause_only_while_a_reply_runs_and_none_uses_a_grammar() {
        assert!(!can_pause_slots(false, []), "all idle");
        assert!(can_pause_slots(false, [false]));
        assert!(can_pause_slots(false, [false, false]));
        assert!(!can_pause_slots(false, [false, true]));
        assert!(!can_pause_slots(false, [true]));
        assert!(!can_pause_slots(true, [false]), "did not fit before");
    }

    #[tokio::test]
    async fn a_request_survives_repeated_updates_of_the_slots() {
        let gate = SuspendGate::new();
        let mut slots = SlotsGate::new(gate.clone());
        slots.set(true);
        let request = tokio::spawn({
            let gate = gate.clone();
            async move { gate.request_suspend(LONG).await }
        });
        while !matches!(*gate.lock(), Phase::Requested) {
            tokio::task::yield_now().await;
        }
        slots.set(true); // the next step, nothing changed
        assert!(gate.begin_suspend(), "the request is still there");
        gate.confirm_suspended();
        assert!(request.await.unwrap());

        slots.set(false);
        assert!(gate.is_suspended(), "the memory stays handed over");
        assert!(gate.resume(args()));
        assert!(matches!(
            gate.wait_for_resume(&mut || false),
            Wake::Resume(_)
        ));
        slots.set(true);
        assert!(gate.can_suspend(Duration::ZERO), "can be suspended again");
        slots.set(false);
        assert!(!gate.can_suspend(Duration::ZERO));
    }
}
