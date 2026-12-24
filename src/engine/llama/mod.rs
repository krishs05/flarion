mod cpu;
mod inference;
mod protocol;
mod reply_text;
mod sampling;
mod schema;
mod suspend;
mod template;
mod tools;
mod worker;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use tokio::sync::{Mutex, Notify, OnceCell, mpsc, oneshot};
use tracing::{info, warn};

use crate::api::types::{ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse};
use crate::config::ModelConfig;
use crate::engine::backend::{Evictor, InferenceBackend, ModelInfo};
use crate::engine::gguf::GgufSummary;
use crate::engine::scheduling::{Placement, ResolvedPlacement, Scheduler};
use crate::error::EngineError;

use inference::LlamaAdapter;
use protocol::{InFlightGuard, WorkerCommand};
use suspend::{CarrySlot, LoadArgs, SuspendGate};
pub use suspend::{LocalLimits, StateBudget};
use template::ToolTemplate;

/// Longest wait for a reply to reach a token boundary and copy its state.
/// Loads of other models wait meanwhile, so this stays short.
const SUSPEND_TIMEOUT: Duration = Duration::from_secs(10);
/// The same with parallel slots, which read whole batches of prompts at once.
const SUSPEND_SLOTS_TIMEOUT: Duration = Duration::from_secs(30);
/// How often a load looks again whether a busy model can make way.
const VRAM_POLL_INTERVAL: Duration = Duration::from_millis(100);

pub(crate) struct LoadedState {
    cmd_tx: mpsc::Sender<WorkerCommand>,
    /// Handle to the worker OS thread; joined on shutdown / unload.
    worker_handle: Option<JoinHandle<()>>,
}

pub(crate) enum LoadState {
    Unloaded,
    Loading(Arc<Notify>),
    Loaded(LoadedState),
    /// The worker is shutting down and still holds its reservation.
    Unloading(Arc<Notify>),
}

/// Handle to one local model. Loading and unloading run in tasks of their own,
/// each with a clone: request futures are dropped when a client disconnects or
/// a timeout fires, and must not leave a model half loaded behind.
#[derive(Clone)]
pub struct LlamaBackend(Arc<LocalModel>);

impl std::ops::Deref for LlamaBackend {
    type Target = LocalModel;

    fn deref(&self) -> &LocalModel {
        &self.0
    }
}

pub struct LocalModel {
    config: ModelConfig,
    poisoned: Arc<AtomicBool>,
    draining: Arc<AtomicBool>,

    scheduler: Arc<Scheduler>,
    estimated_vram_mb: u64,

    pub(crate) load_state: Mutex<LoadState>,
    /// Unix millis of most recent request completion or load success.
    pub(crate) last_used_ms: Arc<AtomicU64>,
    /// Count of requests currently executing + loading sentinel.
    pub(crate) in_flight: Arc<AtomicU32>,
    /// Process-wide mutex serializing load + evict sequences.
    load_coordinator: Arc<Mutex<()>>,
    /// Late-bound (set after registry construction).
    evictor: OnceCell<Weak<dyn Evictor>>,

    /// Placement state: `Auto` until first successful load, then
    /// `Resolved(Placement)` for the model's lifetime.
    pub(crate) placement: Mutex<ResolvedPlacement>,
    /// Idle TTL after which the background sweeper may unload this model.
    /// `None` when disabled (`None`/`Some(0)`) or when `config.pin == true`.
    keep_alive: Option<Duration>,

    limits: LocalLimits,
    /// Conversations of the last unload, for the next load.
    carry: CarrySlot,
    /// Gate of the current worker thread.
    gate: std::sync::Mutex<Option<Arc<SuspendGate>>>,
    /// Read from the model file on first use, so that requests with tools can
    /// be checked before the model is loaded. `None` when there is none.
    tool_template: OnceCell<Option<ToolTemplate>>,
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl LlamaBackend {
    pub fn new(
        config: &ModelConfig,
        scheduler: Arc<Scheduler>,
        estimated_vram_mb: u64,
        load_coordinator: Arc<Mutex<()>>,
    ) -> Result<Self, EngineError> {
        if config.path.is_none() {
            return Err(EngineError::ModelLoadFailed(format!(
                "local backend '{}' has no path (config validation should have caught this)",
                config.id
            )));
        }
        let initial_placement = ResolvedPlacement::from_gpus(&config.gpus);
        let keep_alive = if config.pin {
            None
        } else {
            config
                .keep_alive_secs
                .filter(|&secs| secs > 0)
                .map(Duration::from_secs)
        };
        Ok(Self(Arc::new(LocalModel {
            config: config.clone(),
            poisoned: Arc::new(AtomicBool::new(false)),
            draining: Arc::new(AtomicBool::new(false)),
            scheduler,
            estimated_vram_mb,
            load_state: Mutex::new(LoadState::Unloaded),
            last_used_ms: Arc::new(AtomicU64::new(0)),
            in_flight: Arc::new(AtomicU32::new(0)),
            load_coordinator,
            evictor: OnceCell::new(),
            placement: Mutex::new(initial_placement),
            keep_alive,
            limits: LocalLimits::default(),
            carry: CarrySlot::default(),
            gate: std::sync::Mutex::new(None),
            tool_template: OnceCell::new(),
        })))
    }

    pub fn with_limits(mut self, limits: LocalLimits) -> Self {
        Arc::get_mut(&mut self.0)
            .expect("limits are set before the backend is shared")
            .limits = limits;
        self
    }

    fn gate(&self) -> Option<Arc<SuspendGate>> {
        self.gate
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Give back the VRAM reservation. Auto-placed models return to `Auto`, so
    /// the next load picks the best device again.
    async fn release_reservation(&self) {
        let mut placement = self.placement.lock().await;
        if let ResolvedPlacement::Resolved(p) = &*placement {
            self.scheduler.release(&self.config.id, p.gpus());
            for &gpu_id in p.gpus() {
                crate::metrics::set_vram_reserved_on_gpu(&self.config.id, gpu_id, 0);
            }
        }
        if self.config.gpus.is_empty() {
            *placement = ResolvedPlacement::Auto;
        }
    }

    /// Whether waiting for other models can help at all.
    async fn fits_an_empty_budget(&self) -> bool {
        let Ok(placement) = self.resolve_placement_or_fail().await else {
            return false;
        };
        placement
            .per_device_cost(self.estimated_vram_mb)
            .iter()
            .all(|&(gpu_id, cost)| {
                self.scheduler
                    .set(gpu_id)
                    .is_some_and(|set| cost <= set.budget_mb())
            })
    }

    /// Reserve memory, waiting up to `limits.vram_wait` for busy models.
    /// Returns the coordinator lock so the load that follows stays serialized;
    /// it is free while waiting, since a suspended model needs it to return.
    async fn reserve_or_wait(&self) -> Result<tokio::sync::MutexGuard<'_, ()>, EngineError> {
        let deadline = tokio::time::Instant::now() + self.limits.vram_wait;
        loop {
            let coordinator = self.load_coordinator.lock().await;
            match self.try_reserve_with_eviction().await {
                Ok(()) => return Ok(coordinator),
                Err(EngineError::ModelUnavailable(_))
                    if tokio::time::Instant::now() < deadline
                        && self.fits_an_empty_budget().await
                        && !self.draining.load(Ordering::Acquire) => {}
                Err(e) => return Err(e),
            }
            drop(coordinator);
            tokio::time::sleep(VRAM_POLL_INTERVAL).await;
        }
    }

    /// Fails when the model file cannot be read, which loading will report.
    async fn tool_template(&self) -> Result<Option<&ToolTemplate>, EngineError> {
        let read = || async {
            let path = self.config.path.clone().unwrap_or_default();
            let failed = |e: String| EngineError::ModelLoadFailed(e);
            tokio::task::spawn_blocking(move || {
                let header = GgufSummary::read(&path).map_err(|e| failed(e.to_string()))?;
                Ok(header
                    .tool_template()
                    .and_then(|t| ToolTemplate::compile(t, String::new(), String::new())))
            })
            .await
            .map_err(|e| failed(e.to_string()))?
        };
        Ok(self.tool_template.get_or_try_init(read).await?.as_ref())
    }

    /// Resolve the current placement. If Auto, pick the device with the
    /// most free budget via the scheduler; does NOT commit. Call
    /// `commit_placement` after a successful reservation to lock in the
    /// Auto-chosen device.
    pub(crate) async fn resolve_placement_or_fail(&self) -> Result<Placement, EngineError> {
        let guard = self.placement.lock().await;
        match &*guard {
            ResolvedPlacement::Resolved(p) => Ok(p.clone()),
            ResolvedPlacement::Auto => {
                let Some(gpu_id) = self.scheduler.pick_most_free_device() else {
                    return Err(EngineError::ModelUnavailable(
                        "auto-placement: no devices configured".into(),
                    ));
                };
                Ok(Placement::SingleDevice(gpu_id))
            }
        }
    }

    /// Lock in the chosen placement if the model was previously Auto.
    /// Idempotent.
    pub(crate) async fn commit_placement(&self, resolved: Placement) {
        let mut guard = self.placement.lock().await;
        if matches!(&*guard, ResolvedPlacement::Auto) {
            *guard = ResolvedPlacement::Resolved(resolved);
        }
    }

    pub(crate) fn touch_last_used(&self) {
        self.last_used_ms.store(now_unix_ms(), Ordering::Release);
    }

    /// Spawn the worker OS thread and drive it through Load. Returns the
    /// populated `LoadedState` on success. Task 14 adds the eviction loop
    /// around this call.
    async fn spawn_worker_and_send_load(
        &self,
        placement: &crate::engine::scheduling::Placement,
    ) -> Result<LoadedState, EngineError> {
        let (main_gpu, devices, split_mode) = placement.to_llama_args();

        let (cmd_tx, cmd_rx) = mpsc::channel(64);
        let config = self.config.clone();
        let poisoned = self.poisoned.clone();
        let thread_name = format!("flarion-llama-{}", self.config.id);
        let gate = SuspendGate::new();
        *self
            .gate
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(gate.clone());
        let adapter = LlamaAdapter::new(self.limits.clone(), gate, self.carry.clone());

        let handle = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                worker::run(config, cmd_rx, poisoned, adapter);
            })
            .map_err(|e| EngineError::ModelLoadFailed(format!("failed to spawn worker: {e}")))?;

        let (ack_tx, ack_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Load {
                main_gpu,
                devices,
                split_mode,
                ack: ack_tx,
            })
            .await
            .map_err(|_| EngineError::ModelLoadFailed("worker thread exited before Load".into()))?;

        ack_rx.await.map_err(|_| {
            EngineError::ModelLoadFailed("worker thread panicked during Load".into())
        })??;

        Ok(LoadedState {
            cmd_tx,
            worker_handle: Some(handle),
        })
    }

    /// Single-flight 2F-compatible ensure_loaded: returns Ok when Loaded,
    /// otherwise transitions Unloaded → Loading → Loaded. No eviction yet
    /// (Task 14 adds that to load_as_leader).
    pub(crate) async fn ensure_loaded(&self) -> Result<(), EngineError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(EngineError::BackendPoisoned);
        }
        if self.draining.load(Ordering::Acquire) {
            return Err(EngineError::BackendDraining);
        }

        loop {
            // `notified_owned` is created under the state lock, so a load that
            // finishes before the await below still wakes this waiter.
            let loading = {
                let mut guard = self.load_state.lock().await;
                match &*guard {
                    LoadState::Loaded(_) => return Ok(()),
                    LoadState::Loading(n) | LoadState::Unloading(n) => n.clone().notified_owned(),
                    LoadState::Unloaded => {
                        let n = Arc::new(Notify::new());
                        *guard = LoadState::Loading(n.clone());
                        drop(guard);
                        return self.load_detached(n).await.map(|_| ());
                    }
                }
            };
            loading.await;
        }
    }

    async fn load_as_leader(
        &self,
        notify: Arc<Notify>,
    ) -> Result<mpsc::Sender<WorkerCommand>, EngineError> {
        tracing::info!(
            model_id = %self.config.id,
            estimated_mb = self.estimated_vram_mb,
            "lazy load triggered"
        );

        let _coord = match self.reserve_or_wait().await {
            Ok(coordinator) => coordinator,
            Err(e) => {
                self.fail_loading(&notify).await;
                metrics::counter!(
                    "flarion_model_loads_total",
                    "model" => self.config.id.clone(),
                    "result" => "over_budget",
                )
                .increment(1);
                return Err(e);
            }
        };

        // Reservation succeeded — commit_placement ran inside
        // try_reserve_with_eviction for Auto models. Read it out now.
        let resolved: Placement = {
            let guard = self.placement.lock().await;
            match &*guard {
                ResolvedPlacement::Resolved(p) => p.clone(),
                ResolvedPlacement::Auto => {
                    // Should not happen — try_reserve_with_eviction commits
                    // before returning Ok. Defensive bail.
                    self.fail_loading(&notify).await;
                    return Err(EngineError::InferenceFailed(
                        "placement remained Auto after successful reservation".into(),
                    ));
                }
            }
        };

        match self.spawn_worker_and_send_load(&resolved).await {
            Ok(loaded) => {
                let cmd_tx = loaded.cmd_tx.clone();
                {
                    let mut guard = self.load_state.lock().await;
                    *guard = LoadState::Loaded(loaded);
                    // Stamp last_used_ms before Loaded becomes visible so
                    // unload_if_idle cannot observe Loaded with timestamp 0.
                    self.touch_last_used();
                }
                notify.notify_waiters();
                // Emit per-device reserved gauges for every device this
                // placement touches.
                for (gpu_id, cost) in resolved.per_device_cost(self.estimated_vram_mb) {
                    crate::metrics::set_vram_reserved_on_gpu(&self.config.id, gpu_id, cost);
                }
                metrics::counter!(
                    "flarion_model_loads_total",
                    "model" => self.config.id.clone(),
                    "result" => "success",
                )
                .increment(1);
                Ok(cmd_tx)
            }
            Err(e) => {
                self.scheduler.release(&self.config.id, resolved.gpus());
                for (gpu_id, _) in resolved.per_device_cost(self.estimated_vram_mb) {
                    crate::metrics::set_vram_reserved_on_gpu(&self.config.id, gpu_id, 0);
                }
                self.fail_loading(&notify).await;
                metrics::counter!(
                    "flarion_model_loads_total",
                    "model" => self.config.id.clone(),
                    "result" => "load_failed",
                )
                .increment(1);
                Err(e)
            }
        }
    }

    /// Reserve `estimated_vram_mb` for `self.config.id`, evicting LRU
    /// victims as necessary. Returns Ok with the reservation held; caller
    /// must either `spawn_worker_and_send_load` or `release` on failure.
    pub(crate) async fn try_reserve_with_eviction(&self) -> Result<(), EngineError> {
        use crate::engine::scheduling::{ReservationContext, SchedulerError};
        loop {
            // Resolve placement on each iteration — Auto may migrate across
            // iterations based on live free-budget numbers.
            let resolved = self.resolve_placement_or_fail().await?;
            let per_device_costs = resolved.per_device_cost(self.estimated_vram_mb);

            let ctx = ReservationContext {
                model_id: &self.config.id,
                pinned: self.config.pin,
                last_used_ms: self.last_used_ms.clone(),
                in_flight: self.in_flight.clone(),
            };

            match self.scheduler.try_reserve_split(&per_device_costs, ctx) {
                Ok(()) => {
                    self.commit_placement(resolved).await;
                    return Ok(());
                }
                Err(SchedulerError::OverBudget { gpu_id, inner }) => {
                    // Free only what is missing, not the whole model's cost:
                    // part of the budget may already be unused.
                    let needed_mb = inner.shortfall_mb();

                    let Some(set) = self.scheduler.set(gpu_id) else {
                        return Err(EngineError::InferenceFailed(format!(
                            "placement targets unknown gpu {gpu_id}"
                        )));
                    };
                    let Some(victims) = set.pick_eviction_candidates(needed_mb) else {
                        if self.suspend_busy_models(&set, needed_mb).await {
                            continue;
                        }
                        return Err(EngineError::ModelUnavailable(format!(
                            "VRAM budget exceeded on gpu {gpu_id}: {inner}; no idle, unpinned models can free the missing {needed_mb}MB"
                        )));
                    };

                    let Some(evictor) = self.evictor.get().and_then(|w| w.upgrade()) else {
                        return Err(EngineError::ModelUnavailable(
                            "no evictor bound; cannot free VRAM".into(),
                        ));
                    };

                    let mut any_evicted = false;
                    for v in victims {
                        match evictor.unload(&v).await {
                            Ok(()) => {
                                metrics::counter!(
                                    "flarion_model_evictions_total",
                                    "model" => v.clone(),
                                    "reason" => "lru",
                                    "gpu" => gpu_id.to_string(),
                                )
                                .increment(1);
                                tracing::info!(
                                    victim_model_id = %v,
                                    gpu_id = gpu_id,
                                    "evicted model to free VRAM"
                                );
                                any_evicted = true;
                            }
                            Err(EngineError::BackendBusy) => continue,
                            Err(e) => return Err(e),
                        }
                    }
                    if !any_evicted {
                        return Err(EngineError::ModelUnavailable(format!(
                            "all eviction candidates busy on gpu {gpu_id}; retry shortly"
                        )));
                    }
                    // loop back — retry try_reserve_split
                }
                Err(SchedulerError::UnknownGpu { gpu_id }) => {
                    return Err(EngineError::InferenceFailed(format!(
                        "placement targets unknown gpu {gpu_id}"
                    )));
                }
                Err(SchedulerError::Poisoned { gpu_id }) => {
                    return Err(EngineError::InferenceFailed(format!(
                        "resident set poisoned for gpu {gpu_id}"
                    )));
                }
            }
        }
    }

    /// Pause running replies so that `needed_mb` becomes free, if the settings
    /// and those replies allow it. Returns whether any memory was freed.
    async fn suspend_busy_models(
        &self,
        set: &crate::engine::scheduling::ResidentSet,
        needed_mb: u64,
    ) -> bool {
        if self.limits.suspend_after.is_none() {
            return false;
        }
        let Some(evictor) = self.evictor.get().and_then(|w| w.upgrade()) else {
            return false;
        };
        let Some(victims) = set.pick_suspend_candidates(needed_mb, |id| evictor.can_suspend(id))
        else {
            return false;
        };
        let mut freed = false;
        for victim in victims {
            match evictor.suspend(&victim).await {
                Ok(()) => {
                    info!(model_id = %self.config.id, victim_model_id = %victim, "suspended a reply to free VRAM");
                    freed = true;
                }
                // Finished or refused in the meantime. The caller looks again.
                Err(e) => tracing::debug!(victim_model_id = %victim, error = %e, "not suspended"),
            }
        }
        freed
    }

    /// Bring a suspended reply back once its memory is available again.
    /// Returns when it runs, or when nobody needs it any more.
    async fn resume_when_possible(&self, gate: Arc<SuspendGate>) {
        while gate.is_suspended() {
            if self.in_flight.load(Ordering::Acquire) == 0 {
                // The client left and no request is queued. If one arrives
                // right now, `unload` reports busy and we go on.
                if self.unload().await.is_ok() {
                    return;
                }
                continue;
            }
            // Do not take the memory from the other model for a reply that only
            // waits for its client to read.
            if !gate.wants_memory() {
                tokio::time::sleep(VRAM_POLL_INTERVAL).await;
                continue;
            }
            // Suspending the other model in turn needs its own minimum run, so
            // two busy models alternate instead of thrashing.
            let coordinator = self.load_coordinator.lock().await;
            if !gate.wants_memory() || self.in_flight.load(Ordering::Acquire) == 0 {
                continue; // The client left while we waited for the lock.
            }
            if self.try_reserve_with_eviction().await.is_ok() {
                let placement = match &*self.placement.lock().await {
                    ResolvedPlacement::Resolved(p) => p.clone(),
                    ResolvedPlacement::Auto => unreachable!("a reservation resolves the placement"),
                };
                for (gpu_id, cost) in placement.per_device_cost(self.estimated_vram_mb) {
                    crate::metrics::set_vram_reserved_on_gpu(&self.config.id, gpu_id, cost);
                }
                let (main_gpu, devices, split_mode) = placement.to_llama_args();
                if !gate.resume(LoadArgs {
                    main_gpu,
                    devices,
                    split_mode,
                }) {
                    // Shut down in the meantime.
                    self.release_reservation().await;
                }
                return;
            }
            drop(coordinator);
            tokio::time::sleep(VRAM_POLL_INTERVAL).await;
        }
    }

    async fn fail_loading(&self, notify: &Notify) {
        let mut guard = self.load_state.lock().await;
        *guard = LoadState::Unloaded;
        notify.notify_waiters();
    }

    /// Request-path entry point. Returns an RAII guard that keeps
    /// `in_flight > 0` for the duration of the request (preventing the model
    /// from being chosen as an eviction victim while in use) together with a
    /// cloned `WorkerCommand` sender — acquiring `load_state` and checking
    /// `poisoned`/`draining` only once per request.
    async fn ensure_loaded_for_request(
        &self,
    ) -> Result<(InFlightGuard, mpsc::Sender<WorkerCommand>), EngineError> {
        loop {
            if self.poisoned.load(Ordering::Acquire) {
                return Err(EngineError::BackendPoisoned);
            }
            if self.draining.load(Ordering::Acquire) {
                return Err(EngineError::BackendDraining);
            }

            // `notified_owned` is created under the state lock, so a load that
            // finishes before the await below still wakes this waiter.
            let loading = {
                let mut guard = self.load_state.lock().await;
                match &*guard {
                    LoadState::Loaded(loaded) => {
                        // Bump in_flight and clone cmd_tx while still holding
                        // the state lock so unload/unload_if_idle can't race.
                        self.in_flight.fetch_add(1, Ordering::Release);
                        self.touch_last_used();
                        let tx = loaded.cmd_tx.clone();
                        return Ok((
                            InFlightGuard::new(self.in_flight.clone(), self.last_used_ms.clone()),
                            tx,
                        ));
                    }
                    LoadState::Loading(n) | LoadState::Unloading(n) => n.clone().notified_owned(),
                    LoadState::Unloaded => {
                        let n = Arc::new(Notify::new());
                        *guard = LoadState::Loading(n.clone());
                        drop(guard);
                        return self.load_detached(n).await;
                    }
                }
            };
            loading.await;
        }
    }

    /// Load in a task of its own, so that `Loading` always ends, also when the
    /// caller is dropped. Returns `(InFlightGuard, cmd_tx)` on success, so the
    /// caller observes `in_flight >= 1` continuously from the moment the load
    /// begins until it drops the guard.
    async fn load_detached(
        &self,
        notify: Arc<Notify>,
    ) -> Result<(InFlightGuard, mpsc::Sender<WorkerCommand>), EngineError> {
        // Loading sentinel: keep in_flight > 0 while the load is in progress
        // so pick_eviction_candidates won't pick this not-yet-loaded model.
        self.in_flight.fetch_add(1, Ordering::Release);
        let sentinel = InFlightGuard::new(self.in_flight.clone(), self.last_used_ms.clone());

        let this = self.clone();
        let leader = notify.clone();
        let load =
            tokio::spawn(async move { this.load_as_leader(leader).await.map(|tx| (sentinel, tx)) });
        match load.await {
            Ok(result) => result,
            Err(e) => {
                self.fail_loading(&notify).await;
                Err(EngineError::ModelLoadFailed(format!(
                    "load task failed: {e}"
                )))
            }
        }
    }

    /// Unload the model if it is currently loaded, has no in-flight requests,
    /// and has been idle for at least `max_idle` (matching Ollama's
    /// `keep_alive` TTL behavior).
    ///
    /// Returns `Ok(true)` if the model was unloaded, or `Ok(false)` if it is
    /// pinned, draining, already unloaded, currently loading, busy with
    /// in-flight requests, or used more recently than `max_idle`.
    pub async fn unload_if_idle(&self, max_idle: Duration) -> Result<bool, EngineError> {
        if self.config.pin || self.draining.load(Ordering::Acquire) {
            return Ok(false);
        }
        let (loaded, done) = {
            let mut guard = self.load_state.lock().await;
            if self.draining.load(Ordering::Acquire) || self.in_flight.load(Ordering::Acquire) > 0 {
                return Ok(false);
            }
            match &*guard {
                LoadState::Unloaded | LoadState::Loading(_) | LoadState::Unloading(_) => {
                    return Ok(false);
                }
                LoadState::Loaded(_) => {
                    let last_used = self.last_used_ms.load(Ordering::Acquire);
                    let elapsed_ms = now_unix_ms().saturating_sub(last_used);
                    let max_idle_ms = max_idle.as_millis().min(u64::MAX as u128) as u64;
                    if elapsed_ms < max_idle_ms {
                        return Ok(false);
                    }
                    Self::begin_unload(&mut guard)
                }
            }
        };

        self.teardown_detached(loaded, done, "idle_ttl").await;
        Ok(true)
    }

    /// Take the worker out of a `Loaded` state. New requests wait until
    /// `teardown_detached` is done, so that two copies are never resident.
    fn begin_unload(state: &mut LoadState) -> (LoadedState, Arc<Notify>) {
        let done = Arc::new(Notify::new());
        let LoadState::Loaded(loaded) =
            std::mem::replace(state, LoadState::Unloading(done.clone()))
        else {
            unreachable!("only called on a loaded model")
        };
        (loaded, done)
    }

    async fn teardown_detached(
        &self,
        loaded: LoadedState,
        done: Arc<Notify>,
        reason: &'static str,
    ) {
        let this = self.clone();
        let teardown = tokio::spawn(async move {
            this.teardown_loaded(loaded, reason).await;
            *this.load_state.lock().await = LoadState::Unloaded;
            done.notify_waiters();
        });
        if let Err(e) = teardown.await {
            warn!(model_id = %self.config.id, error = %e, "unload task failed");
        }
    }

    /// Stop the worker thread, join it, release scheduler reservations, and
    /// reset auto-placed models back to `Auto`.
    async fn teardown_loaded(&self, loaded: LoadedState, reason: &'static str) {
        // Shutdown sequence: send, await ack with timeout, join worker.
        let (ack_tx, ack_rx) = oneshot::channel();
        let send_ok = loaded
            .cmd_tx
            .send(WorkerCommand::Shutdown { ack: ack_tx })
            .await
            .is_ok();
        drop(loaded.cmd_tx);

        if send_ok {
            let _ = tokio::time::timeout(Duration::from_secs(30), ack_rx).await;
        }

        if let Some(handle) = loaded.worker_handle {
            let join_res = tokio::task::spawn_blocking(move || handle.join()).await;
            if join_res.is_err() {
                tracing::warn!(
                    model_id = %self.config.id,
                    "worker thread panicked during unload"
                );
            }
        }

        self.release_reservation().await;

        metrics::counter!(
            "flarion_model_unloads_total",
            "model" => self.config.id.clone(),
            "result" => "success",
        )
        .increment(1);
        tracing::info!(model_id = %self.config.id, reason, "model unloaded");
    }
}

#[async_trait]
impl InferenceBackend for LlamaBackend {
    async fn load(&self) -> Result<(), EngineError> {
        self.ensure_loaded().await
    }

    async fn validate(&self, request: &ChatCompletionRequest) -> Result<(), EngineError> {
        let refuse = |msg: &str| EngineError::UnsupportedRequest(msg.into());
        for (format, message) in [
            (
                request.response_format.clone(),
                "response_format.json_schema.schema: invalid or unsupported JSON Schema",
            ),
            (
                tools::constraint(request),
                "tools: a parameters schema is invalid or unsupported",
            ),
        ] {
            let Some(format) = format else { continue };
            // Large schemas take a while to convert.
            tokio::task::spawn_blocking(move || inference::resolve_grammar_gbnf(Some(&format)))
                .await
                .map_err(|e| EngineError::InferenceFailed(e.to_string()))?
                .map_err(|_| refuse(message))?;
        }
        if request.uses_tools()
            && let Ok(template) = self.tool_template().await
        {
            template::render_with_tools(template, request)?;
        }
        Ok(())
    }

    async fn chat_completion(
        &self,
        mut request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, EngineError> {
        let parser = tools::prepare(&mut request);
        let (guard, cmd_tx) = self.ensure_loaded_for_request().await?;
        let (ack_tx, ack_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Chat {
                request,
                ack: ack_tx,
                guard: Some(guard),
            })
            .await
            .map_err(|_| EngineError::BackendPoisoned)?;
        let response = ack_rx.await.map_err(|_| EngineError::BackendPoisoned)??;
        Ok(match parser {
            Some(parser) => tools::parse_response(parser, response),
            None => response,
        })
    }

    async fn chat_completion_stream(
        &self,
        mut request: ChatCompletionRequest,
        tx: mpsc::Sender<ChatCompletionChunk>,
    ) -> Result<(), EngineError> {
        let parser = tools::prepare(&mut request);
        let (guard, cmd_tx) = self.ensure_loaded_for_request().await?;
        let (done_tx, done_rx) = oneshot::channel();
        let (chunks, forward) = match parser {
            Some(parser) => {
                let (chunks, rx) = mpsc::channel(tx.max_capacity());
                (chunks, Some(tools::forward_stream(parser, rx, tx)))
            }
            None => (tx, None),
        };
        cmd_tx
            .send(WorkerCommand::ChatStream {
                request,
                chunks,
                done: done_tx,
                guard: Some(guard),
            })
            .await
            .map_err(|_| EngineError::BackendPoisoned)?;
        let done = match forward {
            Some(forward) => tokio::join!(forward, done_rx).1,
            None => done_rx.await,
        };
        done.map_err(|_| EngineError::BackendPoisoned)?
    }

    fn model_info(&self) -> ModelInfo {
        let loaded = !self.poisoned.load(Ordering::Acquire) && {
            // try_lock keeps model_info non-blocking.
            match self.load_state.try_lock() {
                Ok(g) => matches!(&*g, LoadState::Loaded(_)),
                Err(_) => false, // contended; report not-loaded
            }
        };
        ModelInfo {
            id: self.config.id.clone(),
            context_size: self.config.context_size,
            loaded: loaded && !self.is_suspended(),
            provider: "local".into(),
        }
    }

    fn provider(&self) -> &'static str {
        "local"
    }

    fn max_tokens_cap(&self) -> u32 {
        self.config.max_tokens_cap.unwrap_or(8192)
    }

    async fn bind_evictor(&self, evictor: Weak<dyn Evictor>) {
        let _ = self.evictor.set(evictor);
    }

    fn idle_keep_alive(&self) -> Option<Duration> {
        self.keep_alive
    }

    fn can_suspend(&self) -> bool {
        !self.config.pin
            && self
                .limits
                .suspend_after
                .is_some_and(|min_run| self.gate().is_some_and(|gate| gate.can_suspend(min_run)))
    }

    fn is_suspended(&self) -> bool {
        self.gate().is_some_and(|gate| gate.is_suspended())
    }

    async fn suspend(&self) -> Result<(), EngineError> {
        let gate = self.gate().ok_or(EngineError::BackendBusy)?;
        let timeout = if self.config.parallel_slots.unwrap_or(1) > 1 {
            SUSPEND_SLOTS_TIMEOUT
        } else {
            SUSPEND_TIMEOUT
        };
        if !gate.request_suspend(timeout).await {
            return Err(EngineError::BackendBusy);
        }
        self.release_reservation().await;
        let this = self.clone();
        tokio::spawn(async move { this.resume_when_possible(gate).await });
        Ok(())
    }

    async fn unload_if_idle(&self, max_idle: Duration) -> Result<bool, EngineError> {
        LlamaBackend::unload_if_idle(self, max_idle).await
    }

    async fn unload(&self) -> Result<(), EngineError> {
        let (loaded, done) = {
            let mut guard = self.load_state.lock().await;
            if self.in_flight.load(Ordering::Acquire) > 0 {
                return Err(EngineError::BackendBusy);
            }

            match &*guard {
                LoadState::Loaded(_) => Self::begin_unload(&mut guard),
                LoadState::Unloaded => return Ok(()),
                LoadState::Loading(_) => return Err(EngineError::BackendBusy),
                LoadState::Unloading(n) => {
                    let done = n.clone().notified_owned();
                    drop(guard);
                    done.await;
                    return Ok(());
                }
            }
        };

        self.teardown_detached(loaded, done, "unload").await;
        Ok(())
    }

    async fn shutdown(&self, grace: Duration) {
        self.draining.store(true, Ordering::Release);
        // Ends a suspended reply; other work runs on until the grace period.
        if let Some(gate) = self.gate() {
            gate.close();
        }
        let loaded = {
            let mut guard = self.load_state.lock().await;
            match std::mem::replace(&mut *guard, LoadState::Unloaded) {
                LoadState::Loaded(l) => Some(l),
                _ => None,
            }
        };
        let Some(mut loaded) = loaded else { return };

        let (ack_tx, ack_rx) = oneshot::channel();
        if loaded
            .cmd_tx
            .send(WorkerCommand::Shutdown { ack: ack_tx })
            .await
            .is_err()
        {
            return;
        }
        drop(loaded.cmd_tx);

        match tokio::time::timeout(grace, ack_rx).await {
            Ok(Ok(())) => info!(model_id = %self.config.id, "drained cleanly"),
            Ok(Err(_)) => warn!(
                model_id = %self.config.id,
                "worker exited without ack (panic or error)"
            ),
            Err(_) => warn!(
                model_id = %self.config.id,
                grace_secs = grace.as_secs(),
                "shutdown grace exceeded; abandoning worker"
            ),
        }

        if let Some(handle) = loaded.worker_handle.take() {
            let _ = tokio::task::spawn_blocking(move || handle.join()).await;
        }

        self.release_reservation().await;
        tracing::info!(model_id = %self.config.id, "released reservation on shutdown");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::ChatMessage;
    use crate::config::BackendType;
    use std::path::PathBuf;

    fn test_config() -> ModelConfig {
        ModelConfig {
            id: "test".into(),
            backend: BackendType::Local,
            path: Some(PathBuf::from("/tmp/x.gguf")),
            context_size: 4096,
            gpu_layers: 0,
            threads: None,
            batch_size: None,
            ubatch_size: None,
            kv_cache_type_k: None,
            kv_cache_type_v: None,
            use_mmap: None,
            use_mlock: None,
            prefix_cache_slots: None,
            seed: None,
            api_key: None,
            base_url: None,
            upstream_model: None,
            timeout_secs: None,
            max_tokens_cap: None,
            lazy: false,
            vram_mb: None,
            pin: false,
            gpus: vec![],
            repo: None,
            revision: None,
            dtype: None,
            hf_token_env: None,
            adapters: Vec::new(),
            keep_alive_secs: None,
            flash_attn: None,
            swa_full: None,
            cpu_moe: None,
            rope_scaling_type: None,
            rope_freq_base: None,
            rope_freq_scale: None,
            yarn_ext_factor: None,
            yarn_attn_factor: None,
            yarn_beta_fast: None,
            yarn_beta_slow: None,
            yarn_orig_ctx: None,
            speculative_ngram: None,
            speculative_draft_max: None,
            parallel_slots: None,
        }
    }

    fn test_request() -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "test".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
                ..Default::default()
            }],
            stream: false,
            temperature: 0.7,
            top_p: 0.9,
            max_tokens: 16,
            stop: Vec::new(),
            seed: None,
            response_format: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn backend_rejects_while_poisoned() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        backend.poisoned.store(true, Ordering::Release);

        let err = backend.chat_completion(test_request()).await.unwrap_err();
        assert!(matches!(err, EngineError::BackendPoisoned));
    }

    #[tokio::test]
    async fn backend_rejects_while_draining() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        backend.draining.store(true, Ordering::Release);

        let err = backend.chat_completion(test_request()).await.unwrap_err();
        assert!(matches!(err, EngineError::BackendDraining));
    }

    // chat_completion always calls ensure_loaded, which fails fast here
    // because /tmp/x.gguf doesn't exist — so we see ModelLoadFailed.
    #[tokio::test]
    async fn backend_without_load_returns_error() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        let err = backend.chat_completion(test_request()).await.unwrap_err();
        assert!(
            matches!(err, EngineError::ModelLoadFailed(_)),
            "expected ModelLoadFailed, got {err:?}"
        );
    }

    #[test]
    fn backend_new_rejects_missing_path() {
        let mut cfg = test_config();
        cfg.path = None;
        match LlamaBackend::new(
            &cfg,
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        ) {
            Err(EngineError::ModelLoadFailed(_)) => {}
            Err(other) => panic!("expected ModelLoadFailed, got {other:?}"),
            Ok(_) => panic!("expected error, got Ok"),
        }
    }

    #[test]
    fn backend_model_info_reflects_poisoned() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        assert!(!backend.model_info().loaded);
        backend.poisoned.store(true, Ordering::Release);
        assert!(!backend.model_info().loaded);
    }

    #[tokio::test]
    async fn lazy_backend_does_not_load_on_new() {
        let mut cfg = test_config();
        cfg.lazy = true;
        let sched = crate::engine::scheduling::Scheduler::new(vec![0]);
        let backend =
            LlamaBackend::new(&cfg, sched, 0, Arc::new(tokio::sync::Mutex::new(()))).unwrap();
        let state = backend.load_state.lock().await;
        assert!(matches!(&*state, LoadState::Unloaded));
    }

    #[tokio::test]
    async fn ensure_loaded_returns_over_budget_when_resident_set_full() {
        use crate::engine::scheduling::{ReservationRequest, Scheduler};
        let cfg = test_config();
        let sched = Scheduler::new(vec![1000]);
        sched
            .set(0)
            .unwrap()
            .try_reserve(ReservationRequest {
                model_id: "other",
                cost_mb: 1000,
                pinned: false,
                last_used_ms: Arc::new(AtomicU64::new(0)),
                in_flight: Arc::new(AtomicU32::new(0)),
            })
            .unwrap();
        let backend =
            LlamaBackend::new(&cfg, sched, 500, Arc::new(tokio::sync::Mutex::new(()))).unwrap();
        let err = backend.ensure_loaded().await.unwrap_err();
        assert!(matches!(err, EngineError::ModelUnavailable(_)));
        // State must return to Unloaded so a later retry can succeed, and
        // no worker should have been spawned before the reservation failed.
        let state = backend.load_state.lock().await;
        assert!(matches!(&*state, LoadState::Unloaded));
    }

    #[tokio::test]
    async fn ensure_loaded_returns_draining_error() {
        let cfg = test_config();
        let sched = crate::engine::scheduling::Scheduler::new(vec![0]);
        let backend =
            LlamaBackend::new(&cfg, sched, 0, Arc::new(tokio::sync::Mutex::new(()))).unwrap();
        backend.draining.store(true, Ordering::Release);
        let err = backend.ensure_loaded().await.unwrap_err();
        assert!(matches!(err, EngineError::BackendDraining));
    }

    #[tokio::test]
    async fn ensure_loaded_returns_poisoned_error() {
        let cfg = test_config();
        let sched = crate::engine::scheduling::Scheduler::new(vec![0]);
        let backend =
            LlamaBackend::new(&cfg, sched, 0, Arc::new(tokio::sync::Mutex::new(()))).unwrap();
        backend.poisoned.store(true, Ordering::Release);
        let err = backend.ensure_loaded().await.unwrap_err();
        assert!(matches!(err, EngineError::BackendPoisoned));
    }

    #[tokio::test]
    async fn backend_state_starts_unloaded() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        let state = backend.load_state.lock().await;
        assert!(matches!(&*state, LoadState::Unloaded));
    }

    #[tokio::test]
    async fn backend_touch_last_used_updates_timestamp() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        let before = backend
            .last_used_ms
            .load(std::sync::atomic::Ordering::Acquire);
        std::thread::sleep(std::time::Duration::from_millis(2));
        backend.touch_last_used();
        let after = backend
            .last_used_ms
            .load(std::sync::atomic::Ordering::Acquire);
        assert!(after > before, "before={before} after={after}");
    }

    #[tokio::test]
    async fn in_flight_guard_increments_and_decrements() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        // Simulate a loaded state by directly transitioning — we're only
        // testing InFlightGuard bookkeeping, not the load path.
        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
        }

        assert_eq!(backend.in_flight.load(Ordering::Acquire), 0);
        {
            let _g = backend.ensure_loaded_for_request().await.unwrap();
            assert_eq!(backend.in_flight.load(Ordering::Acquire), 1);
        }
        assert_eq!(backend.in_flight.load(Ordering::Acquire), 0);
    }

    #[tokio::test]
    async fn ensure_loaded_for_request_touches_last_used() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
        }
        let before = backend.last_used_ms.load(Ordering::Acquire);
        std::thread::sleep(std::time::Duration::from_millis(2));
        let _g = backend.ensure_loaded_for_request().await.unwrap();
        let after = backend.last_used_ms.load(Ordering::Acquire);
        assert!(after > before);
    }

    #[tokio::test]
    async fn unload_when_unloaded_is_noop() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        backend.unload().await.unwrap();
        let state = backend.load_state.lock().await;
        assert!(matches!(&*state, LoadState::Unloaded));
    }

    #[tokio::test]
    async fn unload_when_busy_returns_backend_busy() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        // Fake Loaded + in_flight=1.
        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
        }
        backend.in_flight.store(1, Ordering::Release);
        let err = backend.unload().await.unwrap_err();
        assert!(matches!(err, EngineError::BackendBusy), "got {err:?}");
        // State should still be Loaded.
        let state = backend.load_state.lock().await;
        assert!(matches!(&*state, LoadState::Loaded(_)));
    }

    #[tokio::test]
    async fn eviction_loop_unloads_lru_victim_and_releases_budget() {
        use crate::engine::backend::Evictor;
        use crate::engine::scheduling::{ReservationRequest, Scheduler};

        // A stub evictor that records calls and releases the reservation,
        // mirroring what the real `LlamaBackend::unload` does (it is the sole
        // authority for releasing on the scheduler after a successful unload).
        struct StubEvictor {
            calls: Arc<std::sync::Mutex<Vec<String>>>,
            set0: Arc<crate::engine::scheduling::ResidentSet>,
        }
        #[async_trait]
        impl Evictor for StubEvictor {
            async fn unload(&self, id: &str) -> Result<(), EngineError> {
                self.calls.lock().unwrap().push(id.to_string());
                self.set0.release(id);
                crate::metrics::set_vram_reserved_on_gpu(id, 0, 0);
                Ok(())
            }
        }

        let sched = Scheduler::new(vec![1000]);
        let set0 = sched.set(0).unwrap();
        set0.try_reserve(ReservationRequest {
            model_id: "old",
            cost_mb: 800,
            pinned: false,
            last_used_ms: Arc::new(AtomicU64::new(100)),
            in_flight: Arc::new(AtomicU32::new(0)),
        })
        .unwrap();

        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub: Arc<dyn Evictor> = Arc::new(StubEvictor {
            calls: calls.clone(),
            set0: set0.clone(),
        });
        let weak = Arc::downgrade(&stub);

        let mut cfg = test_config();
        cfg.lazy = true;
        let backend = LlamaBackend::new(
            &cfg,
            sched,
            600, // needs 600 MB, only 200 MB free → must evict "old"
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        backend.bind_evictor(weak).await;

        // Drive the reservation+eviction helper directly. We do NOT call
        // ensure_loaded (which would proceed to spawn_worker_and_send_load
        // and fail on the missing GGUF). This isolates the eviction logic.
        let result = backend.try_reserve_with_eviction().await;
        assert!(result.is_ok(), "reservation failed: {result:?}");
        assert_eq!(calls.lock().unwrap().as_slice(), &["old".to_string()]);
        assert_eq!(set0.total_reserved_mb(), 600);
    }

    #[tokio::test]
    async fn two_parallel_lazy_loads_serialize_via_coordinator() {
        // This test validates only the coordinator mutex — not the worker
        // spawn, which requires a real GGUF. We drive try_reserve_with_eviction
        // on two backends sharing the same resident_set + load_coordinator and
        // assert that the total reserved never exceeds budget.
        use crate::engine::backend::Evictor;

        // Stub evictor that always refuses (no-op unload returns BackendBusy) —
        // tests that the FIRST reserver wins without interference.
        struct RefusingEvictor;
        #[async_trait]
        impl Evictor for RefusingEvictor {
            async fn unload(&self, _id: &str) -> Result<(), EngineError> {
                Err(EngineError::BackendBusy)
            }
        }

        let sched = crate::engine::scheduling::Scheduler::new(vec![1000]);
        let set0 = sched.set(0).unwrap();
        let coord: Arc<tokio::sync::Mutex<()>> = Arc::new(tokio::sync::Mutex::new(()));
        let stub: Arc<dyn Evictor> = Arc::new(RefusingEvictor);
        let weak = Arc::downgrade(&stub);

        let mut cfg_a = test_config();
        cfg_a.id = "a".into();
        cfg_a.lazy = true;
        let a = Arc::new(LlamaBackend::new(&cfg_a, sched.clone(), 600, coord.clone()).unwrap());
        a.bind_evictor(weak.clone()).await;

        let mut cfg_b = test_config();
        cfg_b.id = "b".into();
        cfg_b.lazy = true;
        let b = Arc::new(LlamaBackend::new(&cfg_b, sched.clone(), 600, coord.clone()).unwrap());
        b.bind_evictor(weak.clone()).await;

        // Drive both reservations concurrently with the SAME load_coordinator
        // held manually around each call so serialization is observable in
        // this test (production serializes via load_as_leader, not directly).
        let a2 = a.clone();
        let b2 = b.clone();
        let coord_a = coord.clone();
        let coord_b = coord.clone();
        let fa = tokio::spawn(async move {
            let _g = coord_a.lock().await;
            a2.try_reserve_with_eviction().await
        });
        let fb = tokio::spawn(async move {
            let _g = coord_b.lock().await;
            b2.try_reserve_with_eviction().await
        });

        let (ra, rb) = tokio::join!(fa, fb);
        let ra = ra.unwrap();
        let rb = rb.unwrap();

        // Exactly one succeeded (the first to grab coord); the other failed
        // because budget was full and RefusingEvictor refuses every unload.
        let succ = ra.is_ok() as u32 + rb.is_ok() as u32;
        assert_eq!(succ, 1, "expected exactly one success, got {ra:?} / {rb:?}");
        assert_eq!(set0.total_reserved_mb(), 600);
    }

    #[tokio::test]
    async fn backend_constructs_with_scheduler_and_auto_placement() {
        use crate::engine::scheduling::{ResolvedPlacement, Scheduler};
        let sched = Scheduler::new(vec![1000, 1000]);
        let cfg = test_config(); // gpus = []
        let backend =
            LlamaBackend::new(&cfg, sched, 500, Arc::new(tokio::sync::Mutex::new(()))).unwrap();
        let p = backend.placement.lock().await;
        assert!(matches!(&*p, ResolvedPlacement::Auto));
    }

    #[tokio::test]
    async fn backend_constructs_with_single_device_placement() {
        use crate::engine::scheduling::{Placement, ResolvedPlacement, Scheduler};
        let sched = Scheduler::new(vec![1000, 1000]);
        let mut cfg = test_config();
        cfg.gpus = vec![1];
        let backend =
            LlamaBackend::new(&cfg, sched, 500, Arc::new(tokio::sync::Mutex::new(()))).unwrap();
        let p = backend.placement.lock().await;
        match &*p {
            ResolvedPlacement::Resolved(Placement::SingleDevice(n)) => assert_eq!(*n, 1),
            other => panic!("got {other:?}"),
        }
    }

    #[tokio::test]
    async fn backend_resolves_auto_placement_to_most_free_device() {
        use crate::engine::scheduling::{Placement, Scheduler};
        let sched = Scheduler::new(vec![500, 1000]); // gpu 1 has more free
        let cfg = test_config();
        let backend = LlamaBackend::new(
            &cfg,
            sched.clone(),
            200,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        let p = backend.resolve_placement_or_fail().await.unwrap();
        assert_eq!(p, Placement::SingleDevice(1));
    }

    #[tokio::test]
    async fn multi_device_reserve_with_eviction_reserves_on_all_gpus_for_split_model() {
        use crate::engine::backend::Evictor;
        use crate::engine::scheduling::Scheduler;

        struct NoopEvictor;
        #[async_trait]
        impl Evictor for NoopEvictor {
            async fn unload(&self, _id: &str) -> Result<(), EngineError> {
                Ok(())
            }
        }

        let sched = Scheduler::new(vec![10000, 10000]);
        let coord = Arc::new(tokio::sync::Mutex::new(()));
        let evictor: Arc<dyn Evictor> = Arc::new(NoopEvictor);
        let weak = Arc::downgrade(&evictor);

        let mut cfg = test_config();
        cfg.id = "split".into();
        cfg.gpus = vec![0, 1];
        cfg.lazy = true;
        let backend = LlamaBackend::new(&cfg, sched.clone(), 10000, coord).unwrap();
        backend.bind_evictor(weak).await;

        backend.try_reserve_with_eviction().await.unwrap();

        // 10000 MB split uniformly across 2 devices = 5000 each.
        assert_eq!(sched.set(0).unwrap().total_reserved_mb(), 5000);
        assert_eq!(sched.set(1).unwrap().total_reserved_mb(), 5000);
    }

    #[tokio::test]
    async fn multi_device_reserve_with_eviction_commits_auto_placement() {
        use crate::engine::backend::Evictor;
        use crate::engine::scheduling::{Placement, ResolvedPlacement, Scheduler};

        struct NoopEvictor;
        #[async_trait]
        impl Evictor for NoopEvictor {
            async fn unload(&self, _id: &str) -> Result<(), EngineError> {
                Ok(())
            }
        }

        // Device 0 has less free (800); device 1 has more (2000).
        let sched = Scheduler::new(vec![800, 2000]);
        let coord = Arc::new(tokio::sync::Mutex::new(()));
        let evictor: Arc<dyn Evictor> = Arc::new(NoopEvictor);
        let weak = Arc::downgrade(&evictor);

        let mut cfg = test_config();
        cfg.id = "auto".into();
        cfg.gpus = vec![]; // Auto
        cfg.lazy = true;
        let backend = LlamaBackend::new(&cfg, sched.clone(), 500, coord).unwrap();
        backend.bind_evictor(weak).await;

        backend.try_reserve_with_eviction().await.unwrap();

        // Best-fit picked gpu 1 (more free).
        let placement = backend.placement.lock().await;
        match &*placement {
            ResolvedPlacement::Resolved(Placement::SingleDevice(n)) => assert_eq!(*n, 1),
            other => panic!("expected SingleDevice(1), got {other:?}"),
        }
        assert_eq!(sched.set(1).unwrap().total_reserved_mb(), 500);
        assert_eq!(sched.set(0).unwrap().total_reserved_mb(), 0);
    }

    #[tokio::test]
    async fn unload_releases_split_model_reservations_on_all_gpus() {
        use crate::engine::backend::Evictor;
        use crate::engine::scheduling::Scheduler;

        struct NoopEvictor;
        #[async_trait]
        impl Evictor for NoopEvictor {
            async fn unload(&self, _id: &str) -> Result<(), EngineError> {
                Ok(())
            }
        }

        let sched = Scheduler::new(vec![10000, 10000]);
        let coord = Arc::new(tokio::sync::Mutex::new(()));
        let evictor: Arc<dyn Evictor> = Arc::new(NoopEvictor);

        let mut cfg = test_config();
        cfg.id = "split".into();
        cfg.gpus = vec![0, 1];
        cfg.lazy = true;
        let backend = LlamaBackend::new(&cfg, sched.clone(), 10000, coord).unwrap();
        backend.bind_evictor(Arc::downgrade(&evictor)).await;

        backend.try_reserve_with_eviction().await.unwrap();

        // Fake Loaded state (cannot spawn llama-cpp without a GGUF).
        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
        }

        backend.unload().await.unwrap();

        // Both devices released.
        assert_eq!(sched.set(0).unwrap().total_reserved_mb(), 0);
        assert_eq!(sched.set(1).unwrap().total_reserved_mb(), 0);
    }

    #[tokio::test]
    async fn unload_of_auto_placed_model_resets_placement_to_auto() {
        use crate::engine::backend::Evictor;
        use crate::engine::scheduling::{ResolvedPlacement, Scheduler};

        struct NoopEvictor;
        #[async_trait]
        impl Evictor for NoopEvictor {
            async fn unload(&self, _id: &str) -> Result<(), EngineError> {
                Ok(())
            }
        }

        let sched = Scheduler::new(vec![10000, 10000]);
        let coord = Arc::new(tokio::sync::Mutex::new(()));
        let evictor: Arc<dyn Evictor> = Arc::new(NoopEvictor);

        let mut cfg = test_config();
        cfg.id = "auto".into();
        cfg.gpus = vec![]; // Auto
        cfg.lazy = true;
        let backend = LlamaBackend::new(&cfg, sched.clone(), 1000, coord).unwrap();
        backend.bind_evictor(Arc::downgrade(&evictor)).await;

        backend.try_reserve_with_eviction().await.unwrap();

        // Placement should be committed after reserve.
        {
            let p = backend.placement.lock().await;
            assert!(matches!(&*p, ResolvedPlacement::Resolved(_)));
        }

        // Fake Loaded state.
        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
        }

        backend.unload().await.unwrap();

        // Auto models reset after unload so next load re-best-fits.
        let p = backend.placement.lock().await;
        assert!(matches!(&*p, ResolvedPlacement::Auto));
    }

    #[tokio::test]
    async fn unload_of_explicit_model_does_not_reset_placement() {
        use crate::engine::backend::Evictor;
        use crate::engine::scheduling::{Placement, ResolvedPlacement, Scheduler};

        struct NoopEvictor;
        #[async_trait]
        impl Evictor for NoopEvictor {
            async fn unload(&self, _id: &str) -> Result<(), EngineError> {
                Ok(())
            }
        }

        let sched = Scheduler::new(vec![10000, 10000]);
        let coord = Arc::new(tokio::sync::Mutex::new(()));
        let evictor: Arc<dyn Evictor> = Arc::new(NoopEvictor);

        let mut cfg = test_config();
        cfg.id = "pinned_gpu_1".into();
        cfg.gpus = vec![1];
        cfg.lazy = true;
        let backend = LlamaBackend::new(&cfg, sched.clone(), 1000, coord).unwrap();
        backend.bind_evictor(Arc::downgrade(&evictor)).await;

        backend.try_reserve_with_eviction().await.unwrap();
        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
        }
        backend.unload().await.unwrap();

        // Placement remains Resolved(SingleDevice(1)) across unload.
        let p = backend.placement.lock().await;
        match &*p {
            ResolvedPlacement::Resolved(Placement::SingleDevice(n)) => assert_eq!(*n, 1),
            other => panic!("got {other:?}"),
        }
    }

    #[tokio::test]
    async fn ensure_loaded_for_request_returns_usable_cmd_tx_and_updates_last_used_on_drop() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        let mut rx = {
            let (dummy_tx, rx) = tokio::sync::mpsc::channel(2);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
            rx
        };

        let (guard, cmd_tx) = backend.ensure_loaded_for_request().await.unwrap();
        assert_eq!(backend.in_flight.load(Ordering::Acquire), 1);
        let (ack_tx, _ack_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Shutdown { ack: ack_tx })
            .await
            .unwrap();
        assert!(matches!(
            rx.try_recv().unwrap(),
            WorkerCommand::Shutdown { .. }
        ));

        let before_drop = backend.last_used_ms.load(Ordering::Acquire);
        std::thread::sleep(Duration::from_millis(2));
        drop(guard);
        let after_drop = backend.last_used_ms.load(Ordering::Acquire);
        assert_eq!(backend.in_flight.load(Ordering::Acquire), 0);
        assert!(
            after_drop > before_drop,
            "before={before_drop} after={after_drop}"
        );
    }

    #[tokio::test]
    async fn unload_if_idle_when_unloaded_returns_false() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        let unloaded = backend.unload_if_idle(Duration::ZERO).await.unwrap();
        assert!(!unloaded);
    }

    #[tokio::test]
    async fn unload_if_idle_when_loading_returns_false() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        {
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loading(Arc::new(Notify::new()));
        }
        let unloaded = backend.unload_if_idle(Duration::ZERO).await.unwrap();
        assert!(!unloaded);
        let guard = backend.load_state.lock().await;
        assert!(matches!(&*guard, LoadState::Loading(_)));
    }

    #[tokio::test]
    async fn unload_if_idle_when_active_within_ttl_returns_false() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
            backend.touch_last_used();
        }
        let unloaded = backend
            .unload_if_idle(Duration::from_secs(60))
            .await
            .unwrap();
        assert!(!unloaded);
        let guard = backend.load_state.lock().await;
        assert!(matches!(&*guard, LoadState::Loaded(_)));
    }

    #[tokio::test]
    async fn unload_if_idle_when_busy_returns_false() {
        let backend = LlamaBackend::new(
            &test_config(),
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
        }
        // Old timestamp, yet in_flight == 1 must prevent unloading.
        backend
            .last_used_ms
            .store(now_unix_ms().saturating_sub(10_000), Ordering::Release);
        backend.in_flight.store(1, Ordering::Release);

        let unloaded = backend
            .unload_if_idle(Duration::from_millis(50))
            .await
            .unwrap();
        assert!(!unloaded);
        let guard = backend.load_state.lock().await;
        assert!(matches!(&*guard, LoadState::Loaded(_)));
    }

    #[tokio::test]
    async fn unload_if_idle_when_idle_past_ttl_unloads_and_releases() {
        use crate::engine::backend::Evictor;
        use crate::engine::scheduling::Scheduler;

        struct NoopEvictor;
        #[async_trait]
        impl Evictor for NoopEvictor {
            async fn unload(&self, _id: &str) -> Result<(), EngineError> {
                Ok(())
            }
        }

        let sched = Scheduler::new(vec![10_000]);
        let coord = Arc::new(tokio::sync::Mutex::new(()));
        let evictor: Arc<dyn Evictor> = Arc::new(NoopEvictor);

        let mut cfg = test_config();
        cfg.id = "idle_model".into();
        cfg.lazy = true;
        let backend = LlamaBackend::new(&cfg, sched.clone(), 2_000, coord).unwrap();
        backend.bind_evictor(Arc::downgrade(&evictor)).await;
        backend.try_reserve_with_eviction().await.unwrap();
        assert_eq!(sched.set(0).unwrap().total_reserved_mb(), 2_000);

        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
        }
        backend
            .last_used_ms
            .store(now_unix_ms().saturating_sub(500), Ordering::Release);

        let unloaded = backend
            .unload_if_idle(Duration::from_millis(50))
            .await
            .unwrap();
        assert!(unloaded);
        assert_eq!(sched.set(0).unwrap().total_reserved_mb(), 0);
        let guard = backend.load_state.lock().await;
        assert!(matches!(&*guard, LoadState::Unloaded));
    }

    #[test]
    fn idle_keep_alive_resolves_from_config_and_pin() {
        let mk = |keep_alive_secs: Option<u64>, pin: bool| {
            let mut cfg = test_config();
            cfg.keep_alive_secs = keep_alive_secs;
            cfg.pin = pin;
            LlamaBackend::new(
                &cfg,
                crate::engine::scheduling::Scheduler::new(vec![0]),
                0,
                Arc::new(tokio::sync::Mutex::new(())),
            )
            .unwrap()
        };

        assert_eq!(mk(None, false).idle_keep_alive(), None);
        assert_eq!(mk(Some(0), false).idle_keep_alive(), None);
        assert_eq!(
            mk(Some(30), false).idle_keep_alive(),
            Some(Duration::from_secs(30))
        );
        assert_eq!(mk(Some(30), true).idle_keep_alive(), None);
    }

    #[tokio::test]
    async fn pinned_model_never_unloads_if_idle() {
        let mut cfg = test_config();
        cfg.pin = true;
        cfg.keep_alive_secs = Some(5);
        let backend = LlamaBackend::new(
            &cfg,
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        assert_eq!(backend.idle_keep_alive(), None);

        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
        }
        backend
            .last_used_ms
            .store(now_unix_ms().saturating_sub(60_000), Ordering::Release);

        let unloaded = backend.unload_if_idle(Duration::ZERO).await.unwrap();
        assert!(!unloaded);
        let guard = backend.load_state.lock().await;
        assert!(matches!(&*guard, LoadState::Loaded(_)));
    }

    #[tokio::test]
    async fn draining_model_never_unloads_if_idle() {
        let mut cfg = test_config();
        cfg.keep_alive_secs = Some(5);
        let backend = LlamaBackend::new(
            &cfg,
            crate::engine::scheduling::Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap();
        {
            let (dummy_tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut guard = backend.load_state.lock().await;
            *guard = LoadState::Loaded(LoadedState {
                cmd_tx: dummy_tx,
                worker_handle: None,
            });
        }
        backend
            .last_used_ms
            .store(now_unix_ms().saturating_sub(60_000), Ordering::Release);
        backend.draining.store(true, Ordering::Release);

        let unloaded = backend.unload_if_idle(Duration::ZERO).await.unwrap();
        assert!(!unloaded);
        let guard = backend.load_state.lock().await;
        assert!(matches!(&*guard, LoadState::Loaded(_)));
    }

    #[tokio::test]
    async fn a_load_ends_when_its_caller_is_dropped() {
        // Another model holds the memory, so the load waits.
        let scheduler = crate::engine::scheduling::Scheduler::new(vec![1000]);
        scheduler
            .try_reserve_split(
                &[(0, 800)],
                crate::engine::scheduling::ReservationContext {
                    model_id: "other",
                    pinned: true,
                    last_used_ms: Arc::new(AtomicU64::new(0)),
                    in_flight: Arc::new(AtomicU32::new(1)),
                },
            )
            .unwrap();
        let backend = LlamaBackend::new(&test_config(), scheduler, 600, Arc::new(Mutex::new(())))
            .unwrap()
            .with_limits(LocalLimits {
                vram_wait: Duration::from_millis(300),
                ..LocalLimits::default()
            });

        let caller = tokio::time::timeout(Duration::from_millis(50), backend.load()).await;
        assert!(caller.is_err(), "still waiting for memory");
        assert!(matches!(
            &*backend.load_state.lock().await,
            LoadState::Loading(_)
        ));

        // Used to hang for good, as the state stayed `Loading`.
        let next = tokio::time::timeout(Duration::from_secs(10), backend.load()).await;
        assert!(matches!(next, Ok(Err(EngineError::ModelUnavailable(_)))));
        assert_eq!(backend.in_flight.load(Ordering::Acquire), 0);
    }
}
