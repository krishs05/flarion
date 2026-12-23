use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use tokio::sync::{mpsc, oneshot};

use crate::api::types::{ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse};
use crate::error::EngineError;

/// Keeps a model's `in_flight` count up while a request needs it. Travels with
/// the command: when a client disconnects its future is dropped at once, but
/// the worker may still be busy with the request.
pub(crate) struct InFlightGuard {
    counter: Arc<AtomicU32>,
    last_used_ms: Arc<AtomicU64>,
}

impl InFlightGuard {
    pub(super) fn new(counter: Arc<AtomicU32>, last_used_ms: Arc<AtomicU64>) -> Self {
        Self {
            counter,
            last_used_ms,
        }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        // Record completion timestamp before releasing in_flight so
        // unload_if_idle observing in_flight == 0 sees the completion time.
        self.last_used_ms
            .store(super::now_unix_ms(), Ordering::Release);
        self.counter.fetch_sub(1, Ordering::Release);
    }
}

/// Commands sent from `LlamaBackend` (async side) to the worker OS thread.
pub(super) enum WorkerCommand {
    /// Load the GGUF model into memory. Sent exactly once, as the first
    /// command after the worker thread spawns. Placement args apply to
    /// the underlying `LlamaModelParams` via `with_main_gpu`,
    /// `with_split_mode`, and `with_devices`.
    Load {
        main_gpu: u32,
        devices: Vec<usize>,
        split_mode: llama_cpp_2::model::params::LlamaSplitMode,
        ack: oneshot::Sender<Result<(), EngineError>>,
    },

    /// Non-streaming chat completion. Worker sends the full response via `ack`.
    Chat {
        request: ChatCompletionRequest,
        ack: oneshot::Sender<Result<ChatCompletionResponse, EngineError>>,
        guard: Option<InFlightGuard>,
    },

    /// Streaming chat completion. Worker sends chunks to `chunks` as they
    /// are generated and observes `chunks.is_closed()` between tokens to
    /// cancel generation when the client disconnects. Final Ok/Err arrives
    /// via `done` regardless of cancellation.
    ChatStream {
        request: ChatCompletionRequest,
        chunks: mpsc::Sender<ChatCompletionChunk>,
        done: oneshot::Sender<Result<(), EngineError>>,
        guard: Option<InFlightGuard>,
    },

    /// Graceful shutdown. Worker finishes any in-progress inference, drops
    /// the model state, and exits the thread. Sent by
    /// `LlamaBackend::shutdown`.
    Shutdown { ack: oneshot::Sender<()> },
}

/// What the dispatch loop should do after handling one command.
pub(super) enum DispatchOutcome {
    Continue,
    Shutdown,
}
