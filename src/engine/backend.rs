use std::sync::Weak;

use crate::api::types::{ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse};
use crate::error::EngineError;

#[allow(dead_code)]
pub struct ModelInfo {
    pub id: String,
    pub context_size: u32,
    pub loaded: bool,
    pub provider: String,
}

#[async_trait::async_trait]
pub trait InferenceBackend: Send + Sync {
    async fn load(&self) -> Result<(), EngineError>;

    /// Reject a request this backend cannot honor, before any work starts.
    /// Streaming responses send their status line first, so this is the only
    /// point where such a request can still get a 400.
    async fn validate(&self, _request: &ChatCompletionRequest) -> Result<(), EngineError> {
        Ok(())
    }

    async fn chat_completion(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, EngineError>;
    async fn chat_completion_stream(
        &self,
        request: ChatCompletionRequest,
        tx: tokio::sync::mpsc::Sender<ChatCompletionChunk>,
    ) -> Result<(), EngineError>;
    fn model_info(&self) -> ModelInfo;

    /// Provider identifier used in /v1/models `owned_by` field and in logs.
    /// Returns one of: "local", "openai", "groq", "anthropic".
    #[allow(dead_code)]
    fn provider(&self) -> &'static str;

    /// Upper bound on `max_tokens` this backend will accept. Requests above
    /// this are silently clamped in the chat handler before inference runs.
    fn max_tokens_cap(&self) -> u32 {
        8192
    }

    /// Whether this backend inspects HTTP request headers during dispatch.
    /// Returning false lets the HTTP handler skip allocating a header map.
    fn needs_headers(&self) -> bool {
        false
    }

    /// Gracefully shut down this backend, cancelling any in-flight work
    /// within `grace`. Default is a no-op — only backends that own
    /// non-async resources (e.g. OS-thread workers) need to override.
    async fn shutdown(&self, _grace: std::time::Duration) {}

    /// Unload the model and release its VRAM reservation. Returns
    /// `EngineError::BackendBusy` if an in-flight request prevents unload.
    /// Default no-op for backends without resident resources (cloud).
    async fn unload(&self) -> Result<(), EngineError> {
        Ok(())
    }

    /// Set or clear the session pin for this backend. Default no-op is correct
    /// for cloud/remote backends (nothing to pin); local backends can override
    /// to flip a runtime `AtomicBool` that `LoadCoordinator` checks before
    /// evicting.
    async fn pin(&self, _pinned: bool) -> Result<(), EngineError> {
        Ok(())
    }

    /// Install a weak handle to the eviction orchestrator. Called after
    /// the registry is built (late-bind to break the Registry↔backend
    /// cycle). Default no-op for backends that don't drive eviction
    /// (cloud).
    async fn bind_evictor(&self, _evictor: Weak<dyn Evictor>) {}

    /// Idle TTL after which a background sweeper may unload this backend.
    /// Returns `None` when idle eviction is disabled or unsupported (cloud,
    /// routes, pinned models).
    fn idle_keep_alive(&self) -> Option<std::time::Duration> {
        None
    }

    /// Unload this backend if it has been idle for at least `max_idle`.
    /// Returns `Ok(true)` if unloaded, `Ok(false)` if kept resident (busy,
    /// pinned, already unloaded, or not idle long enough). Default no-op for
    /// backends without resident resources.
    async fn unload_if_idle(&self, _max_idle: std::time::Duration) -> Result<bool, EngineError> {
        Ok(false)
    }

    /// Whether a reply is running that can make way for another model now.
    fn can_suspend(&self) -> bool {
        false
    }

    fn is_suspended(&self) -> bool {
        false
    }

    /// Pause the running reply and free the model's memory. After `Ok`, the
    /// caller must have `resume` run, which brings the reply back.
    async fn suspend(&self) -> Result<(), EngineError> {
        Err(EngineError::BackendBusy)
    }

    /// Wait until the memory for a suspended model is available again, then
    /// let it continue. Returns once it does, or nobody needs it any more.
    async fn resume(&self) {}
}

/// Eviction orchestrator handed to each local backend after registry
/// construction. A backend that needs to load a new model over budget calls
/// `evictor.unload(victim_id)` to free space.
#[async_trait::async_trait]
pub trait Evictor: Send + Sync {
    async fn unload(&self, model_id: &str) -> Result<(), EngineError>;

    /// See `InferenceBackend::can_suspend`.
    fn can_suspend(&self, _model_id: &str) -> bool {
        false
    }

    /// Suspend a busy model and see to it that it resumes later.
    async fn suspend(&self, _model_id: &str) -> Result<(), EngineError> {
        Err(EngineError::BackendBusy)
    }
}
