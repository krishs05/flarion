use std::ops::ControlFlow;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::mpsc;
use tracing::{error, info};

use crate::api::types::{
    ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatMessage, Usage,
};
use crate::config::ModelConfig;
use crate::error::EngineError;

use super::inference::{GenerationEvent, ModelAdapter, completion_id, unix_timestamp};
use super::protocol::{DispatchOutcome, WorkerCommand};

/// OS-thread entry point. Generic over the adapter so tests can inject
/// `ScriptedAdapter` instead of the real `LlamaAdapter`.
pub(super) fn run<M: ModelAdapter>(
    config: ModelConfig,
    mut cmd_rx: mpsc::Receiver<WorkerCommand>,
    poisoned: Arc<AtomicBool>,
    mut adapter: M,
) {
    // First command must be Load. Anything else is a caller-side API misuse.
    let (load_main_gpu, load_devices, load_split_mode, load_ack) = match cmd_rx.blocking_recv() {
        Some(WorkerCommand::Load {
            main_gpu,
            devices,
            split_mode,
            ack,
        }) => (main_gpu, devices, split_mode, ack),
        Some(_) | None => {
            error!("worker: first command was not Load or channel closed");
            return;
        }
    };

    match adapter.load(&config, load_main_gpu, &load_devices, load_split_mode) {
        Ok(()) => {
            let _ = load_ack.send(Ok(()));
            crate::metrics::set_backend_poisoned(&config.id, false);
            info!(model_id = %config.id, "llama worker started");
        }
        Err(e) => {
            let _ = load_ack.send(Err(e));
            return;
        }
    }

    if config.parallel_slots.unwrap_or(1) > 1 {
        let batched = std::panic::catch_unwind(AssertUnwindSafe(|| {
            adapter.run_batched_loop(&config, &mut cmd_rx)
        }));
        match batched {
            Ok(Ok(true)) => {
                drop(adapter);
                info!(model_id = %config.id, "llama batched worker exited cleanly");
                return;
            }
            Ok(Ok(false)) => {
                info!(
                    model_id = %config.id,
                    parallel_slots = config.parallel_slots.unwrap_or(1),
                    "adapter does not support batched loop; falling back to FIFO"
                );
            }
            Ok(Err(e)) => {
                poisoned.store(true, Ordering::Release);
                error!(
                    model_id = %config.id,
                    error = %e,
                    "llama batched worker failed, marking backend poisoned"
                );
                crate::metrics::set_backend_poisoned(&config.id, true);
                drop(adapter);
                return;
            }
            Err(_) => {
                poisoned.store(true, Ordering::Release);
                error!(
                    model_id = %config.id,
                    "llama batched worker panicked, marking backend poisoned"
                );
                crate::metrics::set_backend_poisoned(&config.id, true);
                drop(adapter);
                return;
            }
        }
    }

    while let Some(cmd) = cmd_rx.blocking_recv() {
        let outcome =
            std::panic::catch_unwind(AssertUnwindSafe(|| dispatch(&mut adapter, &config, cmd)));
        match outcome {
            Ok(DispatchOutcome::Continue) => {}
            Ok(DispatchOutcome::Shutdown) => break,
            Err(_) => {
                poisoned.store(true, Ordering::Release);
                error!(model_id = %config.id, "llama worker panicked, marking backend poisoned");
                crate::metrics::set_backend_poisoned(&config.id, true);
                break;
            }
        }
    }

    drop(adapter);
    info!(model_id = %config.id, "llama worker exited cleanly");
}

/// Handle one command; returns `Shutdown` only for `WorkerCommand::Shutdown`.
fn dispatch<M: ModelAdapter>(
    adapter: &mut M,
    config: &ModelConfig,
    cmd: WorkerCommand,
) -> DispatchOutcome {
    match cmd {
        WorkerCommand::Load { .. } => {
            error!("worker: received duplicate Load command");
            DispatchOutcome::Continue
        }
        WorkerCommand::Chat {
            request,
            ack,
            guard: _guard,
        } => {
            if ack.is_closed() {
                return DispatchOutcome::Continue;
            }
            let result = handle_chat(adapter, config, request, &|| ack.is_closed());
            let _ = ack.send(result);
            DispatchOutcome::Continue
        }
        WorkerCommand::ChatStream {
            request,
            chunks,
            done,
            guard: _guard,
        } => {
            if chunks.is_closed() {
                let _ = done.send(Ok(()));
                return DispatchOutcome::Continue;
            }
            let result = handle_chat_stream(adapter, config, request, &chunks);
            let _ = done.send(result);
            DispatchOutcome::Continue
        }
        WorkerCommand::Shutdown { ack } => {
            adapter.unloading();
            let _ = ack.send(());
            DispatchOutcome::Shutdown
        }
    }
}

const CHUNK_OBJECT: &str = "chat.completion.chunk";

fn build_token_chunk(id: &str, created: i64, model: &str, text: &str) -> ChatCompletionChunk {
    // Note: ChatCompletionChunk fields are owned Strings/Vecs in src/api/types.rs,
    // so each emitted token chunk allocates id/object/model/content/choices once.
    // Switching those fields to Arc<str>/Cow<'static, str> in api/types.rs would
    // eliminate the 3 invariant metadata allocations per token.
    ChatCompletionChunk {
        id: id.to_owned(),
        object: CHUNK_OBJECT.to_owned(),
        created,
        model: model.to_owned(),
        choices: vec![ChatCompletionChunkChoice {
            index: 0,
            delta: ChatDelta {
                role: None,
                content: Some(text.to_owned()),
                ..Default::default()
            },
            finish_reason: None,
        }],
        usage: None,
    }
}

/// Non-streaming chat handler. Selected by `WorkerCommand::Chat` (distinct
/// from `request.stream`, which the API layer inspects when choosing commands).
fn handle_chat<M: ModelAdapter>(
    adapter: &mut M,
    config: &ModelConfig,
    request: ChatCompletionRequest,
    client_gone: &dyn Fn() -> bool,
) -> Result<ChatCompletionResponse, EngineError> {
    let id = completion_id();
    let created = unix_timestamp();

    // Non-streaming: the adapter accumulates text internally; the callback only
    // stops work nobody waits for any more.
    let result = adapter.generate(&request, config, &mut |_event: GenerationEvent<'_>| {
        if client_gone() {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })?;

    Ok(ChatCompletionResponse {
        id,
        object: "chat.completion".into(),
        created,
        model: request.model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".into(),
                content: result.text,
                ..Default::default()
            },
            finish_reason: result.finish_reason.as_str().to_owned(),
        }],
        usage: Usage {
            prompt_tokens: result.prompt_tokens,
            completion_tokens: result.completion_tokens,
            total_tokens: result.prompt_tokens + result.completion_tokens,
        },
    })
}

/// Streaming chat handler. Selected by `WorkerCommand::ChatStream` (distinct
/// from `request.stream`, which the API layer inspects when choosing commands).
fn handle_chat_stream<M: ModelAdapter>(
    adapter: &mut M,
    config: &ModelConfig,
    mut request: ChatCompletionRequest,
    chunks: &tokio::sync::mpsc::Sender<ChatCompletionChunk>,
) -> Result<(), EngineError> {
    // Client already gone → avoid generating id/timestamp or allocating chunks.
    if chunks.is_closed() {
        return Ok(());
    }

    let id = completion_id();
    let created = unix_timestamp();
    let model_id = std::mem::take(&mut request.model);

    // Opening chunk announces the assistant role, matching OpenAI's contract.
    let role_chunk = ChatCompletionChunk {
        id: id.clone(),
        object: CHUNK_OBJECT.to_owned(),
        created,
        model: model_id.clone(),
        choices: vec![ChatCompletionChunkChoice {
            index: 0,
            delta: ChatDelta {
                role: Some("assistant".into()),
                content: None,
                ..Default::default()
            },
            finish_reason: None,
        }],
        usage: None,
    };
    if chunks.blocking_send(role_chunk).is_err() {
        return Ok(());
    }

    // Borrow `id` and `model_id` inside the closure so we don't allocate extra
    // upfront clones just to satisfy the final chunk after `generate` returns.
    let result = adapter.generate(&request, config, &mut |event: GenerationEvent<'_>| {
        // Check cancellation before allocating the chunk and its owned strings.
        if chunks.is_closed() {
            return ControlFlow::Break(());
        }

        let GenerationEvent::Token { text } = event else {
            return ControlFlow::Continue(());
        };
        let chunk = build_token_chunk(&id, created, &model_id, text);

        // Try a non-blocking send first; only fall back to blocking_send when
        // the channel is full (backpressure). A closed channel means the
        // client disconnected, so cancel generation.
        use tokio::sync::mpsc::error::TrySendError;
        match chunks.try_send(chunk) {
            Ok(()) => {}
            Err(TrySendError::Full(c)) => {
                if chunks.blocking_send(c).is_err() {
                    return ControlFlow::Break(());
                }
            }
            Err(TrySendError::Closed(_)) => {
                return ControlFlow::Break(());
            }
        }

        ControlFlow::Continue(())
    })?;

    // Emit a final chunk carrying finish_reason only when we actually
    // finished generating and the client is still connected.
    if !result.canceled && !chunks.is_closed() {
        let final_chunk = ChatCompletionChunk {
            id,
            object: CHUNK_OBJECT.to_owned(),
            created,
            model: model_id,
            choices: vec![ChatCompletionChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: None,
                    content: None,
                    ..Default::default()
                },
                finish_reason: Some(result.finish_reason.as_str().to_owned()),
            }],
            usage: Some(Usage::new(result.prompt_tokens, result.completion_tokens)),
        };
        let _ = chunks.blocking_send(final_chunk);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BackendType;
    use crate::engine::llama::inference::test_adapter::{ScriptStep, ScriptedAdapter};
    use crate::engine::llama::protocol::WorkerCommand;
    use std::path::PathBuf;
    use tokio::sync::oneshot;

    fn load_cmd(ack: oneshot::Sender<Result<(), EngineError>>) -> WorkerCommand {
        WorkerCommand::Load {
            main_gpu: 0,
            devices: vec![],
            split_mode: llama_cpp_2::model::params::LlamaSplitMode::None,
            ack,
        }
    }

    fn test_config() -> ModelConfig {
        ModelConfig {
            id: "test-model".into(),
            backend: BackendType::Local,
            path: Some(PathBuf::from("/tmp/test.gguf")),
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

    fn spawn_worker(
        adapter: ScriptedAdapter,
    ) -> (
        mpsc::Sender<WorkerCommand>,
        Arc<AtomicBool>,
        std::thread::JoinHandle<()>,
    ) {
        let (cmd_tx, cmd_rx) = mpsc::channel(32);
        let poisoned = Arc::new(AtomicBool::new(false));
        let poisoned_clone = poisoned.clone();
        let config = test_config();
        let handle = std::thread::spawn(move || {
            run(config, cmd_rx, poisoned_clone, adapter);
        });
        (cmd_tx, poisoned, handle)
    }

    #[tokio::test]
    async fn worker_load_success() {
        let adapter = ScriptedAdapter::new(vec![]);
        let (cmd_tx, poisoned, handle) = spawn_worker(adapter);

        let (ack_tx, ack_rx) = oneshot::channel();
        cmd_tx
            .send(load_cmd(ack_tx))
            .await
            .unwrap();
        let result = ack_rx.await.unwrap();
        assert!(result.is_ok());
        assert!(!poisoned.load(Ordering::SeqCst));

        let (sd_tx, sd_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Shutdown { ack: sd_tx })
            .await
            .unwrap();
        sd_rx.await.unwrap();
        handle.join().unwrap();
    }

    #[tokio::test]
    async fn worker_load_failure_exits_thread() {
        let adapter = ScriptedAdapter::new(vec![ScriptStep::LoadFails("boom".into())]);
        let (cmd_tx, poisoned, handle) = spawn_worker(adapter);

        let (ack_tx, ack_rx) = oneshot::channel();
        cmd_tx
            .send(load_cmd(ack_tx))
            .await
            .unwrap();
        let result = ack_rx.await.unwrap();
        assert!(matches!(
            result,
            Err(crate::error::EngineError::ModelLoadFailed(_))
        ));

        // Thread exits itself on load failure; poisoned only flips on panic.
        handle.join().unwrap();
        assert!(!poisoned.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn worker_chat_non_streaming_returns_response() {
        let adapter = ScriptedAdapter::new(vec![
            ScriptStep::Token("Hello".into()),
            ScriptStep::Token(" world".into()),
            ScriptStep::Eog,
        ]);
        let (cmd_tx, _poisoned, handle) = spawn_worker(adapter);

        let (load_tx, load_rx) = oneshot::channel();
        cmd_tx
            .send(load_cmd(load_tx))
            .await
            .unwrap();
        load_rx.await.unwrap().unwrap();

        let (chat_tx, chat_rx) = oneshot::channel();
        let request = crate::api::types::ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![crate::api::types::ChatMessage {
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
        };
        cmd_tx
            .send(WorkerCommand::Chat {
                request,
                ack: chat_tx, guard: None
            })
            .await
            .unwrap();

        let resp = chat_rx.await.unwrap().unwrap();
        assert_eq!(resp.choices[0].message.content, "Hello world");
        assert_eq!(resp.choices[0].finish_reason, "stop");
        assert_eq!(resp.usage.completion_tokens, 2);

        let (sd_tx, sd_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Shutdown { ack: sd_tx })
            .await
            .unwrap();
        sd_rx.await.unwrap();
        handle.join().unwrap();
    }

    #[tokio::test]
    async fn worker_chat_stream_emits_all_chunks() {
        let adapter = ScriptedAdapter::new(vec![
            ScriptStep::Token("a".into()),
            ScriptStep::Token("b".into()),
            ScriptStep::Eog,
        ]);
        let (cmd_tx, _poisoned, handle) = spawn_worker(adapter);

        let (load_tx, load_rx) = oneshot::channel();
        cmd_tx
            .send(load_cmd(load_tx))
            .await
            .unwrap();
        load_rx.await.unwrap().unwrap();

        let (chunk_tx, mut chunk_rx) = tokio::sync::mpsc::channel(16);
        let (done_tx, done_rx) = oneshot::channel();
        let request = crate::api::types::ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![crate::api::types::ChatMessage {
                role: "user".into(),
                content: "go".into(),
                ..Default::default()
            }],
            stream: true,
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
        };
        cmd_tx
            .send(WorkerCommand::ChatStream {
                request,
                chunks: chunk_tx,
                done: done_tx, guard: None
            })
            .await
            .unwrap();

        let mut content = String::new();
        let mut saw_finish = false;
        while let Some(chunk) = chunk_rx.recv().await {
            if let Some(c) = &chunk.choices[0].delta.content {
                content.push_str(c);
            }
            if chunk.choices[0].finish_reason.is_some() {
                assert_eq!(chunk.usage.unwrap().completion_tokens, 2);
                saw_finish = true;
            }
        }
        assert_eq!(content, "ab");
        assert!(saw_finish);
        done_rx.await.unwrap().unwrap();

        let (sd_tx, sd_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Shutdown { ack: sd_tx })
            .await
            .unwrap();
        sd_rx.await.unwrap();
        handle.join().unwrap();
    }

    #[tokio::test]
    async fn worker_chat_stream_client_disconnect_cancels() {
        let adapter = ScriptedAdapter::new(vec![
            ScriptStep::Token("one".into()),
            ScriptStep::Token("two".into()),
            ScriptStep::Token("three".into()),
            ScriptStep::Token("four".into()),
            ScriptStep::Eog,
        ]);
        // Must clone before `adapter` is moved into spawn_worker.
        let sampled_counter = adapter.sampled.clone();
        let (cmd_tx, _poisoned, handle) = spawn_worker(adapter);

        let (load_tx, load_rx) = oneshot::channel();
        cmd_tx
            .send(load_cmd(load_tx))
            .await
            .unwrap();
        load_rx.await.unwrap().unwrap();

        // Tiny channel so subsequent sends hit Closed quickly after drop.
        let (chunk_tx, mut chunk_rx) = tokio::sync::mpsc::channel(2);
        let (done_tx, done_rx) = oneshot::channel();
        let request = crate::api::types::ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![crate::api::types::ChatMessage {
                role: "user".into(),
                content: "go".into(),
                ..Default::default()
            }],
            stream: true,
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
        };
        cmd_tx
            .send(WorkerCommand::ChatStream {
                request,
                chunks: chunk_tx,
                done: done_tx, guard: None
            })
            .await
            .unwrap();

        // Drop the receiver to simulate the client disconnecting mid-stream.
        let _first = chunk_rx.recv().await.unwrap();
        drop(chunk_rx);

        let result = done_rx.await.unwrap();
        assert!(result.is_ok(), "done should resolve Ok even on cancel");

        assert!(
            sampled_counter.load(Ordering::SeqCst) < 4,
            "expected early cancellation, got {} sampled",
            sampled_counter.load(Ordering::SeqCst)
        );

        let (sd_tx, sd_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Shutdown { ack: sd_tx })
            .await
            .unwrap();
        sd_rx.await.unwrap();
        handle.join().unwrap();
    }

    #[tokio::test]
    async fn worker_shutdown_drains_queue_and_fifo() {
        // Three Chat commands then Shutdown: all three must complete in FIFO
        // order before the Shutdown ack fires.
        let adapter = ScriptedAdapter::new(vec![
            ScriptStep::Token("1".into()),
            ScriptStep::Eog,
            ScriptStep::Token("2".into()),
            ScriptStep::Eog,
            ScriptStep::Token("3".into()),
            ScriptStep::Eog,
        ]);
        let (cmd_tx, _poisoned, handle) = spawn_worker(adapter);

        let (load_tx, load_rx) = oneshot::channel();
        cmd_tx
            .send(load_cmd(load_tx))
            .await
            .unwrap();
        load_rx.await.unwrap().unwrap();

        let mk_req = |tag: &str| crate::api::types::ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![crate::api::types::ChatMessage {
                role: "user".into(),
                content: tag.into(),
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
        };

        let (tx1, rx1) = oneshot::channel();
        let (tx2, rx2) = oneshot::channel();
        let (tx3, rx3) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Chat {
                request: mk_req("a"),
                ack: tx1, guard: None
            })
            .await
            .unwrap();
        cmd_tx
            .send(WorkerCommand::Chat {
                request: mk_req("b"),
                ack: tx2, guard: None
            })
            .await
            .unwrap();
        cmd_tx
            .send(WorkerCommand::Chat {
                request: mk_req("c"),
                ack: tx3, guard: None
            })
            .await
            .unwrap();

        let (sd_tx, sd_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Shutdown { ack: sd_tx })
            .await
            .unwrap();

        assert_eq!(rx1.await.unwrap().unwrap().choices[0].message.content, "1");
        assert_eq!(rx2.await.unwrap().unwrap().choices[0].message.content, "2");
        assert_eq!(rx3.await.unwrap().unwrap().choices[0].message.content, "3");
        sd_rx.await.unwrap();

        handle.join().unwrap();
    }

    #[tokio::test]
    async fn worker_panic_during_generate_poisons_backend() {
        let adapter = ScriptedAdapter::new(vec![ScriptStep::PanicOnSample]);
        let (cmd_tx, poisoned, handle) = spawn_worker(adapter);

        let (load_tx, load_rx) = oneshot::channel();
        cmd_tx
            .send(load_cmd(load_tx))
            .await
            .unwrap();
        load_rx.await.unwrap().unwrap();

        assert!(!poisoned.load(Ordering::SeqCst));

        let (chat_tx, chat_rx) = oneshot::channel();
        let request = crate::api::types::ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![crate::api::types::ChatMessage {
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
        };
        cmd_tx
            .send(WorkerCommand::Chat {
                request,
                ack: chat_tx, guard: None
            })
            .await
            .unwrap();

        // catch_unwind drops the ack; the chat receiver should see that.
        let result = chat_rx.await;
        assert!(result.is_err(), "ack should have been dropped due to panic");

        handle.join().unwrap();
        assert!(poisoned.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn worker_chat_skips_generation_when_ack_dropped() {
        let adapter = ScriptedAdapter::new(vec![
            ScriptStep::Token("unused".into()),
            ScriptStep::Eog,
        ]);
        let sampled_counter = adapter.sampled.clone();
        let (cmd_tx, _poisoned, handle) = spawn_worker(adapter);

        let (load_tx, load_rx) = oneshot::channel();
        cmd_tx.send(load_cmd(load_tx)).await.unwrap();
        load_rx.await.unwrap().unwrap();

        let (chat_tx, chat_rx) = oneshot::channel();
        drop(chat_rx);
        let request = crate::api::types::ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![crate::api::types::ChatMessage {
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
        };
        cmd_tx
            .send(WorkerCommand::Chat {
                request,
                ack: chat_tx, guard: None
            })
            .await
            .unwrap();

        let (sd_tx, sd_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Shutdown { ack: sd_tx })
            .await
            .unwrap();
        sd_rx.await.unwrap();
        handle.join().unwrap();

        assert_eq!(sampled_counter.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn worker_chat_stream_skips_generation_when_chunks_closed() {
        let adapter = ScriptedAdapter::new(vec![
            ScriptStep::Token("unused".into()),
            ScriptStep::Eog,
        ]);
        let sampled_counter = adapter.sampled.clone();
        let (cmd_tx, _poisoned, handle) = spawn_worker(adapter);

        let (load_tx, load_rx) = oneshot::channel();
        cmd_tx.send(load_cmd(load_tx)).await.unwrap();
        load_rx.await.unwrap().unwrap();

        let (chunk_tx, chunk_rx) = tokio::sync::mpsc::channel(4);
        drop(chunk_rx);
        let (done_tx, done_rx) = oneshot::channel();
        let request = crate::api::types::ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![crate::api::types::ChatMessage {
                role: "user".into(),
                content: "hi".into(),
                ..Default::default()
            }],
            stream: true,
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
        };
        cmd_tx
            .send(WorkerCommand::ChatStream {
                request,
                chunks: chunk_tx,
                done: done_tx, guard: None
            })
            .await
            .unwrap();

        assert!(done_rx.await.unwrap().is_ok());

        let (sd_tx, sd_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Shutdown { ack: sd_tx })
            .await
            .unwrap();
        sd_rx.await.unwrap();
        handle.join().unwrap();

        assert_eq!(sampled_counter.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn worker_parallel_slots_falls_back_to_fifo_when_unsupported() {
        let adapter = ScriptedAdapter::new(vec![
            ScriptStep::Token("Hello".into()),
            ScriptStep::Token(" batched".into()),
            ScriptStep::Eog,
        ]);
        let (cmd_tx, cmd_rx) = mpsc::channel(32);
        let poisoned = Arc::new(AtomicBool::new(false));
        let poisoned_clone = poisoned.clone();
        let mut config = test_config();
        config.parallel_slots = Some(4);
        let handle = std::thread::spawn(move || {
            run(config, cmd_rx, poisoned_clone, adapter);
        });

        let (load_tx, load_rx) = oneshot::channel();
        cmd_tx.send(load_cmd(load_tx)).await.unwrap();
        load_rx.await.unwrap().unwrap();

        let (chat_tx, chat_rx) = oneshot::channel();
        let request = crate::api::types::ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![crate::api::types::ChatMessage {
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
        };
        cmd_tx
            .send(WorkerCommand::Chat {
                request,
                ack: chat_tx, guard: None
            })
            .await
            .unwrap();

        let resp = chat_rx.await.unwrap().unwrap();
        assert_eq!(resp.choices[0].message.content, "Hello batched");
        assert!(!poisoned.load(Ordering::SeqCst));

        let (sd_tx, sd_rx) = oneshot::channel();
        cmd_tx
            .send(WorkerCommand::Shutdown { ack: sd_tx })
            .await
            .unwrap();
        sd_rx.await.unwrap();
        handle.join().unwrap();
    }
}
