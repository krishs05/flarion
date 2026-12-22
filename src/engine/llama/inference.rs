use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Mutex;

use tracing::{debug, info, warn};

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend as LlamaCppBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::openai::OpenAIChatTemplateParams;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

use crate::api::types::{ChatCompletionRequest, ChatMessage};
use crate::config::ModelConfig;
use crate::error::EngineError;

const DEFAULT_BATCH_SIZE: usize = 2048;
const DEFAULT_UBATCH_SIZE: u32 = 512;

/// Compute `(n_threads, n_threads_batch)`. When explicitly configured, use the
/// configured value for both. Otherwise cap single-token decode threads at 8 to
/// avoid barrier contention on high-core machines while letting batch prefill
/// use all available cores.
pub(super) fn default_thread_counts(configured: Option<u32>) -> (i32, i32) {
    if let Some(t) = configured {
        let n = t.max(1) as i32;
        return (n, n);
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let decode_threads = avail.clamp(1, 8) as i32;
    let batch_threads = avail.max(1) as i32;
    (decode_threads, batch_threads)
}

/// Length of the longest common prefix between two token slices.
pub(super) fn longest_common_prefix(cached: &[LlamaToken], prompt: &[LlamaToken]) -> usize {
    cached
        .iter()
        .zip(prompt.iter())
        .take_while(|(a, b)| a == b)
        .count()
}

/// Number of leading prompt tokens that can be reused from the KV cache.
/// Always leaves at least 1 token to decode so logits are freshly populated.
pub(super) fn reusable_prefix_len(cached: &[LlamaToken], prompt: &[LlamaToken]) -> usize {
    if prompt.is_empty() {
        return 0;
    }
    longest_common_prefix(cached, prompt).min(prompt.len() - 1)
}

/// Compute `(start, end)` chunk ranges covering `len` tokens with max chunk size `chunk_size`.
pub(super) fn chunk_ranges(len: usize, chunk_size: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let step = chunk_size.max(1);
    let mut ranges = Vec::with_capacity(len.div_ceil(step));
    let mut start = 0;
    while start < len {
        let end = (start + step).min(len);
        ranges.push((start, end));
        start = end;
    }
    ranges
}

/// Format chat messages into a prompt using the cached chat template when
/// available, falling back through OAI-compat Jinja and a hand-rolled ChatML
/// template for models whose embedded template the legacy engine can't handle.
pub(super) fn format_prompt(
    model: &LlamaModel,
    cached_template: Option<&LlamaChatTemplate>,
    messages: &[ChatMessage],
) -> Result<String, EngineError> {
    if let Some(template) = cached_template {
        match apply_model_template(model, template, messages) {
            Ok(s) => Ok(s),
            Err(e) => {
                warn!(error = %e, "legacy chat template failed, trying Jinja OAI-compat path");
                try_oaicompat_or_fallback(model, template, messages)
            }
        }
    } else {
        debug!("model has no chat template, using ChatML fallback");
        Ok(format_chatml_fallback(messages))
    }
}

fn apply_model_template(
    model: &LlamaModel,
    template: &LlamaChatTemplate,
    messages: &[ChatMessage],
) -> Result<String, EngineError> {
    let chat_messages: Vec<LlamaChatMessage> = messages
        .iter()
        .map(|m| {
            LlamaChatMessage::new(m.role.clone(), m.content.clone())
                .map_err(|e| EngineError::InferenceFailed(format!("chat message error: {e}")))
        })
        .collect::<Result<Vec<_>, _>>()?;

    model
        .apply_chat_template(template, &chat_messages, true)
        .map_err(|e| EngineError::InferenceFailed(format!("failed to apply chat template: {e}")))
}

fn try_oaicompat_or_fallback(
    model: &LlamaModel,
    template: &LlamaChatTemplate,
    messages: &[ChatMessage],
) -> Result<String, EngineError> {
    let messages_json = serde_json::to_string(messages).map_err(|e| {
        EngineError::InferenceFailed(format!("serialize messages for chat template: {e}"))
    })?;
    let params = OpenAIChatTemplateParams {
        messages_json: &messages_json,
        tools_json: None,
        tool_choice: None,
        json_schema: None,
        grammar: None,
        reasoning_format: None,
        chat_template_kwargs: None,
        add_generation_prompt: true,
        use_jinja: true,
        parallel_tool_calls: false,
        enable_thinking: false,
        add_bos: false,
        add_eos: false,
        parse_tool_calls: false,
    };
    match model.apply_chat_template_oaicompat(template, &params) {
        Ok(result) => Ok(result.prompt),
        Err(e) => {
            warn!(error = %e, "OAI-compat chat template failed, using Gemma-style turn fallback");
            Ok(format_gemma_turn_fallback(messages))
        }
    }
}

fn format_gemma_turn_fallback(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let role = match msg.role.as_str() {
            "user" => "user",
            "assistant" => "model",
            "system" => "user",
            _ => "user",
        };
        prompt.push_str("<start_of_turn>");
        prompt.push_str(role);
        prompt.push('\n');
        prompt.push_str(&msg.content);
        prompt.push_str("<end_of_turn>\n");
    }
    prompt.push_str("<start_of_turn>model\n");
    prompt
}

fn format_chatml_fallback(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            msg.role, msg.content
        ));
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

pub(super) fn build_sampler(
    request: &ChatCompletionRequest,
    config_seed: Option<u32>,
) -> LlamaSampler {
    if request.temperature <= 0.0 {
        return LlamaSampler::greedy();
    }

    let seed = request.seed.or(config_seed).unwrap_or(0);

    LlamaSampler::chain(
        [
            LlamaSampler::top_p(request.top_p, 1),
            LlamaSampler::temp(request.temperature),
            LlamaSampler::dist(seed),
        ],
        true,
    )
}

pub(super) fn completion_id() -> String {
    format!("chatcmpl-{}", uuid::Uuid::new_v4())
}

pub(super) fn unix_timestamp() -> i64 {
    chrono::Utc::now().timestamp()
}

/// Return the first stop sequence from `stop_sequences` that `text` ends with.
pub(super) fn check_stop_sequences<'a>(
    text: &str,
    stop_sequences: &'a [String],
) -> Option<&'a str> {
    for stop in stop_sequences {
        if text.ends_with(stop.as_str()) {
            return Some(stop.as_str());
        }
    }
    None
}

/// Event emitted by `ModelAdapter::generate` to its callback.
pub(super) enum GenerationEvent<'a> {
    Token { text: &'a str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

pub(super) struct GenerationResult {
    pub(super) text: String,
    pub(super) prompt_tokens: u32,
    pub(super) completion_tokens: u32,
    pub(super) finish_reason: FinishReason,
    /// Set when the callback returned `ControlFlow::Break` before EOS/length.
    pub(super) canceled: bool,
}

/// Abstraction over the llama-cpp-2 calls the worker makes; swapped for
/// `ScriptedAdapter` in tests. Implementations live exclusively on the worker
/// OS thread and do not need to be `Send`.
pub(super) trait ModelAdapter: 'static {
    fn load(
        &mut self,
        config: &ModelConfig,
        main_gpu: u32,
        devices: &[usize],
        split_mode: llama_cpp_2::model::params::LlamaSplitMode,
    ) -> Result<(), EngineError>;

    /// Generate tokens, invoking `on_event` for each sampled token. If the
    /// callback returns `ControlFlow::Break`, the run ends early with
    /// `GenerationResult::canceled = true` and partial `text` /
    /// `completion_tokens` reflecting what was produced so far.
    fn generate(
        &mut self,
        request: &ChatCompletionRequest,
        config: &ModelConfig,
        on_event: &mut dyn FnMut(GenerationEvent<'_>) -> ControlFlow<()>,
    ) -> Result<GenerationResult, EngineError>;
}

/// llama.cpp allows only one `llama_backend_init` per process; each worker
/// thread used to call `LlamaCppBackend::init()`, which failed for the second
/// local model (`BackendAlreadyInitialized`).
static LLAMA_CPP_BACKEND: Mutex<Option<&'static LlamaCppBackend>> = Mutex::new(None);

fn llama_cpp_backend() -> Result<&'static LlamaCppBackend, EngineError> {
    let mut guard = LLAMA_CPP_BACKEND.lock().unwrap();
    if let Some(b) = *guard {
        return Ok(b);
    }
    let b = LlamaCppBackend::init().map_err(|e| {
        EngineError::ModelLoadFailed(format!("failed to init llama backend: {e}"))
    })?;
    let leaked: &'static LlamaCppBackend = Box::leak(Box::new(b));
    *guard = Some(leaked);
    Ok(leaked)
}

struct LlamaState {
    // Field drop order matters: `ctx` holds a raw pointer into `model`, so
    // `ctx` MUST be declared before `model`. `model` lives in a `Box` so its
    // address remains stable across moves of `LlamaState`.
    ctx: LlamaContext<'static>,
    /// Exact token sequence currently stored in sequence 0 of `ctx`'s KV cache.
    cached_tokens: Vec<LlamaToken>,
    /// Cached chat template (avoids GGUF metadata lookup on every request).
    cached_template: Option<LlamaChatTemplate>,
    /// Reusable batch buffer bounded to `batch_capacity`.
    batch: LlamaBatch<'static>,
    batch_capacity: usize,
    model: Box<LlamaModel>,
}

impl LlamaState {
    fn reset_kv_cache(&mut self) {
        self.ctx.clear_kv_cache();
        self.cached_tokens.clear();
    }
}

#[derive(Default)]
pub(super) struct LlamaAdapter {
    state: Option<LlamaState>,
}

impl ModelAdapter for LlamaAdapter {
    fn load(
        &mut self,
        config: &ModelConfig,
        main_gpu: u32,
        devices: &[usize],
        split_mode: llama_cpp_2::model::params::LlamaSplitMode,
    ) -> Result<(), EngineError> {
        let path: &Path = config.path.as_ref().ok_or_else(|| {
            EngineError::ModelLoadFailed(format!("local backend '{}' has no path", config.id))
        })?;

        info!(
            model_path = %path.display(),
            main_gpu,
            devices = ?devices,
            split_mode = ?split_mode,
            "loading model"
        );

        let backend = llama_cpp_backend()?;

        let mut params = LlamaModelParams::default()
            .with_n_gpu_layers(config.gpu_layers)
            .with_main_gpu(main_gpu as i32)
            .with_split_mode(split_mode);
        if !devices.is_empty() {
            params = params.with_devices(devices).map_err(|e| {
                EngineError::ModelLoadFailed(format!(
                    "failed to set devices {devices:?}: {e}"
                ))
            })?;
        }

        let model = Box::new(
            LlamaModel::load_from_file(backend, path, &params)
                .map_err(|e| EngineError::ModelLoadFailed(format!("failed to load model: {e}")))?,
        );

        let context_size = config.context_size.max(1) as usize;
        let configured_batch = config
            .batch_size
            .map_or(DEFAULT_BATCH_SIZE, |b| b.max(1) as usize);
        let batch_capacity = configured_batch.min(context_size);
        let n_batch = u32::try_from(batch_capacity).map_err(|_| {
            EngineError::ModelLoadFailed("n_batch does not fit in u32".into())
        })?;
        let n_ubatch = n_batch.min(DEFAULT_UBATCH_SIZE);
        let (n_threads, n_threads_batch) = default_thread_counts(config.threads);

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(config.context_size))
            .with_n_batch(n_batch)
            .with_n_ubatch(n_ubatch)
            .with_n_threads(n_threads)
            .with_n_threads_batch(n_threads_batch)
            .with_no_perf(true);

        // SAFETY: `model` is heap-allocated in a `Box` whose address never moves
        // for the lifetime of `LlamaState`. `LlamaState` never replaces or takes
        // `&mut` to `model`, and `ctx` is declared strictly before `model` so
        // Rust drops `ctx` before `model` (including on unload and unwind).
        let model_ref: &'static LlamaModel = unsafe { &*(&*model as *const LlamaModel) };
        let ctx = model_ref
            .new_context(backend, ctx_params)
            .map_err(|e| EngineError::ModelLoadFailed(format!("context creation failed: {e}")))?;

        let cached_template = model.chat_template(None).ok();
        let batch = LlamaBatch::new(batch_capacity, 1);

        info!(
            model_id = %config.id,
            context_size = config.context_size,
            gpu_layers = config.gpu_layers,
            n_batch,
            n_ubatch,
            n_threads,
            n_threads_batch,
            has_chat_template = cached_template.is_some(),
            "model loaded successfully"
        );

        self.state = Some(LlamaState {
            ctx,
            cached_tokens: Vec::new(),
            cached_template,
            batch,
            batch_capacity,
            model,
        });
        Ok(())
    }

    fn generate(
        &mut self,
        request: &ChatCompletionRequest,
        config: &ModelConfig,
        on_event: &mut dyn FnMut(GenerationEvent<'_>) -> ControlFlow<()>,
    ) -> Result<GenerationResult, EngineError> {
        let state = self
            .state
            .as_mut()
            .ok_or_else(|| EngineError::InferenceFailed("model not loaded".into()))?;

        let prompt = format_prompt(
            &state.model,
            state.cached_template.as_ref(),
            &request.messages,
        )?;
        let tokens = state
            .model
            .str_to_token(&prompt, AddBos::Never)
            .map_err(|e| EngineError::InferenceFailed(format!("tokenization failed: {e}")))?;

        if tokens.is_empty() {
            return Err(EngineError::InferenceFailed("prompt tokenized to empty sequence".into()));
        }

        let prompt_len = tokens.len();
        let prompt_token_count = prompt_len as u32;
        let context_size = config.context_size as usize;
        if prompt_len > context_size {
            return Err(EngineError::ContextLengthExceeded {
                requested: prompt_len,
                max: context_size,
            });
        }

        // Reuse the longest matching prefix from the persistent KV cache.
        let mut prefix_len = reusable_prefix_len(&state.cached_tokens, &tokens);
        if prefix_len == 0 {
            if !state.cached_tokens.is_empty() {
                state.reset_kv_cache();
            }
        } else if prefix_len < state.cached_tokens.len() {
            match state
                .ctx
                .clear_kv_cache_seq(Some(0), Some(prefix_len as u32), None)
            {
                Ok(true) => {
                    state.cached_tokens.truncate(prefix_len);
                }
                Ok(false) | Err(_) => {
                    debug!("partial KV cache eviction unsupported; clearing full cache");
                    state.reset_kv_cache();
                    prefix_len = 0;
                }
            }
        }

        debug!(
            model_id = %config.id,
            prompt_tokens = prompt_len,
            cache_hit_tokens = prefix_len,
            prefill_tokens = prompt_len - prefix_len,
            "prompt KV cache lookup"
        );

        let suffix = &tokens[prefix_len..];
        let chunks = chunk_ranges(suffix.len(), state.batch_capacity);
        let last_chunk_idx = chunks.len().saturating_sub(1);
        for (chunk_idx, (start, end)) in chunks.into_iter().enumerate() {
            let chunk = &suffix[start..end];
            let is_last_chunk = chunk_idx == last_chunk_idx;
            let last_tok_idx = chunk.len() - 1;

            state.batch.clear();
            for (i, &tok) in chunk.iter().enumerate() {
                let want_logits = is_last_chunk && i == last_tok_idx;
                if let Err(e) = state
                    .batch
                    .add(tok, (prefix_len + start + i) as i32, &[0], want_logits)
                {
                    state.reset_kv_cache();
                    return Err(EngineError::InferenceFailed(format!(
                        "failed to add prompt token to batch: {e}"
                    )));
                }
            }

            if let Err(e) = state.ctx.decode(&mut state.batch) {
                state.reset_kv_cache();
                return Err(EngineError::InferenceFailed(format!(
                    "prompt decode failed: {e}"
                )));
            }
        }

        // Sync cached token history with the exact tokens now resident in seq 0.
        state.cached_tokens.extend_from_slice(suffix);

        let mut sampler = build_sampler(request, config.seed);

        let max_tokens = request.max_tokens as usize;
        let mut generated_text = String::new();
        let mut completion_tokens: u32 = 0;
        let mut finish_reason = FinishReason::Length;
        let mut canceled = false;
        let mut decoder = encoding_rs::UTF_8.new_decoder();

        for _ in 0..max_tokens {
            let token = sampler.sample(&state.ctx, -1);
            sampler.accept(token);

            if state.model.is_eog_token(token) {
                finish_reason = FinishReason::Stop;
                break;
            }

            match state.model.token_to_piece(token, &mut decoder, false, None) {
                Ok(piece) => {
                    generated_text.push_str(&piece);

                    if let Some(stop_seq) = check_stop_sequences(&generated_text, &request.stop) {
                        generated_text.truncate(generated_text.len() - stop_seq.len());
                        finish_reason = FinishReason::Stop;
                        completion_tokens += 1;
                        break;
                    }

                    completion_tokens += 1;

                    if matches!(
                        on_event(GenerationEvent::Token { text: &piece }),
                        ControlFlow::Break(())
                    ) {
                        canceled = true;
                        break;
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, "failed to decode token, skipping");
                    completion_tokens += 1;
                }
            }

            let pos = state.cached_tokens.len();
            if pos >= context_size {
                finish_reason = FinishReason::Length;
                break;
            }

            state.batch.clear();
            if let Err(e) = state.batch.add(token, pos as i32, &[0], true) {
                state.reset_kv_cache();
                return Err(EngineError::InferenceFailed(format!(
                    "failed to add token to batch: {e}"
                )));
            }

            if let Err(e) = state.ctx.decode(&mut state.batch) {
                state.reset_kv_cache();
                return Err(EngineError::InferenceFailed(format!(
                    "decode step failed: {e}"
                )));
            }
            state.cached_tokens.push(token);
        }

        Ok(GenerationResult {
            text: generated_text,
            prompt_tokens: prompt_token_count,
            completion_tokens,
            finish_reason,
            canceled,
        })
    }
}

#[cfg(test)]
pub(super) mod test_adapter {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Debug)]
    #[allow(dead_code)]
    pub(crate) enum ScriptStep {
        Token(String),
        Eog,
        LoadFails(String),
        PanicOnSample,
        /// Sleep inside `generate` to simulate slow inference.
        SleepMs(u64),
    }

    pub(crate) struct ScriptedAdapter {
        pub(crate) script: Arc<Mutex<Vec<ScriptStep>>>,
        /// Number of token steps consumed, used by tests to assert early cancel.
        pub(crate) sampled: Arc<std::sync::atomic::AtomicUsize>,
        loaded: bool,
    }

    impl ScriptedAdapter {
        pub(crate) fn new(script: Vec<ScriptStep>) -> Self {
            Self {
                script: Arc::new(Mutex::new(script)),
                sampled: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                loaded: false,
            }
        }

        pub(crate) fn sampled_count(&self) -> usize {
            self.sampled.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl ModelAdapter for ScriptedAdapter {
        fn load(
            &mut self,
            _config: &ModelConfig,
            _main_gpu: u32,
            _devices: &[usize],
            _split_mode: llama_cpp_2::model::params::LlamaSplitMode,
        ) -> Result<(), EngineError> {
            let mut script = self.script.lock().unwrap();
            if let Some(ScriptStep::LoadFails(msg)) = script.first().cloned() {
                script.remove(0);
                return Err(EngineError::ModelLoadFailed(msg));
            }
            self.loaded = true;
            Ok(())
        }

        fn generate(
            &mut self,
            _request: &ChatCompletionRequest,
            _config: &ModelConfig,
            on_event: &mut dyn FnMut(GenerationEvent<'_>) -> ControlFlow<()>,
        ) -> Result<GenerationResult, EngineError> {
            if !self.loaded {
                return Err(EngineError::InferenceFailed("not loaded".into()));
            }
            let mut text = String::new();
            let mut completion_tokens = 0u32;
            let mut finish = FinishReason::Length;
            let mut canceled = false;

            loop {
                let step = {
                    let mut script = self.script.lock().unwrap();
                    if script.is_empty() {
                        break;
                    }
                    script.remove(0)
                };
                match step {
                    ScriptStep::Token(t) => {
                        self.sampled
                            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        text.push_str(&t);
                        completion_tokens += 1;
                        if matches!(
                            on_event(GenerationEvent::Token { text: &t }),
                            ControlFlow::Break(())
                        ) {
                            canceled = true;
                            break;
                        }
                    }
                    ScriptStep::Eog => {
                        finish = FinishReason::Stop;
                        break;
                    }
                    ScriptStep::PanicOnSample => {
                        panic!("ScriptedAdapter: PanicOnSample step reached");
                    }
                    ScriptStep::SleepMs(ms) => {
                        std::thread::sleep(std::time::Duration::from_millis(ms));
                    }
                    // LoadFails only applies at load time.
                    ScriptStep::LoadFails(_) => {}
                }
            }

            Ok(GenerationResult {
                text,
                prompt_tokens: 1,
                completion_tokens,
                finish_reason: finish,
                canceled,
            })
        }
    }
}

#[cfg(test)]
mod scripted_adapter_tests {
    use super::test_adapter::{ScriptStep, ScriptedAdapter};
    use super::*;
    use crate::api::types::ChatMessage;
    use crate::config::BackendType;
    use std::ops::ControlFlow;

    fn minimal_req() -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "test".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            stream: false,
            temperature: 0.7,
            top_p: 0.9,
            max_tokens: 16,
            stop: Vec::new(),
            seed: None,
        }
    }

    fn minimal_cfg() -> ModelConfig {
        ModelConfig {
            id: "test".into(),
            backend: BackendType::Local,
            path: Some(std::path::PathBuf::from("/tmp/test.gguf")),
            context_size: 4096,
            gpu_layers: 99,
            threads: None,
            batch_size: None,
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
        }
    }

    #[test]
    fn scripted_load_succeeds_by_default() {
        let mut a = ScriptedAdapter::new(vec![]);
        assert!(a.load(&minimal_cfg(), 0, &[], llama_cpp_2::model::params::LlamaSplitMode::None).is_ok());
    }

    #[test]
    fn scripted_load_fails_when_step_requests() {
        let mut a = ScriptedAdapter::new(vec![ScriptStep::LoadFails("boom".into())]);
        let err = a.load(&minimal_cfg(), 0, &[], llama_cpp_2::model::params::LlamaSplitMode::None).unwrap_err();
        assert!(matches!(err, EngineError::ModelLoadFailed(ref m) if m == "boom"));
    }

    #[test]
    fn scripted_generate_emits_tokens_and_stops() {
        let mut a = ScriptedAdapter::new(vec![
            ScriptStep::Token("hi".into()),
            ScriptStep::Token(" ".into()),
            ScriptStep::Token("world".into()),
            ScriptStep::Eog,
        ]);
        a.load(&minimal_cfg(), 0, &[], llama_cpp_2::model::params::LlamaSplitMode::None).unwrap();
        let mut events = Vec::new();
        let result = a
            .generate(&minimal_req(), &minimal_cfg(), &mut |e| {
                let GenerationEvent::Token { text } = e;
                events.push(text.to_string());
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(events, vec!["hi", " ", "world"]);
        assert_eq!(result.text, "hi world");
        assert_eq!(result.completion_tokens, 3);
        assert_eq!(result.finish_reason, FinishReason::Stop);
        assert!(!result.canceled);
    }

    #[test]
    fn scripted_generate_cancels_on_break() {
        let mut a = ScriptedAdapter::new(vec![
            ScriptStep::Token("a".into()),
            ScriptStep::Token("b".into()),
            ScriptStep::Token("c".into()),
            ScriptStep::Eog,
        ]);
        a.load(&minimal_cfg(), 0, &[], llama_cpp_2::model::params::LlamaSplitMode::None).unwrap();
        let mut count = 0;
        let result = a
            .generate(&minimal_req(), &minimal_cfg(), &mut |_| {
                count += 1;
                if count >= 2 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert!(result.canceled);
        assert_eq!(result.completion_tokens, 2);
        assert_eq!(a.sampled_count(), 2);
    }

    #[test]
    #[should_panic(expected = "PanicOnSample")]
    fn scripted_generate_panics_on_script_step() {
        let mut a = ScriptedAdapter::new(vec![ScriptStep::PanicOnSample]);
        a.load(&minimal_cfg(), 0, &[], llama_cpp_2::model::params::LlamaSplitMode::None).unwrap();
        let _ = a.generate(&minimal_req(), &minimal_cfg(), &mut |_| {
            ControlFlow::Continue(())
        });
    }
}

#[cfg(test)]
mod perf_helper_tests {
    use super::*;

    fn toks(ids: &[i32]) -> Vec<LlamaToken> {
        ids.iter().copied().map(LlamaToken).collect()
    }

    #[test]
    fn default_threads_respects_explicit_value() {
        assert_eq!(default_thread_counts(Some(6)), (6, 6));
        assert_eq!(default_thread_counts(Some(0)), (1, 1));
    }

    #[test]
    fn default_threads_auto_sane_bounds() {
        let (decode, batch) = default_thread_counts(None);
        assert!((1..=8).contains(&decode));
        assert!(batch >= decode);
    }

    #[test]
    fn longest_common_prefix_cases() {
        assert_eq!(longest_common_prefix(&toks(&[]), &toks(&[1, 2])), 0);
        assert_eq!(longest_common_prefix(&toks(&[1, 2, 3]), &toks(&[1, 2, 9])), 2);
        assert_eq!(longest_common_prefix(&toks(&[1, 2, 3]), &toks(&[1, 2, 3])), 3);
        assert_eq!(longest_common_prefix(&toks(&[4, 5]), &toks(&[1, 2, 3])), 0);
    }

    #[test]
    fn reusable_prefix_always_leaves_one_token_to_decode() {
        assert_eq!(reusable_prefix_len(&toks(&[1, 2, 3]), &toks(&[])), 0);
        assert_eq!(reusable_prefix_len(&toks(&[1, 2, 3]), &toks(&[1, 2, 3])), 2);
        assert_eq!(reusable_prefix_len(&toks(&[1, 2, 3]), &toks(&[1, 2, 3, 4])), 3);
        assert_eq!(reusable_prefix_len(&toks(&[1, 2, 3]), &toks(&[1])), 0);
        assert_eq!(reusable_prefix_len(&toks(&[1, 2, 3]), &toks(&[9, 8])), 0);
    }

    #[test]
    fn chunk_ranges_covers_entire_input() {
        assert_eq!(chunk_ranges(0, 4), Vec::<(usize, usize)>::new());
        assert_eq!(chunk_ranges(3, 4), vec![(0, 3)]);
        assert_eq!(chunk_ranges(8, 4), vec![(0, 4), (4, 8)]);
        assert_eq!(chunk_ranges(9, 4), vec![(0, 4), (4, 8), (8, 9)]);
        assert_eq!(chunk_ranges(3, 0), vec![(0, 1), (1, 2), (2, 3)]);
    }
}
