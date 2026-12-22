use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Mutex;

use tracing::{debug, info, warn};

use llama_cpp_2::LlamaStateSeqFlags;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
use llama_cpp_2::llama_backend::LlamaBackend as LlamaCppBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::openai::OpenAIChatTemplateParams;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

use crate::api::types::{ChatCompletionRequest, ChatMessage, ResponseFormat};
use crate::config::{KvCacheQuant, ModelConfig};
use crate::error::EngineError;

const DEFAULT_BATCH_SIZE: usize = 2048;
const DEFAULT_UBATCH_SIZE: u32 = 512;
const DEFAULT_PREFIX_CACHE_SLOTS: usize = 4;
/// Minimum active sequence length worth snapshotting into the in-RAM LRU cache.
const MIN_SNAPSHOT_TOKENS: usize = 32;
/// Safety cap on a single KV snapshot buffer (256 MiB) to avoid unbounded RAM use.
const MAX_SNAPSHOT_BYTES: usize = 256 * 1024 * 1024;
/// Initial buffer size passed to `token_to_piece_bytes` (avoids retries for 9..=32B tokens).
const PIECE_BYTES_INIT: usize = 32;

pub(super) fn kv_cache_quant_to_llama(q: KvCacheQuant) -> KvCacheType {
    match q {
        KvCacheQuant::F16 => KvCacheType::F16,
        KvCacheQuant::Bf16 => KvCacheType::BF16,
        KvCacheQuant::Q8_0 => KvCacheType::Q8_0,
        KvCacheQuant::Q5_1 => KvCacheType::Q5_1,
        KvCacheQuant::Q5_0 => KvCacheType::Q5_0,
        KvCacheQuant::Q4_1 => KvCacheType::Q4_1,
        KvCacheQuant::Q4_0 => KvCacheType::Q4_0,
    }
}

/// Cached in-RAM KV snapshot for a single token sequence.
pub(super) struct PrefixSnapshot {
    pub(super) tokens: Vec<LlamaToken>,
    pub(super) data: Vec<u8>,
}

/// Bounded LRU of in-RAM KV sequence snapshots so alternating multi-turn or
/// shared-system-prompt clients don't constantly evict each other from `seq 0`.
/// Front = least-recently-used, back = most-recently-used.
pub(super) struct PrefixCache {
    max_slots: usize,
    entries: VecDeque<PrefixSnapshot>,
}

impl PrefixCache {
    pub(super) fn new(max_slots: usize) -> Self {
        Self {
            max_slots,
            entries: VecDeque::with_capacity(max_slots),
        }
    }

    pub(super) fn max_slots(&self) -> usize {
        self.max_slots
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Find the snapshot index with the longest reusable prefix strictly greater
    /// than `min_prefix_exclusive`.
    pub(super) fn find_best_match(
        &self,
        prompt: &[LlamaToken],
        min_prefix_exclusive: usize,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let prefix = reusable_prefix_len(&entry.tokens, prompt);
            if prefix > min_prefix_exclusive && best.is_none_or(|(_, b)| prefix > b) {
                best = Some((idx, prefix));
            }
        }
        best
    }

    pub(super) fn take(&mut self, idx: usize) -> Option<PrefixSnapshot> {
        self.entries.remove(idx)
    }

    /// Insert (or replace if an existing entry has the exact same tokens or is a
    /// strict prefix of the new snapshot). Returns `true` if an older LRU entry
    /// was evicted to stay within `max_slots`.
    pub(super) fn insert(&mut self, snapshot: PrefixSnapshot) -> bool {
        if self.max_slots == 0 || snapshot.tokens.len() < MIN_SNAPSHOT_TOKENS {
            return false;
        }
        // Drop any existing entry identical to or strictly shorter than a shared prefix
        // that this snapshot supersedes cleanly.
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.tokens == snapshot.tokens)
        {
            self.entries.remove(pos);
        }
        let mut evicted = false;
        if self.entries.len() >= self.max_slots {
            self.entries.pop_front();
            evicted = true;
        }
        self.entries.push_back(snapshot);
        evicted
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Remembers which chat-template rendering path succeeded so subsequent requests
/// never retry a failing legacy API, log warnings, or re-probe fallbacks.
pub(super) enum TemplateMode {
    Unknown(LlamaChatTemplate),
    Legacy(LlamaChatTemplate),
    OaiCompat(LlamaChatTemplate),
    GemmaFallback,
    ChatMl,
}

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
#[cfg(test)]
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

/// Format chat messages into a prompt using the cached `TemplateMode`.
/// On the first request (`Unknown`), probes legacy → OAI-compat Jinja → Gemma
/// turn fallback and updates `mode` so future calls go straight to the winner.
pub(super) fn format_prompt(
    model: &LlamaModel,
    mode: &mut TemplateMode,
    messages: &[ChatMessage],
) -> Result<String, EngineError> {
    match mode {
        TemplateMode::Legacy(template) => apply_model_template(model, template, messages),
        TemplateMode::OaiCompat(template) => apply_oaicompat_template(model, template, messages),
        TemplateMode::GemmaFallback => Ok(format_gemma_turn_fallback(messages)),
        TemplateMode::ChatMl => Ok(format_chatml_fallback(messages)),
        TemplateMode::Unknown(_) => {
            let prev = std::mem::replace(mode, TemplateMode::ChatMl);
            let TemplateMode::Unknown(template) = prev else {
                unreachable!()
            };
            match apply_model_template(model, &template, messages) {
                Ok(s) => {
                    *mode = TemplateMode::Legacy(template);
                    Ok(s)
                }
                Err(e) => {
                    warn!(error = %e, "legacy chat template failed, switching to Jinja OAI-compat path");
                    match apply_oaicompat_template(model, &template, messages) {
                        Ok(s) => {
                            *mode = TemplateMode::OaiCompat(template);
                            Ok(s)
                        }
                        Err(e2) => {
                            warn!(error = %e2, "OAI-compat chat template failed, switching to Gemma-style fallback");
                            *mode = TemplateMode::GemmaFallback;
                            Ok(format_gemma_turn_fallback(messages))
                        }
                    }
                }
            }
        }
    }
}

fn apply_model_template(
    model: &LlamaModel,
    template: &LlamaChatTemplate,
    messages: &[ChatMessage],
) -> Result<String, EngineError> {
    let mut chat_messages = Vec::with_capacity(messages.len());
    for m in messages {
        chat_messages.push(
            LlamaChatMessage::new(m.role.clone(), m.content.clone())
                .map_err(|e| EngineError::InferenceFailed(format!("chat message error: {e}")))?,
        );
    }

    model
        .apply_chat_template(template, &chat_messages, true)
        .map_err(|e| EngineError::InferenceFailed(format!("failed to apply chat template: {e}")))
}

fn apply_oaicompat_template(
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
    model
        .apply_chat_template_oaicompat(template, &params)
        .map(|r| r.prompt)
        .map_err(|e| EngineError::InferenceFailed(format!("OAI-compat chat template failed: {e}")))
}

fn format_gemma_turn_fallback(messages: &[ChatMessage]) -> String {
    let est: usize = messages.iter().map(|m| m.content.len() + 36).sum::<usize>() + 24;
    let mut prompt = String::with_capacity(est);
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
    let est: usize = messages
        .iter()
        .map(|m| m.role.len() + m.content.len() + 28)
        .sum::<usize>()
        + 24;
    let mut prompt = String::with_capacity(est);
    for msg in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(&msg.role);
        prompt.push('\n');
        prompt.push_str(&msg.content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

pub(super) fn resolve_grammar_gbnf(
    response_format: Option<&ResponseFormat>,
) -> Result<Option<String>, EngineError> {
    match response_format {
        None | Some(ResponseFormat::Text) => Ok(None),
        Some(ResponseFormat::JsonObject) => {
            let gbnf = llama_cpp_2::json_schema_to_grammar(r#"{"type":"object"}"#).map_err(|e| {
                EngineError::InferenceFailed(format!("failed to compile json_object grammar: {e}"))
            })?;
            Ok(Some(gbnf))
        }
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            let schema_json = serde_json::to_string(&json_schema.schema).map_err(|e| {
                EngineError::InferenceFailed(format!("failed to serialize json_schema: {e}"))
            })?;
            let gbnf = llama_cpp_2::json_schema_to_grammar(&schema_json).map_err(|e| {
                EngineError::InferenceFailed(format!(
                    "failed to compile json_schema '{}' grammar: {e}",
                    json_schema.name
                ))
            })?;
            Ok(Some(gbnf))
        }
    }
}

pub(super) fn build_sampler(
    model: &LlamaModel,
    request: &ChatCompletionRequest,
    config_seed: Option<u32>,
) -> Result<LlamaSampler, EngineError> {
    let mut samplers: Vec<LlamaSampler> = Vec::with_capacity(6);

    if let Some(gbnf) = resolve_grammar_gbnf(request.response_format.as_ref())? {
        let grammar_sampler = LlamaSampler::grammar(model, &gbnf, "root").map_err(|e| {
            EngineError::InferenceFailed(format!("failed to initialize grammar sampler: {e}"))
        })?;
        samplers.push(grammar_sampler);
    }

    if let Some(penalty) = request.repeat_penalty
        && (penalty - 1.0).abs() > f32::EPSILON
    {
        samplers.push(LlamaSampler::penalties(64, penalty, 0.0, 0.0));
    }

    if request.temperature <= 0.0 {
        if samplers.is_empty() {
            return Ok(LlamaSampler::greedy());
        }
        samplers.push(LlamaSampler::greedy());
        return Ok(LlamaSampler::chain(samplers, true));
    }

    if let Some(top_k) = request.top_k
        && top_k > 0
    {
        samplers.push(LlamaSampler::top_k(top_k));
    }

    samplers.push(LlamaSampler::top_p(request.top_p, 1));

    if let Some(min_p) = request.min_p
        && min_p > 0.0
    {
        samplers.push(LlamaSampler::min_p(min_p, 1));
    }

    let seed = request.seed.or(config_seed).unwrap_or(0);
    samplers.push(LlamaSampler::temp(request.temperature));
    samplers.push(LlamaSampler::dist(seed));

    Ok(LlamaSampler::chain(samplers, true))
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
    /// In-RAM LRU of evicted sequence snapshots to preserve shared prefixes
    /// across interleaved requests.
    prefix_cache: PrefixCache,
    /// Cached chat-template rendering mode (avoids re-probing/warning per request).
    template_mode: TemplateMode,
    /// Reusable batch buffer bounded to `batch_capacity`.
    batch: LlamaBatch<'static>,
    batch_capacity: usize,
    /// Reusable UTF-8 piece decode buffer.
    piece_buf: String,
    model: Box<LlamaModel>,
}

impl LlamaState {
    fn reset_kv_cache(&mut self) {
        self.ctx.clear_kv_cache();
        self.cached_tokens.clear();
    }

    fn snapshot_active_seq(&self) -> Option<PrefixSnapshot> {
        if self.prefix_cache.max_slots() == 0 || self.cached_tokens.len() < MIN_SNAPSHOT_TOKENS {
            return None;
        }
        let flags = LlamaStateSeqFlags::empty();
        let size = self.ctx.state_seq_get_size_ext(0, flags);
        if size == 0 || size > MAX_SNAPSHOT_BYTES {
            return None;
        }
        let mut data = vec![0u8; size];
        // SAFETY: `data` has exact capacity `size` returned by `state_seq_get_size_ext`
        // with no intervening KV mutations on `self.ctx`.
        let written = unsafe { self.ctx.state_seq_get_data_ext(data.as_mut_ptr(), 0, flags) };
        if written == 0 || written > size {
            return None;
        }
        data.truncate(written);
        Some(PrefixSnapshot {
            tokens: self.cached_tokens.clone(),
            data,
        })
    }

    fn restore_snapshot(&mut self, snap: PrefixSnapshot) -> bool {
        let flags = LlamaStateSeqFlags::empty();
        self.ctx.clear_kv_cache();
        // SAFETY: `snap.data` was produced by `state_seq_get_data_ext` for this
        // same model and context configuration.
        let ok = unsafe { self.ctx.state_seq_set_data_ext(&snap.data, 0, flags) };
        if ok {
            self.cached_tokens = snap.tokens;
            true
        } else {
            self.reset_kv_cache();
            false
        }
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
        if let Some(use_mmap) = config.use_mmap {
            params = params.with_use_mmap(use_mmap);
        }
        if let Some(use_mlock) = config.use_mlock {
            params = params.with_use_mlock(use_mlock);
        }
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
        let n_ubatch = config
            .ubatch_size
            .map_or(DEFAULT_UBATCH_SIZE, |u| u.max(1))
            .min(n_batch);
        let (n_threads, n_threads_batch) = default_thread_counts(config.threads);
        let prefix_cache_slots = config
            .prefix_cache_slots
            .unwrap_or(DEFAULT_PREFIX_CACHE_SLOTS);

        let mut ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(config.context_size))
            .with_n_batch(n_batch)
            .with_n_ubatch(n_ubatch)
            .with_n_threads(n_threads)
            .with_n_threads_batch(n_threads_batch)
            .with_no_perf(true);
        if let Some(qk) = config.kv_cache_type_k {
            ctx_params = ctx_params.with_type_k(kv_cache_quant_to_llama(qk));
        }
        if let Some(qv) = config.kv_cache_type_v {
            ctx_params = ctx_params.with_type_v(kv_cache_quant_to_llama(qv));
        }

        // SAFETY: `model` is heap-allocated in a `Box` whose address never moves
        // for the lifetime of `LlamaState`. `LlamaState` never replaces or takes
        // `&mut` to `model`, and `ctx` is declared strictly before `model` so
        // Rust drops `ctx` before `model` (including on unload and unwind).
        let model_ref: &'static LlamaModel = unsafe { &*(&*model as *const LlamaModel) };
        let ctx = model_ref
            .new_context(backend, ctx_params)
            .map_err(|e| EngineError::ModelLoadFailed(format!("context creation failed: {e}")))?;

        let template_mode = match model.chat_template(None) {
            Ok(t) => TemplateMode::Unknown(t),
            Err(_) => TemplateMode::ChatMl,
        };
        let has_chat_template = !matches!(template_mode, TemplateMode::ChatMl);
        let batch = LlamaBatch::new(batch_capacity, 1);

        info!(
            model_id = %config.id,
            context_size = config.context_size,
            gpu_layers = config.gpu_layers,
            n_batch,
            n_ubatch,
            n_threads,
            n_threads_batch,
            kv_cache_type_k = ?config.kv_cache_type_k,
            kv_cache_type_v = ?config.kv_cache_type_v,
            prefix_cache_slots,
            has_chat_template,
            "model loaded successfully"
        );

        self.state = Some(LlamaState {
            ctx,
            cached_tokens: Vec::new(),
            prefix_cache: PrefixCache::new(prefix_cache_slots),
            template_mode,
            batch,
            batch_capacity,
            piece_buf: String::with_capacity(PIECE_BYTES_INIT),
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

        let prompt = format_prompt(&state.model, &mut state.template_mode, &request.messages)?;
        let tokens = state
            .model
            .str_to_token(&prompt, AddBos::Never)
            .map_err(|e| EngineError::InferenceFailed(format!("tokenization failed: {e}")))?;

        if tokens.is_empty() {
            return Err(EngineError::InferenceFailed(
                "prompt tokenized to empty sequence".into(),
            ));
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

        // 1. Check active seq 0 prefix match AND any saved LRU snapshots.
        let active_prefix = reusable_prefix_len(&state.cached_tokens, &tokens);
        let mut prefix_len = active_prefix;
        let mut evicted = false;
        let mut restored_from_lru = false;

        if let Some((slot_idx, snap_prefix)) =
            state.prefix_cache.find_best_match(&tokens, active_prefix)
            && let Some(best_snap) = state.prefix_cache.take(slot_idx)
        {
            // Save the outgoing active sequence before overwriting seq 0.
            if let Some(outgoing) = state.snapshot_active_seq() {
                evicted |= state.prefix_cache.insert(outgoing);
            }
            if state.restore_snapshot(best_snap) {
                prefix_len = snap_prefix;
                restored_from_lru = true;
            } else {
                prefix_len = 0;
            }
        } else if active_prefix < state.cached_tokens.len()
            && state.cached_tokens.len().saturating_sub(active_prefix) >= 16
        {
            // Snapshot the outgoing active prefix before truncating/clearing it
            // so a subsequent interleaved request can restore it cheaply.
            if let Some(outgoing) = state.snapshot_active_seq() {
                evicted |= state.prefix_cache.insert(outgoing);
            }
        }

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

        let prefill_tokens = prompt_len - prefix_len;
        crate::metrics::record_kv_cache_lookup(&config.id, prefix_len, prefill_tokens, evicted);
        debug!(
            model_id = %config.id,
            prompt_tokens = prompt_len,
            cache_hit_tokens = prefix_len,
            prefill_tokens,
            restored_from_lru,
            "prompt KV cache lookup"
        );

        let suffix = &tokens[prefix_len..];
        let step = state.batch_capacity.max(1);
        for start in (0..suffix.len()).step_by(step) {
            let end = (start + step).min(suffix.len());
            let chunk = &suffix[start..end];
            let is_last_chunk = end == suffix.len();
            let last_tok_idx = chunk.len() - 1;

            state.batch.clear();
            for (i, &tok) in chunk.iter().enumerate() {
                let want_logits = is_last_chunk && i == last_tok_idx;
                if let Err(e) = state
                    .batch
                    .add(tok, (prefix_len + start + i) as i32, &[0], want_logits)
                {
                    state.reset_kv_cache();
                    state.prefix_cache.clear();
                    return Err(EngineError::InferenceFailed(format!(
                        "failed to add prompt token to batch: {e}"
                    )));
                }
            }

            if let Err(e) = state.ctx.decode(&mut state.batch) {
                state.reset_kv_cache();
                state.prefix_cache.clear();
                return Err(EngineError::InferenceFailed(format!(
                    "prompt decode failed: {e}"
                )));
            }
        }

        let max_tokens = request.max_tokens as usize;
        // Pre-reserve cached_tokens for both the newly prefilled suffix and expected decode steps.
        state
            .cached_tokens
            .reserve(suffix.len() + max_tokens.min(context_size.saturating_sub(prompt_len)));
        // Sync cached token history with the exact tokens now resident in seq 0.
        state.cached_tokens.extend_from_slice(suffix);

        let mut sampler = build_sampler(&state.model, request, config.seed)?;

        let mut generated_text = String::new();
        let mut completion_tokens: u32 = 0;
        let mut finish_reason = FinishReason::Length;
        let mut canceled = false;
        let mut decoder = encoding_rs::UTF_8.new_decoder();

        for iter in 0..max_tokens {
            // Note: `LlamaSampler::sample` already calls `llama_sampler_accept` internally;
            // calling `sampler.accept(token)` again would double-advance stateful samplers
            // (grammar / penalties).
            let token = sampler.sample(&state.ctx, -1);

            if state.model.is_eog_token(token) {
                finish_reason = FinishReason::Stop;
                break;
            }

            match state
                .model
                .token_to_piece_bytes(token, PIECE_BYTES_INIT, false, None)
            {
                Ok(bytes) => {
                    state.piece_buf.clear();
                    state.piece_buf.reserve(bytes.len());
                    let (_res, _read, _had_errors) =
                        decoder.decode_to_string(&bytes, &mut state.piece_buf, false);
                    let piece = state.piece_buf.as_str();
                    generated_text.push_str(piece);

                    if !request.stop.is_empty()
                        && let Some(stop_seq) =
                            check_stop_sequences(&generated_text, &request.stop)
                    {
                        generated_text.truncate(generated_text.len() - stop_seq.len());
                        finish_reason = FinishReason::Stop;
                        completion_tokens += 1;
                        break;
                    }

                    completion_tokens += 1;

                    if matches!(
                        on_event(GenerationEvent::Token { text: piece }),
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

            // Skip a wasted forward pass on the very last token of a max_tokens-capped run.
            if iter + 1 >= max_tokens {
                break;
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
            response_format: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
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

    fn snap(start: i32, len: usize) -> PrefixSnapshot {
        PrefixSnapshot {
            tokens: (start..start + len as i32).map(LlamaToken).collect(),
            data: vec![0u8; 4],
        }
    }

    #[test]
    fn prefix_cache_respects_min_tokens_and_max_slots() {
        let mut cache = PrefixCache::new(2);
        // Below MIN_SNAPSHOT_TOKENS (32) -> ignored.
        assert!(!cache.insert(snap(0, 10)));
        assert_eq!(cache.len(), 0);

        assert!(!cache.insert(snap(0, 40)));
        assert!(!cache.insert(snap(100, 40)));
        assert_eq!(cache.len(), 2);

        // Third insert evicts LRU (start=0).
        assert!(cache.insert(snap(200, 40)));
        assert_eq!(cache.len(), 2);
        assert!(cache.find_best_match(&(0..40).map(LlamaToken).collect::<Vec<_>>(), 0).is_none());
        assert!(cache.find_best_match(&(100..140).map(LlamaToken).collect::<Vec<_>>(), 0).is_some());
    }

    #[test]
    fn prefix_cache_picks_longest_matching_snapshot() {
        let mut cache = PrefixCache::new(4);
        cache.insert(snap(0, 40)); // matches 0..40
        cache.insert(snap(0, 64)); // matches 0..64

        let query: Vec<LlamaToken> = (0..70).map(LlamaToken).collect();
        let (idx, matched) = cache.find_best_match(&query, 10).unwrap();
        assert_eq!(matched, 64);
        assert_eq!(cache.take(idx).unwrap().tokens.len(), 64);
    }

    #[test]
    fn prefix_cache_disabled_when_zero_slots() {
        let mut cache = PrefixCache::new(0);
        assert!(!cache.insert(snap(0, 64)));
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn kv_cache_quant_maps_all_variants() {
        assert_eq!(kv_cache_quant_to_llama(KvCacheQuant::F16), KvCacheType::F16);
        assert_eq!(kv_cache_quant_to_llama(KvCacheQuant::Bf16), KvCacheType::BF16);
        assert_eq!(kv_cache_quant_to_llama(KvCacheQuant::Q8_0), KvCacheType::Q8_0);
        assert_eq!(kv_cache_quant_to_llama(KvCacheQuant::Q5_1), KvCacheType::Q5_1);
        assert_eq!(kv_cache_quant_to_llama(KvCacheQuant::Q5_0), KvCacheType::Q5_0);
        assert_eq!(kv_cache_quant_to_llama(KvCacheQuant::Q4_1), KvCacheType::Q4_1);
        assert_eq!(kv_cache_quant_to_llama(KvCacheQuant::Q4_0), KvCacheType::Q4_0);
    }

    #[test]
    fn resolve_grammar_handles_text_json_object_and_schema() {
        use crate::api::types::JsonSchemaSpec;
        assert!(resolve_grammar_gbnf(None).unwrap().is_none());
        assert!(resolve_grammar_gbnf(Some(&ResponseFormat::Text)).unwrap().is_none());

        let obj_gbnf = resolve_grammar_gbnf(Some(&ResponseFormat::JsonObject))
            .unwrap()
            .expect("json_object must emit GBNF");
        assert!(obj_gbnf.contains("root"));

        let schema_spec = JsonSchemaSpec {
            name: "person".into(),
            schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "age": { "type": "integer" }
                },
                "required": ["name", "age"],
                "additionalProperties": false
            }),
            strict: Some(true),
        };
        let schema_gbnf = resolve_grammar_gbnf(Some(&ResponseFormat::JsonSchema {
            json_schema: schema_spec,
        }))
        .unwrap()
        .expect("json_schema must emit GBNF");
        assert!(schema_gbnf.contains("root"));
        assert!(schema_gbnf.contains("name"));
        assert!(schema_gbnf.contains("age"));
    }
}
