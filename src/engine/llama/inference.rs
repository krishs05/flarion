use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use tokio::sync::mpsc::error::TrySendError;
use tracing::{debug, error, info, warn};

use llama_cpp_2::LlamaStateSeqFlags;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams, RopeScalingType};
use llama_cpp_2::llama_backend::LlamaBackend as LlamaCppBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

use crate::api::types::{
    ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatMessage, ResponseFormat, Usage,
};
use crate::config::{FlashAttnMode, KvCacheQuant, ModelConfig, RopeScalingMode};
use crate::error::EngineError;

use super::protocol::WorkerCommand;
use super::template::PromptFormatter;

const DEFAULT_BATCH_SIZE: usize = 2048;
const DEFAULT_UBATCH_SIZE: u32 = 512;
const DEFAULT_PREFIX_CACHE_SLOTS: usize = 4;
/// Minimum active sequence length worth snapshotting into the in-RAM LRU cache.
const MIN_SNAPSHOT_TOKENS: usize = 32;
/// Safety cap on a single KV snapshot buffer (256 MiB) to avoid unbounded RAM use.
const MAX_SNAPSHOT_BYTES: usize = 256 * 1024 * 1024;
/// Primary n-gram length for lossless prompt-lookup speculative decoding.
const SPEC_NGRAM_PRIMARY: usize = 4;
/// Shorter fallback n-gram length when no primary match exists.
const SPEC_NGRAM_FALLBACK: usize = 3;
/// Draft length a request starts with, and returns to after a poor guess.
const SPEC_START_DRAFT: usize = 6;
/// Default ceiling for the adaptive draft length.
const SPEC_MAX_DRAFT: usize = 32;
/// Stop comparing further back once a match is this long: it is unambiguous.
const SPEC_MATCH_CONTEXT: usize = 32;
/// Shorter draft cap for fallback 3-gram matches to limit wasted verify compute.
const SPEC_FALLBACK_MAX_DRAFT: usize = 3;
/// Bound backward history scan so prompt lookup stays fast on very long contexts.
const NGRAM_SEARCH_WINDOW: usize = 8192;
/// Maximum entries retained in the cross-request rolling `NgramPool`.
const NGRAM_POOL_MAX_ENTRIES: usize = 4096;
/// Maximum continuation length stored per `NgramPool` entry.
const NGRAM_POOL_MAX_CONTINUATION: usize = 16;
/// Trailing prompt tokens recorded into `NgramPool` alongside generated output.
const NGRAM_POOL_PROMPT_TAIL: usize = 512;
/// Max prefill tokens added per slot in a batch when decode slots are also active.
const BATCH_PREFILL_CHUNK_WITH_DECODE: usize = 256;
/// Object tag matching `worker.rs` OpenAI streaming chunks.
const BATCH_CHUNK_OBJECT: &str = "chat.completion.chunk";

pub(super) fn kv_cache_quant_to_llama(q: KvCacheQuant) -> KvCacheType {
    match q {
        KvCacheQuant::F16 => KvCacheType::F16,
        KvCacheQuant::Bf16 => KvCacheType::BF16,
        KvCacheQuant::Q8_0 => KvCacheType::Q8_0,
        KvCacheQuant::Q5_1 => KvCacheType::Q5_1,
        KvCacheQuant::Q5_0 => KvCacheType::Q5_0,
        KvCacheQuant::Q4_1 => KvCacheType::Q4_1,
        KvCacheQuant::Q4_0 => KvCacheType::Q4_0,
        KvCacheQuant::Iq4Nl => KvCacheType::IQ4_NL,
        KvCacheQuant::Q4K => KvCacheType::Q4_K,
        KvCacheQuant::Q5K => KvCacheType::Q5_K,
    }
}

pub(super) fn rope_scaling_to_llama(mode: RopeScalingMode) -> RopeScalingType {
    match mode {
        RopeScalingMode::None => RopeScalingType::None,
        RopeScalingMode::Linear => RopeScalingType::Linear,
        RopeScalingMode::Yarn => RopeScalingType::Yarn,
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

/// Compute the maximum draft token count that fits inside `configured_max_draft`,
/// remaining `max_tokens` (leaving room for the bonus token predicted after the
/// last accepted draft), context window (`pos + draft < context_size`), and
/// `batch_capacity` (`1 + draft`).
pub(super) fn choose_speculative_draft_cap(
    configured_max_draft: usize,
    remaining_tokens: usize,
    pos: usize,
    context_size: usize,
    batch_capacity: usize,
) -> usize {
    configured_max_draft
        .min(remaining_tokens.saturating_sub(1))
        .min(context_size.saturating_sub(pos.saturating_add(1)))
        .min(batch_capacity.saturating_sub(1))
}

/// Adaptive cooldown controller for n-gram speculative decoding.
///
/// Low-hit prose can pay CPU verify overhead on spurious matches. After
/// consecutive zero-accept steps, `SpecBackoff` disables the noisier 3-gram
/// fallback immediately and enters an exponential cooldown (`4 -> 8 -> 16`
/// steps) starting on the second consecutive miss. Any accepted draft token
/// resets both miss count and cooldown immediately.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct SpecBackoff {
    consecutive_misses: u32,
    cooldown_remaining: u32,
}

impl SpecBackoff {
    const MIN_COOLDOWN_STEPS: u32 = 4;
    const MAX_COOLDOWN_STEPS: u32 = 16;

    /// Returns `true` if speculative drafting should be attempted on this step.
    /// When cooling down, decrements the remaining cooldown counter by 1.
    pub(super) fn should_draft(&mut self) -> bool {
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            return false;
        }
        true
    }

    /// Allow the shorter 3-gram fallback only when there are no recent misses.
    pub(super) fn allow_fallback_ngram(&self) -> bool {
        self.consecutive_misses == 0
    }

    /// Record the number of accepted draft tokens from a speculative verify step.
    pub(super) fn record_step(&mut self, accepted: usize) {
        if accepted > 0 {
            self.consecutive_misses = 0;
            self.cooldown_remaining = 0;
            return;
        }
        self.consecutive_misses = self.consecutive_misses.saturating_add(1);
        if self.consecutive_misses >= 2 {
            // 2 misses -> 4 steps, 3 misses -> 8 steps, 4+ misses -> 16 steps (capped).
            let shift = (self.consecutive_misses - 2).min(2);
            self.cooldown_remaining =
                (Self::MIN_COOLDOWN_STEPS << shift).min(Self::MAX_COOLDOWN_STEPS);
        }
    }
}

/// Per-request prompt-lookup speculation.
///
/// Lossless for every sampler, not only greedy: a drafted token is kept only
/// if sampling the model's own logits at that position, with the sampler state
/// of the tokens before it, picks the same token. The sampler advances exactly
/// once per emitted token, as it does without drafts.
pub(super) struct Speculator {
    max_draft: usize,
    cap: usize,
    backoff: SpecBackoff,
    pub(super) draft: Vec<LlamaToken>,
    steps: usize,
    proposed: usize,
    accepted: usize,
}

impl Speculator {
    /// `None` when speculation is disabled for this model.
    pub(super) fn for_model(config: &ModelConfig) -> Option<Self> {
        if !config.speculative_ngram.unwrap_or(true) {
            return None;
        }
        let max_draft = config
            .speculative_draft_max
            .unwrap_or(SPEC_MAX_DRAFT)
            .max(1);
        Some(Self {
            max_draft,
            cap: SPEC_START_DRAFT.min(max_draft),
            backoff: SpecBackoff::default(),
            draft: Vec::with_capacity(max_draft),
            steps: 0,
            proposed: 0,
            accepted: 0,
        })
    }

    /// Fill `draft` with up to `limit` guesses for what follows
    /// `[history..., pending]`.
    pub(super) fn propose(
        &mut self,
        history: &[LlamaToken],
        pending: LlamaToken,
        pool: &NgramPool,
        limit: usize,
    ) {
        self.draft.clear();
        let cap = self.cap.min(limit);
        if cap == 0 || !self.backoff.should_draft() {
            return;
        }
        find_ngram_draft_into(history, pending, SPEC_NGRAM_PRIMARY, cap, &mut self.draft);
        if self.draft.is_empty() {
            pool.lookup_into(history, pending, cap, &mut self.draft);
        }
        if self.draft.is_empty() && self.backoff.allow_fallback_ngram() {
            find_ngram_draft_into(
                history,
                pending,
                SPEC_NGRAM_FALLBACK,
                cap.min(SPEC_FALLBACK_MAX_DRAFT),
                &mut self.draft,
            );
        }
    }

    /// Learn from a verified draft: grow while whole drafts are accepted, fall
    /// back to short ones as soon as a guess runs off course.
    pub(super) fn record(&mut self, accepted: usize) {
        let proposed = self.draft.len();
        if proposed == 0 {
            return;
        }
        self.steps += 1;
        self.proposed += proposed;
        self.accepted += accepted;
        self.backoff.record_step(accepted);
        self.cap = if accepted == proposed {
            (self.cap * 2).min(self.max_draft)
        } else {
            (accepted + 1).clamp(SPEC_START_DRAFT.min(self.max_draft), self.max_draft)
        };
    }

    fn log_summary(&self, model_id: &str, completion_tokens: u32) {
        if self.steps > 0 {
            debug!(
                model_id,
                spec_steps = self.steps,
                spec_proposed = self.proposed,
                spec_accepted = self.accepted,
                completion_tokens,
                "n-gram speculative decoding summary"
            );
        }
    }
}

/// Search `history` for the most recent earlier occurrence of its trailing
/// `n`-token n-gram and return up to `max_draft` tokens that immediately followed it.
#[cfg(test)]
pub(super) fn find_ngram_draft(
    history: &[LlamaToken],
    n: usize,
    max_draft: usize,
) -> Vec<LlamaToken> {
    let mut out = Vec::new();
    if let Some((&tail, prefix)) = history.split_last() {
        find_ngram_draft_into(prefix, tail, n, max_draft, &mut out);
    }
    out
}

/// Zero-allocation variant searching logical sequence `[prefix..., tail]` without
/// copying `prefix`, writing up to `max_draft` proposed tokens into `out`.
pub(super) fn find_ngram_draft_into(
    prefix: &[LlamaToken],
    tail: LlamaToken,
    n: usize,
    max_draft: usize,
    out: &mut Vec<LlamaToken>,
) {
    out.clear();
    if n == 0 || max_draft == 0 {
        return;
    }
    let total_len = prefix.len() + 1;
    if total_len <= n {
        return;
    }
    let tail_prefix_len = n - 1;
    let needle_prefix = &prefix[prefix.len() - tail_prefix_len..];
    // Require `start + n < total_len` (`start + n <= prefix.len()`) so at least
    // one token follows the matched n-gram.
    let max_start_exclusive = total_len - n;
    let min_start = max_start_exclusive.saturating_sub(NGRAM_SEARCH_WINDOW);
    // Of all occurrences, continue the one that shares the longest context with
    // the tail; ties go to the most recent. Repeated snippets (code, tables)
    // otherwise send long drafts down the wrong copy.
    let mut best: Option<(usize, usize)> = None;
    for start in (min_start..max_start_exclusive).rev() {
        if prefix[start + tail_prefix_len] != tail
            || &prefix[start..start + tail_prefix_len] != needle_prefix
        {
            continue;
        }
        let context = prefix[..start]
            .iter()
            .rev()
            .zip(prefix[..prefix.len() - tail_prefix_len].iter().rev())
            .take(SPEC_MATCH_CONTEXT)
            .take_while(|(a, b)| a == b)
            .count();
        if best.is_none_or(|(_, c)| context > c) {
            best = Some((start, context));
            if context == SPEC_MATCH_CONTEXT {
                break;
            }
        }
    }
    if let Some((start, _)) = best {
        let follow_start = start + n;
        let follow_end = (follow_start + max_draft).min(total_len);
        out.extend(
            (follow_start..follow_end).map(|i| prefix.get(i).copied().unwrap_or(tail)),
        );
    }
}

/// Count leading drafted tokens matching the verifier's greedy predictions.
#[cfg(test)]
pub(super) fn count_accepted_draft(draft: &[LlamaToken], verified: &[LlamaToken]) -> usize {
    draft
        .iter()
        .zip(verified.iter())
        .take_while(|(d, v)| d == v)
        .count()
}

/// Bounded FIFO rolling cross-request n-gram pool (similar to llama.cpp `ngram-mod`).
///
/// Maps a 4-token key (`SPEC_NGRAM_PRIMARY`) to up to `NGRAM_POOL_MAX_CONTINUATION`
/// following tokens captured from prior greedy completions and trailing prompt context.
pub(super) struct NgramPool {
    max_entries: usize,
    order: VecDeque<[LlamaToken; SPEC_NGRAM_PRIMARY]>,
    entries: HashMap<[LlamaToken; SPEC_NGRAM_PRIMARY], ([LlamaToken; NGRAM_POOL_MAX_CONTINUATION], u8)>,
}

impl NgramPool {
    pub(super) fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            order: VecDeque::with_capacity(max_entries.min(1024)),
            entries: HashMap::with_capacity(max_entries.min(1024)),
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Record all 4-gram -> continuation slices present in `tokens`.
    pub(super) fn record_tokens(&mut self, tokens: &[LlamaToken]) {
        if self.max_entries == 0 || tokens.len() <= SPEC_NGRAM_PRIMARY {
            return;
        }
        let max_start = tokens.len() - SPEC_NGRAM_PRIMARY;
        for start in 0..max_start {
            let key: [LlamaToken; SPEC_NGRAM_PRIMARY] = [
                tokens[start],
                tokens[start + 1],
                tokens[start + 2],
                tokens[start + 3],
            ];
            let follow_start = start + SPEC_NGRAM_PRIMARY;
            let follow_end = (follow_start + NGRAM_POOL_MAX_CONTINUATION).min(tokens.len());
            let mut val = [LlamaToken(0); NGRAM_POOL_MAX_CONTINUATION];
            let count = follow_end - follow_start;
            val[..count].copy_from_slice(&tokens[follow_start..follow_end]);
            let entry = (val, count as u8);

            if let Some(existing) = self.entries.get_mut(&key) {
                *existing = entry;
            } else {
                if self.order.len() >= self.max_entries
                    && let Some(evicted_key) = self.order.pop_front()
                {
                    self.entries.remove(&evicted_key);
                }
                self.order.push_back(key);
                self.entries.insert(key, entry);
            }
        }
    }

    /// Look up the trailing 4-gram of `[prefix..., tail]` and write up to
    /// `max_draft` continuation tokens into `out`.
    pub(super) fn lookup_into(
        &self,
        prefix: &[LlamaToken],
        tail: LlamaToken,
        max_draft: usize,
        out: &mut Vec<LlamaToken>,
    ) {
        out.clear();
        if self.max_entries == 0 || max_draft == 0 || prefix.len() < SPEC_NGRAM_PRIMARY - 1 {
            return;
        }
        let p = prefix.len();
        let key: [LlamaToken; SPEC_NGRAM_PRIMARY] =
            [prefix[p - 3], prefix[p - 2], prefix[p - 1], tail];
        if let Some((vals, count)) = self.entries.get(&key) {
            let take = (*count as usize).min(max_draft);
            out.extend_from_slice(&vals[..take]);
        }
    }
}

/// Pure admission decision mapping an incoming prompt onto an idle KV slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotAdmissionPlan {
    /// Destination slot index (guaranteed idle).
    pub(super) dst_slot: usize,
    /// Optional donor slot index carrying the longest reusable prefix.
    /// Equal to `dst_slot` for in-place reuse.
    pub(super) donor_slot: Option<usize>,
    /// Reusable leading prefix length (always leaves >= 1 token to prefill).
    pub(super) prefix_len: usize,
}

/// Select an idle destination slot and optional zero-copy prefix donor across
/// all slots. Prefers an idle slot with the longest prefix match (in-place
/// reuse); otherwise forks from the best active donor onto the LRU idle slot.
pub(super) fn pick_batch_slot_and_donor(
    slot_tokens: &[&[LlamaToken]],
    slot_idle: &[bool],
    slot_last_used: &[u64],
    prompt: &[LlamaToken],
) -> Option<SlotAdmissionPlan> {
    let mut best_idle_lru: Option<(usize, u64)> = None;
    let mut best_idle_match: Option<(usize, usize, u64)> = None;
    let mut best_any_match: Option<(usize, usize)> = None;

    for idx in 0..slot_tokens.len() {
        let prefix = if slot_tokens[idx].is_empty() {
            0
        } else {
            reusable_prefix_len(slot_tokens[idx], prompt)
        };
        if prefix > 0 && best_any_match.is_none_or(|(_, b)| prefix > b) {
            best_any_match = Some((idx, prefix));
        }
        if slot_idle[idx] {
            let lru = slot_last_used[idx];
            if best_idle_lru.is_none_or(|(_, best_t)| lru < best_t) {
                best_idle_lru = Some((idx, lru));
            }
            if prefix > 0
                && best_idle_match
                    .is_none_or(|(_, bp, bt)| prefix > bp || (prefix == bp && lru < bt))
            {
                best_idle_match = Some((idx, prefix, lru));
            }
        }
    }

    let (lru_idle_slot, _) = best_idle_lru?;

    match (best_idle_match, best_any_match) {
        (Some((idle_slot, idle_prefix, _)), Some((_, any_prefix)))
            if idle_prefix >= any_prefix =>
        {
            Some(SlotAdmissionPlan {
                dst_slot: idle_slot,
                donor_slot: Some(idle_slot),
                prefix_len: idle_prefix,
            })
        }
        (Some((idle_slot, idle_prefix, _)), None) => Some(SlotAdmissionPlan {
            dst_slot: idle_slot,
            donor_slot: Some(idle_slot),
            prefix_len: idle_prefix,
        }),
        (_, Some((donor_slot, prefix))) => Some(SlotAdmissionPlan {
            dst_slot: lru_idle_slot,
            donor_slot: Some(donor_slot),
            prefix_len: prefix,
        }),
        (None, None) => Some(SlotAdmissionPlan {
            dst_slot: lru_idle_slot,
            donor_slot: None,
            prefix_len: 0,
        }),
    }
}

/// Cap per-slot prefill chunk size when decode slots are also active so long
/// prompt prefills do not stall inter-token latency for concurrent streams.
pub(super) fn prefill_chunk_cap(remaining_budget: usize, has_active_decode: bool) -> usize {
    if has_active_decode {
        remaining_budget.min(BATCH_PREFILL_CHUNK_WITH_DECODE)
    } else {
        remaining_budget
    }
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

    let repeat = request.repeat_penalty.unwrap_or(1.0);
    let frequency = request.frequency_penalty.unwrap_or(0.0);
    let presence = request.presence_penalty.unwrap_or(0.0);
    if (repeat - 1.0).abs() > f32::EPSILON || frequency != 0.0 || presence != 0.0 {
        samplers.push(LlamaSampler::penalties(
            model.vocab().n_tokens(),
            64,
            repeat,
            frequency,
            presence,
        ));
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

    /// Opt-in multi-slot continuous batching loop. Returns `Ok(true)` if the
    /// adapter ran the batched scheduler until shutdown/disconnect, or
    /// `Ok(false)` to fall back to the single-slot FIFO loop.
    fn run_batched_loop(
        &mut self,
        _config: &ModelConfig,
        _cmd_rx: &mut tokio::sync::mpsc::Receiver<super::protocol::WorkerCommand>,
    ) -> Result<bool, EngineError> {
        Ok(false)
    }
}

/// llama.cpp allows only one `llama_backend_init` per process; each worker
/// thread used to call `LlamaCppBackend::init()`, which failed for the second
/// local model (`BackendAlreadyInitialized`).
/// Decode one token into `out`, holding back incomplete UTF-8 in `decoder`.
fn decode_piece(
    model: &LlamaModel,
    token: LlamaToken,
    decoder: &mut encoding_rs::Decoder,
    bytes: &mut Vec<u8>,
    out: &mut String,
) {
    bytes.clear();
    out.clear();
    model
        .vocab()
        .token_to_piece_into(token, bytes, false, None);
    out.reserve(decoder.max_utf8_buffer_length(bytes.len()).unwrap_or(0));
    let _ = decoder.decode_to_string(bytes, out, false);
}

static LLAMA_CPP_BACKEND: Mutex<Option<&'static LlamaCppBackend>> = Mutex::new(None);

fn llama_cpp_backend() -> Result<&'static LlamaCppBackend, EngineError> {
    let mut guard = LLAMA_CPP_BACKEND.lock().unwrap();
    if let Some(b) = *guard {
        return Ok(b);
    }
    super::cpu::load_backends().map_err(EngineError::ModelLoadFailed)?;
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
    /// across interleaved requests (disabled in multi-slot mode).
    prefix_cache: PrefixCache,
    /// Cross-request rolling 4-gram pool for speculative decoding.
    ngram_pool: NgramPool,
    formatter: PromptFormatter,
    /// Reusable batch buffer bounded to `batch_capacity`.
    batch: LlamaBatch<'static>,
    batch_capacity: usize,
    /// Reusable token decode buffers.
    piece_bytes: Vec<u8>,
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

        let mut params = std::pin::pin!(params);
        if config.cpu_moe == Some(true) {
            params.as_mut().add_cpu_moe_override();
            info!(
                model_id = %config.id,
                "enabled CPU MoE expert tensor offload override"
            );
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
        let n_slots = config.parallel_slots.unwrap_or(1).max(1);
        let prefix_cache_slots = if n_slots > 1 {
            0
        } else {
            config
                .prefix_cache_slots
                .unwrap_or(DEFAULT_PREFIX_CACHE_SLOTS)
        };

        // Note: intentionally leave `defrag_thold` unset (marked `[DEPRECATED]` in
        // llama.h and unread in llama-context.cpp / llama-kv-cache.cpp in 0.1.143)
        // and leave `swa_full` at its default (`true`) unless explicitly overridden:
        // non-SWA models (e.g. Qwen2.5) ignore it completely, while `swa_full(false)`
        // purges older SWA positions past `n_swa` and can break prefix-cache reuse /
        // LRU snapshots on SWA models (Gemma/Mistral).
        let mut ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(config.context_size))
            .with_n_batch(n_batch)
            .with_n_ubatch(n_ubatch)
            .with_n_threads(n_threads)
            .with_n_threads_batch(n_threads_batch)
            .with_no_perf(true);
        if n_slots > 1 {
            // Unified KV pool lets concurrent slots share `context_size` dynamically
            // and enables zero-copy prefix forks via `copy_kv_cache_seq`.
            ctx_params = ctx_params.with_n_seq_max(n_slots).with_kv_unified(true);
        }
        if let Some(qk) = config.kv_cache_type_k {
            ctx_params = ctx_params.with_type_k(kv_cache_quant_to_llama(qk));
        }
        if let Some(qv) = config.kv_cache_type_v {
            ctx_params = ctx_params.with_type_v(kv_cache_quant_to_llama(qv));
        }
        if let Some(swa_full) = config.swa_full {
            if !swa_full && prefix_cache_slots > 0 {
                warn!(
                    model_id = %config.id,
                    prefix_cache_slots,
                    "swa_full=false may break prefix-cache reuse/snapshots past n_swa on sliding-window models"
                );
            }
            ctx_params = ctx_params.with_swa_full(swa_full);
        }
        // `LlamaContextParams::with_flash_attention_policy` requires
        // `llama_cpp_sys_2::llama_flash_attn_type`, which is not re-exported by
        // `llama-cpp-2` (and `llama-cpp-sys-2` is not a direct dependency). Leave
        // llama.cpp at its default `AUTO` policy and warn if explicitly overridden.
        if let Some(fa) = config.flash_attn
            && fa != FlashAttnMode::Auto
        {
            warn!(
                model_id = %config.id,
                flash_attn = ?fa,
                "flash_attn override unavailable without llama-cpp-sys-2 direct dependency; using llama.cpp default AUTO"
            );
        }
        if let Some(mode) = config.rope_scaling_type {
            ctx_params = ctx_params.with_rope_scaling_type(rope_scaling_to_llama(mode));
        }
        if let Some(base) = config.rope_freq_base {
            ctx_params = ctx_params.with_rope_freq_base(base);
        }
        if let Some(scale) = config.rope_freq_scale {
            ctx_params = ctx_params.with_rope_freq_scale(scale);
        }
        if let Some(v) = config.yarn_ext_factor {
            ctx_params = ctx_params.with_yarn_ext_factor(v);
        }
        if let Some(v) = config.yarn_attn_factor {
            ctx_params = ctx_params.with_yarn_attn_factor(v);
        }
        if let Some(v) = config.yarn_beta_fast {
            ctx_params = ctx_params.with_yarn_beta_fast(v);
        }
        if let Some(v) = config.yarn_beta_slow {
            ctx_params = ctx_params.with_yarn_beta_slow(v);
        }
        if let Some(v) = config.yarn_orig_ctx {
            ctx_params = ctx_params.with_yarn_orig_ctx(v);
        }

        // SAFETY: `model` is heap-allocated in a `Box` whose address never moves
        // for the lifetime of `LlamaState`. `LlamaState` never replaces or takes
        // `&mut` to `model`, and `ctx` is declared strictly before `model` so
        // Rust drops `ctx` before `model` (including on unload and unwind).
        let model_ref: &'static LlamaModel = unsafe { &*(&*model as *const LlamaModel) };
        let ctx = model_ref
            .new_context(backend, ctx_params)
            .map_err(|e| EngineError::ModelLoadFailed(format!("context creation failed: {e}")))?;

        let formatter = PromptFormatter::new(&model);
        let has_chat_template = formatter.has_template();
        let batch = LlamaBatch::new(batch_capacity, 1);
        let ngram_pool_cap = if config.speculative_ngram.unwrap_or(true) {
            NGRAM_POOL_MAX_ENTRIES
        } else {
            0
        };

        info!(
            model_id = %config.id,
            context_size = config.context_size,
            gpu_layers = config.gpu_layers,
            n_batch,
            n_ubatch,
            n_threads,
            n_threads_batch,
            parallel_slots = n_slots,
            kv_unified = n_slots > 1,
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
            ngram_pool: NgramPool::new(ngram_pool_cap),
            formatter,
            batch,
            batch_capacity,
            piece_bytes: Vec::with_capacity(32),
            piece_buf: String::with_capacity(32),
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

        let tokens = state.formatter.prompt_tokens(&state.model, request)?;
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

        if max_tokens == 0 {
            return Ok(GenerationResult {
                text: String::new(),
                prompt_tokens: prompt_token_count,
                completion_tokens: 0,
                finish_reason: FinishReason::Length,
                canceled: false,
            });
        }

        let mut sampler = build_sampler(&state.model, request, config.seed)?;
        let mut spec = Speculator::for_model(config);

        let LlamaState {
            ctx,
            cached_tokens,
            ngram_pool,
            batch,
            batch_capacity,
            piece_bytes,
            piece_buf,
            model,
            ..
        } = state;
        let batch_cap = *batch_capacity;

        let mut emitter = TokenEmitter {
            model,
            piece_bytes,
            piece_buf,
            decoder: encoding_rs::UTF_8.new_decoder(),
            generated_text: String::with_capacity(max_tokens.min(256).saturating_mul(4)),
            stop_sequences: &request.stop,
            completion_tokens: 0,
            on_event,
        };
        let mut finish_reason = FinishReason::Length;
        let mut canceled = false;

        // Sample the first token from the logits already computed by prefill.
        // Note: `LlamaSampler::sample` already calls `llama_sampler_accept` internally;
        // calling `sampler.accept(token)` again would double-advance stateful samplers
        // (grammar / penalties).
        let mut pending_token = sampler.sample(ctx, -1);
        match emitter.emit(pending_token) {
            EmitOutcome::Continue => {}
            EmitOutcome::Stop(reason) => {
                finish_reason = reason;
                return Ok(GenerationResult {
                    text: emitter.generated_text,
                    prompt_tokens: prompt_token_count,
                    completion_tokens: emitter.completion_tokens,
                    finish_reason,
                    canceled,
                });
            }
            EmitOutcome::Canceled => {
                canceled = true;
                return Ok(GenerationResult {
                    text: emitter.generated_text,
                    prompt_tokens: prompt_token_count,
                    completion_tokens: emitter.completion_tokens,
                    finish_reason,
                    canceled,
                });
            }
        }

        while (emitter.completion_tokens as usize) < max_tokens {
            let pos = cached_tokens.len();
            if pos >= context_size {
                finish_reason = FinishReason::Length;
                break;
            }

            let remaining = max_tokens - emitter.completion_tokens as usize;
            if let Some(spec) = &mut spec {
                let limit = choose_speculative_draft_cap(
                    usize::MAX,
                    remaining,
                    pos,
                    context_size,
                    batch_cap,
                );
                spec.propose(cached_tokens, pending_token, ngram_pool, limit);
            }
            let draft: &[LlamaToken] = spec.as_ref().map_or(&[], |s| &s.draft);

            batch.clear();
            if let Err(e) = batch.add(pending_token, pos as i32, &[0], true) {
                ctx.clear_kv_cache();
                cached_tokens.clear();
                return Err(EngineError::InferenceFailed(format!(
                    "failed to add token to batch: {e}"
                )));
            }
            for (i, &dtok) in draft.iter().enumerate() {
                if let Err(e) = batch.add(dtok, (pos + 1 + i) as i32, &[0], true) {
                    ctx.clear_kv_cache();
                    cached_tokens.clear();
                    return Err(EngineError::InferenceFailed(format!(
                        "failed to add speculative token to batch: {e}"
                    )));
                }
            }

            if let Err(e) = ctx.decode(batch) {
                ctx.clear_kv_cache();
                cached_tokens.clear();
                return Err(EngineError::InferenceFailed(format!(
                    "decode step failed: {e}"
                )));
            }
            cached_tokens.push(pending_token);

            if draft.is_empty() {
                let next_token = sampler.sample(ctx, -1);
                match emitter.emit(next_token) {
                    EmitOutcome::Continue => {
                        pending_token = next_token;
                    }
                    EmitOutcome::Stop(reason) => {
                        finish_reason = reason;
                        break;
                    }
                    EmitOutcome::Canceled => {
                        canceled = true;
                        break;
                    }
                }
                continue;
            }

            // Speculative verification: batch index `j` holds logits after token `j - 1`
            // (so index `0` predicts after `pending_token`, index `j` predicts after
            // `draft[j - 1]`, and index `draft.len()` predicts the bonus token after
            // `draft[draft.len() - 1]`).
            let total_decoded = pos + 1 + draft.len();
            let mut accepted = 0usize;
            let mut next_token: Option<LlamaToken> = None;
            let mut early_exit: Option<(Option<FinishReason>, bool)> = None;

            for (j, &dtok) in draft.iter().enumerate() {
                // Lazy sampling avoids scanning vocab logits past the first mismatch.
                let verified = sampler.sample(ctx, j as i32);
                if verified == dtok {
                    accepted += 1;
                    match emitter.emit(dtok) {
                        EmitOutcome::Continue => {
                            cached_tokens.push(dtok);
                        }
                        EmitOutcome::Stop(reason) => {
                            early_exit = Some((Some(reason), false));
                            break;
                        }
                        EmitOutcome::Canceled => {
                            early_exit = Some((None, true));
                            break;
                        }
                    }
                } else {
                    next_token = Some(verified);
                    break;
                }
            }

            let draft_len = draft.len();
            if let Some(spec) = &mut spec {
                spec.record(accepted);
            }

            // Truncate any rejected or uncommitted trailing draft tokens so seq 0's KV
            // cache matches `cached_tokens` exactly.
            let keep_len = cached_tokens.len();
            if keep_len < total_decoded {
                match ctx.clear_kv_cache_seq(Some(0), Some(keep_len as u32), None) {
                    Ok(true) => {}
                    Ok(false) | Err(_) => {
                        debug!(
                            "partial KV eviction failed during speculative decode; resetting cache"
                        );
                        ctx.clear_kv_cache();
                        cached_tokens.clear();
                        if early_exit.is_none() {
                            return Err(EngineError::InferenceFailed(
                                "failed to truncate rejected speculative tokens from KV cache"
                                    .into(),
                            ));
                        }
                    }
                }
            }

            if let Some((reason, was_canceled)) = early_exit {
                if let Some(r) = reason {
                    finish_reason = r;
                }
                canceled = was_canceled;
                break;
            }

            let bonus_or_fix = match next_token {
                Some(v) => v,
                None => sampler.sample(ctx, draft_len as i32),
            };

            match emitter.emit(bonus_or_fix) {
                EmitOutcome::Continue => {
                    pending_token = bonus_or_fix;
                }
                EmitOutcome::Stop(reason) => {
                    finish_reason = reason;
                    break;
                }
                EmitOutcome::Canceled => {
                    canceled = true;
                    break;
                }
            }
        }

        if let Some(spec) = &spec {
            let record_start = prompt_len.saturating_sub(NGRAM_POOL_PROMPT_TAIL);
            if record_start < cached_tokens.len() {
                ngram_pool.record_tokens(&cached_tokens[record_start..]);
            }
            spec.log_summary(&config.id, emitter.completion_tokens);
        }

        Ok(GenerationResult {
            text: emitter.generated_text,
            prompt_tokens: prompt_token_count,
            completion_tokens: emitter.completion_tokens,
            finish_reason,
            canceled,
        })
    }

    fn run_batched_loop(
        &mut self,
        config: &ModelConfig,
        cmd_rx: &mut tokio::sync::mpsc::Receiver<WorkerCommand>,
    ) -> Result<bool, EngineError> {
        let n_slots = config.parallel_slots.unwrap_or(1) as usize;
        if n_slots <= 1 {
            return Ok(false);
        }
        let state = self
            .state
            .as_mut()
            .ok_or_else(|| EngineError::InferenceFailed("model not loaded".into()))?;

        let context_size = config.context_size.max(1) as usize;
        let LlamaState {
            ctx,
            ngram_pool,
            batch,
            batch_capacity,
            piece_bytes,
            piece_buf,
            model,
            formatter,
            ..
        } = state;
        let batch_cap = *batch_capacity;

        let mut slots: Vec<BatchSlot> = (0..n_slots).map(|i| BatchSlot::new(i as i32)).collect();
        let mut pending: VecDeque<WorkerCommand> = VecDeque::new();
        let mut shutdown_ack: Option<tokio::sync::oneshot::Sender<()>> = None;
        let mut cmd_closed = false;
        let mut tick: u64 = 0;

        let mut slot_idle_flags: Vec<bool> = Vec::with_capacity(n_slots);
        let mut slot_lru_ticks: Vec<u64> = Vec::with_capacity(n_slots);
        let mut decode_commits: Vec<(usize, LlamaToken, i32)> = Vec::with_capacity(n_slots);
        // Set after a failed decode: retry that step without speculative tokens.
        let mut skip_drafts = false;
        let mut prefill_commits: Vec<(usize, usize, Option<i32>)> = Vec::with_capacity(n_slots);
        let mut sample_targets: Vec<(usize, i32)> = Vec::with_capacity(n_slots);

        info!(
            model_id = %config.id,
            parallel_slots = n_slots,
            batch_capacity = batch_cap,
            context_size,
            "starting multi-slot continuous batching loop"
        );

        loop {
            tick = tick.wrapping_add(1);
            let shutting_down = shutdown_ack.is_some() || cmd_closed;

            let all_idle = slots.iter().all(|s| matches!(s.phase, SlotPhase::Idle));
            if all_idle && pending.is_empty() {
                if shutting_down {
                    if let Some(ack) = shutdown_ack.take() {
                        let _ = ack.send(());
                    }
                    return Ok(true);
                }
                match cmd_rx.blocking_recv() {
                    Some(cmd) => pending.push_back(cmd),
                    None => {
                        cmd_closed = true;
                        continue;
                    }
                }
            }

            // Drain any additional queued commands without blocking.
            while !cmd_closed {
                match cmd_rx.try_recv() {
                    Ok(cmd) => match cmd {
                        WorkerCommand::Load { .. } => {
                            error!("worker: received duplicate Load command");
                        }
                        WorkerCommand::Shutdown { ack } => {
                            if shutdown_ack.is_none() {
                                shutdown_ack = Some(ack);
                            } else {
                                let _ = ack.send(());
                            }
                        }
                        other => pending.push_back(other),
                    },
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        cmd_closed = true;
                        break;
                    }
                }
            }

            // Handle any Shutdown/Load that arrived via blocking_recv above.
            let mut deferred = 0usize;
            while deferred < pending.len() {
                match pending.front() {
                    Some(WorkerCommand::Shutdown { .. }) => {
                        if let Some(WorkerCommand::Shutdown { ack }) = pending.pop_front() {
                            if shutdown_ack.is_none() {
                                shutdown_ack = Some(ack);
                            } else {
                                let _ = ack.send(());
                            }
                        }
                    }
                    Some(WorkerCommand::Load { .. }) => {
                        let _ = pending.pop_front();
                        error!("worker: received duplicate Load command");
                    }
                    _ => {
                        if let Some(cmd) = pending.pop_front() {
                            pending.push_back(cmd);
                        }
                        deferred += 1;
                    }
                }
            }

            // 1. Drain streaming outboxes and cancel disconnected clients.
            for slot in &mut slots {
                slot.drain_outbox();
                if slot.is_closed() {
                    slot.cancel();
                }
            }

            // 2. Admit pending requests into idle slots with zero-copy prefix forks.
            while !pending.is_empty() && slots.iter().any(|s| matches!(s.phase, SlotPhase::Idle)) {
                let cmd = pending.pop_front().expect("checked non-empty");
                admit_batch_command(
                    cmd,
                    model,
                    formatter,
                    ctx,
                    config,
                    context_size,
                    tick,
                    &mut slots,
                    &mut slot_idle_flags,
                    &mut slot_lru_ticks,
                );
            }

            // 3. Build one shared batch: runnable Decode slots first, then chunked Prefill.
            let mut has_active_decode = false;
            for slot in &slots {
                if matches!(slot.phase, SlotPhase::Decode { .. }) && slot.outbox.is_empty() {
                    has_active_decode = true;
                    break;
                }
            }

            batch.clear();
            decode_commits.clear();
            prefill_commits.clear();
            let mut remaining_budget = batch_cap;

            // Every decoding slot gets its next token before anyone gets a draft.
            let mut draft_budget = remaining_budget.saturating_sub(n_slots);
            for (idx, slot) in slots.iter_mut().enumerate() {
                if remaining_budget == 0 {
                    break;
                }
                if let SlotPhase::Decode { pending_token, req } = &mut slot.phase
                    && slot.outbox.is_empty()
                {
                    let pos = slot.tokens.len();
                    let batch_idx = batch.n_tokens();
                    if let Err(e) = batch.add(*pending_token, pos as i32, &[slot.seq_id], true) {
                        warn!(error = %e, slot = idx, "failed to add decode token to batch");
                        continue;
                    }
                    decode_commits.push((idx, *pending_token, batch_idx));
                    remaining_budget -= 1;

                    let Some(spec) = &mut req.spec else { continue };
                    spec.draft.clear();
                    if skip_drafts {
                        continue;
                    }
                    let limit = choose_speculative_draft_cap(
                        draft_budget,
                        req.max_tokens - req.completion_tokens as usize,
                        pos,
                        context_size,
                        batch_cap,
                    );
                    spec.propose(&slot.tokens, *pending_token, ngram_pool, limit);
                    for i in 0..spec.draft.len() {
                        let at = (pos + 1 + i) as i32;
                        if let Err(e) = batch.add(spec.draft[i], at, &[slot.seq_id], true) {
                            warn!(error = %e, slot = idx, "failed to add draft token to batch");
                            spec.draft.truncate(i);
                            break;
                        }
                    }
                    draft_budget -= spec.draft.len();
                    remaining_budget -= spec.draft.len();
                }
            }
            skip_drafts = false;

            for (idx, slot) in slots.iter().enumerate() {
                let chunk_cap = prefill_chunk_cap(remaining_budget, has_active_decode);
                if chunk_cap == 0 {
                    break;
                }
                if let SlotPhase::Prefill { prompt, cursor, .. } = &slot.phase
                    && slot.outbox.is_empty()
                {
                    let end = (*cursor + chunk_cap).min(prompt.len());
                    let is_final = end == prompt.len();
                    let last_offset = end - *cursor - 1;
                    let mut last_batch_idx: Option<i32> = None;
                    let mut add_ok = true;
                    for (offset, &tok) in prompt[*cursor..end].iter().enumerate() {
                        let want_logits = is_final && offset == last_offset;
                        let batch_idx = batch.n_tokens();
                        let pos = (*cursor + offset) as i32;
                        if let Err(e) = batch.add(tok, pos, &[slot.seq_id], want_logits) {
                            warn!(error = %e, slot = idx, "failed to add prefill token to batch");
                            add_ok = false;
                            break;
                        }
                        if want_logits {
                            last_batch_idx = Some(batch_idx);
                        }
                    }
                    if add_ok {
                        prefill_commits.push((idx, end, last_batch_idx));
                        remaining_budget -= end - *cursor;
                    }
                }
            }

            if batch.n_tokens() == 0 {
                // Only `Finishing` slots waiting on backpressured SSE readers remain.
                if slots.iter().any(|s| !s.outbox.is_empty()) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                continue;
            }

            // 4. Execute one batched decode pass. When the KV pool is full, first
            //    give up speculation for this step, then cached idle slots
            //    (oldest first), and only then the newest active request.
            if let Err(first_err) = ctx.decode(batch) {
                let has_drafts = slots.iter().any(|s| {
                    matches!(&s.phase, SlotPhase::Decode { req, .. }
                        if req.spec.as_ref().is_some_and(|sp| !sp.draft.is_empty()))
                });
                if has_drafts {
                    debug!(error = %first_err, "batched decode failed; retrying without drafts");
                    for &(idx, _, _) in &decode_commits {
                        let slot = &slots[idx];
                        let _ = ctx.clear_kv_cache_seq(
                            Some(slot.seq_id as u32),
                            Some(slot.tokens.len() as u32),
                            None,
                        );
                    }
                    skip_drafts = true;
                    continue;
                }
                warn!(error = %first_err, "batched decode failed; evicting idle slots from the KV cache");
                let mut retry_res = Err(first_err);
                while retry_res.is_err() {
                    let Some(victim) = slots
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| {
                            matches!(s.phase, SlotPhase::Idle) && !s.tokens.is_empty()
                        })
                        .min_by_key(|(_, s)| s.last_used_tick)
                        .map(|(idx, _)| idx)
                    else {
                        break;
                    };
                    let _ = ctx.clear_kv_cache_seq(Some(slots[victim].seq_id as u32), None, None);
                    slots[victim].tokens.clear();
                    retry_res = ctx.decode(batch);
                }
                if let Err(retry_err) = retry_res {
                    let active_victim = slots
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, s)| match &s.phase {
                            SlotPhase::Prefill { req, .. } | SlotPhase::Decode { req, .. } => {
                                Some((idx, req.admitted_tick))
                            }
                            _ => None,
                        })
                        .max_by_key(|(_, t)| *t)
                        .map(|(idx, _)| idx);
                    if let Some(v) = active_victim {
                        let seq = slots[v].seq_id as u32;
                        let _ = ctx.clear_kv_cache_seq(Some(seq), None, None);
                        slots[v].tokens.clear();
                        slots[v].fail(EngineError::InferenceFailed(format!(
                            "batched decode failed: {retry_err}"
                        )));
                    } else {
                        ctx.clear_kv_cache();
                        for s in &mut slots {
                            s.tokens.clear();
                        }
                    }
                    continue;
                }
            }

            // 5. Commit decoded tokens to slot histories only after `ctx.decode` succeeds.
            sample_targets.clear();
            for &(slot_idx, tok, batch_idx) in &decode_commits {
                slots[slot_idx].tokens.push(tok);
                sample_targets.push((slot_idx, batch_idx));
            }
            for &(slot_idx, new_cursor, maybe_last_batch_idx) in &prefill_commits {
                let slot = &mut slots[slot_idx];
                if let SlotPhase::Prefill { prompt, cursor, .. } = &mut slot.phase {
                    slot.tokens.extend_from_slice(&prompt[*cursor..new_cursor]);
                    *cursor = new_cursor;
                }
                if let Some(last_batch_idx) = maybe_last_batch_idx {
                    let old_phase = std::mem::replace(&mut slot.phase, SlotPhase::Idle);
                    if let SlotPhase::Prefill { req, .. } = old_phase {
                        slot.phase = SlotPhase::Decode {
                            pending_token: LlamaToken(0),
                            req,
                        };
                        sample_targets.push((slot_idx, last_batch_idx));
                    }
                }
            }

            // 6. Sample each output row. A slot with a draft keeps going while
            //    the model agrees with it, so one pass can yield many tokens.
            for &(slot_idx, batch_idx) in &sample_targets {
                let slot = &mut slots[slot_idx];
                let drafted = match &mut slot.phase {
                    SlotPhase::Decode { req, .. } => {
                        req.spec.as_mut().map_or_else(Vec::new, |s| std::mem::take(&mut s.draft))
                    }
                    _ => continue,
                };
                let decoded_len = slot.tokens.len() + drafted.len();

                let mut accepted = 0;
                loop {
                    let SlotPhase::Decode { req, .. } = &mut slot.phase else {
                        break;
                    };
                    // `sample` also accepts the token into the sampler state.
                    let token = req.sampler.sample(ctx, batch_idx + accepted as i32);
                    let agreed = drafted.get(accepted) == Some(&token);
                    if !slot.emit(token, model, piece_bytes, piece_buf, context_size, tick) {
                        // Finished here; a matching draft token was still right.
                        accepted += usize::from(agreed);
                        break;
                    }
                    if !agreed {
                        if let SlotPhase::Decode { pending_token, .. } = &mut slot.phase {
                            *pending_token = token;
                        }
                        break;
                    }
                    slot.tokens.push(token);
                    accepted += 1;
                }

                // Drop rejected draft tokens so the KV cache matches `tokens`.
                if slot.tokens.len() < decoded_len {
                    let keep = slot.tokens.len() as u32;
                    if !matches!(
                        ctx.clear_kv_cache_seq(Some(slot.seq_id as u32), Some(keep), None),
                        Ok(true)
                    ) {
                        let _ = ctx.clear_kv_cache_seq(Some(slot.seq_id as u32), None, None);
                        slot.tokens.clear();
                        slot.fail(EngineError::InferenceFailed(
                            "this model cannot roll back rejected speculative tokens; set speculative_ngram = false".into(),
                        ));
                    }
                }

                match &mut slot.phase {
                    SlotPhase::Decode { req, .. } => {
                        if let Some(spec) = &mut req.spec {
                            spec.draft = drafted;
                            spec.record(accepted);
                        }
                    }
                    // Just finished: let later requests draft from this one.
                    _ if slot.tokens.len() > slot.prompt_len => {
                        let from = slot.prompt_len.saturating_sub(NGRAM_POOL_PROMPT_TAIL);
                        ngram_pool.record_tokens(&slot.tokens[from..]);
                    }
                    _ => {}
                }
            }
        }
    }
}

fn batch_token_chunk(id: &str, created: i64, model: &str, text: &str) -> ChatCompletionChunk {
    ChatCompletionChunk {
        id: id.to_owned(),
        object: BATCH_CHUNK_OBJECT.to_owned(),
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

enum SlotResponder {
    Unary {
        id: String,
        created: i64,
        model: String,
        ack: tokio::sync::oneshot::Sender<Result<ChatCompletionResponse, EngineError>>,
    },
    Stream {
        id: String,
        created: i64,
        model: String,
        chunks: tokio::sync::mpsc::Sender<ChatCompletionChunk>,
        done: tokio::sync::oneshot::Sender<Result<(), EngineError>>,
    },
}

impl SlotResponder {
    fn is_closed(&self) -> bool {
        match self {
            SlotResponder::Unary { ack, .. } => ack.is_closed(),
            SlotResponder::Stream { chunks, .. } => chunks.is_closed(),
        }
    }
}

struct SlotRequestState {
    prompt_tokens: u32,
    max_tokens: usize,
    stop: Vec<String>,
    sampler: LlamaSampler,
    decoder: encoding_rs::Decoder,
    generated_text: String,
    completion_tokens: u32,
    spec: Option<Speculator>,
    admitted_tick: u64,
    responder: SlotResponder,
}

enum SlotPhase {
    Idle,
    Prefill {
        prompt: Vec<LlamaToken>,
        cursor: usize,
        req: Box<SlotRequestState>,
    },
    Decode {
        pending_token: LlamaToken,
        req: Box<SlotRequestState>,
    },
    Finishing {
        chunks: tokio::sync::mpsc::Sender<ChatCompletionChunk>,
        done: tokio::sync::oneshot::Sender<Result<(), EngineError>>,
    },
}

struct BatchSlot {
    seq_id: i32,
    /// Tokens whose KV entries are resident for this sequence.
    tokens: Vec<LlamaToken>,
    /// How many of `tokens` belong to the prompt of the last request.
    prompt_len: usize,
    last_used_tick: u64,
    outbox: VecDeque<ChatCompletionChunk>,
    phase: SlotPhase,
}

impl BatchSlot {
    fn new(seq_id: i32) -> Self {
        Self {
            seq_id,
            tokens: Vec::new(),
            prompt_len: 0,
            last_used_tick: 0,
            outbox: VecDeque::new(),
            phase: SlotPhase::Idle,
        }
    }

    fn is_closed(&self) -> bool {
        match &self.phase {
            SlotPhase::Idle => false,
            SlotPhase::Prefill { req, .. } | SlotPhase::Decode { req, .. } => {
                req.responder.is_closed()
            }
            SlotPhase::Finishing { chunks, .. } => chunks.is_closed(),
        }
    }

    fn drain_outbox(&mut self) {
        let chunks = match &self.phase {
            SlotPhase::Prefill { req, .. } | SlotPhase::Decode { req, .. } => match &req.responder {
                SlotResponder::Stream { chunks, .. } => chunks,
                SlotResponder::Unary { .. } => return,
            },
            SlotPhase::Finishing { chunks, .. } => chunks,
            SlotPhase::Idle => return,
        };

        while let Some(chunk) = self.outbox.pop_front() {
            match chunks.try_send(chunk) {
                Ok(()) => {}
                Err(TrySendError::Full(c)) => {
                    self.outbox.push_front(c);
                    return;
                }
                Err(TrySendError::Closed(_)) => {
                    self.outbox.clear();
                    self.cancel();
                    return;
                }
            }
        }

        if self.outbox.is_empty() && matches!(self.phase, SlotPhase::Finishing { .. }) {
            let old = std::mem::replace(&mut self.phase, SlotPhase::Idle);
            if let SlotPhase::Finishing { done, .. } = old {
                let _ = done.send(Ok(()));
            }
        }
    }

    /// Append one generated token to the reply. Returns `false` once the
    /// request has ended (end of text, stop sequence, length, client gone).
    fn emit(
        &mut self,
        token: LlamaToken,
        model: &LlamaModel,
        piece_bytes: &mut Vec<u8>,
        piece_buf: &mut String,
        context_size: usize,
        tick: u64,
    ) -> bool {
        let SlotPhase::Decode { req, .. } = &mut self.phase else {
            return false;
        };
        if model.vocab().is_eog(token) {
            self.finish(FinishReason::Stop, false, tick);
            return false;
        }
        decode_piece(model, token, &mut req.decoder, piece_bytes, piece_buf);
        req.generated_text.push_str(piece_buf);
        req.completion_tokens += 1;

        if !req.stop.is_empty()
            && let Some(stop_seq) = check_stop_sequences(&req.generated_text, &req.stop)
        {
            let keep = req.generated_text.len() - stop_seq.len();
            req.generated_text.truncate(keep);
            self.finish(FinishReason::Stop, false, tick);
            return false;
        }
        if let SlotResponder::Stream {
            id,
            created,
            model: model_id,
            chunks,
            ..
        } = &req.responder
        {
            if chunks.is_closed() {
                self.cancel();
                return false;
            }
            self.outbox
                .push_back(batch_token_chunk(id, *created, model_id, piece_buf));
        }
        if req.completion_tokens as usize >= req.max_tokens || self.tokens.len() >= context_size {
            self.finish(FinishReason::Length, false, tick);
            return false;
        }
        true
    }

    fn cancel(&mut self) {
        self.outbox.clear();
        let old = std::mem::replace(&mut self.phase, SlotPhase::Idle);
        match old {
            SlotPhase::Prefill { req, .. } | SlotPhase::Decode { req, .. } => {
                if let SlotResponder::Stream { done, .. } = req.responder {
                    let _ = done.send(Ok(()));
                }
            }
            SlotPhase::Finishing { done, .. } => {
                let _ = done.send(Ok(()));
            }
            SlotPhase::Idle => {}
        }
    }

    fn fail(&mut self, err: EngineError) {
        self.outbox.clear();
        let old = std::mem::replace(&mut self.phase, SlotPhase::Idle);
        match old {
            SlotPhase::Prefill { req, .. } | SlotPhase::Decode { req, .. } => match req.responder {
                SlotResponder::Unary { ack, .. } => {
                    let _ = ack.send(Err(err));
                }
                SlotResponder::Stream { done, .. } => {
                    let _ = done.send(Err(err));
                }
            },
            SlotPhase::Finishing { done, .. } => {
                let _ = done.send(Err(err));
            }
            SlotPhase::Idle => {}
        }
    }

    fn finish(&mut self, reason: FinishReason, canceled: bool, tick: u64) {
        self.last_used_tick = tick;
        let old = std::mem::replace(&mut self.phase, SlotPhase::Idle);
        let (SlotPhase::Prefill { req, .. } | SlotPhase::Decode { req, .. }) = old else {
            return;
        };
        let req = *req;
        match req.responder {
            SlotResponder::Unary {
                id,
                created,
                model,
                ack,
            } => {
                let _ = ack.send(Ok(ChatCompletionResponse {
                    id,
                    object: "chat.completion".into(),
                    created,
                    model,
                    choices: vec![ChatCompletionChoice {
                        index: 0,
                        message: ChatMessage {
                            role: "assistant".into(),
                            content: req.generated_text,
                            ..Default::default()
                        },
                        finish_reason: reason.as_str().to_owned(),
                    }],
                    usage: Usage {
                        prompt_tokens: req.prompt_tokens,
                        completion_tokens: req.completion_tokens,
                        total_tokens: req.prompt_tokens + req.completion_tokens,
                    },
                }));
            }
            SlotResponder::Stream {
                id,
                created,
                model,
                chunks,
                done,
            } => {
                if !canceled && !chunks.is_closed() {
                    self.outbox.push_back(ChatCompletionChunk {
                        id,
                        object: BATCH_CHUNK_OBJECT.to_owned(),
                        created,
                        model,
                        choices: vec![ChatCompletionChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: None,
                                content: None,
                                ..Default::default()
                            },
                            finish_reason: Some(reason.as_str().to_owned()),
                        }],
                        usage: Some(Usage::new(req.prompt_tokens, req.completion_tokens)),
                    });
                    self.phase = SlotPhase::Finishing { chunks, done };
                    self.drain_outbox();
                } else {
                    self.outbox.clear();
                    let _ = done.send(Ok(()));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn admit_batch_command(
    cmd: WorkerCommand,
    model: &LlamaModel,
    formatter: &PromptFormatter,
    ctx: &mut LlamaContext<'static>,
    config: &ModelConfig,
    context_size: usize,
    tick: u64,
    slots: &mut [BatchSlot],
    slot_idle_flags: &mut Vec<bool>,
    slot_lru_ticks: &mut Vec<u64>,
) {
    let (mut request, is_stream, unary_ack, stream_pair) = match cmd {
        WorkerCommand::Chat { request, ack } => {
            if ack.is_closed() {
                return;
            }
            (request, false, Some(ack), None)
        }
        WorkerCommand::ChatStream {
            request,
            chunks,
            done,
        } => {
            if chunks.is_closed() {
                let _ = done.send(Ok(()));
                return;
            }
            (request, true, None, Some((chunks, done)))
        }
        WorkerCommand::Load { .. } | WorkerCommand::Shutdown { .. } => return,
    };

    type UnaryAck = tokio::sync::oneshot::Sender<Result<ChatCompletionResponse, EngineError>>;
    type StreamReplyPair = (
        tokio::sync::mpsc::Sender<ChatCompletionChunk>,
        tokio::sync::oneshot::Sender<Result<(), EngineError>>,
    );

    let fail_early = |err: EngineError,
                      unary_ack: Option<UnaryAck>,
                      stream_pair: Option<StreamReplyPair>| {
        if let Some(ack) = unary_ack {
            let _ = ack.send(Err(err));
        } else if let Some((_, done)) = stream_pair {
            let _ = done.send(Err(err));
        }
    };

    let tokens = match formatter.prompt_tokens(model, &request) {
        Ok(t) => t,
        Err(e) => {
            fail_early(e, unary_ack, stream_pair);
            return;
        }
    };
    if tokens.len() > context_size {
        fail_early(
            EngineError::ContextLengthExceeded {
                requested: tokens.len(),
                max: context_size,
            },
            unary_ack,
            stream_pair,
        );
        return;
    }

    let id = completion_id();
    let created = unix_timestamp();
    let model_id = std::mem::take(&mut request.model);
    let max_tokens = request.max_tokens as usize;
    let prompt_len = tokens.len();

    if max_tokens == 0 {
        if let Some(ack) = unary_ack {
            let _ = ack.send(Ok(ChatCompletionResponse {
                id,
                object: "chat.completion".into(),
                created,
                model: model_id,
                choices: vec![ChatCompletionChoice {
                    index: 0,
                    message: ChatMessage {
                        role: "assistant".into(),
                        content: String::new(),
                        ..Default::default()
                    },
                    finish_reason: FinishReason::Length.as_str().to_owned(),
                }],
                usage: Usage {
                    prompt_tokens: prompt_len as u32,
                    completion_tokens: 0,
                    total_tokens: prompt_len as u32,
                },
            }));
        } else if let Some((chunks, done)) = stream_pair {
            let _ = chunks.try_send(ChatCompletionChunk {
                id,
                object: BATCH_CHUNK_OBJECT.to_owned(),
                created,
                model: model_id,
                choices: vec![ChatCompletionChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: None,
                        ..Default::default()
                    },
                    finish_reason: Some(FinishReason::Length.as_str().to_owned()),
                }],
                usage: Some(Usage::new(prompt_len as u32, 0)),
            });
            let _ = done.send(Ok(()));
        }
        return;
    }

    let sampler = match build_sampler(model, &request, config.seed) {
        Ok(s) => s,
        Err(e) => {
            fail_early(e, unary_ack, stream_pair);
            return;
        }
    };

    // Compute prefix match against all slots (idle + active donors).
    slot_idle_flags.clear();
    slot_lru_ticks.clear();
    let plan = {
        let mut refs: Vec<&[LlamaToken]> = Vec::with_capacity(slots.len());
        for s in slots.iter() {
            refs.push(s.tokens.as_slice());
            slot_idle_flags.push(matches!(s.phase, SlotPhase::Idle));
            slot_lru_ticks.push(s.last_used_tick);
        }
        pick_batch_slot_and_donor(&refs, slot_idle_flags, slot_lru_ticks, &tokens)
            .expect("caller verified at least one idle slot")
    };

    let dst_seq = slots[plan.dst_slot].seq_id;
    let mut prefix_len = plan.prefix_len;

    match plan.donor_slot {
        Some(donor) if donor == plan.dst_slot && prefix_len > 0 => {
            if prefix_len < slots[plan.dst_slot].tokens.len() {
                match ctx.clear_kv_cache_seq(Some(dst_seq as u32), Some(prefix_len as u32), None) {
                    Ok(true) => slots[plan.dst_slot].tokens.truncate(prefix_len),
                    Ok(false) | Err(_) => {
                        let _ = ctx.clear_kv_cache_seq(Some(dst_seq as u32), None, None);
                        slots[plan.dst_slot].tokens.clear();
                        prefix_len = 0;
                    }
                }
            }
        }
        Some(donor) if prefix_len > 0 => {
            let src_seq = slots[donor].seq_id;
            let _ = ctx.clear_kv_cache_seq(Some(dst_seq as u32), None, None);
            if ctx
                .copy_kv_cache_seq(src_seq, dst_seq, Some(0), Some(prefix_len as u32))
                .is_ok()
            {
                let copied = slots[donor].tokens[..prefix_len].to_vec();
                slots[plan.dst_slot].tokens = copied;
            } else {
                slots[plan.dst_slot].tokens.clear();
                prefix_len = 0;
            }
        }
        _ => {
            if !slots[plan.dst_slot].tokens.is_empty() {
                let _ = ctx.clear_kv_cache_seq(Some(dst_seq as u32), None, None);
                slots[plan.dst_slot].tokens.clear();
            }
            prefix_len = 0;
        }
    }

    let prefill_tokens = prompt_len - prefix_len;
    crate::metrics::record_kv_cache_lookup(&config.id, prefix_len, prefill_tokens, false);
    debug!(
        model_id = %config.id,
        dst_slot = plan.dst_slot,
        donor_slot = ?plan.donor_slot,
        prompt_tokens = prompt_len,
        cache_hit_tokens = prefix_len,
        prefill_tokens,
        is_stream,
        "multi-slot KV prefix lookup"
    );

    let dst = &mut slots[plan.dst_slot];
    dst.last_used_tick = tick;
    dst.prompt_len = prompt_len;
    dst.outbox.clear();

    let responder = if let Some((chunks, done)) = stream_pair {
        // Opening assistant role chunk matching `worker.rs`.
        dst.outbox.push_back(ChatCompletionChunk {
            id: id.clone(),
            object: BATCH_CHUNK_OBJECT.to_owned(),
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
        });
        SlotResponder::Stream {
            id,
            created,
            model: model_id,
            chunks,
            done,
        }
    } else {
        SlotResponder::Unary {
            id,
            created,
            model: model_id,
            ack: unary_ack.expect("unary request has ack"),
        }
    };

    dst.phase = SlotPhase::Prefill {
        prompt: tokens,
        cursor: prefix_len,
        req: Box::new(SlotRequestState {
            prompt_tokens: prompt_len as u32,
            max_tokens,
            stop: request.stop,
            sampler,
            decoder: encoding_rs::UTF_8.new_decoder(),
            generated_text: String::with_capacity(max_tokens.min(256).saturating_mul(4)),
            completion_tokens: 0,
            spec: Speculator::for_model(config),
            admitted_tick: tick,
            responder,
        }),
    };
    if is_stream {
        dst.drain_outbox();
    }
}

enum EmitOutcome {
    Continue,
    Stop(FinishReason),
    Canceled,
}

struct TokenEmitter<'a, 'b> {
    model: &'a LlamaModel,
    piece_bytes: &'a mut Vec<u8>,
    piece_buf: &'a mut String,
    decoder: encoding_rs::Decoder,
    generated_text: String,
    stop_sequences: &'a [String],
    completion_tokens: u32,
    on_event: &'b mut dyn FnMut(GenerationEvent<'_>) -> ControlFlow<()>,
}

impl TokenEmitter<'_, '_> {
    fn emit(&mut self, token: LlamaToken) -> EmitOutcome {
        if self.model.vocab().is_eog(token) {
            return EmitOutcome::Stop(FinishReason::Stop);
        }

        decode_piece(
            self.model,
            token,
            &mut self.decoder,
            self.piece_bytes,
            self.piece_buf,
        );
        let piece = self.piece_buf.as_str();
        self.generated_text.push_str(piece);
        self.completion_tokens += 1;

        if !self.stop_sequences.is_empty()
            && let Some(stop_seq) = check_stop_sequences(&self.generated_text, self.stop_sequences)
        {
            self.generated_text
                .truncate(self.generated_text.len() - stop_seq.len());
            return EmitOutcome::Stop(FinishReason::Stop);
        }

        if (self.on_event)(GenerationEvent::Token { text: piece }).is_break() {
            return EmitOutcome::Canceled;
        }

        EmitOutcome::Continue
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
        assert_eq!(kv_cache_quant_to_llama(KvCacheQuant::Iq4Nl), KvCacheType::IQ4_NL);
        assert_eq!(kv_cache_quant_to_llama(KvCacheQuant::Q4K), KvCacheType::Q4_K);
        assert_eq!(kv_cache_quant_to_llama(KvCacheQuant::Q5K), KvCacheType::Q5_K);
    }

    #[test]
    fn rope_scaling_maps_all_variants() {
        assert_eq!(rope_scaling_to_llama(RopeScalingMode::None), RopeScalingType::None);
        assert_eq!(rope_scaling_to_llama(RopeScalingMode::Linear), RopeScalingType::Linear);
        assert_eq!(rope_scaling_to_llama(RopeScalingMode::Yarn), RopeScalingType::Yarn);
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

    #[test]
    fn find_ngram_draft_handles_empty_short_zero_and_no_match() {
        assert_eq!(find_ngram_draft(&toks(&[]), 3, 4), toks(&[]));
        assert_eq!(find_ngram_draft(&toks(&[1, 2]), 3, 4), toks(&[]));
        assert_eq!(find_ngram_draft(&toks(&[1, 2, 3]), 3, 4), toks(&[]));
        assert_eq!(find_ngram_draft(&toks(&[1, 2, 3, 4]), 0, 4), toks(&[]));
        assert_eq!(find_ngram_draft(&toks(&[1, 2, 3, 1, 2, 3]), 3, 0), toks(&[]));
        assert_eq!(find_ngram_draft(&toks(&[1, 2, 3, 4, 5, 6, 7]), 3, 4), toks(&[]));
    }

    #[test]
    fn find_ngram_draft_prefers_most_recent_match_and_caps_len() {
        // Two earlier occurrences of `[1, 2, 3]`: first followed by `[10, 11, 12]`,
        // second (most recent) followed by `[20, 21, 22, 23, 24]`.
        let hist = toks(&[1, 2, 3, 10, 11, 12, 1, 2, 3, 20, 21, 22, 23, 24, 1, 2, 3]);
        assert_eq!(find_ngram_draft(&hist, 3, 4), toks(&[20, 21, 22, 23]));
        assert_eq!(find_ngram_draft(&hist, 3, 2), toks(&[20, 21]));
        // `n = 1` matches most recent earlier `3` (followed by `20, 21, 22`).
        assert_eq!(find_ngram_draft(&hist, 1, 3), toks(&[20, 21, 22]));
    }

    #[test]
    fn find_ngram_draft_handles_self_overlap_and_cycles() {
        // `[7, 7, 7]` at 0..3 matches trailing `[7, 7, 7]` at 1..4; next token is `7`.
        assert_eq!(find_ngram_draft(&toks(&[7, 7, 7, 7]), 3, 4), toks(&[7]));
        // Repeating cycle `[1, 2, 3]` followed by `[1, 2, 3]`.
        assert_eq!(
            find_ngram_draft(&toks(&[1, 2, 3, 1, 2, 3]), 3, 4),
            toks(&[1, 2, 3])
        );
        // Zero-alloc variant clears stale buffer entries on miss and matches `find_ngram_draft`.
        let mut buf = toks(&[99, 98, 97]);
        find_ngram_draft_into(&toks(&[1, 2, 3, 4, 5]), LlamaToken(6), 3, 4, &mut buf);
        assert!(buf.is_empty());
        find_ngram_draft_into(&toks(&[1, 2, 3, 4, 5, 1, 2]), LlamaToken(3), 3, 2, &mut buf);
        assert_eq!(buf, toks(&[4, 5]));
    }

    #[test]
    fn find_ngram_draft_follows_the_longest_matching_context() {
        // `1 2 3` occurs twice. The older copy shares more context (`9 8`), so
        // it wins over the more recent one.
        let history = toks(&[9, 8, 1, 2, 3, 50, 51, 7, 7, 1, 2, 3, 60, 61, 9, 8, 1, 2, 3]);
        assert_eq!(find_ngram_draft(&history, 3, 2), toks(&[50, 51]));
    }

    fn speculator(max: Option<usize>, enabled: Option<bool>) -> Option<Speculator> {
        let mut cfg: ModelConfig =
            toml::from_str("id = \"m\"\nbackend = \"local\"").unwrap();
        cfg.speculative_draft_max = max;
        cfg.speculative_ngram = enabled;
        Speculator::for_model(&cfg)
    }

    #[test]
    fn draft_length_grows_on_full_accepts_and_drops_on_a_miss() {
        let pool = NgramPool::new(0);
        // 0..200, then 0 1 2 again: the continuation is long and unambiguous.
        let ids: Vec<i32> = (0..200).chain(0..4).collect();
        let history = toks(&ids[..ids.len() - 1]);
        let mut s = speculator(None, None).unwrap();
        let mut lens = vec![];
        for _ in 0..4 {
            s.propose(&history, LlamaToken(3), &pool, usize::MAX);
            lens.push(s.draft.len());
            s.record(s.draft.len());
        }
        assert_eq!(lens, [6, 12, 24, 32]);
        assert_eq!(s.draft[0], LlamaToken(4));
        s.record(9);
        s.propose(&history, LlamaToken(3), &pool, usize::MAX);
        assert_eq!(s.draft.len(), 10);
        s.propose(&history, LlamaToken(3), &pool, 2);
        assert_eq!(s.draft.len(), 2, "the caller's limit always holds");
        s.propose(&history, LlamaToken(3), &pool, 0);
        assert!(s.draft.is_empty());
    }

    #[test]
    fn speculation_follows_config() {
        assert!(speculator(None, Some(false)).is_none());
        assert_eq!(speculator(Some(2), None).unwrap().cap, 2);
    }

    #[test]
    fn count_accepted_draft_cases() {
        assert_eq!(count_accepted_draft(&toks(&[]), &toks(&[])), 0);
        assert_eq!(count_accepted_draft(&toks(&[1, 2, 3]), &toks(&[1, 2, 3])), 3);
        assert_eq!(count_accepted_draft(&toks(&[1, 2, 3]), &toks(&[1, 2, 9])), 2);
        assert_eq!(count_accepted_draft(&toks(&[1, 2, 3]), &toks(&[9, 2, 3])), 0);
        assert_eq!(count_accepted_draft(&toks(&[1, 2]), &toks(&[1, 2, 3, 4])), 2);
        assert_eq!(count_accepted_draft(&toks(&[1, 2, 3, 4]), &toks(&[1, 2])), 2);
    }

    #[test]
    fn choose_speculative_draft_cap_respects_all_limits() {
        assert_eq!(
            choose_speculative_draft_cap(SPEC_MAX_DRAFT, 100, 10, 4096, 2048),
            SPEC_MAX_DRAFT
        );
        assert_eq!(choose_speculative_draft_cap(12, 100, 10, 4096, 2048), 12);
        assert_eq!(choose_speculative_draft_cap(SPEC_MAX_DRAFT, 1, 10, 4096, 2048), 0);
        assert_eq!(choose_speculative_draft_cap(SPEC_MAX_DRAFT, 3, 10, 4096, 2048), 2);
        assert_eq!(choose_speculative_draft_cap(SPEC_MAX_DRAFT, 100, 4095, 4096, 2048), 0);
        assert_eq!(choose_speculative_draft_cap(SPEC_MAX_DRAFT, 100, 4093, 4096, 2048), 2);
        assert_eq!(choose_speculative_draft_cap(SPEC_MAX_DRAFT, 100, 10, 4096, 1), 0);
        assert_eq!(choose_speculative_draft_cap(SPEC_MAX_DRAFT, 100, 10, 4096, 4), 3);
    }

    #[test]
    fn spec_backoff_disables_fallback_cools_down_and_resets_on_hit() {
        let mut backoff = SpecBackoff::default();
        assert!(backoff.should_draft());
        assert!(backoff.allow_fallback_ngram());

        // 1st miss: disables 3-gram fallback, no cooldown yet.
        backoff.record_step(0);
        assert!(!backoff.allow_fallback_ngram());
        assert!(backoff.should_draft());

        // 2nd miss: enters 4-step cooldown.
        backoff.record_step(0);
        for _ in 0..4 {
            assert!(!backoff.should_draft());
        }
        assert!(backoff.should_draft());

        // 3rd miss: enters 8-step cooldown.
        backoff.record_step(0);
        for _ in 0..8 {
            assert!(!backoff.should_draft());
        }
        assert!(backoff.should_draft());

        // 4th and 5th misses: capped at 16-step cooldown.
        backoff.record_step(0);
        for _ in 0..16 {
            assert!(!backoff.should_draft());
        }
        assert!(backoff.should_draft());

        backoff.record_step(0);
        for _ in 0..16 {
            assert!(!backoff.should_draft());
        }
        assert!(backoff.should_draft());

        // Any accepted token resets miss count and cooldown immediately.
        backoff.record_step(1);
        assert!(backoff.allow_fallback_ngram());
        assert!(backoff.should_draft());
    }

    #[test]
    fn ngram_pool_records_looks_up_overwrites_and_evicts() {
        let mut pool = NgramPool::new(3);
        let mut out = toks(&[99]);
        // Miss clears stale buffer.
        pool.lookup_into(&toks(&[1, 2, 3]), LlamaToken(4), 6, &mut out);
        assert!(out.is_empty());

        // Short sequence (< 5 tokens) records nothing.
        pool.record_tokens(&toks(&[1, 2, 3, 4]));
        assert_eq!(pool.len(), 0);

        // Insert 3 distinct 4-gram keys: `[1,2,3,4] -> [5,6,7]`, `[2,3,4,5] -> [6,7]`, `[3,4,5,6] -> [7]`.
        pool.record_tokens(&toks(&[1, 2, 3, 4, 5, 6, 7]));
        assert_eq!(pool.len(), 3);
        pool.lookup_into(&toks(&[1, 2, 3]), LlamaToken(4), 2, &mut out);
        assert_eq!(out, toks(&[5, 6]));
        pool.lookup_into(&toks(&[1, 2, 3]), LlamaToken(4), 6, &mut out);
        assert_eq!(out, toks(&[5, 6, 7]));

        // Updating an existing single key refreshes its value without growing `len()` or evicting.
        pool.record_tokens(&toks(&[1, 2, 3, 4, 90]));
        assert_eq!(pool.len(), 3);
        pool.lookup_into(&toks(&[1, 2, 3]), LlamaToken(4), 6, &mut out);
        assert_eq!(out, toks(&[90]));

        // Inserting a 4th distinct key evicts the FIFO-oldest key `[1,2,3,4]`.
        pool.record_tokens(&toks(&[10, 11, 12, 13, 14]));
        assert_eq!(pool.len(), 3);
        pool.lookup_into(&toks(&[1, 2, 3]), LlamaToken(4), 6, &mut out);
        assert!(out.is_empty());
        pool.lookup_into(&toks(&[2, 3, 4]), LlamaToken(5), 6, &mut out);
        assert_eq!(out, toks(&[6, 7]));
        pool.lookup_into(&toks(&[10, 11, 12]), LlamaToken(13), 6, &mut out);
        assert_eq!(out, toks(&[14]));

        // Zero-capacity pool is a no-op.
        let mut disabled = NgramPool::new(0);
        disabled.record_tokens(&toks(&[1, 2, 3, 4, 5, 6]));
        assert_eq!(disabled.len(), 0);
    }

    #[test]
    fn pick_batch_slot_and_donor_selects_idle_lru_and_active_donor() {
        let s0 = toks(&[1, 2, 3, 4, 5, 6]);
        let s1 = toks(&[1, 2, 3, 9, 9]);
        let s2 = toks(&[50, 51]);
        let query = toks(&[1, 2, 3, 4, 5, 6]);

        // All slots active -> None.
        let refs = [s0.as_slice(), s1.as_slice(), s2.as_slice()];
        assert!(pick_batch_slot_and_donor(&refs, &[false, false, false], &[1, 2, 3], &query).is_none());

        // Idle slot 0 matches 5 (leaves >= 1 token of 6-token query) -> in-place reuse.
        let plan = pick_batch_slot_and_donor(&refs, &[true, true, true], &[10, 5, 1], &query).unwrap();
        assert_eq!(
            plan,
            SlotAdmissionPlan {
                dst_slot: 0,
                donor_slot: Some(0),
                prefix_len: 5,
            }
        );

        // Active slot 0 has strictly longer match (5 vs idle slot 1's 3) -> fork onto LRU idle slot 2.
        let plan = pick_batch_slot_and_donor(&refs, &[false, true, true], &[10, 8, 2], &query).unwrap();
        assert_eq!(
            plan,
            SlotAdmissionPlan {
                dst_slot: 2,
                donor_slot: Some(0),
                prefix_len: 5,
            }
        );

        // No prefix matches anywhere -> fresh prefill onto LRU idle slot 2.
        let unrelated = toks(&[100, 101, 102]);
        let plan =
            pick_batch_slot_and_donor(&refs, &[false, true, true], &[10, 8, 2], &unrelated).unwrap();
        assert_eq!(
            plan,
            SlotAdmissionPlan {
                dst_slot: 2,
                donor_slot: None,
                prefix_len: 0,
            }
        );
    }

    #[test]
    fn prefill_chunk_cap_protects_active_decode_latency() {
        assert_eq!(prefill_chunk_cap(1024, false), 1024);
        assert_eq!(prefill_chunk_cap(1024, true), BATCH_PREFILL_CHUNK_WITH_DECODE);
        assert_eq!(prefill_chunk_cap(64, true), 64);
        assert_eq!(prefill_chunk_cap(0, true), 0);
    }
}
