use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use tokio::sync::mpsc::error::TrySendError;
use tracing::{debug, error, info, warn};

use llama_cpp_2::LlamaStateSeqFlags;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams, RopeScalingType};
use llama_cpp_2::llama_backend::LlamaBackend as LlamaCppBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::token::LlamaToken;

use crate::api::types::{
    ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatMessage, ResponseFormat, Usage,
};
use crate::config::{FlashAttnMode, KvCacheQuant, ModelConfig, RopeScalingMode};
use crate::error::EngineError;

use super::protocol::{InFlightGuard, WorkerCommand};
use super::reply_text::ReplyText;
use super::sampling::{Sampler, build_sampler};
use super::suspend::{
    Carried, CarrySlot, FileId, LoadArgs, LocalLimits, SavedPool, SavedSeq, SlotsGate, SuspendGate,
    Wake, can_pause_slots,
};
use super::template::PromptFormatter;

const DEFAULT_BATCH_SIZE: usize = 2048;
const DEFAULT_UBATCH_SIZE: u32 = 512;
const DEFAULT_PREFIX_CACHE_SLOTS: usize = 4;
/// Minimum active sequence length worth snapshotting into the in-RAM LRU cache.
const MIN_SNAPSHOT_TOKENS: usize = 32;
/// Attempts to load a suspended model again before its reply fails.
const RELOAD_ATTEMPTS: u32 = 3;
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

/// Bounded LRU of in-RAM KV sequence snapshots so alternating multi-turn or
/// shared-system-prompt clients don't constantly evict each other from `seq 0`.
/// Front = least-recently-used, back = most-recently-used.
pub(super) struct PrefixCache {
    max_slots: usize,
    entries: VecDeque<SavedSeq>,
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

    pub(super) fn take(&mut self, idx: usize) -> Option<SavedSeq> {
        self.entries.remove(idx)
    }

    /// Insert (or replace if an existing entry has the exact same tokens or is a
    /// strict prefix of the new snapshot). Returns `true` if an older LRU entry
    /// was evicted to stay within `max_slots`.
    pub(super) fn insert(&mut self, snapshot: SavedSeq) -> bool {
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

    /// Drop the least recently used snapshot. `false` when there is none.
    fn drop_oldest(&mut self) -> bool {
        self.entries.pop_front().is_some()
    }

    fn drain(&mut self) -> impl Iterator<Item = SavedSeq> + '_ {
        self.entries.drain(..)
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

/// Whether a computed sequence can be cut back to any shorter prefix, or that
/// prefix copied to another slot. Recurrent state has no per-token history, and
/// without `swa_full` a sliding window has already dropped the tokens a shorter
/// sequence needs.
fn can_use_partial_prefix(config: &ModelConfig, model: &LlamaModel) -> bool {
    !(model.is_recurrent() || model.is_hybrid() || config.swa_full == Some(false))
}

/// `None` for models that cannot take back a rejected draft.
fn speculator_for(config: &ModelConfig, model: &LlamaModel) -> Option<Speculator> {
    if !can_use_partial_prefix(config, model) {
        return None;
    }
    Speculator::for_model(config)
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
        out.extend((follow_start..follow_end).map(|i| prefix.get(i).copied().unwrap_or(tail)));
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
    entries:
        HashMap<[LlamaToken; SPEC_NGRAM_PRIMARY], ([LlamaToken; NGRAM_POOL_MAX_CONTINUATION], u8)>,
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
///
/// Without `partial_ok` (see `can_use_partial_prefix`) a slot only counts when
/// the prompt continues everything that slot holds.
pub(super) fn pick_batch_slot_and_donor(
    slot_tokens: &[&[LlamaToken]],
    slot_idle: &[bool],
    slot_last_used: &[u64],
    prompt: &[LlamaToken],
    partial_ok: bool,
) -> Option<SlotAdmissionPlan> {
    let mut best_idle_lru: Option<(usize, u64)> = None;
    let mut best_idle_match: Option<(usize, usize, u64)> = None;
    let mut best_any_match: Option<(usize, usize)> = None;

    for idx in 0..slot_tokens.len() {
        let mut prefix = reusable_prefix_len(slot_tokens[idx], prompt);
        if !partial_ok && prefix != slot_tokens[idx].len() {
            prefix = 0;
        }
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
        (Some((idle_slot, idle_prefix, _)), Some((_, any_prefix))) if idle_prefix >= any_prefix => {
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

const SCHEMA_STACK_BYTES: usize = 32 * 1024 * 1024;

pub(super) fn resolve_grammar_gbnf(
    response_format: Option<&ResponseFormat>,
) -> Result<Option<String>, EngineError> {
    match response_format {
        None | Some(ResponseFormat::Text) => Ok(None),
        Some(ResponseFormat::JsonObject) => {
            let gbnf =
                llama_cpp_2::json_schema_to_grammar(r#"{"type":"object"}"#).map_err(|e| {
                    EngineError::InferenceFailed(format!(
                        "failed to compile json_object grammar: {e}"
                    ))
                })?;
            Ok(Some(gbnf))
        }
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            let schema_json = serde_json::to_string(&json_schema.schema).map_err(|e| {
                EngineError::InferenceFailed(format!("failed to serialize json_schema: {e}"))
            })?;
            let failed = |e: String| {
                EngineError::InferenceFailed(format!(
                    "failed to compile json_schema '{}' grammar: {e}",
                    json_schema.name
                ))
            };
            super::schema::check(&json_schema.schema).map_err(|e| failed(e.into()))?;
            // The converter recurses as deep as `check` allows, which does not
            // fit the default stack.
            let gbnf = std::thread::scope(|scope| {
                std::thread::Builder::new()
                    .stack_size(SCHEMA_STACK_BYTES)
                    .spawn_scoped(scope, || llama_cpp_2::json_schema_to_grammar(&schema_json))
                    .map_err(|e| failed(e.to_string()))?
                    .join()
                    .map_err(|_| failed("converter panicked".into()))?
                    .map_err(|e| failed(e.to_string()))
            })?;
            Ok(Some(gbnf))
        }
    }
}

/// Whether `build_sampler` adds a grammar. Grammar samplers point into the
/// model's vocabulary, so such a reply cannot outlive the loaded model.
pub(super) fn uses_grammar(request: &ChatCompletionRequest) -> bool {
    !matches!(request.response_format, None | Some(ResponseFormat::Text))
}

pub(super) fn completion_id() -> String {
    format!("chatcmpl-{}", uuid::Uuid::new_v4())
}

pub(super) fn unix_timestamp() -> i64 {
    chrono::Utc::now().timestamp()
}

/// Event emitted by `ModelAdapter::generate` to its callback.
pub(super) enum GenerationEvent<'a> {
    Token {
        text: &'a str,
    },
    /// No new text yet (reading the prompt, or suspended). Lets the callback
    /// end a run whose client is gone.
    Waiting,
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

impl GenerationResult {
    fn canceled() -> Self {
        Self {
            text: String::new(),
            prompt_tokens: 0,
            completion_tokens: 0,
            finish_reason: FinishReason::Length,
            canceled: true,
        }
    }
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

    /// The worker is about to exit and free the model.
    fn unloading(&mut self) {}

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
    model.vocab().token_to_piece_into(token, bytes, false, None);
    out.reserve(decoder.max_utf8_buffer_length(bytes.len()).unwrap_or(0));
    let _ = decoder.decode_to_string(bytes, out, false);
}

/// llama.cpp allows only one `llama_backend_init` per process; each worker
/// thread used to call `LlamaCppBackend::init()`, which failed for the second
/// local model (`BackendAlreadyInitialized`).
static LLAMA_CPP_BACKEND: Mutex<Option<&'static LlamaCppBackend>> = Mutex::new(None);

pub(super) fn llama_cpp_backend() -> Result<&'static LlamaCppBackend, EngineError> {
    let mut guard = LLAMA_CPP_BACKEND.lock().unwrap();
    if let Some(b) = *guard {
        return Ok(b);
    }
    super::cpu::load_backends().map_err(EngineError::ModelLoadFailed)?;
    let b = LlamaCppBackend::init()
        .map_err(|e| EngineError::ModelLoadFailed(format!("failed to init llama backend: {e}")))?;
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
    /// Bring sequence 0 to the longest already computed prefix of `tokens`,
    /// from the live cache or a snapshot. Returns its length.
    fn reuse_prefix(
        &mut self,
        tokens: &[LlamaToken],
        config: &ModelConfig,
        limits: &LocalLimits,
    ) -> usize {
        let active_prefix = reusable_prefix_len(&self.cached_tokens, tokens);
        let mut prefix_len = active_prefix;
        let mut evicted = false;
        let mut restored_from_lru = false;

        if let Some((slot_idx, snap_prefix)) =
            self.prefix_cache.find_best_match(tokens, active_prefix)
            && let Some(best_snap) = self.prefix_cache.take(slot_idx)
        {
            // Save the outgoing active sequence before overwriting seq 0.
            if let Some(outgoing) = self.snapshot_active_seq(limits) {
                evicted |= self.prefix_cache.insert(outgoing);
            }
            if self.restore_snapshot(best_snap) {
                prefix_len = snap_prefix;
                restored_from_lru = true;
            } else {
                prefix_len = 0;
            }
        } else if self.cached_tokens.len() - active_prefix >= 16 {
            // Snapshot the outgoing active prefix before truncating/clearing it
            // so a subsequent interleaved request can restore it cheaply.
            if let Some(outgoing) = self.snapshot_active_seq(limits) {
                evicted |= self.prefix_cache.insert(outgoing);
            }
        }

        if prefix_len == 0 {
            if !self.cached_tokens.is_empty() {
                self.reset_kv_cache();
            }
        } else if prefix_len < self.cached_tokens.len() {
            match self
                .ctx
                .clear_kv_cache_seq(Some(0), Some(prefix_len as u32), None)
            {
                Ok(true) => self.cached_tokens.truncate(prefix_len),
                Ok(false) | Err(_) => {
                    debug!("partial KV cache eviction unsupported; clearing full cache");
                    self.reset_kv_cache();
                    prefix_len = 0;
                }
            }
        }

        let prefill_tokens = tokens.len() - prefix_len;
        crate::metrics::record_kv_cache_lookup(&config.id, prefix_len, prefill_tokens, evicted);
        debug!(
            model_id = %config.id,
            prompt_tokens = tokens.len(),
            cache_hit_tokens = prefix_len,
            prefill_tokens,
            restored_from_lru,
            "prompt KV cache lookup"
        );
        prefix_len
    }

    /// Decode `tokens[from..]` into sequence 0, leaving logits for the last
    /// one. Goes one micro-batch at a time, which costs nothing (llama.cpp
    /// splits larger batches the same way) and lets a vanished client stop it:
    /// then it returns `false` and keeps what was read for a retry.
    fn prefill(
        &mut self,
        tokens: &[LlamaToken],
        from: usize,
        client_gone: &mut dyn FnMut() -> bool,
    ) -> Result<bool, EngineError> {
        let step = self.batch_capacity.min(self.ctx.n_ubatch() as usize).max(1);
        let mut start = from;
        while start < tokens.len() {
            if start > from && client_gone() {
                return Ok(false);
            }
            let end = (start + step).min(tokens.len());
            self.batch.clear();
            let mut result = Ok(());
            for (i, &token) in tokens[start..end].iter().enumerate() {
                let pos = start + i;
                result = self
                    .batch
                    .add(token, pos as i32, &[0], pos + 1 == tokens.len())
                    .map_err(|e| format!("failed to add prompt token to batch: {e}"));
                if result.is_err() {
                    break;
                }
            }
            let result = result.and_then(|()| {
                self.ctx
                    .decode(&mut self.batch)
                    .map_err(|e| format!("prompt decode failed: {e}"))
            });
            if let Err(e) = result {
                self.reset_kv_cache();
                self.prefix_cache.clear();
                return Err(EngineError::InferenceFailed(e));
            }
            self.cached_tokens.extend_from_slice(&tokens[start..end]);
            start = end;
        }
        Ok(true)
    }

    fn reset_kv_cache(&mut self) {
        self.ctx.clear_kv_cache();
        self.cached_tokens.clear();
    }

    /// Copy one sequence to RAM. `None` if it is too short to be worth it or
    /// does not fit the budget even after dropping older snapshots.
    fn save_seq(
        ctx: &LlamaContext<'_>,
        seq: i32,
        tokens: &[LlamaToken],
        limits: &LocalLimits,
        mut make_room: impl FnMut() -> bool,
    ) -> Option<SavedSeq> {
        let flags = LlamaStateSeqFlags::empty();
        let size = ctx.state_seq_get_size_ext(seq, flags);
        if size == 0 || tokens.is_empty() {
            return None;
        }
        let permit = loop {
            match limits.saved_state.reserve(size) {
                Some(permit) => break permit,
                None if limits.saved_state.reclaim() || make_room() => {}
                None => {
                    crate::metrics::record_saved_state_skipped();
                    debug!(
                        size_mb = size / (1024 * 1024),
                        tokens = tokens.len(),
                        "conversation not kept in RAM: saved_state_max_mb reached"
                    );
                    return None;
                }
            }
        };
        let mut data = vec![0u8; size];
        // SAFETY: `data` has exact capacity `size` returned by `state_seq_get_size_ext`
        // with no intervening KV mutations on `ctx`.
        let written = unsafe { ctx.state_seq_get_data_ext(data.as_mut_ptr(), seq, flags) };
        if written == 0 || written > size {
            return None;
        }
        data.truncate(written);
        Some(SavedSeq {
            tokens: tokens.to_vec(),
            data,
            _permit: Some(permit),
        })
    }

    fn snapshot_active_seq(&mut self, limits: &LocalLimits) -> Option<SavedSeq> {
        if self.prefix_cache.max_slots() == 0 || self.cached_tokens.len() < MIN_SNAPSHOT_TOKENS {
            return None;
        }
        let Self {
            ctx,
            cached_tokens,
            prefix_cache,
            ..
        } = self;
        Self::save_seq(ctx, 0, cached_tokens, limits, || prefix_cache.drop_oldest())
    }

    /// Copy the KV state of all slots to RAM, giving up the conversations of
    /// idle slots (oldest first) if the budget needs it. `None` if it does not
    /// fit even then. Takes the tokens out of `slots`.
    fn save_pool(
        ctx: &mut LlamaContext<'_>,
        slots: &mut [BatchSlot],
        limits: &LocalLimits,
    ) -> Option<SavedPool> {
        let (size, permit) = loop {
            let size = ctx.get_state_size();
            if size == 0 {
                return None;
            }
            if let Some(permit) = limits.saved_state.reserve(size) {
                break (size, permit);
            }
            if limits.saved_state.reclaim() {
                continue;
            }
            let Some(oldest) = slots
                .iter_mut()
                .filter(|s| matches!(s.phase, SlotPhase::Idle) && !s.tokens.is_empty())
                .min_by_key(|s| s.last_used_tick)
            else {
                crate::metrics::record_saved_state_skipped();
                debug!(
                    size_mb = size / (1024 * 1024),
                    "replies not suspended: saved_state_max_mb reached"
                );
                return None;
            };
            let _ = ctx.clear_kv_cache_seq(Some(oldest.seq_id as u32), None, None);
            oldest.tokens.clear();
        };
        let mut data = vec![0u8; size];
        // SAFETY: `data` has the size reported for the state, which nothing
        // changed since.
        let written = unsafe { ctx.copy_state_data(data.as_mut_ptr()) };
        if written == 0 || written > size {
            return None;
        }
        data.truncate(written);
        Some(SavedPool {
            slots: slots
                .iter_mut()
                .map(|s| (std::mem::take(&mut s.tokens), s.last_used_tick))
                .collect(),
            data,
            _permit: Some(permit),
        })
    }

    /// Put back what `save_pool` saved. `false` leaves an empty KV cache.
    fn restore_pool(ctx: &mut LlamaContext<'_>, data: &[u8], limits: &LocalLimits) -> bool {
        // SAFETY: only blocks made by `save_pool` in this process get here, and
        // only for the same model file and configuration.
        let ok = !limits.saved_state.rejects_restores()
            && unsafe { ctx.set_state_data(data) } == data.len();
        if !ok {
            ctx.clear_kv_cache();
        }
        ok
    }

    fn restore_snapshot(&mut self, snap: SavedSeq) -> bool {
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

pub(super) struct LlamaAdapter {
    state: Option<LlamaState>,
    limits: LocalLimits,
    gate: Arc<SuspendGate>,
    /// Conversations handed from an unloaded model to its next load.
    carry: CarrySlot,
    placement: Option<LoadArgs>,
    file: Option<FileId>,
}

impl Drop for LlamaAdapter {
    fn drop(&mut self) {
        self.state = None;
        self.gate.close();
    }
}

impl LlamaAdapter {
    pub(super) fn new(limits: LocalLimits, gate: Arc<SuspendGate>, carry: CarrySlot) -> Self {
        Self {
            state: None,
            limits,
            gate,
            carry,
            placement: None,
            file: None,
        }
    }

    /// Leave conversations in `carry` for the next load of this model.
    fn stash(&mut self, include_active: bool) {
        let Some(state) = &mut self.state else { return };
        if self.gate.is_closed() {
            return; // The process is shutting down: nobody will load again.
        }
        if include_active && let Some(active) = state.snapshot_active_seq(&self.limits) {
            state.prefix_cache.insert(active);
        }
        let carried = Carried {
            file: self.file,
            seqs: state.prefix_cache.drain().collect(),
            pool: None,
            ngram_pool: std::mem::replace(&mut state.ngram_pool, NgramPool::new(0)),
        };
        self.limits.saved_state.park(&self.carry, carried);
    }

    /// A suspended worker whose client left still has no model. Wait for the
    /// scheduler to return the memory before the next request runs.
    fn ensure_loaded(
        &mut self,
        config: &ModelConfig,
        client_gone: &mut dyn FnMut() -> bool,
    ) -> Result<bool, EngineError> {
        if self.state.is_some() {
            return Ok(true);
        }
        if self.gate.is_closed() {
            return Err(EngineError::BackendDraining);
        }
        let args = if self.gate.is_handed_over() {
            match self.gate.wait_for_resume(client_gone) {
                Wake::Resume(args) => args,
                Wake::ClientGone => return Ok(false),
                Wake::Closed => return Err(EngineError::BackendDraining),
            }
        } else {
            // The memory is ours, but an earlier reload failed.
            self.placement
                .clone()
                .ok_or_else(|| EngineError::InferenceFailed("model not loaded".into()))?
        };
        self.placement = Some(args.clone());
        let mut attempt = 1;
        loop {
            match self.load(config, args.main_gpu, &args.devices, args.split_mode) {
                Ok(()) => return Ok(true),
                Err(e) if attempt == RELOAD_ATTEMPTS => return Err(e),
                Err(e) => {
                    warn!(model_id = %config.id, error = %e, attempt, "reload failed; retrying")
                }
            }
            attempt += 1;
        }
    }

    /// Give the memory to another model and continue once it is back.
    /// Returns `false` if the client left in the meantime.
    fn suspend_reply(
        &mut self,
        config: &ModelConfig,
        client_gone: &mut dyn FnMut() -> bool,
    ) -> Result<bool, EngineError> {
        let state = self.state.as_mut().expect("a running reply has a model");
        let started = Instant::now();
        let LlamaState {
            ctx,
            cached_tokens,
            prefix_cache,
            ..
        } = &mut *state;
        let Some(saved) = LlamaState::save_seq(ctx, 0, cached_tokens, &self.limits, || {
            prefix_cache.drop_oldest()
        }) else {
            // Too large to keep: this reply runs to its end.
            self.gate.leave_reply();
            crate::metrics::record_suspend(&config.id, "refused");
            return Ok(true);
        };
        let file = self.file;
        self.stash(false);
        self.state = None;
        self.gate.confirm_suspended();
        info!(
            model_id = %config.id,
            tokens = saved.tokens.len(),
            saved_mb = saved.data.len() / (1024 * 1024),
            save_ms = started.elapsed().as_millis() as u64,
            "reply suspended"
        );

        if !self.ensure_loaded(config, client_gone)? {
            crate::metrics::record_suspend(&config.id, "client_gone");
            let mut carry = self.carry.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(carried) = carry.as_mut() {
                carried.seqs.push(saved);
            }
            return Ok(false);
        }
        if self.file != file {
            crate::metrics::record_suspend(&config.id, "failed");
            return Err(EngineError::InferenceFailed(
                "the model file changed while the reply was suspended".into(),
            ));
        }
        let state = self.state.as_mut().expect("just loaded");
        let tokens = saved.tokens.clone();
        let outcome = if state.restore_snapshot(saved) {
            "resumed"
        } else {
            warn!(model_id = %config.id, "saved state was rejected; reading the conversation again");
            if !state.prefill(&tokens, 0, client_gone)? {
                return Ok(false);
            }
            "recomputed"
        };
        crate::metrics::record_suspend(&config.id, outcome);
        crate::metrics::record_suspended_seconds(started.elapsed().as_secs_f64());
        info!(
            model_id = %config.id,
            outcome,
            paused_ms = started.elapsed().as_millis() as u64,
            "reply continues"
        );
        self.gate.enter_reply();
        Ok(true)
    }
}

/// All slots while another model uses the memory.
struct PausedSlots {
    pool: SavedPool,
    file: Option<FileId>,
    /// Start of the pause. `None` once nobody waits for its end any more.
    since: Option<Instant>,
}

impl LlamaAdapter {
    /// Give the memory of a batching model to another one. `None` if the state
    /// is too large to keep: then the replies run on.
    fn suspend_slots(
        &mut self,
        config: &ModelConfig,
        slots: &mut [BatchSlot],
        slots_gate: &mut SlotsGate,
    ) -> Option<PausedSlots> {
        let state = self.state.as_mut().expect("running slots have a model");
        let started = Instant::now();
        let Some(pool) = LlamaState::save_pool(&mut state.ctx, slots, &self.limits) else {
            slots_gate.set(false);
            crate::metrics::record_suspend(&config.id, "refused");
            return None;
        };
        let save_ms = started.elapsed().as_millis() as u64;
        self.state = None;
        self.gate.confirm_suspended();
        slots_gate.set(false);
        info!(
            model_id = %config.id,
            replies = slots.iter().filter(|s| !matches!(s.phase, SlotPhase::Idle)).count(),
            tokens = pool.slots.iter().map(|(t, _)| t.len()).sum::<usize>(),
            saved_mb = pool.data.len() / (1024 * 1024),
            save_ms,
            "replies suspended"
        );
        Some(PausedSlots {
            pool,
            file: self.file,
            since: Some(started),
        })
    }

    /// The model is loaded again: continue where `suspend_slots` stopped.
    fn resume_slots(&mut self, config: &ModelConfig, paused: PausedSlots, slots: &mut [BatchSlot]) {
        let PausedSlots { pool, file, since } = paused;
        let started = Instant::now();
        let ctx = &mut self.state.as_mut().expect("just loaded").ctx;
        let outcome = if self.file != file {
            for slot in slots.iter_mut().filter(|s| s.needs_model()) {
                slot.fail(EngineError::InferenceFailed(
                    "the model file changed while the reply was suspended".into(),
                ));
            }
            "failed"
        } else if LlamaState::restore_pool(ctx, &pool.data, &self.limits) {
            for (slot, (tokens, _)) in slots.iter_mut().zip(pool.slots) {
                slot.tokens = tokens;
            }
            "resumed"
        } else {
            warn!(model_id = %config.id, "saved state was rejected; reading the conversations again");
            for (slot, (tokens, _)) in slots.iter_mut().zip(pool.slots) {
                slot.read_again(tokens);
            }
            "recomputed"
        };
        let Some(since) = since else {
            return; // Counted when the last client left.
        };
        crate::metrics::record_suspend(&config.id, outcome);
        crate::metrics::record_suspended_seconds(since.elapsed().as_secs_f64());
        info!(
            model_id = %config.id,
            outcome,
            restore_ms = started.elapsed().as_millis() as u64,
            paused_ms = since.elapsed().as_millis() as u64,
            "replies continue"
        );
    }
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
        let file = FileId::of(path);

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
                EngineError::ModelLoadFailed(format!("failed to set devices {devices:?}: {e}"))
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
        let n_batch = u32::try_from(batch_capacity)
            .map_err(|_| EngineError::ModelLoadFailed("n_batch does not fit in u32".into()))?;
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
        if n_slots > 1 && !can_use_partial_prefix(config, &model) {
            info!(
                model_id = %config.id,
                "this model cannot go back to an earlier token: parallel requests share a prompt prefix only when it matches a slot completely"
            );
        }

        let mut prefix_cache = PrefixCache::new(prefix_cache_slots);
        let mut ngram_pool = NgramPool::new(ngram_pool_cap);
        let mut carry = self.carry.lock().unwrap_or_else(PoisonError::into_inner);
        if carry.as_ref().is_some_and(|c| c.file.is_some() && c.file == file)
            // The batching loop puts conversations back into its slots itself.
            && n_slots == 1
            && let Some(carried) = carry.take()
        {
            info!(model_id = %config.id, conversations = carried.seqs.len(), "kept from last load");
            for seq in carried.seqs {
                prefix_cache.insert(seq);
            }
            ngram_pool = carried.ngram_pool;
        } else if carry.as_ref().is_some_and(|c| c.file != file) {
            *carry = None;
        }
        drop(carry);
        self.file = file;
        self.placement = Some(LoadArgs {
            main_gpu,
            devices: devices.to_vec(),
            split_mode,
        });
        self.gate.mark_resident();

        self.state = Some(LlamaState {
            ctx,
            cached_tokens: Vec::new(),
            prefix_cache,
            ngram_pool,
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
        if !self.ensure_loaded(config, &mut || {
            on_event(GenerationEvent::Waiting).is_break()
        })? {
            return Ok(GenerationResult::canceled());
        }
        let state = self.state.as_mut().expect("ensured above");
        let tokens = state.formatter.prompt_tokens(&state.model, request)?;
        let context_size = config.context_size as usize;
        if tokens.len() > context_size {
            return Err(EngineError::ContextLengthExceeded {
                requested: tokens.len(),
                max: context_size,
            });
        }

        let prefix_len = state.reuse_prefix(&tokens, config, &self.limits);
        let read_all = state.prefill(&tokens, prefix_len, &mut || {
            on_event(GenerationEvent::Waiting).is_break()
        })?;
        if !read_all {
            return Ok(GenerationResult {
                prompt_tokens: tokens.len() as u32,
                ..GenerationResult::canceled()
            });
        }

        let mut reply = Reply {
            prompt_len: tokens.len(),
            context_size,
            max_tokens: request.max_tokens as usize,
            stops: &request.stop,
            sampler: build_sampler(&state.model, request, config.seed)?,
            spec: speculator_for(config, &state.model),
            decoder: encoding_rs::UTF_8.new_decoder(),
            text: ReplyText::default(),
            completion_tokens: 0,
            pending_token: LlamaToken(0),
            finish: None,
        };
        // Expected growth, so the token loop does not reallocate.
        state.cached_tokens.reserve(
            reply
                .max_tokens
                .min(context_size.saturating_sub(tokens.len())),
        );

        if reply.max_tokens == 0 {
            reply.finish = Some(Finish::Reason(FinishReason::Length));
        } else {
            // The prefill left the logits for the first token.
            // Note: `Sampler::sample` already calls `llama_sampler_accept`
            // internally; calling `sampler.accept(token)` again would advance
            // stateful samplers (grammar, penalties) twice.
            let first = reply.sampler.sample(&state.ctx, -1);
            reply.emit(first, state, on_event);
        }

        if self.limits.suspend_after.is_some() && !uses_grammar(request) {
            self.gate.enter_reply();
        }
        let result = self.run_reply(&mut reply, config, on_event);
        self.gate.leave_reply();
        result?;

        if let Some(state) = &mut self.state
            && let Some(spec) = &reply.spec
        {
            let record_start = reply.prompt_len.saturating_sub(NGRAM_POOL_PROMPT_TAIL);
            if record_start < state.cached_tokens.len() {
                state
                    .ngram_pool
                    .record_tokens(&state.cached_tokens[record_start..]);
            }
            spec.log_summary(&config.id, reply.completion_tokens);
        }
        Ok(reply.into_result(on_event))
    }

    fn unloading(&mut self) {
        self.stash(true);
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
        let batch_cap = state.batch_capacity;
        // The model may be suspended and loaded again. What outlives that is
        // kept here, not in `self.state`.
        let mut ngram_pool = std::mem::replace(&mut state.ngram_pool, NgramPool::new(0));

        let mut slots: Vec<BatchSlot> = (0..n_slots).map(|i| BatchSlot::new(i as i32)).collect();
        let mut pending: VecDeque<WorkerCommand> = VecDeque::new();
        let mut shutdown_ack: Option<tokio::sync::oneshot::Sender<()>> = None;
        let mut cmd_closed = false;
        let mut tick: u64 = 0;
        let mut paused: Option<PausedSlots> = None;
        let mut slots_gate = SlotsGate::new(self.gate.clone());
        // The state did not fit in RAM. Worth another try once a request comes
        // or goes.
        let mut suspend_refused = false;
        let mut last_running = 0;

        let mut slot_idle_flags: Vec<bool> = Vec::with_capacity(n_slots);
        let mut slot_lru_ticks: Vec<u64> = Vec::with_capacity(n_slots);
        let mut decode_commits: Vec<(usize, LlamaToken, i32)> = Vec::with_capacity(n_slots);
        // Set after a failed decode: retry that step without speculative tokens.
        let mut skip_drafts = false;
        let mut prefill_commits: Vec<(usize, usize, Option<i32>)> = Vec::with_capacity(n_slots);
        let mut sample_targets: Vec<(usize, i32)> = Vec::with_capacity(n_slots);

        let carried = {
            let mut carry = self.carry.lock().unwrap_or_else(PoisonError::into_inner);
            carry
                .take()
                .filter(|c| c.file.is_some() && c.file == self.file)
        };
        if let Some(mut carried) = carried {
            ngram_pool = carried.ngram_pool;
            if let Some(pool) = carried.pool
                && LlamaState::restore_pool(&mut state.ctx, &pool.data, &self.limits)
            {
                for (slot, (tokens, last_used)) in slots.iter_mut().zip(pool.slots) {
                    slot.tokens = tokens;
                    slot.last_used_tick = last_used;
                    tick = tick.max(last_used);
                }
            }
            // Most recent first, in case not all of them fit.
            for slot in &mut slots {
                let Some(saved) = carried.seqs.pop() else {
                    break;
                };
                // Oldest conversations are replaced first.
                slot.last_used_tick = carried.seqs.len() as u64;
                tick = tick.max(slot.last_used_tick);
                // SAFETY: saved by `state_seq_get_data_ext` from the same model
                // file and configuration.
                let restored = unsafe {
                    state.ctx.state_seq_set_data_ext(
                        &saved.data,
                        slot.seq_id,
                        LlamaStateSeqFlags::empty(),
                    )
                };
                if restored {
                    slot.tokens = saved.tokens;
                } else {
                    let _ = state
                        .ctx
                        .clear_kv_cache_seq(Some(slot.seq_id as u32), None, None);
                }
            }
        }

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
                slots_gate.set(false);
                if shutting_down {
                    if !self.gate.is_closed() {
                        let mut carried = Carried {
                            file: self.file,
                            seqs: Vec::new(),
                            pool: None,
                            ngram_pool: std::mem::replace(&mut ngram_pool, NgramPool::new(0)),
                        };
                        if let Some(paused) = paused.take() {
                            // Unloaded before the model was needed again.
                            carried.file = paused.file;
                            carried.pool = Some(paused.pool);
                        } else if let Some(state) = &self.state {
                            slots.sort_by_key(|s| std::cmp::Reverse(s.last_used_tick));
                            carried.seqs = slots
                                .iter()
                                .filter(|s| s.tokens.len() >= MIN_SNAPSHOT_TOKENS)
                                .map_while(|s| {
                                    LlamaState::save_seq(
                                        &state.ctx,
                                        s.seq_id,
                                        &s.tokens,
                                        &self.limits,
                                        || false,
                                    )
                                })
                                .collect();
                            carried.seqs.reverse();
                        }
                        self.limits.saved_state.park(&self.carry, carried);
                    }
                    if let Some(ack) = shutdown_ack.take() {
                        let _ = ack.send(());
                    }
                    return Ok(true);
                }
                match cmd_rx.blocking_recv() {
                    Some(cmd) => queue_command(cmd, &mut pending, &mut shutdown_ack),
                    None => {
                        cmd_closed = true;
                        continue;
                    }
                }
            }

            // Drain any additional queued commands without blocking.
            queue_waiting_commands(cmd_rx, &mut pending, &mut shutdown_ack, &mut cmd_closed);

            // 1. Drain streaming outboxes and cancel disconnected clients.
            for slot in &mut slots {
                slot.drain_outbox();
                if slot.is_closed() {
                    slot.cancel();
                }
            }

            // While suspended: wait until the memory is back, or the model would
            // have nothing to do.
            if self.state.is_none() {
                drop_abandoned(&mut pending);
                let unfinished = !pending.is_empty() || slots.iter().any(BatchSlot::needs_model);
                let loaded = if has_work_for_model(&slots, &pending)
                    // Reserved while the last work went away. Load, so that the
                    // memory can be taken from this model again.
                    || self.gate.is_returned()
                    // Shutting down: ends the unfinished ones with an error.
                    || (self.gate.is_closed() && unfinished)
                {
                    self.ensure_loaded(config, &mut || {
                        for slot in &mut slots {
                            slot.drain_outbox();
                            if slot.is_closed() {
                                slot.cancel();
                            }
                        }
                        queue_waiting_commands(
                            cmd_rx,
                            &mut pending,
                            &mut shutdown_ack,
                            &mut cmd_closed,
                        );
                        drop_abandoned(&mut pending);
                        !has_work_for_model(&slots, &pending)
                    })
                } else {
                    Ok(false)
                };
                match loaded {
                    Ok(true) => {
                        if let Some(paused) = paused.take() {
                            self.resume_slots(config, paused, &mut slots);
                        }
                    }
                    Ok(false) => {
                        if !slots.iter().any(BatchSlot::needs_model)
                            && paused.as_mut().is_some_and(|p| p.since.take().is_some())
                        {
                            crate::metrics::record_suspend(&config.id, "client_gone");
                        }
                        if slots.iter().any(|s| !s.outbox.is_empty()) {
                            // Replies whose clients read slowly.
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        continue;
                    }
                    Err(e) => {
                        error!(model_id = %config.id, error = %e, "suspended replies cannot continue");
                        // The saved conversations go too: `file` may be stale.
                        if paused.take().is_some_and(|p| p.since.is_some()) {
                            crate::metrics::record_suspend(&config.id, "failed");
                        }
                        let again = || match &e {
                            EngineError::BackendDraining => EngineError::BackendDraining,
                            EngineError::ModelLoadFailed(m) => {
                                EngineError::ModelLoadFailed(m.clone())
                            }
                            other => EngineError::InferenceFailed(other.to_string()),
                        };
                        for slot in slots.iter_mut().filter(|s| s.needs_model()) {
                            slot.fail(again());
                        }
                        for cmd in pending.drain(..) {
                            reject_command(cmd, again());
                        }
                        continue;
                    }
                }
            }

            // 2. Admit pending requests into idle slots with zero-copy prefix forks.
            let mut admitted = false;
            while !pending.is_empty() && slots.iter().any(|s| matches!(s.phase, SlotPhase::Idle)) {
                let cmd = pending.pop_front().expect("checked non-empty");
                let LlamaState {
                    ctx,
                    model,
                    formatter,
                    ..
                } = self.state.as_mut().expect("loaded above");
                admitted = true;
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

            // Another model may take the memory here: each slot's tokens are
            // exactly its KV content, without drafts, and the pending token is
            // not decoded yet.
            let running = slots.iter().filter(|s| s.needs_model()).count();
            if admitted || running < last_running {
                suspend_refused = false;
            }
            last_running = running;
            slots_gate.set(
                self.limits.suspend_after.is_some()
                    && can_pause_slots(
                        suspend_refused,
                        slots.iter().filter_map(BatchSlot::uses_grammar),
                    ),
            );
            if self.gate.begin_suspend() {
                paused = self.suspend_slots(config, &mut slots, &mut slots_gate);
                if paused.is_some() {
                    continue;
                }
                suspend_refused = true;
            }

            let LlamaState {
                ctx,
                batch,
                piece_bytes,
                piece_buf,
                model,
                ..
            } = self.state.as_mut().expect("loaded above");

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
                    spec.propose(&slot.tokens, *pending_token, &ngram_pool, limit);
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
                if let SlotPhase::Prefill {
                    prompt,
                    cursor,
                    resume_pending,
                    ..
                } = &slot.phase
                    && slot.outbox.is_empty()
                {
                    let end = (*cursor + chunk_cap).min(prompt.len());
                    // After a pause the next token is known already.
                    let is_final = end == prompt.len() && resume_pending.is_none();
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
                        .filter(|(_, s)| matches!(s.phase, SlotPhase::Idle) && !s.tokens.is_empty())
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
                let SlotPhase::Prefill {
                    prompt,
                    cursor,
                    resume_pending,
                    ..
                } = &mut slot.phase
                else {
                    continue;
                };
                slot.tokens.extend_from_slice(&prompt[*cursor..new_cursor]);
                *cursor = new_cursor;
                if new_cursor < prompt.len() {
                    continue;
                }
                let resume_pending = *resume_pending;
                if let SlotPhase::Prefill { req, .. } =
                    std::mem::replace(&mut slot.phase, SlotPhase::Idle)
                {
                    slot.phase = SlotPhase::Decode {
                        pending_token: resume_pending.unwrap_or(LlamaToken(0)),
                        req,
                    };
                }
                // Without a row the pending token was sampled before a pause.
                if let Some(last_batch_idx) = maybe_last_batch_idx {
                    sample_targets.push((slot_idx, last_batch_idx));
                }
            }

            // 6. Sample each output row. A slot with a draft keeps going while
            //    the model agrees with it, so one pass can yield many tokens.
            for &(slot_idx, batch_idx) in &sample_targets {
                let slot = &mut slots[slot_idx];
                let drafted = match &mut slot.phase {
                    SlotPhase::Decode { req, .. } => req
                        .spec
                        .as_mut()
                        .map_or_else(Vec::new, |s| std::mem::take(&mut s.draft)),
                    _ => continue,
                };
                let decoded_len = slot.tokens.len() + drafted.len();

                let mut accepted = 0;
                while let SlotPhase::Decode { req, .. } = &mut slot.phase {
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
                        // A finished reply only has chunks left to deliver.
                        if matches!(slot.phase, SlotPhase::Decode { .. }) {
                            slot.fail(EngineError::InferenceFailed(
                                "this model cannot roll back rejected speculative tokens; set speculative_ngram = false".into(),
                            ));
                        }
                    }
                }

                match &mut slot.phase {
                    SlotPhase::Decode { req, .. } => {
                        if let Some(spec) = &mut req.spec {
                            spec.draft = drafted;
                            spec.record(accepted);
                            // A slot may sit out the next steps while its client
                            // reads. Only drafts in the batch may be left here.
                            spec.draft.clear();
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
    sampler: Sampler,
    decoder: encoding_rs::Decoder,
    text: ReplyText,
    completion_tokens: u32,
    spec: Option<Speculator>,
    /// The sampler points into the loaded model.
    uses_grammar: bool,
    admitted_tick: u64,
    responder: SlotResponder,
    _guard: Option<InFlightGuard>,
}

enum SlotPhase {
    Idle,
    Prefill {
        prompt: Vec<LlamaToken>,
        cursor: usize,
        /// Set when a running reply is read again after a pause: the token to
        /// go on with, already sampled and sent.
        resume_pending: Option<LlamaToken>,
        req: Box<SlotRequestState>,
    },
    Decode {
        pending_token: LlamaToken,
        req: Box<SlotRequestState>,
    },
    Finishing {
        chunks: tokio::sync::mpsc::Sender<ChatCompletionChunk>,
        done: tokio::sync::oneshot::Sender<Result<(), EngineError>>,
        /// Chunks are still to be delivered, so the model stays busy.
        _guard: Option<InFlightGuard>,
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

    /// `false` for finished replies too, which only have chunks to deliver.
    fn needs_model(&self) -> bool {
        matches!(
            self.phase,
            SlotPhase::Prefill { .. } | SlotPhase::Decode { .. }
        )
    }

    /// Whether the model could compute something for this slot now. A running
    /// reply gets no new token until its client has read the ones before.
    fn is_runnable(&self) -> bool {
        self.needs_model() && self.outbox.is_empty()
    }

    /// Whether the request in this slot still needs a grammar. `None` when idle.
    fn uses_grammar(&self) -> Option<bool> {
        match &self.phase {
            SlotPhase::Idle => None,
            SlotPhase::Prefill { req, .. } | SlotPhase::Decode { req, .. } => {
                Some(req.uses_grammar)
            }
            SlotPhase::Finishing { .. } => Some(false),
        }
    }

    /// The KV cache is empty after a pause: compute `computed`, the tokens this
    /// slot had, once more if its request goes on.
    fn read_again(&mut self, computed: Vec<LlamaToken>) {
        self.tokens.clear();
        self.phase = match std::mem::replace(&mut self.phase, SlotPhase::Idle) {
            SlotPhase::Prefill {
                prompt,
                resume_pending,
                req,
                ..
            } => SlotPhase::Prefill {
                prompt,
                cursor: 0,
                resume_pending,
                req,
            },
            SlotPhase::Decode { pending_token, req } => SlotPhase::Prefill {
                prompt: computed,
                cursor: 0,
                resume_pending: Some(pending_token),
                req,
            },
            other => other,
        };
    }

    fn drain_outbox(&mut self) {
        let chunks = match &self.phase {
            SlotPhase::Prefill { req, .. } | SlotPhase::Decode { req, .. } => {
                match &req.responder {
                    SlotResponder::Stream { chunks, .. } => chunks,
                    SlotResponder::Unary { .. } => return,
                }
            }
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
        req.completion_tokens += 1;
        let (text, stopped) = req.text.push(piece_buf, &req.stop);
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
            if !text.is_empty() {
                self.outbox
                    .push_back(batch_token_chunk(id, *created, model_id, text));
            }
        }
        if stopped {
            self.finish(FinishReason::Stop, false, tick);
            return false;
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
        let mut req = *req;
        if !canceled
            && let SlotResponder::Stream {
                id, created, model, ..
            } = &req.responder
        {
            let rest = req.text.flush();
            if !rest.is_empty() {
                self.outbox
                    .push_back(batch_token_chunk(id, *created, model, rest));
            }
        }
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
                            content: req.text.into_string(),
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
                    self.phase = SlotPhase::Finishing {
                        chunks,
                        done,
                        _guard: req._guard,
                    };
                    self.drain_outbox();
                } else {
                    self.outbox.clear();
                    let _ = done.send(Ok(()));
                }
            }
        }
    }
}

/// Whether a loaded model would have something to compute. A waiting request
/// counts only if a slot is free for it.
fn has_work_for_model(slots: &[BatchSlot], pending: &VecDeque<WorkerCommand>) -> bool {
    slots
        .iter()
        .any(|s| s.is_runnable() || (matches!(s.phase, SlotPhase::Idle) && !pending.is_empty()))
}

fn queue_command(
    cmd: WorkerCommand,
    pending: &mut VecDeque<WorkerCommand>,
    shutdown_ack: &mut Option<tokio::sync::oneshot::Sender<()>>,
) {
    match cmd {
        WorkerCommand::Load { .. } => error!("worker: received duplicate Load command"),
        WorkerCommand::Shutdown { ack } => {
            if shutdown_ack.is_none() {
                *shutdown_ack = Some(ack);
            } else {
                let _ = ack.send(());
            }
        }
        chat => pending.push_back(chat),
    }
}

/// Take over all commands that wait in the channel, without blocking.
fn queue_waiting_commands(
    cmd_rx: &mut tokio::sync::mpsc::Receiver<WorkerCommand>,
    pending: &mut VecDeque<WorkerCommand>,
    shutdown_ack: &mut Option<tokio::sync::oneshot::Sender<()>>,
    closed: &mut bool,
) {
    use tokio::sync::mpsc::error::TryRecvError;
    while !*closed {
        match cmd_rx.try_recv() {
            Ok(cmd) => queue_command(cmd, pending, shutdown_ack),
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Disconnected) => *closed = true,
        }
    }
}

/// Drop queued requests whose client left.
fn drop_abandoned(pending: &mut VecDeque<WorkerCommand>) {
    for _ in 0..pending.len() {
        match pending.pop_front() {
            Some(WorkerCommand::Chat { ack, .. }) if ack.is_closed() => {}
            Some(WorkerCommand::ChatStream { chunks, done, .. }) if chunks.is_closed() => {
                let _ = done.send(Ok(()));
            }
            Some(cmd) => pending.push_back(cmd),
            None => break,
        }
    }
}

fn reject_command(cmd: WorkerCommand, err: EngineError) {
    match cmd {
        WorkerCommand::Chat { ack, .. } => {
            let _ = ack.send(Err(err));
        }
        WorkerCommand::ChatStream { done, .. } => {
            let _ = done.send(Err(err));
        }
        WorkerCommand::Load { .. } | WorkerCommand::Shutdown { .. } => {}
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
    let (mut request, is_stream, unary_ack, stream_pair, guard) = match cmd {
        WorkerCommand::Chat {
            request,
            ack,
            guard,
        } => {
            if ack.is_closed() {
                return;
            }
            (request, false, Some(ack), None, guard)
        }
        WorkerCommand::ChatStream {
            request,
            chunks,
            done,
            guard,
        } => {
            if chunks.is_closed() {
                let _ = done.send(Ok(()));
                return;
            }
            (request, true, None, Some((chunks, done)), guard)
        }
        WorkerCommand::Load { .. } | WorkerCommand::Shutdown { .. } => return,
    };

    type UnaryAck = tokio::sync::oneshot::Sender<Result<ChatCompletionResponse, EngineError>>;
    type StreamReplyPair = (
        tokio::sync::mpsc::Sender<ChatCompletionChunk>,
        tokio::sync::oneshot::Sender<Result<(), EngineError>>,
    );

    let fail_early =
        |err: EngineError, unary_ack: Option<UnaryAck>, stream_pair: Option<StreamReplyPair>| {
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

    let uses_grammar = uses_grammar(&request);
    let sampler = match build_sampler(model, &request, config.seed) {
        Ok(s) => s,
        Err(e) => {
            fail_early(e, unary_ack, stream_pair);
            return;
        }
    };

    // Compute prefix match against all slots (idle + active donors).
    let partial_ok = can_use_partial_prefix(config, model);
    slot_idle_flags.clear();
    slot_lru_ticks.clear();
    let plan = {
        let mut refs: Vec<&[LlamaToken]> = Vec::with_capacity(slots.len());
        for s in slots.iter() {
            refs.push(s.tokens.as_slice());
            slot_idle_flags.push(matches!(s.phase, SlotPhase::Idle));
            slot_lru_ticks.push(s.last_used_tick);
        }
        pick_batch_slot_and_donor(&refs, slot_idle_flags, slot_lru_ticks, &tokens, partial_ok)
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

    // The state must end exactly where the prompt goes on. A hybrid model
    // reports the older of its two halves as the maximum and the newer one as
    // the minimum, so both are checked.
    if !partial_ok
        && prefix_len > 0
        && (ctx.kv_cache_seq_pos_max(dst_seq) + 1 != prefix_len as i32
            || ctx.kv_cache_seq_pos_min(dst_seq) >= prefix_len as i32)
    {
        warn!(model_id = %config.id, prefix_len, "copied state does not match its tokens; reading the whole prompt");
        let _ = ctx.clear_kv_cache_seq(Some(dst_seq as u32), None, None);
        slots[plan.dst_slot].tokens.clear();
        prefix_len = 0;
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
        resume_pending: None,
        req: Box::new(SlotRequestState {
            prompt_tokens: prompt_len as u32,
            max_tokens,
            stop: request.stop,
            sampler,
            decoder: encoding_rs::UTF_8.new_decoder(),
            text: ReplyText::default(),
            completion_tokens: 0,
            spec: speculator_for(config, model),
            uses_grammar,
            admitted_tick: tick,
            responder,
            _guard: guard,
        }),
    };
    if is_stream {
        dst.drain_outbox();
    }
}

enum Finish {
    Reason(FinishReason),
    Canceled,
}

/// One reply in progress, apart from the model that produces it: nothing here
/// points into the model, so it survives a suspend. (A grammar sampler does
/// point there, which is why such replies are never suspended.)
struct Reply<'a> {
    prompt_len: usize,
    context_size: usize,
    max_tokens: usize,
    stops: &'a [String],
    sampler: Sampler,
    spec: Option<Speculator>,
    decoder: encoding_rs::Decoder,
    text: ReplyText,
    completion_tokens: u32,
    /// Sampled and sent, but not yet decoded into the KV cache.
    pending_token: LlamaToken,
    finish: Option<Finish>,
}

impl Reply<'_> {
    /// Add one sampled token to the reply and make it the pending one. Returns
    /// `false` when that ended the reply (`finish` is set).
    fn emit(
        &mut self,
        token: LlamaToken,
        state: &mut LlamaState,
        on_event: &mut dyn FnMut(GenerationEvent<'_>) -> ControlFlow<()>,
    ) -> bool {
        if state.model.vocab().is_eog(token) {
            self.finish = Some(Finish::Reason(FinishReason::Stop));
            return false;
        }
        decode_piece(
            &state.model,
            token,
            &mut self.decoder,
            &mut state.piece_bytes,
            &mut state.piece_buf,
        );
        self.completion_tokens += 1;
        self.pending_token = token;

        let (text, stopped) = self.text.push(&state.piece_buf, self.stops);
        let event = if text.is_empty() {
            GenerationEvent::Waiting
        } else {
            GenerationEvent::Token { text }
        };
        if on_event(event).is_break() {
            self.finish = Some(Finish::Canceled);
        } else if stopped {
            self.finish = Some(Finish::Reason(FinishReason::Stop));
        } else if self.completion_tokens as usize >= self.max_tokens {
            self.finish = Some(Finish::Reason(FinishReason::Length));
        }
        self.finish.is_none()
    }

    fn into_result(
        mut self,
        on_event: &mut dyn FnMut(GenerationEvent<'_>) -> ControlFlow<()>,
    ) -> GenerationResult {
        let canceled = matches!(self.finish, Some(Finish::Canceled));
        if !canceled {
            let rest = self.text.flush();
            if !rest.is_empty() {
                let _ = on_event(GenerationEvent::Token { text: rest });
            }
        }
        GenerationResult {
            text: self.text.into_string(),
            prompt_tokens: self.prompt_len as u32,
            completion_tokens: self.completion_tokens,
            finish_reason: match self.finish {
                Some(Finish::Reason(reason)) => reason,
                _ => FinishReason::Length,
            },
            canceled,
        }
    }
}

impl LlamaState {
    /// Decode the pending token plus any drafted ones, and emit what follows.
    fn step(
        &mut self,
        reply: &mut Reply<'_>,
        on_event: &mut dyn FnMut(GenerationEvent<'_>) -> ControlFlow<()>,
    ) -> Result<(), EngineError> {
        let pos = self.cached_tokens.len();
        if pos >= reply.context_size {
            reply.finish = Some(Finish::Reason(FinishReason::Length));
            return Ok(());
        }

        let draft = match &mut reply.spec {
            Some(spec) => {
                let limit = choose_speculative_draft_cap(
                    usize::MAX,
                    reply.max_tokens - reply.completion_tokens as usize,
                    pos,
                    reply.context_size,
                    self.batch_capacity,
                );
                spec.propose(
                    &self.cached_tokens,
                    reply.pending_token,
                    &self.ngram_pool,
                    limit,
                );
                std::mem::take(&mut spec.draft)
            }
            None => Vec::new(),
        };

        self.batch.clear();
        let result = std::iter::once(&reply.pending_token)
            .chain(&draft)
            .enumerate()
            .try_for_each(|(i, &t)| self.batch.add(t, (pos + i) as i32, &[0], true))
            .map_err(|e| format!("failed to add token to batch: {e}"))
            .and_then(|()| {
                self.ctx
                    .decode(&mut self.batch)
                    .map_err(|e| format!("decode step failed: {e}"))
            });
        if let Err(e) = result {
            self.reset_kv_cache();
            return Err(EngineError::InferenceFailed(e));
        }
        self.cached_tokens.push(reply.pending_token);

        // Row `i` predicts the token after `draft[i - 1]`. Keep going while the
        // model picks what was drafted; the first disagreement, or the token
        // after the last draft, becomes the next pending token.
        let mut accepted = 0;
        loop {
            let token = reply.sampler.sample(&self.ctx, accepted as i32);
            let agreed = draft.get(accepted) == Some(&token);
            accepted += usize::from(agreed);
            if !reply.emit(token, self, on_event) || !agreed {
                break;
            }
            self.cached_tokens.push(token);
        }

        // Drop drafted tokens that are not part of the reply from the KV cache.
        let keep = self.cached_tokens.len();
        if keep < pos + 1 + draft.len()
            && !matches!(
                self.ctx
                    .clear_kv_cache_seq(Some(0), Some(keep as u32), None),
                Ok(true)
            )
        {
            self.reset_kv_cache();
            if reply.finish.is_none() {
                return Err(EngineError::InferenceFailed(
                    "this model cannot roll back rejected speculative tokens; set speculative_ngram = false".into(),
                ));
            }
        }
        if let Some(spec) = &mut reply.spec {
            spec.draft = draft;
            spec.record(accepted);
        }
        Ok(())
    }
}

impl LlamaAdapter {
    /// Generate until the reply ends, giving up the model in between when the
    /// scheduler asks for it.
    fn run_reply(
        &mut self,
        reply: &mut Reply<'_>,
        config: &ModelConfig,
        on_event: &mut dyn FnMut(GenerationEvent<'_>) -> ControlFlow<()>,
    ) -> Result<(), EngineError> {
        while reply.finish.is_none() {
            if self.gate.begin_suspend() {
                let mut client_gone = || on_event(GenerationEvent::Waiting).is_break();
                if !self.suspend_reply(config, &mut client_gone)? {
                    reply.finish = Some(Finish::Canceled);
                    break;
                }
            }
            let state = self.state.as_mut().expect("resumed or never suspended");
            state.step(reply, on_event)?;
        }
        Ok(())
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
        assert!(
            a.load(
                &minimal_cfg(),
                0,
                &[],
                llama_cpp_2::model::params::LlamaSplitMode::None
            )
            .is_ok()
        );
    }

    #[test]
    fn scripted_load_fails_when_step_requests() {
        let mut a = ScriptedAdapter::new(vec![ScriptStep::LoadFails("boom".into())]);
        let err = a
            .load(
                &minimal_cfg(),
                0,
                &[],
                llama_cpp_2::model::params::LlamaSplitMode::None,
            )
            .unwrap_err();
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
        a.load(
            &minimal_cfg(),
            0,
            &[],
            llama_cpp_2::model::params::LlamaSplitMode::None,
        )
        .unwrap();
        let mut events = Vec::new();
        let result = a
            .generate(&minimal_req(), &minimal_cfg(), &mut |e| {
                let GenerationEvent::Token { text } = e else {
                    return ControlFlow::Continue(());
                };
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
        a.load(
            &minimal_cfg(),
            0,
            &[],
            llama_cpp_2::model::params::LlamaSplitMode::None,
        )
        .unwrap();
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
        a.load(
            &minimal_cfg(),
            0,
            &[],
            llama_cpp_2::model::params::LlamaSplitMode::None,
        )
        .unwrap();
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
        assert_eq!(
            longest_common_prefix(&toks(&[1, 2, 3]), &toks(&[1, 2, 9])),
            2
        );
        assert_eq!(
            longest_common_prefix(&toks(&[1, 2, 3]), &toks(&[1, 2, 3])),
            3
        );
        assert_eq!(longest_common_prefix(&toks(&[4, 5]), &toks(&[1, 2, 3])), 0);
    }

    #[test]
    fn reusable_prefix_always_leaves_one_token_to_decode() {
        assert_eq!(reusable_prefix_len(&toks(&[1, 2, 3]), &toks(&[])), 0);
        assert_eq!(reusable_prefix_len(&toks(&[1, 2, 3]), &toks(&[1, 2, 3])), 2);
        assert_eq!(
            reusable_prefix_len(&toks(&[1, 2, 3]), &toks(&[1, 2, 3, 4])),
            3
        );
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

    fn snap(start: i32, len: usize) -> SavedSeq {
        SavedSeq {
            tokens: (start..start + len as i32).map(LlamaToken).collect(),
            _permit: None,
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
        assert!(
            cache
                .find_best_match(&(0..40).map(LlamaToken).collect::<Vec<_>>(), 0)
                .is_none()
        );
        assert!(
            cache
                .find_best_match(&(100..140).map(LlamaToken).collect::<Vec<_>>(), 0)
                .is_some()
        );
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
        assert_eq!(
            kv_cache_quant_to_llama(KvCacheQuant::Bf16),
            KvCacheType::BF16
        );
        assert_eq!(
            kv_cache_quant_to_llama(KvCacheQuant::Q8_0),
            KvCacheType::Q8_0
        );
        assert_eq!(
            kv_cache_quant_to_llama(KvCacheQuant::Q5_1),
            KvCacheType::Q5_1
        );
        assert_eq!(
            kv_cache_quant_to_llama(KvCacheQuant::Q5_0),
            KvCacheType::Q5_0
        );
        assert_eq!(
            kv_cache_quant_to_llama(KvCacheQuant::Q4_1),
            KvCacheType::Q4_1
        );
        assert_eq!(
            kv_cache_quant_to_llama(KvCacheQuant::Q4_0),
            KvCacheType::Q4_0
        );
        assert_eq!(
            kv_cache_quant_to_llama(KvCacheQuant::Iq4Nl),
            KvCacheType::IQ4_NL
        );
        assert_eq!(
            kv_cache_quant_to_llama(KvCacheQuant::Q4K),
            KvCacheType::Q4_K
        );
        assert_eq!(
            kv_cache_quant_to_llama(KvCacheQuant::Q5K),
            KvCacheType::Q5_K
        );
    }

    #[test]
    fn rope_scaling_maps_all_variants() {
        assert_eq!(
            rope_scaling_to_llama(RopeScalingMode::None),
            RopeScalingType::None
        );
        assert_eq!(
            rope_scaling_to_llama(RopeScalingMode::Linear),
            RopeScalingType::Linear
        );
        assert_eq!(
            rope_scaling_to_llama(RopeScalingMode::Yarn),
            RopeScalingType::Yarn
        );
    }

    #[test]
    fn hostile_schemas_are_refused_and_deep_ones_fit_the_stack() {
        let convert = |schema: serde_json::Value| {
            resolve_grammar_gbnf(Some(&ResponseFormat::JsonSchema {
                json_schema: serde_json::from_value(
                    serde_json::json!({"name": "s", "schema": schema}),
                )
                .unwrap(),
            }))
        };
        // Overflowed the stack inside llama.cpp, which no `catch` survives.
        assert!(
            convert(serde_json::json!({
                "allOf": [{"$ref": "#/$defs/a"}],
                "$defs": {"a": {"$ref": "#/$defs/a"}},
            }))
            .is_err()
        );

        // Close to the limit: 380 nested definitions.
        let mut defs = serde_json::Map::new();
        for i in 0..380 {
            defs.insert(
                format!("d{i}"),
                serde_json::json!({"type": "object", "properties":
                    {"x": {"$ref": format!("#/$defs/d{}", i + 1)}}}),
            );
        }
        defs.insert("d380".into(), serde_json::json!({"type": "string"}));
        assert!(convert(serde_json::json!({"$ref": "#/$defs/d0", "$defs": defs})).is_ok());
    }

    #[test]
    fn resolve_grammar_handles_text_json_object_and_schema() {
        use crate::api::types::JsonSchemaSpec;
        assert!(resolve_grammar_gbnf(None).unwrap().is_none());
        assert!(
            resolve_grammar_gbnf(Some(&ResponseFormat::Text))
                .unwrap()
                .is_none()
        );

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
        assert_eq!(
            find_ngram_draft(&toks(&[1, 2, 3, 1, 2, 3]), 3, 0),
            toks(&[])
        );
        assert_eq!(
            find_ngram_draft(&toks(&[1, 2, 3, 4, 5, 6, 7]), 3, 4),
            toks(&[])
        );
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
        let mut cfg: ModelConfig = toml::from_str("id = \"m\"\nbackend = \"local\"").unwrap();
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
        assert_eq!(
            count_accepted_draft(&toks(&[1, 2, 3]), &toks(&[1, 2, 3])),
            3
        );
        assert_eq!(
            count_accepted_draft(&toks(&[1, 2, 3]), &toks(&[1, 2, 9])),
            2
        );
        assert_eq!(
            count_accepted_draft(&toks(&[1, 2, 3]), &toks(&[9, 2, 3])),
            0
        );
        assert_eq!(
            count_accepted_draft(&toks(&[1, 2]), &toks(&[1, 2, 3, 4])),
            2
        );
        assert_eq!(
            count_accepted_draft(&toks(&[1, 2, 3, 4]), &toks(&[1, 2])),
            2
        );
    }

    #[test]
    fn choose_speculative_draft_cap_respects_all_limits() {
        assert_eq!(
            choose_speculative_draft_cap(SPEC_MAX_DRAFT, 100, 10, 4096, 2048),
            SPEC_MAX_DRAFT
        );
        assert_eq!(choose_speculative_draft_cap(12, 100, 10, 4096, 2048), 12);
        assert_eq!(
            choose_speculative_draft_cap(SPEC_MAX_DRAFT, 1, 10, 4096, 2048),
            0
        );
        assert_eq!(
            choose_speculative_draft_cap(SPEC_MAX_DRAFT, 3, 10, 4096, 2048),
            2
        );
        assert_eq!(
            choose_speculative_draft_cap(SPEC_MAX_DRAFT, 100, 4095, 4096, 2048),
            0
        );
        assert_eq!(
            choose_speculative_draft_cap(SPEC_MAX_DRAFT, 100, 4093, 4096, 2048),
            2
        );
        assert_eq!(
            choose_speculative_draft_cap(SPEC_MAX_DRAFT, 100, 10, 4096, 1),
            0
        );
        assert_eq!(
            choose_speculative_draft_cap(SPEC_MAX_DRAFT, 100, 10, 4096, 4),
            3
        );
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
        assert!(
            pick_batch_slot_and_donor(&refs, &[false, false, false], &[1, 2, 3], &query, true)
                .is_none()
        );

        // Idle slot 0 matches 5 (leaves >= 1 token of 6-token query) -> in-place reuse.
        let plan = pick_batch_slot_and_donor(&refs, &[true, true, true], &[10, 5, 1], &query, true)
            .unwrap();
        assert_eq!(
            plan,
            SlotAdmissionPlan {
                dst_slot: 0,
                donor_slot: Some(0),
                prefix_len: 5,
            }
        );

        // Active slot 0 has strictly longer match (5 vs idle slot 1's 3) -> fork onto LRU idle slot 2.
        let plan =
            pick_batch_slot_and_donor(&refs, &[false, true, true], &[10, 8, 2], &query, true)
                .unwrap();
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
            pick_batch_slot_and_donor(&refs, &[false, true, true], &[10, 8, 2], &unrelated, true)
                .unwrap();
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
    fn pick_batch_slot_and_donor_needs_a_complete_match_without_partial_prefixes() {
        let query = toks(&[1, 2, 3, 4, 5, 6]);
        let partial = toks(&[1, 2, 3, 9]);
        let whole = toks(&[1, 2, 3, 4]);
        let none = SlotAdmissionPlan {
            dst_slot: 1,
            donor_slot: None,
            prefix_len: 0,
        };

        // Neither an active nor an idle slot may be cut back or copied in part,
        // not even by the one token an identical prompt has to decode again.
        for other in [&partial, &query] {
            for idle in [false, true] {
                let refs = [other.as_slice(), &[]];
                let plan = pick_batch_slot_and_donor(&refs, &[idle, true], &[2, 1], &query, false)
                    .unwrap();
                assert_eq!(plan, none);
            }
        }

        // A slot the prompt continues is used, in place or as a donor.
        let refs = [whole.as_slice(), partial.as_slice()];
        for (idle, dst_slot) in [(true, 0), (false, 1)] {
            let plan =
                pick_batch_slot_and_donor(&refs, &[idle, true], &[2, 1], &query, false).unwrap();
            assert_eq!(
                plan,
                SlotAdmissionPlan {
                    dst_slot,
                    donor_slot: Some(0),
                    prefix_len: 4,
                }
            );
        }
    }

    fn slot_request(uses_grammar: bool) -> Box<SlotRequestState> {
        let (ack, _) = tokio::sync::oneshot::channel();
        Box::new(SlotRequestState {
            prompt_tokens: 0,
            max_tokens: 1,
            stop: Vec::new(),
            sampler: LlamaSampler::greedy(),
            decoder: encoding_rs::UTF_8.new_decoder(),
            text: ReplyText::default(),
            completion_tokens: 0,
            spec: None,
            uses_grammar,
            admitted_tick: 0,
            responder: SlotResponder::Unary {
                id: String::new(),
                created: 0,
                model: String::new(),
                ack,
            },
            _guard: None,
        })
    }

    fn slot_in(phase: SlotPhase) -> BatchSlot {
        BatchSlot {
            phase,
            ..BatchSlot::new(0)
        }
    }

    #[test]
    fn slots_report_whether_they_hold_the_model() {
        let decode = |uses_grammar| {
            slot_in(SlotPhase::Decode {
                pending_token: LlamaToken(1),
                req: slot_request(uses_grammar),
            })
        };
        let prefill = |uses_grammar| {
            slot_in(SlotPhase::Prefill {
                prompt: toks(&[1]),
                cursor: 0,
                resume_pending: None,
                req: slot_request(uses_grammar),
            })
        };
        let finishing = slot_in(SlotPhase::Finishing {
            chunks: tokio::sync::mpsc::channel(1).0,
            done: tokio::sync::oneshot::channel().0,
            _guard: None,
        });
        assert_eq!(slot_in(SlotPhase::Idle).uses_grammar(), None);
        assert_eq!(finishing.uses_grammar(), Some(false));
        assert!(!finishing.needs_model());
        for uses_grammar in [false, true] {
            for slot in [decode(uses_grammar), prefill(uses_grammar)] {
                assert_eq!(slot.uses_grammar(), Some(uses_grammar));
                assert!(slot.needs_model());
            }
        }
        // A reply that its client does not read is unfinished, but the model
        // can do nothing for it. A waiting request needs a free slot.
        let none = VecDeque::new();
        let waiting = VecDeque::from([WorkerCommand::Shutdown {
            ack: tokio::sync::oneshot::channel().0,
        }]);
        let mut unread = decode(false);
        unread.outbox.push_back(batch_token_chunk("", 0, "", "x"));
        assert!(unread.needs_model() && !unread.is_runnable());
        assert!(decode(false).is_runnable() && prefill(false).is_runnable());
        assert!(!finishing.is_runnable());
        let mut slots = vec![unread, finishing];
        assert!(!has_work_for_model(&slots, &none));
        assert!(!has_work_for_model(&slots, &waiting), "no slot is free");
        slots.push(slot_in(SlotPhase::Idle));
        assert!(!has_work_for_model(&slots, &none));
        assert!(has_work_for_model(&slots, &waiting));
        slots.push(decode(false));
        assert!(has_work_for_model(&slots, &none));
        let finishing = slots.swap_remove(1);

        // Only delivering, or next to a running reply: both may pause.
        let can_pause = |slots: &[BatchSlot]| {
            can_pause_slots(false, slots.iter().filter_map(BatchSlot::uses_grammar))
        };
        assert!(!can_pause(&[slot_in(SlotPhase::Idle)]));
        assert!(can_pause(&[slot_in(SlotPhase::Idle), finishing]));
        assert!(can_pause(&[decode(false), prefill(false)]));
        assert!(!can_pause(&[decode(false), prefill(true)]));
    }

    #[test]
    fn a_reply_is_read_again_without_losing_its_next_token() {
        // Running: everything computed so far is the prompt, the token that was
        // sent already comes next.
        let mut slot = slot_in(SlotPhase::Decode {
            pending_token: LlamaToken(9),
            req: slot_request(false),
        });
        slot.prompt_len = 2;
        slot.read_again(toks(&[1, 2, 3]));
        let expect = |slot: &BatchSlot, tokens: &[i32], pending: Option<i32>| {
            assert!(slot.tokens.is_empty());
            let SlotPhase::Prefill {
                prompt,
                cursor: 0,
                resume_pending,
                ..
            } = &slot.phase
            else {
                panic!("expected a prefill from the start");
            };
            assert_eq!(*prompt, toks(tokens));
            assert_eq!(*resume_pending, pending.map(LlamaToken));
        };
        expect(&slot, &[1, 2, 3], Some(9));
        assert_eq!(slot.prompt_len, 2);
        // Paused again before that was done.
        slot.read_again(toks(&[1]));
        expect(&slot, &[1, 2, 3], Some(9));

        // Still reading its prompt: starts over, nothing was sampled yet.
        let mut slot = slot_in(SlotPhase::Prefill {
            prompt: toks(&[4, 5, 6]),
            cursor: 2,
            resume_pending: None,
            req: slot_request(false),
        });
        slot.read_again(toks(&[4, 5]));
        expect(&slot, &[4, 5, 6], None);

        let mut idle = slot_in(SlotPhase::Idle);
        idle.tokens = toks(&[1, 2]);
        idle.read_again(toks(&[1, 2]));
        assert!(idle.tokens.is_empty() && matches!(idle.phase, SlotPhase::Idle));
    }

    #[test]
    fn prefill_chunk_cap_protects_active_decode_latency() {
        assert_eq!(prefill_chunk_cap(1024, false), 1024);
        assert_eq!(
            prefill_chunk_cap(1024, true),
            BATCH_PREFILL_CHUNK_WITH_DECODE
        );
        assert_eq!(prefill_chunk_cap(64, true), 64);
        assert_eq!(prefill_chunk_cap(0, true), 0);
    }
}
