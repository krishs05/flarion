//! Picks the next token from the model's logits.
//!
//! llama.cpp copies and partly sorts the whole vocabulary for every token, even
//! for the most common settings: greedy, and `top_p` without `top_k`. Both have
//! a fast path here that looks at the logits in place. It picks the same tokens
//! and leaves the random draw to llama.cpp, so seeds keep their meaning.

use std::cmp::Ordering;

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::token::data::LlamaTokenData;
use llama_cpp_2::token::data_array::LlamaTokenDataArray;

use crate::api::types::ChatCompletionRequest;
use crate::error::EngineError;

use super::inference::{resolve_grammar_gbnf, uses_grammar};

/// How a request picks its tokens.
///
/// `Greedy` and `Nucleus` hold no pointer into the model, so they survive a
/// suspend, which frees the model. Only `Chain` can contain a grammar, and only
/// a grammar points into the model (see `uses_grammar`).
pub(super) enum Sampler {
    /// The highest logit.
    Greedy,
    /// Temperature and `top_p`, nothing else.
    Nucleus(Nucleus),
    /// Everything else: llama.cpp's own samplers.
    Chain(LlamaSampler),
}

impl Sampler {
    /// Pick a token from output row `idx` and accept it into the sampler state.
    pub(super) fn sample(&mut self, ctx: &LlamaContext<'_>, idx: i32) -> LlamaToken {
        match self {
            Sampler::Greedy => token(argmax(ctx.get_logits_ith(idx))),
            Sampler::Nucleus(nucleus) => nucleus.sample(ctx.get_logits_ith(idx)),
            Sampler::Chain(chain) => chain.sample(ctx, idx),
        }
    }
}

pub(super) fn build_sampler(
    model: &LlamaModel,
    request: &ChatCompletionRequest,
    config_seed: Option<u32>,
) -> Result<Sampler, EngineError> {
    let seed = request
        .seed
        .or(config_seed)
        .unwrap_or_else(|| uuid::Uuid::new_v4().as_u128() as u32);
    Ok(match Kind::of(request) {
        Kind::Greedy => Sampler::Greedy,
        Kind::Nucleus => Sampler::Nucleus(Nucleus::new(request.temperature, request.top_p, seed)),
        Kind::Chain => Sampler::Chain(build_chain(model, request, seed)?),
    })
}

/// Which `Sampler` a request gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Greedy,
    Nucleus,
    Chain,
}

impl Kind {
    fn of(request: &ChatCompletionRequest) -> Self {
        if uses_grammar(request) || penalties(request).is_some() {
            return Kind::Chain;
        }
        if request.temperature <= 0.0 {
            return Kind::Greedy;
        }
        // With `top_p >= 1` llama.cpp draws in vocabulary order, not sorted.
        let nucleus = request.temperature > 0.0
            && request.top_p > 0.0
            && request.top_p < 1.0
            && request.top_k.is_none_or(|k| k <= 0)
            && request.min_p.is_none_or(|p| p <= 0.0);
        if nucleus { Kind::Nucleus } else { Kind::Chain }
    }
}

/// Repeat, frequency and presence penalty, if any of them does something.
fn penalties(request: &ChatCompletionRequest) -> Option<(f32, f32, f32)> {
    let repeat = request.repeat_penalty.unwrap_or(1.0);
    let frequency = request.frequency_penalty.unwrap_or(0.0);
    let presence = request.presence_penalty.unwrap_or(0.0);
    ((repeat - 1.0).abs() > f32::EPSILON || frequency != 0.0 || presence != 0.0)
        .then_some((repeat, frequency, presence))
}

fn build_chain(
    model: &LlamaModel,
    request: &ChatCompletionRequest,
    seed: u32,
) -> Result<LlamaSampler, EngineError> {
    let mut samplers: Vec<LlamaSampler> = Vec::with_capacity(6);

    if let Some(gbnf) = resolve_grammar_gbnf(request.response_format.as_ref())? {
        let grammar_sampler = LlamaSampler::grammar(model, &gbnf, "root").map_err(|e| {
            EngineError::InferenceFailed(format!("failed to initialize grammar sampler: {e}"))
        })?;
        samplers.push(grammar_sampler);
    }

    if let Some((repeat, frequency, presence)) = penalties(request) {
        samplers.push(LlamaSampler::penalties(
            model.vocab().n_tokens(),
            64,
            repeat,
            frequency,
            presence,
        ));
    }

    if request.temperature <= 0.0 {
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

    samplers.push(LlamaSampler::temp(request.temperature));
    samplers.push(LlamaSampler::dist(seed));

    Ok(LlamaSampler::chain(samplers, true))
}

/// `top_p` and temperature without sorting the vocabulary.
pub(super) struct Nucleus {
    top_p: f32,
    /// Temperature and the random draw. The only random generator, also for
    /// tokens that take the fallback.
    tail: LlamaSampler,
    /// Kept between tokens to reuse the allocation.
    candidates: Vec<LlamaTokenData>,
    /// llama.cpp's `top_p`, for logits the fast path cannot handle.
    fallback: Option<LlamaSampler>,
}

impl Nucleus {
    fn new(temperature: f32, top_p: f32, seed: u32) -> Self {
        Self {
            top_p,
            tail: LlamaSampler::chain(
                [LlamaSampler::temp(temperature), LlamaSampler::dist(seed)],
                true,
            ),
            candidates: Vec::new(),
            fallback: None,
        }
    }

    fn sample(&mut self, logits: &[f32]) -> LlamaToken {
        let mut candidates = std::mem::take(&mut self.candidates);
        let selected = select_nucleus(logits, self.top_p, &mut candidates);
        let mut array = LlamaTokenDataArray::new(candidates, selected);
        if !selected {
            array.data.clear();
            array
                .data
                .extend((0..logits.len()).map(|i| LlamaTokenData::new(token(i), logits[i], 0.0)));
            let top_p = self.top_p;
            self.fallback
                .get_or_insert_with(|| LlamaSampler::top_p(top_p, 1))
                .apply(&mut array);
        }
        self.tail.apply(&mut array);
        let picked = array.selected_token();
        self.candidates = array.data;
        picked.expect("dist selects one of at least one candidate")
    }
}

fn token(index: usize) -> LlamaToken {
    LlamaToken(index as i32)
}

/// Fill `out` with the most likely tokens, best first, whose probabilities add
/// up to `top_p`. False if a logit is NaN or the highest one is not finite.
fn select_nucleus(logits: &[f32], top_p: f32, out: &mut Vec<LlamaTokenData>) -> bool {
    out.clear();
    let max = max_logit(logits);
    if !max.is_finite() {
        return false;
    }
    let total = sum_exp(logits, max);
    if !total.is_finite() {
        return false;
    }

    // Usually a handful of tokens near the maximum are enough, so look at
    // those first. The margin covers the rounding of the two sums.
    let top_p = f64::from(top_p);
    let needed = top_p * total * (1.0 + 1e-6);
    for window in [4.0, 8.0, 12.0, 20.0, f32::INFINITY] {
        out.clear();
        if collect(logits, max, max - window, out) >= needed {
            break;
        }
    }

    out.sort_unstable_by(|a, b| {
        b.logit()
            .partial_cmp(&a.logit())
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.id().cmp(&b.id()))
    });
    let mut cumulative = 0.0;
    let reached = out.iter().position(|c| {
        cumulative += f64::from(c.p()) / total;
        cumulative >= top_p
    });
    if let Some(last) = reached {
        out.truncate(last + 1);
    }
    !out.is_empty()
}

/// Values handled at once by the loops below. They are plain Rust in a shape
/// the compiler turns into vector code.
const LANES: usize = 16;

/// Compile a scan twice on x86, for the baseline and for AVX2, and pick at run
/// time. Other targets have vector units in their baseline (NEON). Every
/// version computes exactly the same result.
macro_rules! vectorized {
    ($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $scan:ident;) => {
        $(#[$doc])*
        fn $name($($arg: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn avx2($($arg: $ty),*) -> $ret {
                    $scan($($arg),*)
                }
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: the CPU has AVX2, checked in the line above.
                    return unsafe { avx2($($arg),*) };
                }
            }
            $scan($($arg),*)
        }
    };
}

vectorized! {
    /// Highest logit, ignoring NaN. Negative infinity if there is none.
    fn max_logit(logits: &[f32]) -> f32 = max_scan;
}

vectorized! {
    /// Sum of `exp(logit - max)`. NaN if any logit is NaN.
    fn sum_exp(logits: &[f32], max: f32) -> f64 = sum_exp_scan;
}

vectorized! {
    /// Index of the first logit of at least `min`.
    fn first_from(logits: &[f32], min: f32) -> Option<usize> = first_from_scan;
}

vectorized! {
    /// Append all tokens with a logit of at least `min`, with `exp(logit - max)`
    /// as their weight. Returns the sum of the weights.
    fn collect(logits: &[f32], max: f32, min: f32, out: &mut Vec<LlamaTokenData>) -> f64 = collect_scan;
}

/// First index of the highest logit, like llama.cpp's greedy sampler. That one
/// starts at index 0 and moves only to higher values, so it stays there if the
/// first logit is NaN.
fn argmax(logits: &[f32]) -> usize {
    if logits.first().is_none_or(|l| l.is_nan()) {
        return 0;
    }
    first_from(logits, max_logit(logits)).unwrap_or(0)
}

#[inline(always)]
fn max_scan(logits: &[f32]) -> f32 {
    let (chunks, rest) = logits.as_chunks::<LANES>();
    let mut max = [f32::NEG_INFINITY; LANES];
    for chunk in chunks {
        for (m, &l) in max.iter_mut().zip(chunk) {
            *m = if l > *m { l } else { *m };
        }
    }
    max.iter()
        .chain(rest)
        .fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a })
}

#[inline(always)]
fn sum_exp_scan(logits: &[f32], max: f32) -> f64 {
    // Two loops per block are faster than one that also widens to f64.
    let mut block = [0.0f32; 256];
    let mut sums = [0.0f64; 8];
    let mut tail = 0.0;
    for logits in logits.chunks(block.len()) {
        let powers = &mut block[..logits.len()];
        for (power, &l) in powers.iter_mut().zip(logits) {
            *power = exp_approx(l - max);
        }
        let (chunks, rest) = powers.as_chunks::<8>();
        for chunk in chunks {
            for (sum, &power) in sums.iter_mut().zip(chunk) {
                *sum += f64::from(power);
            }
        }
        tail += rest.iter().copied().map(f64::from).sum::<f64>();
    }
    sums.iter().sum::<f64>() + tail
}

#[inline(always)]
fn first_from_scan(logits: &[f32], min: f32) -> Option<usize> {
    let (chunks, _) = logits.as_chunks::<LANES>();
    let skipped = chunks
        .iter()
        .take_while(|chunk| !any_from(chunk, min))
        .count();
    let start = skipped * LANES;
    logits[start..]
        .iter()
        .position(|&l| l >= min)
        .map(|i| start + i)
}

#[inline(always)]
fn collect_scan(logits: &[f32], max: f32, min: f32, out: &mut Vec<LlamaTokenData>) -> f64 {
    let mut mass = 0.0;
    for (c, chunk) in logits.chunks(LANES).enumerate() {
        if let Ok(full) = <&[f32; LANES]>::try_from(chunk)
            && !any_from(full, min)
        {
            continue;
        }
        for (i, &logit) in chunk.iter().enumerate() {
            if logit >= min {
                let p = (logit - max).exp();
                mass += f64::from(p);
                out.push(LlamaTokenData::new(token(c * LANES + i), logit, p));
            }
        }
    }
    mass
}

#[inline(always)]
fn any_from(chunk: &[f32; LANES], min: f32) -> bool {
    let mut any = false;
    for &l in chunk {
        any |= l >= min;
    }
    any
}

/// `exp(x)` for `x <= 0` with a relative error below 1e-6, without a call that
/// would keep the loop from being vectorized. Below -87 it stays at `exp(-87)`,
/// which is nothing next to the maximum's 1. NaN stays NaN.
#[inline(always)]
fn exp_approx(x: f32) -> f32 {
    // Adding this rounds to a whole number and leaves it in the lowest bits.
    const ROUND: f32 = 12_582_912.0; // 1.5 * 2^23
    let x = if x < -87.0 { -87.0 } else { x };
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    // x = n * ln 2 + r, with ln 2 in two parts to keep r exact
    let r = x - n * 0.693_145_75 - n * 1.428_606_8e-6;
    let mut p = 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    p * f32::from_bits(shifted.to_bits().wrapping_add(127) << 23) // times 2^n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that look like logits: a bell curve, or a few high peaks on it.
    fn random_logits(rng: &mut Rng, len: usize, spread: f32) -> Vec<f32> {
        (0..len)
            .map(|_| (0..4).map(|_| rng.unit() - 0.5).sum::<f32>() * spread)
            .collect()
    }

    /// Small generator for repeatable tests (xorshift).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    const LENGTHS: [usize; 10] = [1, 7, 8, 9, 15, 16, 17, 1000, 151_936, 151_943];

    #[test]
    fn scans_match_plain_loops() {
        let mut rng = Rng(42);
        for len in LENGTHS {
            for spread in [0.5, 5.0, 60.0, 400.0] {
                let logits = random_logits(&mut rng, len, spread);
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(max_logit(&logits), max);
                assert_eq!(max_scan(&logits), max);
                let first = logits.iter().position(|&l| l == max).unwrap();
                assert_eq!(argmax(&logits), first);

                let exact: f64 = logits.iter().map(|&l| f64::from(l - max).exp()).sum();
                let sum = sum_exp(&logits, max);
                assert!(
                    (sum / exact - 1.0).abs() < 1e-5,
                    "{len} {spread}: {sum} {exact}"
                );
                assert_eq!(sum, sum_exp_scan(&logits, max));

                let min = max - spread / 4.0;
                let mut out = Vec::new();
                let mass = collect(&logits, max, min, &mut out);
                let expected: Vec<usize> = (0..len).filter(|&i| logits[i] >= min).collect();
                assert_eq!(ids(&out), expected);
                let exact: f64 = expected
                    .iter()
                    .map(|&i| f64::from(logits[i] - max).exp())
                    .sum();
                assert!((mass / exact - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn exp_is_accurate() {
        for i in 0..=870_000 {
            let x = -(i as f32) / 10_000.0;
            let exact = f64::from(x).exp();
            assert!((f64::from(exp_approx(x)) / exact - 1.0).abs() < 1e-6, "{x}");
        }
    }

    #[test]
    fn argmax_takes_the_first_of_equal_logits() {
        for len in LENGTHS {
            for first in [0, len / 3, len / 2, len - 1] {
                let mut logits = vec![-3.0; len];
                logits[first] = 2.5;
                logits[len - 1] = 2.5;
                assert_eq!(argmax(&logits), first);
            }
            assert_eq!(argmax(&vec![f32::NEG_INFINITY; len]), 0);
        }
    }

    /// llama.cpp's rule for greedy, NaN included.
    fn plain_argmax(logits: &[f32]) -> usize {
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        best
    }

    #[test]
    fn unusable_logits_take_the_fallback() {
        let mut rng = Rng(7);
        for len in LENGTHS {
            for at in [0, len / 2, len - 1] {
                for bad in [f32::NAN, f32::INFINITY] {
                    let mut logits = random_logits(&mut rng, len, 5.0);
                    logits[at] = bad;
                    assert_eq!(argmax(&logits), plain_argmax(&logits));
                    assert!(
                        !select_nucleus(&logits, 0.9, &mut Vec::new()),
                        "{len} {at} {bad}"
                    );
                }
            }
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let logits = vec![bad; len];
                assert_eq!(argmax(&logits), 0);
                assert!(!select_nucleus(&logits, 0.9, &mut Vec::new()));
            }
        }
        assert!(!select_nucleus(&[], 0.9, &mut Vec::new()));
        // A masked token is no reason to give up.
        let mut out = Vec::new();
        assert!(select_nucleus(
            &[f32::NEG_INFINITY, 1.0, 0.0],
            0.99,
            &mut out
        ));
        assert_eq!(ids(&out), [1, 2]);
    }

    #[test]
    fn the_fallback_samples_with_the_same_generator() {
        let mut nucleus = Nucleus::new(0.7, 0.9, 1);
        assert!(nucleus.sample(&[0.0, f32::INFINITY, 0.0]).0 < 3);
        assert!(nucleus.fallback.is_some());
        // Both paths draw once per token: after a fallback token the sequence
        // goes on where a chain of llama.cpp's samplers would be.
        let mut rng = Rng(3);
        let mut chain = LlamaSampler::chain(
            [
                LlamaSampler::top_p(0.9, 1),
                LlamaSampler::temp(0.7),
                LlamaSampler::dist(1),
            ],
            true,
        );
        let mut plain = |logits: &[f32]| {
            let data = (0..logits.len()).map(|i| LlamaTokenData::new(token(i), logits[i], 0.0));
            let mut array = LlamaTokenDataArray::from_iter(data, false);
            array.apply_sampler(&mut chain);
            array.selected_token().unwrap()
        };
        plain(&[0.0, 1.0, 0.0]);
        for _ in 0..200 {
            let logits = random_logits(&mut rng, 2000, 20.0);
            assert_eq!(nucleus.sample(&logits), plain(&logits));
        }
    }

    fn ids(data: &[LlamaTokenData]) -> Vec<usize> {
        data.iter().map(|c| c.id().0 as usize).collect()
    }

    /// `top_p` the obvious way: sort everything, add up.
    fn plain_nucleus(logits: &[f32], top_p: f32) -> Vec<usize> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f64> = logits.iter().map(|&l| f64::from(l - max).exp()).collect();
        let total: f64 = p.iter().sum();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap()); // stable
        let mut cumulative = 0.0;
        let keep = order.iter().position(|&i| {
            cumulative += p[i] / total;
            cumulative >= f64::from(top_p)
        });
        order.truncate(keep.map_or(order.len(), |k| k + 1));
        order
    }

    #[test]
    fn nucleus_keeps_what_sorting_everything_keeps() {
        let mut rng = Rng(11);
        let mut out = Vec::new();
        for case in 0..200 {
            let len = [5, 300, 5_003, 40_000][case % 4];
            // From nearly uniform to a single dominant token.
            let spread = [0.1, 2.0, 12.0, 50.0, 200.0][case % 5];
            let mut logits = random_logits(&mut rng, len, spread);
            if case % 3 == 0 {
                // Equal logits are kept in token order.
                logits
                    .iter_mut()
                    .for_each(|l| *l = (*l * 4.0).round() / 4.0);
            }
            for top_p in [0.1, 0.5, 0.9, 0.99] {
                assert!(select_nucleus(&logits, top_p, &mut out));
                assert_eq!(
                    ids(&out),
                    plain_nucleus(&logits, top_p),
                    "case {case}, top_p {top_p}"
                );
            }
        }
    }

    #[test]
    fn requests_get_the_right_sampler() {
        use Kind::{Chain, Greedy, Nucleus};
        for (fields, expected) in [
            (r#"{}"#, Nucleus),
            (r#"{"temperature": 1.5, "top_p": 0.2, "seed": 3}"#, Nucleus),
            (r#"{"top_k": 0, "min_p": 0.0}"#, Nucleus),
            (r#"{"top_k": -1}"#, Nucleus),
            (
                r#"{"repeat_penalty": 1.0, "presence_penalty": 0.0}"#,
                Nucleus,
            ),
            (r#"{"response_format": {"type": "text"}}"#, Nucleus),
            (r#"{"temperature": 0}"#, Greedy),
            (
                r#"{"temperature": 0, "top_k": 40, "min_p": 0.1, "top_p": 1}"#,
                Greedy,
            ),
            (r#"{"top_k": 40}"#, Chain),
            (r#"{"min_p": 0.05}"#, Chain),
            (r#"{"top_p": 1.0}"#, Chain),
            (r#"{"top_p": 0.0}"#, Chain),
            (r#"{"repeat_penalty": 1.1}"#, Chain),
            (r#"{"frequency_penalty": 0.5}"#, Chain),
            (r#"{"presence_penalty": 0.5}"#, Chain),
            (r#"{"response_format": {"type": "json_object"}}"#, Chain),
            (r#"{"temperature": 0, "repeat_penalty": 1.1}"#, Chain),
            (
                r#"{"temperature": 0, "response_format": {"type": "json_object"}}"#,
                Chain,
            ),
        ] {
            let mut json: serde_json::Value = serde_json::from_str(fields).unwrap();
            json["model"] = "m".into();
            json["messages"] = serde_json::json!([{"role": "user", "content": "Hi"}]);
            let request: ChatCompletionRequest = serde_json::from_value(json).unwrap();
            assert_eq!(Kind::of(&request), expected, "{fields}");
        }
    }

    /// 5,000 tokens of real text, old and new sampler side by side on the same
    /// logits. Needs a small GGUF file and a few minutes:
    /// `FLARION_TEST_GGUF=/path/model.gguf cargo test --release --lib real_logits -- --nocapture`.
    /// Passes without doing anything when the variable is not set.
    #[test]
    fn fast_paths_match_llama_cpp_on_real_logits() {
        use std::num::NonZeroU32;
        use std::time::{Duration, Instant};

        use llama_cpp_2::context::params::LlamaContextParams;
        use llama_cpp_2::llama_batch::LlamaBatch;
        use llama_cpp_2::model::params::LlamaModelParams;

        const STEPS: usize = 5000;
        const TOPICS: [&str; 5] = [
            "the history of lighthouses",
            "how bread rises",
            "a Python class for a bank account",
            "the fall of Rome",
            "a poem about winter, then its German translation",
        ];
        let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
            eprintln!("skipped: FLARION_TEST_GGUF is not set");
            return;
        };
        let backend = super::super::inference::llama_cpp_backend().unwrap();
        let params = LlamaModelParams::default().with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(backend, path, &params).unwrap();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get() as i32);
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(1024))
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        let mut ctx = model.new_context(backend, params).unwrap();

        let (mut steps, mut other_sampled, mut other_greedy) = (0, 0, 0);
        // [new, old]
        let (mut nucleus_time, mut greedy_time) = ([Duration::ZERO; 2], [Duration::ZERO; 2]);
        for round in 0.. {
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "Hi"}],
                "seed": 100 + round,
            }))
            .unwrap();
            let mut new = build_sampler(&model, &request, None).unwrap();
            assert!(matches!(new, Sampler::Nucleus(_)));
            let mut old = build_chain(&model, &request, 100 + round).unwrap();
            let (mut new_greedy, mut old_greedy) = (Sampler::Greedy, LlamaSampler::greedy());

            let topic = TOPICS[round as usize % TOPICS.len()];
            let prompt = format!(
                "<|im_start|>user\nWrite in detail: {topic}.<|im_end|>\n<|im_start|>assistant\n"
            );
            let prompt = model.vocab().tokenize(prompt.as_bytes(), false, true);
            ctx.clear_kv_cache();
            let mut batch = LlamaBatch::new(512, 1);
            batch.add_sequence(&prompt, 0, false).unwrap();
            for position in prompt.len().. {
                ctx.decode(&mut batch).unwrap();
                // Right after a decode the logits have partly left the cache.
                // The new samplers take turns in going first, so their times
                // are the ones that count; the old ones profit from that.
                let timed = |time: &mut Duration, sampler: &mut dyn FnMut() -> LlamaToken| {
                    let start = Instant::now();
                    let token = sampler();
                    *time += start.elapsed();
                    token
                };
                let [new_time, old_time] = &mut nucleus_time;
                let [new_greedy_time, old_greedy_time] = &mut greedy_time;
                let (picked, picked_greedy);
                if steps % 2 == 0 {
                    picked = timed(new_time, &mut || new.sample(&ctx, -1));
                    picked_greedy = new_greedy.sample(&ctx, -1);
                } else {
                    picked_greedy = timed(new_greedy_time, &mut || new_greedy.sample(&ctx, -1));
                    picked = new.sample(&ctx, -1);
                }
                let expected_greedy = timed(old_greedy_time, &mut || old_greedy.sample(&ctx, -1));
                let expected = timed(old_time, &mut || old.sample(&ctx, -1));
                other_greedy += usize::from(picked_greedy != expected_greedy);
                other_sampled += usize::from(picked != expected);
                steps += 1;
                if steps == STEPS || position == 1000 || model.vocab().is_eog(expected) {
                    break;
                }
                batch.clear();
                batch.add(expected, position as i32, &[0], true).unwrap();
            }
            if steps == STEPS {
                break;
            }
        }

        let ms = |time: Duration, count: usize| time.as_secs_f64() * 1e3 / count as f64;
        eprintln!(
            "{steps} steps: {other_sampled} sampled and {other_greedy} greedy tokens differ; \
             top_p {:.3} ms (llama.cpp {:.3}), greedy {:.3} ms (llama.cpp {:.3})",
            ms(nucleus_time[0], steps / 2),
            ms(nucleus_time[1], steps),
            ms(greedy_time[0], steps / 2),
            ms(greedy_time[1], steps),
        );
        assert_eq!(other_greedy, 0);
        assert!(other_sampled * 1000 <= steps);
    }
}
