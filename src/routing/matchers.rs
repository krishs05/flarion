use std::collections::HashMap;

use regex::Regex;

use crate::api::types::ChatCompletionRequest;
use crate::config::Matchers;

/// Request shape extracted from an incoming ChatCompletionRequest + its HTTP headers.
#[allow(dead_code)]
pub struct MatchContext<'a> {
    pub stream: bool,
    pub prompt_tokens: u32,
    pub message_count: u32,
    pub has_system_prompt: bool,
    pub last_user_content: Option<&'a str>,
    pub headers: HashMap<String, String>,
}

impl<'a> MatchContext<'a> {
    #[allow(dead_code)]
    pub fn from_request(
        request: &'a ChatCompletionRequest,
        headers: HashMap<String, String>,
    ) -> Self {
        let prompt_tokens = estimate_prompt_tokens(request);
        let has_system_prompt = request
            .messages
            .iter()
            .any(|m| m.role == "system" || m.role == "developer");
        let last_user_content = request
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.as_str());
        Self {
            stream: request.stream,
            prompt_tokens,
            message_count: request.messages.len() as u32,
            has_system_prompt,
            last_user_content,
            headers,
        }
    }
}

/// Approximate prompt size by character count / 4.
#[allow(dead_code)]
pub fn estimate_prompt_tokens(request: &ChatCompletionRequest) -> u32 {
    let chars: usize = request
        .messages
        .iter()
        .map(|m| m.content.chars().count())
        .sum();
    (chars / 4) as u32
}

const FNV1A_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV1A_PRIME: u64 = 0x100000001b3;
const PREFIX_HASH_MAX_BYTES: usize = 2048;

/// Compute a fast, O(1)-bounded FNV-1a 64-bit hash over role + content bytes of
/// `system` messages and the first `user` message, capped at 2,048 bytes total.
/// Returns `None` if no matching non-empty prefix content is present.
pub fn compute_prefix_hash(request: &ChatCompletionRequest) -> Option<u64> {
    let mut hash = FNV1A_OFFSET_BASIS;
    let mut remaining = PREFIX_HASH_MAX_BYTES;
    let mut saw_first_user = false;
    let mut saw_content = false;

    let feed = |hash: &mut u64, remaining: &mut usize, bytes: &[u8]| {
        let take = bytes.len().min(*remaining);
        for &b in &bytes[..take] {
            *hash ^= b as u64;
            *hash = hash.wrapping_mul(FNV1A_PRIME);
        }
        *remaining -= take;
    };

    for msg in &request.messages {
        if remaining == 0 {
            break;
        }
        let include = if msg.role == "system" || msg.role == "developer" {
            true
        } else if msg.role == "user" && !saw_first_user {
            saw_first_user = true;
            true
        } else {
            false
        };
        if !include {
            continue;
        }
        if !msg.content.is_empty() {
            saw_content = true;
        }
        feed(&mut hash, &mut remaining, msg.role.as_bytes());
        if remaining > 0 {
            // Delimit role from content to avoid boundary collisions.
            hash ^= 0u64;
            hash = hash.wrapping_mul(FNV1A_PRIME);
            feed(&mut hash, &mut remaining, msg.content.as_bytes());
        }
        if remaining > 0 {
            hash ^= 0xffu64;
            hash = hash.wrapping_mul(FNV1A_PRIME);
        }
    }

    if saw_content { Some(hash) } else { None }
}

/// A precompiled view of `Matchers` with `content_regex: Option<Regex>`.
pub struct CompiledMatchers {
    pub stream: Option<bool>,
    pub prompt_tokens_gte: Option<u32>,
    pub prompt_tokens_lte: Option<u32>,
    pub message_count_gte: Option<u32>,
    pub message_count_lte: Option<u32>,
    pub has_system_prompt: Option<bool>,
    pub content_regex: Option<Regex>,
    pub header_equals: HashMap<String, String>,
}

impl CompiledMatchers {
    pub fn compile(m: &Matchers) -> Result<Self, regex::Error> {
        let content_regex = match &m.content_regex {
            Some(pat) => Some(Regex::new(pat)?),
            None => None,
        };
        let header_equals = m
            .header_equals
            .iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), v.clone()))
            .collect();
        Ok(Self {
            stream: m.stream,
            prompt_tokens_gte: m.prompt_tokens_gte,
            prompt_tokens_lte: m.prompt_tokens_lte,
            message_count_gte: m.message_count_gte,
            message_count_lte: m.message_count_lte,
            has_system_prompt: m.has_system_prompt,
            content_regex,
            header_equals,
        })
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.stream.is_none()
            && self.prompt_tokens_gte.is_none()
            && self.prompt_tokens_lte.is_none()
            && self.message_count_gte.is_none()
            && self.message_count_lte.is_none()
            && self.has_system_prompt.is_none()
            && self.content_regex.is_none()
            && self.header_equals.is_empty()
    }

    /// True if every set matcher field is satisfied by the context (AND semantics).
    #[allow(dead_code)]
    pub fn matches(&self, ctx: &MatchContext<'_>) -> bool {
        if let Some(expected) = self.stream
            && ctx.stream != expected
        {
            return false;
        }
        if let Some(min) = self.prompt_tokens_gte
            && ctx.prompt_tokens < min
        {
            return false;
        }
        if let Some(max) = self.prompt_tokens_lte
            && ctx.prompt_tokens > max
        {
            return false;
        }
        if let Some(min) = self.message_count_gte
            && ctx.message_count < min
        {
            return false;
        }
        if let Some(max) = self.message_count_lte
            && ctx.message_count > max
        {
            return false;
        }
        if let Some(expected) = self.has_system_prompt
            && ctx.has_system_prompt != expected
        {
            return false;
        }
        if let Some(ref regex) = self.content_regex {
            let hay = ctx.last_user_content.unwrap_or("");
            if !regex.is_match(hay) {
                return false;
            }
        }
        for (key_lower, v) in &self.header_equals {
            let actual = ctx
                .headers
                .get(key_lower)
                .map(String::as_str)
                .or_else(|| {
                    ctx.headers
                        .iter()
                        .find(|(hk, _)| hk.eq_ignore_ascii_case(key_lower))
                        .map(|(_, hv)| hv.as_str())
                });
            if actual != Some(v.as_str()) {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::ChatMessage;

    fn req(messages: Vec<(&str, &str)>, stream: bool) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "m".into(),
            messages: messages
                .into_iter()
                .map(|(r, c)| ChatMessage {
                    role: r.into(),
                    content: c.into(),
                    ..Default::default()
                })
                .collect(),
            stream,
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

    fn ctx<'a>(request: &'a ChatCompletionRequest, headers: &[(&str, &str)]) -> MatchContext<'a> {
        let map: HashMap<String, String> = headers
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        MatchContext::from_request(request, map)
    }

    #[test]
    fn estimate_tokens_roughly_chars_over_four() {
        let r = req(vec![("user", "abcdefgh")], false);
        assert_eq!(estimate_prompt_tokens(&r), 2);
    }

    #[test]
    fn empty_matchers_match_everything() {
        let m = CompiledMatchers::compile(&Matchers::default()).unwrap();
        let r = req(vec![("user", "hi")], false);
        assert!(m.matches(&ctx(&r, &[])));
    }

    #[test]
    fn stream_matcher_true_matches_stream_true() {
        let m = CompiledMatchers::compile(&Matchers {
            stream: Some(true),
            ..Matchers::default()
        })
        .unwrap();
        let r_stream = req(vec![("user", "x")], true);
        let r_nostream = req(vec![("user", "x")], false);
        assert!(m.matches(&ctx(&r_stream, &[])));
        assert!(!m.matches(&ctx(&r_nostream, &[])));
    }

    #[test]
    fn prompt_tokens_gte_threshold() {
        let m = CompiledMatchers::compile(&Matchers {
            prompt_tokens_gte: Some(10),
            ..Matchers::default()
        })
        .unwrap();
        let short = req(vec![("user", "hi")], false);
        let long = req(vec![("user", &"x".repeat(100))], false);
        assert!(!m.matches(&ctx(&short, &[])));
        assert!(m.matches(&ctx(&long, &[])));
    }

    #[test]
    fn prompt_tokens_lte_threshold() {
        let m = CompiledMatchers::compile(&Matchers {
            prompt_tokens_lte: Some(5),
            ..Matchers::default()
        })
        .unwrap();
        let short = req(vec![("user", "hi")], false);
        let long = req(vec![("user", &"x".repeat(100))], false);
        assert!(m.matches(&ctx(&short, &[])));
        assert!(!m.matches(&ctx(&long, &[])));
    }

    #[test]
    fn has_system_prompt_matcher() {
        let m = CompiledMatchers::compile(&Matchers {
            has_system_prompt: Some(true),
            ..Matchers::default()
        })
        .unwrap();
        let with_sys = req(vec![("system", "you are helpful"), ("user", "hi")], false);
        let without = req(vec![("user", "hi")], false);
        assert!(m.matches(&ctx(&with_sys, &[])));
        assert!(!m.matches(&ctx(&without, &[])));
    }

    #[test]
    fn content_regex_matches_last_user_message() {
        let m = CompiledMatchers::compile(&Matchers {
            content_regex: Some(r"(?i)code".into()),
            ..Matchers::default()
        })
        .unwrap();
        let code_req = req(vec![("user", "write some CODE for me")], false);
        let normal = req(vec![("user", "hello there")], false);
        assert!(m.matches(&ctx(&code_req, &[])));
        assert!(!m.matches(&ctx(&normal, &[])));
    }

    #[test]
    fn header_equals_matcher_case_insensitive_name() {
        let m = CompiledMatchers::compile(&Matchers {
            header_equals: [("X-Flarion-Route".to_string(), "fast".to_string())]
                .into_iter()
                .collect(),
            ..Matchers::default()
        })
        .unwrap();
        let r = req(vec![("user", "x")], false);
        assert!(m.matches(&ctx(&r, &[("x-flarion-route", "fast")])));
        assert!(!m.matches(&ctx(&r, &[("x-flarion-route", "slow")])));
        assert!(!m.matches(&ctx(&r, &[])));
    }

    #[test]
    fn message_count_thresholds() {
        let m = CompiledMatchers::compile(&Matchers {
            message_count_gte: Some(3),
            ..Matchers::default()
        })
        .unwrap();
        let single = req(vec![("user", "x")], false);
        let many = req(
            vec![("user", "a"), ("assistant", "b"), ("user", "c")],
            false,
        );
        assert!(!m.matches(&ctx(&single, &[])));
        assert!(m.matches(&ctx(&many, &[])));
    }

    #[test]
    fn multiple_matchers_and_combined() {
        let m = CompiledMatchers::compile(&Matchers {
            stream: Some(true),
            prompt_tokens_gte: Some(5),
            ..Matchers::default()
        })
        .unwrap();
        let r_pass = req(vec![("user", &"x".repeat(100))], true);
        let r_fail_stream = req(vec![("user", &"x".repeat(100))], false);
        let r_fail_tokens = req(vec![("user", "hi")], true);
        assert!(m.matches(&ctx(&r_pass, &[])));
        assert!(!m.matches(&ctx(&r_fail_stream, &[])));
        assert!(!m.matches(&ctx(&r_fail_tokens, &[])));
    }

    #[test]
    fn invalid_regex_rejected_at_compile() {
        let m = Matchers {
            content_regex: Some("(unclosed".into()),
            ..Matchers::default()
        };
        assert!(CompiledMatchers::compile(&m).is_err());
    }

    #[test]
    fn prefix_hash_is_deterministic_and_stable_across_follow_ups() {
        let turn1 = req(
            vec![("system", "You are helpful."), ("user", "First question")],
            false,
        );
        let turn1_dup = req(
            vec![("system", "You are helpful."), ("user", "First question")],
            true,
        );
        let turn2 = req(
            vec![
                ("system", "You are helpful."),
                ("user", "First question"),
                ("assistant", "First answer"),
                ("user", "Follow-up question"),
            ],
            false,
        );
        let different_first_user = req(
            vec![("system", "You are helpful."), ("user", "Other question")],
            false,
        );

        let h1 = compute_prefix_hash(&turn1).expect("expected hash");
        assert_eq!(Some(h1), compute_prefix_hash(&turn1_dup));
        assert_eq!(Some(h1), compute_prefix_hash(&turn2));
        assert_ne!(Some(h1), compute_prefix_hash(&different_first_user));
    }

    #[test]
    fn prefix_hash_caps_at_2048_bytes() {
        let mut s1 = "a".repeat(2048);
        s1.push_str("TAIL_ONE");
        let mut s2 = "a".repeat(2048);
        s2.push_str("TAIL_TWO");

        let r1 = req(vec![("system", &s1), ("user", "q1")], false);
        let r2 = req(vec![("system", &s2), ("user", "q2")], false);
        assert_eq!(compute_prefix_hash(&r1), compute_prefix_hash(&r2));
        assert!(compute_prefix_hash(&r1).is_some());

        let s3 = format!("b{}", "a".repeat(2050));
        let r3 = req(vec![("system", &s3), ("user", "q1")], false);
        assert_ne!(compute_prefix_hash(&r1), compute_prefix_hash(&r3));
    }

    #[test]
    fn prefix_hash_returns_none_for_empty_or_assistant_only() {
        assert!(compute_prefix_hash(&req(vec![], false)).is_none());
        assert!(compute_prefix_hash(&req(vec![("assistant", "hi")], false)).is_none());
        assert!(compute_prefix_hash(&req(vec![("system", ""), ("user", "")], false)).is_none());
    }

    #[test]
    fn prefix_hash_distinguishes_role_and_content_boundaries() {
        let r1 = req(vec![("system", "ab"), ("user", "c")], false);
        let r2 = req(vec![("system", "a"), ("user", "bc")], false);
        assert_ne!(compute_prefix_hash(&r1), compute_prefix_hash(&r2));
    }
}
