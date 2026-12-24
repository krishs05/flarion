use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use async_trait::async_trait;
use dashmap::DashMap;

use crate::api::types::{ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse};
use crate::engine::backend::{InferenceBackend, ModelInfo};
use crate::error::{EngineError, is_retryable};
use crate::metrics::{
    FALLBACKS_TOTAL, FIRST_TOKEN_SECONDS, REQUESTS_TOTAL, ROUTE_EXHAUSTED_TOTAL,
    ROUTE_RULE_MATCHES_TOTAL,
};
use crate::routing::matchers::{MatchContext, compute_prefix_hash};
use crate::routing::rules::{CompiledRoute, CompiledRule};
use crate::routing::trace::{REQUEST_HEADERS, update};

const PREFIX_AFFINITY_CAPACITY: usize = 1024;
const SATURATION_SLACK: usize = 2;

struct PrefixAffinityTable {
    map: HashMap<u64, String>,
    order: VecDeque<u64>,
    capacity: usize,
}

impl PrefixAffinityTable {
    fn new(capacity: usize) -> Self {
        Self {
            map: HashMap::with_capacity(capacity.min(PREFIX_AFFINITY_CAPACITY)),
            order: VecDeque::with_capacity(capacity.min(PREFIX_AFFINITY_CAPACITY)),
            capacity,
        }
    }

    fn get(&self, hash: u64) -> Option<String> {
        self.map.get(&hash).cloned()
    }

    fn record(&mut self, hash: u64, target_id: String) {
        if self.capacity == 0 {
            return;
        }
        if let Some(existing) = self.map.get_mut(&hash) {
            if *existing != target_id {
                *existing = target_id;
            }
            return;
        }
        if self.map.len() >= self.capacity
            && let Some(oldest) = self.order.pop_front()
        {
            self.map.remove(&oldest);
        }
        self.order.push_back(hash);
        self.map.insert(hash, target_id);
    }
}

struct InFlightGuard {
    counter: Arc<AtomicUsize>,
}

impl InFlightGuard {
    fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self { counter }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

struct AbortOnDrop<T>(Option<tokio::task::JoinHandle<T>>);

impl<T> AbortOnDrop<T> {
    fn new(handle: tokio::task::JoinHandle<T>) -> Self {
        Self(Some(handle))
    }

    /// Wait for the task. `None` if it panicked.
    async fn join(&mut self) -> Option<T> {
        let result = match &mut self.0 {
            Some(handle) => handle.await.ok(),
            None => None,
        };
        self.0 = None;
        result
    }
}

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

/// Map attempt position `0..len` to the rule's target index when `preferred`
/// is promoted to position 0 while preserving configured order for the rest.
fn candidate_target_index(pos: usize, preferred: Option<usize>) -> usize {
    match preferred {
        None => pos,
        Some(pref) => {
            if pos == 0 {
                pref
            } else if pos <= pref {
                pos - 1
            } else {
                pos
            }
        }
    }
}

pub struct RoutedBackend {
    pub route: CompiledRoute,
    pub context_size: u32,
    in_flight: DashMap<String, Arc<AtomicUsize>>,
    prefix_affinity: Mutex<PrefixAffinityTable>,
}

impl RoutedBackend {
    pub fn new(route: CompiledRoute, context_size: u32) -> Self {
        Self {
            route,
            context_size,
            in_flight: DashMap::new(),
            prefix_affinity: Mutex::new(PrefixAffinityTable::new(PREFIX_AFFINITY_CAPACITY)),
        }
    }

    fn in_flight_counter(&self, backend_id: &str) -> Arc<AtomicUsize> {
        if let Some(c) = self.in_flight.get(backend_id) {
            return c.value().clone();
        }
        self.in_flight
            .entry(backend_id.to_string())
            .or_insert_with(|| Arc::new(AtomicUsize::new(0)))
            .clone()
    }

    fn acquire_in_flight(&self, backend_id: &str) -> InFlightGuard {
        InFlightGuard::new(self.in_flight_counter(backend_id))
    }

    fn in_flight_count(&self, backend_id: &str) -> usize {
        self.in_flight
            .get(backend_id)
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(0)
    }

    fn preferred_target_index(
        &self,
        rule: &CompiledRule,
        prefix_hash: Option<u64>,
    ) -> Option<usize> {
        if rule.targets.len() < 2 {
            return None;
        }
        let hash = prefix_hash?;
        let preferred_id = self
            .prefix_affinity
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(hash)?;
        let pref_idx = rule.target_ids.iter().position(|id| id == &preferred_id)?;
        if pref_idx == 0 {
            return None;
        }
        let min_in_flight = rule
            .target_ids
            .iter()
            .map(|id| self.in_flight_count(id))
            .min()
            .unwrap_or(0);
        if self.in_flight_count(&preferred_id) < min_in_flight.saturating_add(SATURATION_SLACK) {
            Some(pref_idx)
        } else {
            None
        }
    }

    fn record_prefix_affinity(&self, prefix_hash: Option<u64>, target_id: &str) {
        if let Some(hash) = prefix_hash {
            self.prefix_affinity
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record(hash, target_id.to_string());
        }
    }

    fn route_uses_headers(&self) -> bool {
        self.route
            .rules
            .iter()
            .any(|r| !r.matchers.header_equals.is_empty())
    }

    fn select_rule<'a>(&'a self, request: &ChatCompletionRequest) -> Option<&'a CompiledRule> {
        let headers = if self.route_uses_headers() {
            REQUEST_HEADERS.try_with(|h| h.clone()).unwrap_or_default()
        } else {
            HashMap::new()
        };
        self.select_rule_with_headers(request, headers)
    }

    pub fn select_rule_with_headers<'a>(
        &'a self,
        request: &ChatCompletionRequest,
        headers: HashMap<String, String>,
    ) -> Option<&'a CompiledRule> {
        let ctx = MatchContext::from_request(request, headers);
        self.route.select_rule(&ctx)
    }

    fn reason_label(err: &EngineError) -> &'static str {
        match err {
            EngineError::Timeout => "timeout",
            EngineError::Network(_) => "network",
            EngineError::UpstreamServerError { .. } => "upstream_5xx",
            EngineError::RateLimited { .. } => "rate_limited",
            EngineError::UpstreamRejected {
                status: 401 | 403, ..
            } => "upstream_auth",
            EngineError::UpstreamRejected { .. } => "upstream_rejected",
            _ => "other",
        }
    }

    /// Record that `backend_id` failed and `to_backend` is next.
    fn record_fallback(&self, backend_id: &str, to_backend: String, reason: &'static str) {
        // The next target may hide this from the client, and cost more.
        if reason == "upstream_auth" {
            tracing::warn!(
                route = %self.route.id,
                backend = %backend_id,
                "the provider refuses this backend's credentials, check its api_key"
            );
        }
        metrics::counter!(
            FALLBACKS_TOTAL,
            "route" => self.route.id.clone(),
            "from_backend" => backend_id.to_owned(),
            "to_backend" => to_backend,
            "reason" => reason,
        )
        .increment(1);
    }

    /// The error of a route whose targets all failed. When a target found
    /// fault with the request itself, the client needs to hear that.
    fn exhausted(&self, mut attempts: Vec<(String, Box<EngineError>)>) -> EngineError {
        metrics::counter!(
            ROUTE_EXHAUSTED_TOTAL,
            "route" => self.route.id.clone(),
        )
        .increment(1);
        let blames_request = |err: &EngineError| {
            matches!(
                err,
                EngineError::UpstreamRejected {
                    status: 400 | 404 | 413 | 422,
                    ..
                } | EngineError::ContextLengthExceeded { .. }
            )
        };
        match attempts.iter().position(|(_, err)| blames_request(err)) {
            Some(i) => *attempts.swap_remove(i).1,
            None => EngineError::AllBackendsFailed {
                route_id: self.route.id.clone(),
                attempts,
            },
        }
    }
}

#[async_trait]
impl InferenceBackend for RoutedBackend {
    async fn load(&self) -> Result<(), EngineError> {
        Ok(())
    }

    /// A route can serve a request when any target of the matching rule can;
    /// dispatch skips the targets that cannot.
    async fn validate(&self, request: &ChatCompletionRequest) -> Result<(), EngineError> {
        let Some(rule) = self
            .select_rule(request)
            .or_else(|| self.route.rules.first())
        else {
            return Ok(());
        };
        let mut first_err = None;
        for target in &rule.targets {
            match target.validate(request).await {
                Ok(()) => return Ok(()),
                Err(e) => first_err = first_err.or(Some(e)),
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    async fn chat_completion(
        &self,
        mut request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, EngineError> {
        let rule = self
            .select_rule(&request)
            .or_else(|| self.route.rules.first())
            .ok_or_else(|| {
                EngineError::InferenceFailed(format!("route '{}' has no rules", self.route.id))
            })?;

        metrics::counter!(
            ROUTE_RULE_MATCHES_TOTAL,
            "route" => self.route.id.clone(),
            "rule" => rule.name.clone(),
        )
        .increment(1);

        update(|t| {
            t.route_id = Some(self.route.id.clone());
            t.rule = Some(rule.name.clone());
        });

        let prefix_hash = if rule.targets.len() >= 2 {
            compute_prefix_hash(&request)
        } else {
            None
        };
        let preferred_idx = self.preferred_target_index(rule, prefix_hash);

        let mut attempts: Vec<(String, Box<EngineError>)> = Vec::new();
        let mut fallback_count: u32 = 0;

        let target_count = rule.targets.len();
        let last_pos = target_count.saturating_sub(1);
        for pos in 0..target_count {
            let idx = candidate_target_index(pos, preferred_idx);
            let backend = &rule.targets[idx];
            let backend_id = rule.target_ids[idx].clone();
            if let Err(err) = backend.validate(&request).await {
                attempts.push((backend_id, Box::new(err)));
                fallback_count += 1;
                continue;
            }
            let _in_flight_guard = self.acquire_in_flight(&backend_id);
            let req = if pos == last_pos {
                std::mem::take(&mut request)
            } else {
                request.clone()
            };
            let start = Instant::now();
            let result =
                tokio::time::timeout(rule.first_token_timeout, backend.chat_completion(req)).await;

            let outcome = match result {
                Ok(inner) => inner,
                Err(_) => Err(EngineError::Timeout),
            };

            match outcome {
                Ok(response) => {
                    self.record_prefix_affinity(prefix_hash, &backend_id);
                    let elapsed = start.elapsed().as_secs_f64();
                    metrics::histogram!(
                        FIRST_TOKEN_SECONDS,
                        "route" => self.route.id.clone(),
                        "backend" => backend_id.clone(),
                    )
                    .record(elapsed);
                    metrics::counter!(
                        REQUESTS_TOTAL,
                        "route" => self.route.id.clone(),
                        "backend" => backend_id.clone(),
                        "status" => "success",
                    )
                    .increment(1);

                    update(|t| {
                        t.backend_id = Some(backend_id);
                        t.fallback_count = fallback_count;
                    });
                    return Ok(response);
                }
                Err(err) if is_retryable(&err) => {
                    let to_backend = if pos + 1 < target_count {
                        let next_idx = candidate_target_index(pos + 1, preferred_idx);
                        rule.target_ids[next_idx].clone()
                    } else {
                        "none".into()
                    };
                    self.record_fallback(&backend_id, to_backend, Self::reason_label(&err));
                    tracing::warn!(
                        route = %self.route.id,
                        backend = %backend_id,
                        error = %err,
                        "retryable error, trying next backend"
                    );
                    attempts.push((backend_id, Box::new(err)));
                    fallback_count += 1;
                    continue;
                }
                Err(err) => return Err(err),
            }
        }

        Err(self.exhausted(attempts))
    }

    async fn chat_completion_stream(
        &self,
        request: ChatCompletionRequest,
        client_tx: tokio::sync::mpsc::Sender<ChatCompletionChunk>,
    ) -> Result<(), EngineError> {
        let rule = self
            .select_rule(&request)
            .or_else(|| self.route.rules.first())
            .ok_or_else(|| {
                EngineError::InferenceFailed(format!("route '{}' has no rules", self.route.id))
            })?;

        metrics::counter!(
            ROUTE_RULE_MATCHES_TOTAL,
            "route" => self.route.id.clone(),
            "rule" => rule.name.clone(),
        )
        .increment(1);

        update(|t| {
            t.route_id = Some(self.route.id.clone());
            t.rule = Some(rule.name.clone());
        });

        let prefix_hash = if rule.targets.len() >= 2 {
            compute_prefix_hash(&request)
        } else {
            None
        };
        let preferred_idx = self.preferred_target_index(rule, prefix_hash);

        let mut fallback_count: u32 = 0;
        let mut attempts: Vec<(String, Box<EngineError>)> = Vec::new();

        let target_count = rule.targets.len();
        for pos in 0..target_count {
            let idx = candidate_target_index(pos, preferred_idx);
            let backend = &rule.targets[idx];
            let backend_id = rule.target_ids[idx].clone();
            if let Err(err) = backend.validate(&request).await {
                attempts.push((backend_id, Box::new(err)));
                fallback_count += 1;
                continue;
            }
            let _in_flight_guard = self.acquire_in_flight(&backend_id);
            let (internal_tx, mut internal_rx) =
                tokio::sync::mpsc::channel::<ChatCompletionChunk>(256);
            let backend_clone = backend.clone();
            let request_clone = request.clone();
            let route_id = self.route.id.clone();

            let trace_slot = crate::routing::trace::current();
            let start = Instant::now();
            let mut task = AbortOnDrop::new(tokio::spawn(async move {
                let fut = backend_clone.chat_completion_stream(request_clone, internal_tx);
                match trace_slot {
                    Some(slot) => crate::routing::trace::scope(slot, fut).await,
                    None => fut.await,
                }
            }));

            // A target that ends without a chunk says why in its task's result.
            let first = tokio::time::timeout(rule.first_token_timeout, async {
                match internal_rx.recv().await {
                    Some(chunk) => Ok(chunk),
                    None => Err(match task.join().await {
                        Some(Err(err)) => err,
                        _ => EngineError::Network("stream closed before first chunk".into()),
                    }),
                }
            })
            .await;

            match first {
                Ok(Ok(chunk)) => {
                    self.record_prefix_affinity(prefix_hash, &backend_id);
                    let elapsed = start.elapsed().as_secs_f64();
                    metrics::histogram!(
                        FIRST_TOKEN_SECONDS,
                        "route" => route_id.clone(),
                        "backend" => backend_id.clone(),
                    )
                    .record(elapsed);

                    update(|t| {
                        t.backend_id = Some(backend_id.clone());
                        t.fallback_count = fallback_count;
                    });

                    if client_tx.send(chunk).await.is_err() {
                        return Ok(());
                    }

                    while let Some(chunk) = internal_rx.recv().await {
                        if client_tx.send(chunk).await.is_err() {
                            return Ok(());
                        }
                    }

                    let result = task.join().await.unwrap_or(Ok(()));

                    metrics::counter!(
                        REQUESTS_TOTAL,
                        "route" => route_id,
                        "backend" => backend_id,
                        "status" => if result.is_ok() { "success" } else { "server_error" },
                    )
                    .increment(1);
                    return result;
                }
                failed => {
                    let (err, reason) = match failed {
                        Ok(Err(err)) => {
                            let reason = Self::reason_label(&err);
                            (err, reason)
                        }
                        _ => (EngineError::Timeout, "first_token_timeout"),
                    };
                    drop(task); // Aborts a target that timed out.
                    let to_backend = if pos + 1 < target_count {
                        let next_idx = candidate_target_index(pos + 1, preferred_idx);
                        rule.target_ids[next_idx].clone()
                    } else {
                        "none".into()
                    };
                    self.record_fallback(&backend_id, to_backend, reason);
                    tracing::warn!(
                        route = %self.route.id,
                        backend = %backend_id,
                        error = %err,
                        "streaming target failed before first chunk; trying next"
                    );
                    attempts.push((backend_id, Box::new(err)));
                    fallback_count += 1;
                    continue;
                }
            }
        }

        Err(self.exhausted(attempts))
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.route.id.clone(),
            context_size: self.context_size,
            loaded: true,
            provider: "route".to_string(),
        }
    }

    fn provider(&self) -> &'static str {
        "route"
    }

    fn needs_headers(&self) -> bool {
        self.route_uses_headers()
    }

    fn max_tokens_cap(&self) -> u32 {
        // Conservative: return the MIN across all rules' targets. Any fallback
        // in any rule must be able to serve the request, so the effective cap
        // is the smallest cap in the entire route.
        self.route
            .rules
            .iter()
            .flat_map(|rule| rule.targets.iter())
            .map(|b| b.max_tokens_cap())
            .min()
            .unwrap_or(8192)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::ChatMessage;
    use crate::config::Matchers;
    use crate::engine::testing::MockBackend;
    use crate::routing::matchers::CompiledMatchers;
    use crate::routing::rules::CompiledRule;
    use std::sync::Arc;
    use std::time::Duration;

    fn req(stream: bool) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "route".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
                ..Default::default()
            }],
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

    fn route(rules: Vec<CompiledRule>) -> RoutedBackend {
        RoutedBackend::new(
            CompiledRoute {
                id: "chat".into(),
                rules,
            },
            4096,
        )
    }

    fn rule(
        name: &str,
        targets: Vec<Arc<dyn InferenceBackend>>,
        target_ids: Vec<&str>,
        timeout: Duration,
    ) -> CompiledRule {
        CompiledRule {
            name: name.into(),
            matchers: CompiledMatchers::compile(&Matchers::default()).unwrap(),
            targets,
            target_ids: target_ids.iter().map(|s| s.to_string()).collect(),
            first_token_timeout: timeout,
        }
    }

    #[tokio::test]
    async fn first_target_succeeds_no_fallback() {
        let a = Arc::new(MockBackend::succeeding("a", "ok")) as Arc<dyn InferenceBackend>;
        let routed = route(vec![rule(
            "default",
            vec![a],
            vec!["a"],
            Duration::from_secs(5),
        )]);
        let resp = routed.chat_completion(req(false)).await.unwrap();
        assert_eq!(resp.choices[0].message.content, "ok");
    }

    #[tokio::test]
    async fn targets_that_cannot_serve_the_request_are_skipped() {
        let picky = || Arc::new(MockBackend::succeeding("a", "from-a").with_refusal("no tools"));
        let able = MockBackend::with_behaviors(
            "b",
            vec![
                MockBackend::succeeding("b", "from-b").behavior(),
                MockBackend::streaming_chunks("b", vec!["from-b".into()]).behavior(),
            ],
        );
        let second = Duration::from_secs(1);
        let backend = route(vec![rule(
            "r",
            vec![picky(), Arc::new(able)],
            vec!["a", "b"],
            second,
        )]);
        backend.validate(&req(false)).await.unwrap();
        let resp = backend.chat_completion(req(false)).await.unwrap();
        assert_eq!(resp.choices[0].message.content, "from-b");

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        backend.chat_completion_stream(req(true), tx).await.unwrap();
        let first = rx.recv().await.unwrap();
        assert_eq!(first.choices[0].delta.content.as_deref(), Some("from-b"));

        let none_able = route(vec![rule("r", vec![picky()], vec!["a"], second)]);
        let err = none_able.validate(&req(false)).await.unwrap_err();
        assert!(matches!(err, EngineError::UnsupportedRequest(m) if m == "no tools"));
    }

    #[tokio::test]
    async fn retryable_error_triggers_fallback() {
        let a = Arc::new(MockBackend::failing(
            "a",
            EngineError::Network("down".into()),
        )) as Arc<dyn InferenceBackend>;
        let b = Arc::new(MockBackend::succeeding("b", "from-b")) as Arc<dyn InferenceBackend>;
        let routed = route(vec![rule(
            "default",
            vec![a, b],
            vec!["a", "b"],
            Duration::from_secs(5),
        )]);
        let resp = routed.chat_completion(req(false)).await.unwrap();
        assert_eq!(resp.choices[0].message.content, "from-b");
    }

    #[tokio::test]
    async fn non_retryable_error_surfaces_immediately() {
        let a = Arc::new(MockBackend::failing(
            "a",
            EngineError::InferenceFailed("bad request".into()),
        )) as Arc<dyn InferenceBackend>;
        let b = Arc::new(MockBackend::succeeding("b", "from-b")) as Arc<dyn InferenceBackend>;
        let routed = route(vec![rule(
            "default",
            vec![a, b],
            vec!["a", "b"],
            Duration::from_secs(5),
        )]);
        let err = routed.chat_completion(req(false)).await.unwrap_err();
        assert!(matches!(err, EngineError::InferenceFailed(_)));
    }

    #[tokio::test]
    async fn all_fail_returns_all_backends_failed() {
        let a = Arc::new(MockBackend::failing("a", EngineError::Network("x".into())))
            as Arc<dyn InferenceBackend>;
        let b =
            Arc::new(MockBackend::failing("b", EngineError::Timeout)) as Arc<dyn InferenceBackend>;
        let routed = route(vec![rule(
            "default",
            vec![a, b],
            vec!["a", "b"],
            Duration::from_secs(5),
        )]);
        let err = routed.chat_completion(req(false)).await.unwrap_err();
        match err {
            EngineError::AllBackendsFailed { route_id, attempts } => {
                assert_eq!(route_id, "chat");
                assert_eq!(attempts.len(), 2);
                assert_eq!(attempts[0].0, "a");
                assert_eq!(attempts[1].0, "b");
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[tokio::test]
    async fn first_token_timeout_triggers_streaming_fallback() {
        let slow = Arc::new(MockBackend::timing_out("slow", Duration::from_secs(60)))
            as Arc<dyn InferenceBackend>;
        let fast = Arc::new(MockBackend::streaming_chunks("fast", vec!["hello".into()]))
            as Arc<dyn InferenceBackend>;
        let routed = route(vec![rule(
            "default",
            vec![slow, fast],
            vec!["slow", "fast"],
            Duration::from_millis(100),
        )]);
        let (tx, mut rx) = tokio::sync::mpsc::channel::<ChatCompletionChunk>(16);
        tokio::spawn(async move {
            routed.chat_completion_stream(req(true), tx).await.unwrap();
        });
        let first = rx.recv().await.unwrap();
        assert_eq!(
            first.choices[0].delta.content.as_deref(),
            Some("hello"),
            "expected first chunk from fast backend"
        );
    }

    #[tokio::test]
    async fn mid_stream_failure_does_not_retry() {
        let primary = Arc::new(MockBackend::streaming_then_error(
            "primary",
            vec!["a".into(), "b".into()],
            EngineError::Network("broke".into()),
        )) as Arc<dyn InferenceBackend>;
        let fallback = Arc::new(MockBackend::streaming_chunks(
            "fallback",
            vec!["SHOULD_NOT_APPEAR".into()],
        )) as Arc<dyn InferenceBackend>;
        let routed = route(vec![rule(
            "default",
            vec![primary, fallback],
            vec!["primary", "fallback"],
            Duration::from_secs(5),
        )]);
        let (tx, mut rx) = tokio::sync::mpsc::channel::<ChatCompletionChunk>(16);
        tokio::spawn(async move {
            let _ = routed.chat_completion_stream(req(true), tx).await;
        });
        let mut texts = Vec::new();
        while let Some(chunk) = rx.recv().await {
            if let Some(c) = chunk.choices[0].delta.content.clone() {
                texts.push(c);
            }
        }
        assert!(
            texts.iter().all(|t| t != "SHOULD_NOT_APPEAR"),
            "fallback should not be invoked after first chunk"
        );
    }

    #[test]
    fn prefix_affinity_table_evicts_oldest_at_capacity() {
        let mut table = PrefixAffinityTable::new(2);
        table.record(1, "a".into());
        table.record(2, "b".into());
        // Updating an existing entry must not evict another entry or duplicate order.
        table.record(1, "a2".into());
        assert_eq!(table.get(1).as_deref(), Some("a2"));
        assert_eq!(table.get(2).as_deref(), Some("b"));
        // Inserting a third key evicts key 1 (oldest).
        table.record(3, "c".into());
        assert_eq!(table.get(1), None);
        assert_eq!(table.get(2).as_deref(), Some("b"));
        assert_eq!(table.get(3).as_deref(), Some("c"));
        assert_eq!(table.map.len(), 2);
        assert_eq!(table.order.len(), 2);
    }

    #[test]
    fn candidate_target_index_promotes_preferred_and_preserves_rest() {
        let got: Vec<usize> = (0..4)
            .map(|pos| candidate_target_index(pos, Some(2)))
            .collect();
        assert_eq!(got, vec![2, 0, 1, 3]);
        let unshifted: Vec<usize> = (0..3)
            .map(|pos| candidate_target_index(pos, None))
            .collect();
        assert_eq!(unshifted, vec![0, 1, 2]);
    }

    #[tokio::test]
    async fn sticky_target_promoted_when_not_saturated() {
        let a = Arc::new(MockBackend::succeeding("a", "from-a")) as Arc<dyn InferenceBackend>;
        let b = Arc::new(MockBackend::succeeding("b", "from-b")) as Arc<dyn InferenceBackend>;
        let routed = route(vec![rule(
            "default",
            vec![a, b],
            vec!["a", "b"],
            Duration::from_secs(5),
        )]);
        let request = req(false);
        let hash = compute_prefix_hash(&request);
        routed.record_prefix_affinity(hash, "b");

        let resp = routed.chat_completion(request).await.unwrap();
        assert_eq!(resp.choices[0].message.content, "from-b");
        assert_eq!(routed.in_flight_count("a"), 0);
        assert_eq!(routed.in_flight_count("b"), 0);
    }

    #[tokio::test]
    async fn sticky_target_spills_over_when_saturated() {
        let a = Arc::new(MockBackend::succeeding("a", "from-a")) as Arc<dyn InferenceBackend>;
        let b = Arc::new(MockBackend::succeeding("b", "from-b")) as Arc<dyn InferenceBackend>;
        let routed = route(vec![rule(
            "default",
            vec![a, b],
            vec!["a", "b"],
            Duration::from_secs(5),
        )]);
        let request = req(false);
        let hash = compute_prefix_hash(&request);
        routed.record_prefix_affinity(hash, "b");

        // Saturate "b" at min_in_flight (0) + SATURATION_SLACK (2).
        let _g1 = routed.acquire_in_flight("b");
        let _g2 = routed.acquire_in_flight("b");
        assert_eq!(routed.in_flight_count("b"), 2);

        let resp = routed.chat_completion(request).await.unwrap();
        assert_eq!(resp.choices[0].message.content, "from-a");
    }

    #[tokio::test]
    async fn streaming_records_affinity_on_first_chunk() {
        let slow = Arc::new(MockBackend::timing_out("a", Duration::from_secs(60)))
            as Arc<dyn InferenceBackend>;
        let fast = Arc::new(MockBackend::streaming_chunks("b", vec!["ok".into()]))
            as Arc<dyn InferenceBackend>;
        let routed = route(vec![rule(
            "default",
            vec![slow, fast],
            vec!["a", "b"],
            Duration::from_millis(50),
        )]);
        let request = req(true);
        let hash = compute_prefix_hash(&request).unwrap();

        let (tx, mut rx) = tokio::sync::mpsc::channel::<ChatCompletionChunk>(16);
        let handle = tokio::spawn({
            let routed = Arc::new(routed);
            let r_clone = routed.clone();
            async move {
                r_clone.chat_completion_stream(request, tx).await.unwrap();
                routed
            }
        });
        let chunk = rx.recv().await.unwrap();
        assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("ok"));
        let routed = handle.await.unwrap();
        let stored = routed.prefix_affinity.lock().unwrap().get(hash);
        assert_eq!(stored.as_deref(), Some("b"));
        assert_eq!(routed.in_flight_count("a"), 0);
        assert_eq!(routed.in_flight_count("b"), 0);
    }

    #[tokio::test]
    async fn in_flight_guard_decrements_on_error_and_drop() {
        let failing = Arc::new(MockBackend::failing(
            "a",
            EngineError::InferenceFailed("boom".into()),
        )) as Arc<dyn InferenceBackend>;
        let routed = route(vec![rule(
            "default",
            vec![failing],
            vec!["a"],
            Duration::from_secs(5),
        )]);
        assert!(routed.chat_completion(req(false)).await.is_err());
        assert_eq!(routed.in_flight_count("a"), 0);

        // Cancel a streaming request mid-flight via timeout and confirm RAII drop resets counter.
        let slow = Arc::new(MockBackend::timing_out("s", Duration::from_secs(60)))
            as Arc<dyn InferenceBackend>;
        let routed_stream = route(vec![rule(
            "default",
            vec![slow],
            vec!["s"],
            Duration::from_secs(60),
        )]);
        let (tx, _rx) = tokio::sync::mpsc::channel::<ChatCompletionChunk>(16);
        let timed_out = tokio::time::timeout(
            Duration::from_millis(20),
            routed_stream.chat_completion_stream(req(true), tx),
        )
        .await;
        assert!(
            timed_out.is_err(),
            "expected stream future to be dropped on timeout"
        );
        assert_eq!(routed_stream.in_flight_count("s"), 0);
    }
}
