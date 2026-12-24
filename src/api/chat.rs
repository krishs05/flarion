use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue};
use axum::response::IntoResponse;
use axum::response::sse::{Event, KeepAlive, Sse};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

use crate::api::extract::ApiJson;
use crate::api::types::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, Usage,
};
use crate::error::ApiError;
use crate::metrics::{COMPLETION_TOKENS, PROMPT_TOKENS, REQUEST_DURATION_SECONDS, REQUESTS_TOTAL};
use crate::routing::matchers::estimate_prompt_tokens;
use crate::routing::trace::{REQUEST_HEADERS, RouteTrace, with_trace};
use crate::server::ApiState;

/// RAII guard that decrements the in-flight counter when dropped (armed).
/// Used only for the non-streaming path; the guard stays armed so Drop
/// always fires the decrement, even on panic.
struct InFlightGuard {
    admin: Arc<crate::admin::state::AdminState>,
    model_id: String,
    armed: bool,
}

impl InFlightGuard {
    fn new(admin: Arc<crate::admin::state::AdminState>, model_id: String) -> Self {
        admin.tracker.in_flight_inc(&model_id);
        Self {
            admin,
            model_id,
            armed: true,
        }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.armed {
            self.admin.tracker.in_flight_dec(&self.model_id);
        }
    }
}

/// RAII guard for the streaming path. Held by [`ChatStream`] so it is
/// consumed (and disarmed) when the terminal SSE future resolves. If the
/// client disconnects before that, the stream is dropped,
/// taking the guard with it; Drop then records the request as canceled.
struct InFlightStreamGuard {
    admin: Option<Arc<crate::admin::state::AdminState>>,
    model_id: String,
    req_id: String,
    started: std::time::Instant,
    backend_id: String,
    armed: bool,
}

impl InFlightStreamGuard {
    /// Called at the end of the reply — disarms, decrements the
    /// counter, emits `Completed`, or `Failed` when there is an `err_reason`.
    async fn finalize(mut self, usage: Option<&Usage>, err_reason: Option<String>) {
        self.armed = false;
        let Some(admin) = self.admin.take() else {
            return;
        };
        admin.tracker.in_flight_dec(&self.model_id);
        let duration_ms = self.started.elapsed().as_millis() as u64;
        let event = match err_reason {
            None => crate::admin::types::RequestEvent::Completed {
                id: std::mem::take(&mut self.req_id),
                ts: chrono::Utc::now().to_rfc3339(),
                route: None,
                matched_rule: None,
                backend: std::mem::take(&mut self.backend_id),
                fallback_count: 0,
                status: "ok".into(),
                ttft_ms: None,
                duration_ms,
                prompt_tokens: usage.map_or(0, |u| u.prompt_tokens as u64),
                completion_tokens: usage.map_or(0, |u| u.completion_tokens as u64),
            },
            Some(reason) => crate::admin::types::RequestEvent::Failed {
                id: std::mem::take(&mut self.req_id),
                ts: chrono::Utc::now().to_rfc3339(),
                backend: std::mem::take(&mut self.backend_id),
                reason,
                duration_ms,
            },
        };
        admin.tracker.record(event).await;
    }
}

/// If the SSE stream is dropped mid-flight (client disconnect), its last event
/// is dropped without running, so `finalize` never fires. Drop here balances
/// the counter and counts the cancel. Recording the event needs an `.await`,
/// so that part moves to a task.
impl Drop for InFlightStreamGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        count_stream("canceled");
        let Some(admin) = self.admin.take() else {
            return;
        };
        admin.tracker.in_flight_dec(&self.model_id);
        let event = crate::admin::types::RequestEvent::Canceled {
            id: std::mem::take(&mut self.req_id),
            ts: chrono::Utc::now().to_rfc3339(),
            backend: std::mem::take(&mut self.backend_id),
            duration_ms: self.started.elapsed().as_millis() as u64,
        };
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(async move { admin.tracker.record(event).await });
        }
    }
}

fn count_stream(status: &'static str) {
    metrics::counter!(
        REQUESTS_TOTAL,
        "route" => "streaming",
        "backend" => "streaming",
        "status" => status,
    )
    .increment(1);
}

/// How long a stream holds back its status line to learn whether it fails.
const STATUS_WAIT: Duration = Duration::from_secs(5);
/// The same once the first chunk is there. Local models send the role chunk
/// before they check the context length, so errors are only moments away; what
/// takes longer is the prompt.
const STATUS_WAIT_AFTER_CHUNK: Duration = Duration::from_millis(500);

/// Read up to the first chunk that has output, or until a wait above runs out.
/// Returns the chunks read, and the error if the reply has already failed.
async fn await_output(
    rx: &mut mpsc::Receiver<ChatCompletionChunk>,
    err_rx: &mut oneshot::Receiver<ApiError>,
) -> (Vec<ChatCompletionChunk>, Option<ApiError>) {
    let has_output = |chunk: &ChatCompletionChunk| {
        chunk.choices.iter().any(|c| {
            c.finish_reason.is_some()
                || c.delta.tool_calls.is_some()
                || c.delta.content.as_ref().is_some_and(|s| !s.is_empty())
        })
    };
    let mut early = Vec::new();
    let mut deadline = tokio::time::Instant::now() + STATUS_WAIT;
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Err(_) => return (early, None),
            Ok(Some(chunk)) => {
                let output = has_output(&chunk);
                early.push(chunk);
                if output {
                    return (early, None);
                }
                if early.len() == 1 {
                    deadline = deadline.min(tokio::time::Instant::now() + STATUS_WAIT_AFTER_CHUNK);
                }
            }
            Ok(None) => {
                let err = match tokio::time::timeout_at(deadline, err_rx).await {
                    Err(_) => None,
                    Ok(result) => Some(result.unwrap_or_else(|_| cut_short())),
                };
                return (early, err);
            }
        }
    }
}

fn cut_short() -> ApiError {
    ApiError::BadGateway("stream ended before the reply was complete".into())
}

/// Metrics and the admin event at the end of a streamed request.
async fn finish_stream(
    guard: InFlightStreamGuard,
    estimated_prompt_tokens: f64,
    usage: Option<&Usage>,
    err: Option<&ApiError>,
) {
    count_stream(if err.is_some() {
        "server_error"
    } else {
        "success"
    });
    // route/backend labels aren't known when streaming, so use a
    // coarse "streaming" label for the token histograms.
    metrics::histogram!(
        PROMPT_TOKENS,
        "route" => "streaming",
        "backend" => "streaming",
    )
    .record(usage.map_or(estimated_prompt_tokens, |u| u.prompt_tokens as f64));
    if let Some(usage) = usage {
        metrics::histogram!(
            COMPLETION_TOKENS,
            "route" => "streaming",
            "backend" => "streaming",
        )
        .record(usage.completion_tokens as f64);
    }
    // Admin lifecycle event — disarms guard, decrements counter, records event.
    guard.finalize(usage, err.map(ToString::to_string)).await;
}

/// The outcome of a chat request, before it is written in a client's format.
pub(crate) enum ChatOutcome {
    Full {
        response: ChatCompletionResponse,
        /// `x-flarion-*`: which route and backend served the request.
        headers: HeaderMap,
    },
    Stream(ChatStream),
}

pub(crate) enum ChatEvent {
    /// Always has choices and never a usage.
    Chunk(ChatCompletionChunk),
    /// The reply is complete. `usage` is a chunk without choices.
    Finished { usage: Option<ChatCompletionChunk> },
    /// The reply failed. The error is safe to show to the client.
    Failed(ApiError),
}

/// A running reply. Dropping it before its last event cancels the reply and
/// counts it as canceled.
pub(crate) struct ChatStream {
    early: std::vec::IntoIter<ChatCompletionChunk>,
    rx: mpsc::Receiver<ChatCompletionChunk>,
    err_rx: oneshot::Receiver<ApiError>,
    /// `None` once the last event is out.
    guard: Option<InFlightStreamGuard>,
    estimated_prompt_tokens: f64,
    finished: bool,
    usage_chunk: Option<ChatCompletionChunk>,
}

impl ChatStream {
    /// The next event; `None` after `Finished` or `Failed`.
    pub(crate) async fn next(&mut self) -> Option<ChatEvent> {
        self.guard.as_ref()?;
        loop {
            let next = match self.early.next() {
                Some(chunk) => Some(chunk),
                None => self.rx.recv().await,
            };
            let Some(mut chunk) = next else {
                return self.end().await;
            };
            self.finished |= chunk.choices.iter().any(|c| c.finish_reason.is_some());
            if let Some(usage) = chunk.usage.take() {
                self.usage_chunk = Some(ChatCompletionChunk {
                    id: chunk.id.clone(),
                    object: chunk.object.clone(),
                    created: chunk.created,
                    model: chunk.model.clone(),
                    choices: Vec::new(),
                    usage: Some(usage),
                });
            }
            // Upstreams send usage on its own; the client gets it at the end.
            if !chunk.choices.is_empty() {
                return Some(ChatEvent::Chunk(chunk));
            }
        }
    }

    async fn end(&mut self) -> Option<ChatEvent> {
        let mut err = (&mut self.err_rx)
            .await
            .ok()
            .map(ApiError::for_running_stream);
        // The client is still here, so a missing finish_reason means that
        // the reply was cut short, whatever the backend says.
        if err.is_none() && !self.finished {
            err = Some(cut_short());
        }
        self.close(err.as_ref()).await;
        Some(match err {
            Some(err) => ChatEvent::Failed(err),
            None => ChatEvent::Finished {
                usage: self.usage_chunk.take(),
            },
        })
    }

    /// Give up on a reply that cannot be passed on, and count it as failed.
    pub(crate) async fn fail(mut self, err: ApiError) {
        self.close(Some(&err)).await;
    }

    async fn close(&mut self, err: Option<&ApiError>) {
        let usage = self.usage_chunk.as_ref().and_then(|c| c.usage.as_ref());
        if let Some(guard) = self.guard.take() {
            finish_stream(guard, self.estimated_prompt_tokens, usage, err).await;
        }
    }
}

/// `POST /v1/chat/completions`.
pub async fn chat_completions(
    State(state): State<ApiState>,
    headers: HeaderMap,
    ApiJson(request): ApiJson<ChatCompletionRequest>,
) -> Result<axum::response::Response, ApiError> {
    let include_usage = request.wants_stream_usage();
    Ok(match run_chat(&state, &headers, request).await? {
        ChatOutcome::Full { response, headers } => (headers, Json(response)).into_response(),
        ChatOutcome::Stream(chat) => openai_sse(chat, include_usage),
    })
}

/// Serve `request`: everything about it that no client format has a say in.
///
/// A streamed reply is returned once it has output, or after the waits of
/// [`await_output`], so failures before that are plain errors.
pub(crate) async fn run_chat(
    state: &ApiState,
    headers: &HeaderMap,
    mut request: ChatCompletionRequest,
) -> Result<ChatOutcome, ApiError> {
    let start = Instant::now();
    let registry = state.registry.clone();
    let admin = state.admin.clone();

    let backend = registry
        .get(&request.model)
        .ok_or_else(|| ApiError::ModelNotFound {
            requested: request.model.clone(),
            available: registry.ids(),
        })?;

    if request.messages.is_empty() {
        return Err(ApiError::BadRequest("messages cannot be empty".to_string()));
    }
    if request.messages.len() > state.max_messages {
        return Err(ApiError::BadRequest(format!(
            "too many messages: {} (max {}, set by [server].max_messages)",
            request.messages.len(),
            state.max_messages
        )));
    }
    // Clamp max_tokens silently — matches OpenAI behavior. Each backend
    // reports its own cap via the trait method; RoutedBackend returns the
    // MIN across its fallback chain.
    let cap = backend.max_tokens_cap();
    if request.max_tokens > cap {
        request.max_tokens = cap;
    }

    let header_map = if backend.needs_headers() {
        headers_to_map(headers)
    } else {
        std::collections::HashMap::new()
    };
    // Routes pick their targets by header, so validation sees them too.
    REQUEST_HEADERS
        .scope(header_map.clone(), backend.validate(&request))
        .await?;

    let prompt_tokens = estimate_prompt_tokens(&request) as f64;
    let model_id = request.model.clone();
    let is_stream = request.stream;

    let req_id = if admin.is_some() {
        format!("req_{}", uuid::Uuid::new_v4().simple())
    } else {
        String::new()
    };

    if is_stream {
        // Streaming: the status line may go out before a target has answered,
        // so the X-Flarion-* trace headers are not set — the routing trace is
        // only surfaced via server logs and metrics emitted by RoutedBackend.

        if let Some(admin) = admin.as_ref() {
            admin.tracker.in_flight_inc(&model_id);
        }
        // From here on a client that leaves is counted as canceled.
        let guard = InFlightStreamGuard {
            admin: admin.clone(),
            model_id: model_id.clone(),
            req_id: req_id.clone(),
            started: start,
            backend_id: model_id.clone(),
            armed: true,
        };
        if let Some(admin) = admin.as_ref() {
            admin
                .tracker
                .record(crate::admin::types::RequestEvent::Started {
                    id: req_id,
                    ts: chrono::Utc::now().to_rfc3339(),
                    route: None,
                    backend: model_id.clone(),
                })
                .await;
        }

        let (tx, mut rx) = mpsc::channel::<ChatCompletionChunk>(256);
        let backend_clone = backend.clone();

        // Surface a terminal failure (if any) from the background task to the
        // SSE stream. A oneshot is enough: only the first failure matters.
        let (err_tx, mut err_rx) = oneshot::channel::<ApiError>();

        tokio::spawn(async move {
            let (result, _trace) = with_trace(async move {
                REQUEST_HEADERS
                    .scope(header_map, async move {
                        backend_clone.chat_completion_stream(request, tx).await
                    })
                    .await
            })
            .await;
            if let Err(e) = result {
                tracing::error!(error = %e, "streaming inference failed");
                let _ = err_tx.send(ApiError::from(e));
            }
        });

        let (early, err) = await_output(&mut rx, &mut err_rx).await;
        if let Some(err) = err {
            finish_stream(guard, prompt_tokens, None, Some(&err)).await;
            return Err(err);
        }

        Ok(ChatOutcome::Stream(ChatStream {
            early: early.into_iter(),
            rx,
            err_rx,
            guard: Some(guard),
            estimated_prompt_tokens: prompt_tokens,
            finished: false,
            usage_chunk: None,
        }))
    } else {
        // Non-streaming: full instrumentation with InFlightGuard + lifecycle events.
        let guard = admin
            .as_ref()
            .map(|a| InFlightGuard::new(a.clone(), model_id.clone()));

        if let Some(admin) = admin.as_ref() {
            admin
                .tracker
                .record(crate::admin::types::RequestEvent::Started {
                    id: req_id.clone(),
                    ts: chrono::Utc::now().to_rfc3339(),
                    route: None,
                    backend: model_id.clone(),
                })
                .await;
        }

        let (result, trace) = with_trace(async move {
            REQUEST_HEADERS
                .scope(
                    header_map,
                    async move { backend.chat_completion(request).await },
                )
                .await
        })
        .await;

        let elapsed = start.elapsed().as_secs_f64();
        let (route_label, backend_label) = match (&trace.route_id, &trace.backend_id) {
            (Some(r), Some(b)) => (r.clone(), b.clone()),
            _ => ("direct".to_string(), model_id.clone()),
        };

        metrics::histogram!(
            REQUEST_DURATION_SECONDS,
            "route" => route_label.clone(),
            "backend" => backend_label.clone(),
        )
        .record(elapsed);
        metrics::histogram!(
            PROMPT_TOKENS,
            "route" => route_label.clone(),
            "backend" => backend_label.clone(),
        )
        .record(
            result
                .as_ref()
                .map_or(prompt_tokens, |r| r.usage.prompt_tokens as f64),
        );

        // Emit terminal lifecycle event; guard drops at function return and
        // decrements the in-flight counter exactly once.
        if let Some(admin) = admin.as_ref() {
            let duration_ms = start.elapsed().as_millis() as u64;
            let event = match &result {
                Ok(resp) => crate::admin::types::RequestEvent::Completed {
                    id: req_id,
                    ts: chrono::Utc::now().to_rfc3339(),
                    route: trace.route_id.clone(),
                    matched_rule: trace.rule.clone(),
                    backend: trace.backend_id.clone().unwrap_or_else(|| model_id.clone()),
                    fallback_count: trace.fallback_count,
                    status: "ok".into(),
                    ttft_ms: None,
                    duration_ms,
                    prompt_tokens: resp.usage.prompt_tokens as u64,
                    completion_tokens: resp.usage.completion_tokens as u64,
                },
                Err(e) => crate::admin::types::RequestEvent::Failed {
                    id: req_id,
                    ts: chrono::Utc::now().to_rfc3339(),
                    backend: trace.backend_id.clone().unwrap_or_else(|| model_id.clone()),
                    reason: e.to_string(),
                    duration_ms,
                },
            };
            admin.tracker.record(event).await;
        }

        // guard drops here, decrementing in-flight counter
        drop(guard);

        match result {
            Ok(response) => {
                metrics::histogram!(
                    COMPLETION_TOKENS,
                    "route" => route_label.clone(),
                    "backend" => backend_label.clone(),
                )
                .record(response.usage.completion_tokens as f64);
                metrics::counter!(
                    REQUESTS_TOTAL,
                    "route" => route_label.clone(),
                    "backend" => backend_label.clone(),
                    "status" => "success",
                )
                .increment(1);

                let mut headers = HeaderMap::new();
                insert_trace_headers(&mut headers, &trace, &model_id);
                Ok(ChatOutcome::Full { response, headers })
            }
            Err(err) => {
                metrics::counter!(
                    REQUESTS_TOTAL,
                    "route" => route_label,
                    "backend" => backend_label,
                    "status" => "server_error",
                )
                .increment(1);
                Err(ApiError::from(err))
            }
        }
    }
}

fn headers_to_map(headers: &HeaderMap) -> std::collections::HashMap<String, String> {
    headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|v| (name.as_str().to_string(), v.to_string()))
        })
        .collect()
}

fn insert_trace_headers(out: &mut HeaderMap, trace: &RouteTrace, direct_id: &str) {
    if let Some(ref r) = trace.route_id {
        if let Ok(v) = HeaderValue::from_str(r) {
            out.insert("x-flarion-route", v);
        }
    } else {
        out.insert("x-flarion-route", HeaderValue::from_static("direct"));
    }
    if let Some(ref rule) = trace.rule
        && let Ok(v) = HeaderValue::from_str(rule)
    {
        out.insert("x-flarion-rule", v);
    }
    let backend = trace.backend_id.as_deref().unwrap_or(direct_id);
    if let Ok(v) = HeaderValue::from_str(backend) {
        out.insert("x-flarion-backend", v);
    }
    // Fallback count is only meaningful for routed requests.
    if trace.route_id.is_some() {
        out.insert(
            "x-flarion-fallback-count",
            HeaderValue::from(trace.fallback_count),
        );
    }
}

/// Write a reply as OpenAI chunks, ending in `[DONE]` or an `error` event.
fn openai_sse(chat: ChatStream, include_usage: bool) -> axum::response::Response {
    let state = (chat, FastSseChunkEncoder::new(), None);
    let events = futures_util::stream::unfold(state, move |state| async move {
        let (mut chat, mut encoder, done) = state;
        if let Some(done) = done {
            return Some((Ok::<_, Infallible>(done), (chat, encoder, None)));
        }
        let mut after = None;
        let event = match chat.next().await? {
            ChatEvent::Chunk(chunk) => match encoder.encode(&chunk) {
                Ok(data) => Event::default().data(data),
                Err(e) => {
                    // Serialization failure is a bug in our own types; emit
                    // a visible SSE `error` event instead of a silent drop.
                    tracing::error!(error = %e, "failed to serialize SSE chunk");
                    Event::default()
                        .event("error")
                        .data(r#"{"error":{"message":"internal serialization error","type":"server_error","code":"internal_error"}}"#)
                }
            },
            ChatEvent::Failed(err) => Event::default()
                .event("error")
                .data(err.openai_body().to_string()),
            ChatEvent::Finished { usage } => {
                let done = Event::default().data("[DONE]");
                match usage
                    .filter(|_| include_usage)
                    .and_then(|chunk| serde_json::to_string(&chunk).ok())
                {
                    Some(usage) => {
                        after = Some(done);
                        Event::default().data(usage)
                    }
                    None => done,
                }
            }
        };
        Some((Ok(event), (chat, encoder, after)))
    });
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}

const SSE_FAST_SUFFIX: &[u8] = br#"},"finish_reason":null}]}"#;

/// Encodes OpenAI-format SSE chunks using a cached JSON prefix for the common
/// single-choice content delta path (`choices.len() == 1`, `delta.role.is_none()`,
/// `finish_reason.is_none()`, `delta.content.is_some()`). Only `delta.content` is
/// serialized per token via `serde_json::to_writer`, guaranteeing byte-for-byte
/// identical JSON escaping while avoiding full struct traversal. Role, final, and
/// multi-choice chunks fall back to `serde_json::to_string`.
struct FastSseChunkEncoder {
    id: String,
    object: String,
    created: i64,
    model: String,
    choice_index: u32,
    prefix: Vec<u8>,
    has_cached: bool,
}

impl FastSseChunkEncoder {
    fn new() -> Self {
        Self {
            id: String::new(),
            object: String::new(),
            created: 0,
            model: String::new(),
            choice_index: 0,
            prefix: Vec::new(),
            has_cached: false,
        }
    }

    fn update_prefix(
        &mut self,
        chunk: &ChatCompletionChunk,
        choice_index: u32,
    ) -> Result<(), serde_json::Error> {
        let mut p =
            Vec::with_capacity(64 + chunk.id.len() + chunk.object.len() + chunk.model.len());
        p.extend_from_slice(br#"{"id":"#);
        serde_json::to_writer(&mut p, &chunk.id)?;
        p.extend_from_slice(br#","object":"#);
        serde_json::to_writer(&mut p, &chunk.object)?;
        p.extend_from_slice(br#","created":"#);
        serde_json::to_writer(&mut p, &chunk.created)?;
        p.extend_from_slice(br#","model":"#);
        serde_json::to_writer(&mut p, &chunk.model)?;
        p.extend_from_slice(br#","choices":[{"index":"#);
        serde_json::to_writer(&mut p, &choice_index)?;
        p.extend_from_slice(br#","delta":{"content":"#);

        self.prefix = p;
        self.id.clear();
        self.id.push_str(&chunk.id);
        self.object.clear();
        self.object.push_str(&chunk.object);
        self.created = chunk.created;
        self.model.clear();
        self.model.push_str(&chunk.model);
        self.choice_index = choice_index;
        self.has_cached = true;
        Ok(())
    }

    fn encode(&mut self, chunk: &ChatCompletionChunk) -> Result<String, serde_json::Error> {
        if chunk.choices.len() != 1 {
            return serde_json::to_string(chunk);
        }
        let choice = &chunk.choices[0];
        if choice.delta.role.is_some()
            || choice.delta.tool_calls.is_some()
            || choice.finish_reason.is_some()
        {
            return serde_json::to_string(chunk);
        }
        let Some(content) = choice.delta.content.as_deref() else {
            return serde_json::to_string(chunk);
        };

        if !self.has_cached
            || self.created != chunk.created
            || self.choice_index != choice.index
            || self.id != chunk.id
            || self.object != chunk.object
            || self.model != chunk.model
        {
            self.update_prefix(chunk, choice.index)?;
        }

        let mut out =
            Vec::with_capacity(self.prefix.len() + content.len() + SSE_FAST_SUFFIX.len() + 2);
        out.extend_from_slice(&self.prefix);
        serde_json::to_writer(&mut out, content)?;
        out.extend_from_slice(SSE_FAST_SUFFIX);
        Ok(String::from_utf8(out)
            .expect("JSON output from ASCII literals and serde_json is valid UTF-8"))
    }
}

#[cfg(test)]
mod admin_emission_tests {
    use super::*;
    use crate::admin::state::AdminState;
    use crate::api::types::{ChatCompletionRequest, ChatMessage};
    use crate::engine::registry::BackendRegistry;
    use crate::engine::testing::MockBackend;
    use axum::extract::State;

    fn mk_request(model: &str, stream: bool) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: model.into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
                ..Default::default()
            }],
            stream,
            temperature: 0.7,
            top_p: 0.9,
            max_tokens: 32,
            stop: vec![],
            seed: None,
            response_format: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn non_streaming_emits_started_and_completed() {
        let mut reg = BackendRegistry::new();
        reg.insert("m".into(), Arc::new(MockBackend::succeeding("m", "hello")));
        let registry = Arc::new(reg);
        let admin = Arc::new(AdminState::new(
            registry.clone(),
            Vec::new(),
            Arc::new(crate::config::FlarionConfig::default()),
            "127.0.0.1:0".into(),
            100,
        ));

        let state = crate::server::ApiState {
            registry: registry.clone(),
            admin: Some(admin.clone()),
            max_messages: 100,
        };
        let _resp = chat_completions(
            State(state),
            HeaderMap::new(),
            ApiJson(mk_request("m", false)),
        )
        .await
        .unwrap();

        let events = admin.tracker.tail(10).await;
        assert_eq!(
            events.len(),
            2,
            "expected Started + Completed, got {} events",
            events.len()
        );
        assert!(matches!(
            events[0],
            crate::admin::types::RequestEvent::Started { .. }
        ));
        assert!(matches!(
            events[1],
            crate::admin::types::RequestEvent::Completed { .. }
        ));
        assert_eq!(admin.tracker.in_flight("m"), 0, "counter must be balanced");
    }

    #[tokio::test]
    async fn non_streaming_without_admin_is_silent() {
        let mut reg = BackendRegistry::new();
        reg.insert("m".into(), Arc::new(MockBackend::succeeding("m", "hello")));
        let registry = Arc::new(reg);
        let state = crate::server::ApiState {
            registry,
            admin: None,
            max_messages: 100,
        };
        let _resp = chat_completions(
            State(state),
            HeaderMap::new(),
            ApiJson(mk_request("m", false)),
        )
        .await
        .unwrap();
        // No panic, handler returns Ok — assertion is behavioral absence of effects.
    }

    #[tokio::test]
    async fn streaming_emits_started_and_completed_on_clean_finish() {
        use http_body_util::BodyExt;

        let mut reg = BackendRegistry::new();
        reg.insert(
            "m".into(),
            Arc::new(MockBackend::streaming_chunks(
                "m",
                vec!["hel".into(), "lo".into()],
            )),
        );
        let registry = Arc::new(reg);
        let admin = Arc::new(AdminState::new(
            registry.clone(),
            Vec::new(),
            Arc::new(crate::config::FlarionConfig::default()),
            "127.0.0.1:0".into(),
            100,
        ));

        let state = crate::server::ApiState {
            registry: registry.clone(),
            admin: Some(admin.clone()),
            max_messages: 100,
        };
        let resp = chat_completions(
            State(state),
            HeaderMap::new(),
            ApiJson(mk_request("m", true)),
        )
        .await
        .unwrap();

        // Drain the SSE body so the reply runs to completion.
        let mut body = resp.into_body();
        while let Some(frame) = body.frame().await {
            let _ = frame;
        }

        // finalize runs before the last event, which the drain above awaited.
        let events = admin.tracker.tail(10).await;
        assert!(
            events.len() >= 2,
            "expected at least Started + Completed, got: {events:?}"
        );
        assert!(
            matches!(
                events.first(),
                Some(crate::admin::types::RequestEvent::Started { .. })
            ),
            "first event: {:?}",
            events.first()
        );
        assert!(
            matches!(
                events.last(),
                Some(crate::admin::types::RequestEvent::Completed {
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    ..
                })
            ),
            "last event: {:?}",
            events.last()
        );
        assert_eq!(admin.tracker.in_flight("m"), 0, "counter must be balanced");
    }
}

#[cfg(test)]
mod stream_guard_tests {
    use super::*;
    use crate::admin::state::AdminState;
    use crate::admin::types::RequestEvent;
    use crate::engine::registry::BackendRegistry;

    #[tokio::test]
    async fn a_dropped_stream_is_recorded_as_canceled() {
        let admin = Arc::new(AdminState::new(
            Arc::new(BackendRegistry::new()),
            Vec::new(),
            Arc::new(crate::config::FlarionConfig::default()),
            "127.0.0.1:0".into(),
            100,
        ));
        admin.tracker.in_flight_inc("m");
        drop(InFlightStreamGuard {
            admin: Some(admin.clone()),
            model_id: "m".into(),
            req_id: "r".into(),
            started: Instant::now(),
            backend_id: "m".into(),
            armed: true,
        });
        assert_eq!(admin.tracker.in_flight("m"), 0);
        // The event is recorded by a spawned task on this same thread.
        tokio::task::yield_now().await;
        let events = admin.tracker.tail(10).await;
        assert!(
            matches!(&events[..], [RequestEvent::Canceled { id, .. }] if id == "r"),
            "{events:?}"
        );
    }
}

#[cfg(test)]
mod fast_sse_encoder_tests {
    use super::*;
    use crate::api::types::{ChatCompletionChunkChoice, ChatDelta};

    fn content_chunk(
        id: &str,
        model: &str,
        created: i64,
        index: u32,
        content: &str,
    ) -> ChatCompletionChunk {
        ChatCompletionChunk {
            id: id.into(),
            object: "chat.completion.chunk".into(),
            created,
            model: model.into(),
            choices: vec![ChatCompletionChunkChoice {
                index,
                delta: ChatDelta {
                    role: None,
                    content: Some(content.into()),
                    ..Default::default()
                },
                finish_reason: None,
            }],
            usage: None,
        }
    }

    #[test]
    fn matches_serde_for_ascii_escapes_and_unicode() {
        let mut enc = FastSseChunkEncoder::new();
        let samples = [
            "",
            "hello world",
            "quote: \"hi\"",
            "backslash: \\path\\to\\file",
            "newlines:\n\r\t\x08\x0c\x00\x1f",
            "slash: a/b/c",
            "unicode: café 日本語 🚀 \u{2028}\u{2029}",
        ];
        for s in samples {
            let chunk = content_chunk("chatcmpl-1", "qwen2.5-0.5b", 1_700_000_000, 0, s);
            let fast = enc.encode(&chunk).unwrap();
            let expected = serde_json::to_string(&chunk).unwrap();
            assert_eq!(fast, expected, "mismatch for content {s:?}");
        }
    }

    #[test]
    fn refreshes_prefix_when_metadata_or_index_changes() {
        let mut enc = FastSseChunkEncoder::new();
        let chunks = [
            content_chunk("chatcmpl-1", "model-a", 100, 0, "first"),
            content_chunk("chatcmpl-2", "model-a", 100, 0, "new-id"),
            content_chunk("chatcmpl-2", "model-\"quoted\"\\b", 101, 2, "new-meta"),
            ChatCompletionChunk {
                id: "chatcmpl-3".into(),
                object: "custom.chunk".into(),
                created: -5,
                model: "m".into(),
                choices: vec![ChatCompletionChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: Some("custom-obj".into()),
                        ..Default::default()
                    },
                    finish_reason: None,
                }],
                usage: None,
            },
        ];
        for chunk in chunks {
            assert_eq!(
                enc.encode(&chunk).unwrap(),
                serde_json::to_string(&chunk).unwrap()
            );
        }
    }

    #[test]
    fn falls_back_for_role_final_empty_delta_and_multi_choice_chunks() {
        let mut enc = FastSseChunkEncoder::new();
        let fallbacks = [
            // Role-only opening chunk
            ChatCompletionChunk {
                id: "chatcmpl-1".into(),
                object: "chat.completion.chunk".into(),
                created: 100,
                model: "m".into(),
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
            },
            // Role + content chunk
            ChatCompletionChunk {
                id: "chatcmpl-1".into(),
                object: "chat.completion.chunk".into(),
                created: 100,
                model: "m".into(),
                choices: vec![ChatCompletionChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: Some("assistant".into()),
                        content: Some("hi".into()),
                        ..Default::default()
                    },
                    finish_reason: None,
                }],
                usage: None,
            },
            // Final chunk with finish_reason
            ChatCompletionChunk {
                id: "chatcmpl-1".into(),
                object: "chat.completion.chunk".into(),
                created: 100,
                model: "m".into(),
                choices: vec![ChatCompletionChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        content: None,
                        ..Default::default()
                    },
                    finish_reason: Some("stop".into()),
                }],
                usage: None,
            },
            // Multi-choice chunk
            ChatCompletionChunk {
                id: "chatcmpl-1".into(),
                object: "chat.completion.chunk".into(),
                created: 100,
                model: "m".into(),
                choices: vec![
                    ChatCompletionChunkChoice {
                        index: 0,
                        delta: ChatDelta {
                            role: None,
                            content: Some("a".into()),
                            ..Default::default()
                        },
                        finish_reason: None,
                    },
                    ChatCompletionChunkChoice {
                        index: 1,
                        delta: ChatDelta {
                            role: None,
                            content: Some("b".into()),
                            ..Default::default()
                        },
                        finish_reason: None,
                    },
                ],
                usage: None,
            },
            // Empty choices
            ChatCompletionChunk {
                id: "chatcmpl-1".into(),
                object: "chat.completion.chunk".into(),
                created: 100,
                model: "m".into(),
                choices: vec![],
                usage: None,
            },
        ];
        for chunk in fallbacks {
            assert_eq!(
                enc.encode(&chunk).unwrap(),
                serde_json::to_string(&chunk).unwrap()
            );
        }
    }
}
