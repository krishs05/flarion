//! Phase 2e: true-streaming integration tests. Uses MockBackend (no GPU).

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use flarion::api::types::{ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse};
use flarion::engine::backend::{InferenceBackend, ModelInfo};
use flarion::engine::registry::BackendRegistry;
use flarion::engine::testing::MockBackend;
use flarion::error::EngineError;
use futures_util::StreamExt;
use tower::ServiceExt;

fn build_app_with_backend(backend: Arc<dyn InferenceBackend>) -> axum::Router {
    let mut registry = BackendRegistry::new();
    registry.insert("mock".into(), backend);
    let registry = Arc::new(registry);

    let config = flarion::config::FlarionConfig::default();
    flarion::server::create_router(registry, &config.server, &config.metrics, None)
}

fn chat_request_body(stream: bool) -> String {
    serde_json::json!({
        "model": "mock",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": stream,
    })
    .to_string()
}

#[tokio::test]
async fn stream_delivers_chunks_progressively() {
    let backend = Arc::new(MockBackend::streaming_paced(
        "mock",
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        Duration::from_millis(50),
    ));
    let app = build_app_with_backend(backend);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(chat_request_body(true)))
        .unwrap();

    let start = Instant::now();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let mut body_stream = resp.into_body().into_data_stream();
    let mut first_chunk_at: Option<Duration> = None;
    let mut chunk_count = 0;
    while let Some(chunk) = body_stream.next().await {
        let _bytes = chunk.unwrap();
        chunk_count += 1;
        if first_chunk_at.is_none() {
            first_chunk_at = Some(start.elapsed());
        }
    }

    assert!(
        chunk_count > 1,
        "expected multiple SSE chunks, got {chunk_count}"
    );
    let first_at = first_chunk_at.expect("no chunks received");
    assert!(
        first_at < Duration::from_millis(500),
        "first chunk arrived after {first_at:?}, not progressively"
    );
}

#[tokio::test]
async fn stream_client_disconnect_cancels_backend() {
    let backend = Arc::new(MockBackend::streaming_paced(
        "mock",
        vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()],
        Duration::from_millis(200),
    ));
    let backend_ref: Arc<MockBackend> = backend.clone();
    let app = build_app_with_backend(backend);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(chat_request_body(true)))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Read one chunk then drop body stream — simulates client disconnect.
    let mut body_stream = resp.into_body().into_data_stream();
    let _first = body_stream.next().await.unwrap().unwrap();
    drop(body_stream);

    // Wait long enough for the next send attempt to fail.
    tokio::time::sleep(Duration::from_millis(400)).await;

    assert!(
        backend_ref.cancel_observed(),
        "backend should have observed client disconnect"
    );
}

#[tokio::test]
async fn stream_completes_with_finish_reason() {
    let backend = Arc::new(MockBackend::streaming_chunks(
        "mock",
        vec!["all".into(), " done".into()],
    ));
    let app = build_app_with_backend(backend);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(chat_request_body(true)))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let mut body_stream = resp.into_body().into_data_stream();
    let mut body_text = String::new();
    while let Some(chunk) = body_stream.next().await {
        let bytes = chunk.unwrap();
        body_text.push_str(std::str::from_utf8(&bytes).unwrap());
    }

    assert!(
        body_text.contains("\"finish_reason\":\"stop\""),
        "got:\n{body_text}"
    );
    assert!(body_text.contains("[DONE]") || body_text.contains("finish_reason"));
}

/// The `data:` payloads of an SSE body, plus whether it had an `error` event.
struct SseBody {
    data: Vec<String>,
    error: bool,
}

impl SseBody {
    fn done(&self) -> bool {
        self.data.iter().any(|d| d == "[DONE]")
    }
    fn json(&self) -> Vec<serde_json::Value> {
        self.data
            .iter()
            .filter_map(|d| serde_json::from_str(d).ok())
            .collect()
    }
}

async fn stream(backend: Arc<dyn InferenceBackend>, extra: serde_json::Value) -> SseBody {
    let (status, text) = stream_text(backend, extra).await;
    assert_eq!(status, StatusCode::OK);
    SseBody {
        data: text
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(String::from)
            .collect(),
        error: text.contains("event: error"),
    }
}

async fn stream_text(
    backend: Arc<dyn InferenceBackend>,
    extra: serde_json::Value,
) -> (StatusCode, String) {
    let mut body = serde_json::json!({
        "model": "mock", "stream": true,
        "messages": [{"role": "user", "content": "hi"}],
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = build_app_with_backend(backend).oneshot(req).await.unwrap();
    let status = resp.status();
    let mut text = String::new();
    let mut chunks = resp.into_body().into_data_stream();
    while let Some(chunk) = chunks.next().await {
        text.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
    }
    (status, text)
}

/// A stream that fails before its first output is an ordinary error response.
async fn assert_502(backend: Arc<dyn InferenceBackend>) {
    let (status, text) = stream_text(backend, serde_json::json!({})).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    let body: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(body["error"]["type"], "server_error");
}

/// A cloud backend talking to a mock upstream that streams `sse`.
async fn cloud(kind: &str, sse: &str) -> (Arc<dyn InferenceBackend>, wiremock::MockServer) {
    let server = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("POST"))
        .respond_with(
            wiremock::ResponseTemplate::new(200).set_body_raw(sse.to_owned(), "text/event-stream"),
        )
        .mount(&server)
        .await;
    (cloud_backend(kind, &server.uri()), server)
}

fn cloud_backend(kind: &str, base_url: &str) -> Arc<dyn InferenceBackend> {
    use flarion::engine::{anthropic::AnthropicBackend, openai::OpenAICompatibleBackend};
    let cfg: flarion::config::ModelConfig = toml::from_str(&format!(
        "id = 'mock'\nbackend = '{kind}'\napi_key = 'k'\nbase_url = '{base_url}'\n"
    ))
    .unwrap();
    match kind {
        "anthropic" => Arc::new(AnthropicBackend::new(&cfg).unwrap()),
        _ => Arc::new(OpenAICompatibleBackend::new(&cfg, "openai").unwrap()),
    }
}

fn include_usage() -> serde_json::Value {
    serde_json::json!({"stream_options": {"include_usage": true}})
}

#[tokio::test]
async fn usage_chunk_is_sent_last_and_only_on_request() {
    let mock = || Arc::new(MockBackend::streaming_chunks("mock", vec!["a".into()]));

    let body = stream(mock(), include_usage()).await;
    let chunks = body.json();
    let (last, rest) = chunks.split_last().unwrap();
    assert_eq!(last["choices"], serde_json::json!([]));
    assert_eq!(last["usage"]["total_tokens"], 2);
    assert_eq!(last["object"], "chat.completion.chunk");
    assert_eq!(last["id"], rest[0]["id"]);
    assert!(rest.iter().all(|c| c.get("usage").is_none()));
    assert_eq!(body.data.last().unwrap(), "[DONE]");

    let body = stream(mock(), serde_json::json!({"stream_options": {}})).await;
    assert!(body.done());
    assert!(!body.data.concat().contains("usage"));
}

/// Sends some text, then returns `Ok` without a finish chunk.
struct CutShort;

#[async_trait::async_trait]
impl InferenceBackend for CutShort {
    async fn load(&self) -> Result<(), EngineError> {
        Ok(())
    }
    async fn chat_completion(
        &self,
        _: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, EngineError> {
        unreachable!()
    }
    async fn chat_completion_stream(
        &self,
        _: ChatCompletionRequest,
        tx: tokio::sync::mpsc::Sender<ChatCompletionChunk>,
    ) -> Result<(), EngineError> {
        let text = OPENAI_TEXT.trim().strip_prefix("data: ").unwrap();
        let _ = tx.send(serde_json::from_str(text).unwrap()).await;
        Ok(())
    }
    fn model_info(&self) -> ModelInfo {
        unreachable!()
    }
    fn provider(&self) -> &'static str {
        "test"
    }
}

#[tokio::test]
async fn a_stream_without_finish_reason_ends_in_an_error() {
    let body = stream(Arc::new(CutShort), include_usage()).await;
    assert!(body.error && !body.done(), "{:?}", body.data);
}

const OPENAI_TEXT: &str = concat!(
    r#"data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"up","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}],"usage":null}"#,
    "\n\n"
);
const OPENAI_FINISH: &str = concat!(
    r#"data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"up","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}"#,
    "\n\n"
);
const OPENAI_USAGE: &str = concat!(
    r#"data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"up","choices":[],"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}"#,
    "\n\ndata: [DONE]\n\n"
);

#[tokio::test]
async fn openai_stream_usage_reaches_the_client_only_when_asked() {
    let sse = [OPENAI_TEXT, OPENAI_FINISH, OPENAI_USAGE].concat();
    let (backend, server) = cloud("openai", &sse).await;

    let body = stream(backend.clone(), include_usage()).await;
    assert!(body.done() && !body.error);
    let last = body.json().pop().unwrap();
    assert_eq!(last["usage"]["prompt_tokens"], 11);
    assert_eq!(last["usage"]["completion_tokens"], 7);
    assert_eq!(last["model"], "mock");

    let body = stream(backend, serde_json::json!({})).await;
    assert!(body.done());
    assert!(!body.data.concat().contains("usage"));

    // Metrics need the counts, so upstream is always asked for them.
    for req in server.received_requests().await.unwrap() {
        let sent: serde_json::Value = req.body_json().unwrap();
        assert_eq!(sent["stream_options"]["include_usage"], true);
    }
}

#[tokio::test]
async fn openai_truncated_or_failed_streams_are_errors() {
    let error = "data: {\"error\":{\"message\":\"overloaded\"}}\n\n";
    for sse in [
        OPENAI_TEXT.to_string(),
        format!("{OPENAI_TEXT}data: [DONE]\n\n"),
        format!("{OPENAI_TEXT}{error}"),
    ] {
        let (backend, _server) = cloud("openai", &sse).await;
        let body = stream(backend, serde_json::json!({})).await;
        assert!(body.error && !body.done(), "{sse:?} gave {:?}", body.data);
    }
    assert_502(cloud("openai", "").await.0).await;
}

const ANTHROPIC_TEXT: &str = concat!(
    r#"data: {"type":"message_start","message":{"id":"m","usage":{"input_tokens":25,"output_tokens":1}}}"#,
    "\n\n",
    r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
    "\n\n",
    r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}"#,
    "\n\n",
);
const ANTHROPIC_STOP: &str = concat!(
    r#"data: {"type":"content_block_stop","index":0}"#,
    "\n\n",
    r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":15}}"#,
    "\n\n",
    r#"data: {"type":"message_stop"}"#,
    "\n\n",
);

#[tokio::test]
async fn anthropic_stream_maps_usage() {
    let (backend, _server) = cloud("anthropic", &[ANTHROPIC_TEXT, ANTHROPIC_STOP].concat()).await;
    let body = stream(backend, include_usage()).await;
    assert!(body.done() && !body.error);
    let last = body.json().pop().unwrap();
    assert_eq!(last["usage"]["prompt_tokens"], 25);
    assert_eq!(last["usage"]["completion_tokens"], 15);
}

#[tokio::test]
async fn anthropic_truncated_or_failed_streams_are_errors() {
    let error = "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\"}}\n\n";
    for sse in [
        ANTHROPIC_TEXT.to_string(),
        format!("{ANTHROPIC_TEXT}{error}"),
    ] {
        let (backend, _server) = cloud("anthropic", &sse).await;
        let body = stream(backend, serde_json::json!({})).await;
        assert!(body.error && !body.done(), "{sse:?} gave {:?}", body.data);
    }
    assert_502(cloud("anthropic", "").await.0).await;
}

/// An upstream whose connection breaks in the middle of the body.
#[tokio::test]
async fn a_broken_upstream_connection_is_an_error() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    for (kind, text) in [("openai", OPENAI_TEXT), ("anthropic", ANTHROPIC_TEXT)] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = sock.read(&mut [0u8; 8192]).await;
            let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: 99999\r\n\r\n";
            let _ = sock.write_all(format!("{head}{text}").as_bytes()).await;
        });
        let backend = cloud_backend(kind, &format!("http://{addr}"));
        let body = stream(backend, serde_json::json!({})).await;
        assert!(body.error && !body.done(), "{kind}: {:?}", body.data);
    }
}

/// A chunk with this delta, as OpenAI-style JSON.
fn chunk(delta: serde_json::Value, finish: Option<&str>) -> ChatCompletionChunk {
    serde_json::from_value(serde_json::json!({
        "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "mock",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }))
    .unwrap()
}

const NOW: Duration = Duration::ZERO;

fn role() -> ChatCompletionChunk {
    chunk(serde_json::json!({"role": "assistant"}), None)
}

fn text(content: &str) -> ChatCompletionChunk {
    chunk(serde_json::json!({"content": content}), None)
}

fn overflow() -> EngineError {
    EngineError::ContextLengthExceeded {
        requested: 5000,
        max: 4096,
    }
}

fn script(
    chunks: Vec<(Duration, ChatCompletionChunk)>,
    end: Result<(), EngineError>,
) -> Arc<MockBackend> {
    Arc::new(MockBackend::streaming_script("mock", chunks, end))
}

/// Local models announce the role before they check the context length.
#[tokio::test]
async fn an_error_after_the_role_chunk_still_sets_the_status() {
    let backend = script(vec![(NOW, role())], Err(overflow()));
    let (status, body) = stream_text(backend, serde_json::json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(
        body["error"]["message"],
        "invalid request: context length exceeded: requested 5000, max 4096"
    );
}

#[tokio::test]
async fn errors_after_output_keep_their_type_when_the_client_can_act_on_them() {
    let limited = EngineError::RateLimited { retry_after: None };
    for (err, message, code) in [
        (
            overflow(),
            "invalid request: context length exceeded: requested 5000, max 4096",
            "bad_request",
        ),
        (limited, "upstream rate limited", "rate_limit_exceeded"),
        (
            EngineError::InferenceFailed("secret".into()),
            "upstream streaming error",
            "upstream_error",
        ),
    ] {
        let backend = script(vec![(NOW, role()), (NOW, text("Hi"))], Err(err));
        let body = stream(backend, serde_json::json!({})).await;
        assert!(body.error && !body.done());
        let events = body.json();
        assert_eq!(events[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(events[1]["choices"][0]["delta"]["content"], "Hi");
        assert_eq!(events[2]["error"]["message"], message);
        assert_eq!(events[2]["error"]["code"], code);
    }
}

#[tokio::test(start_paused = true)]
async fn the_status_line_waits_only_so_long() {
    async fn head_after(backend: Arc<MockBackend>) -> (Duration, StatusCode, String) {
        let start = tokio::time::Instant::now();
        let req = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(chat_request_body(true)))
            .unwrap();
        let resp = build_app_with_backend(backend).oneshot(req).await.unwrap();
        let (waited, status) = (start.elapsed(), resp.status());
        let mut text = String::new();
        let mut chunks = resp.into_body().into_data_stream();
        while let Some(chunk) = chunks.next().await {
            text.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
        }
        (waited, status, text)
    }
    let ms = Duration::from_millis;

    // Silent for 6 s: the headers go out after 5 s, the error follows as SSE.
    let silent = MockBackend::timing_out("mock", ms(6000));
    let (waited, status, body) = head_after(Arc::new(silent)).await;
    assert!(waited >= ms(5000) && waited < ms(5100), "{waited:?}");
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("event: error"), "{body}");
    assert!(body.contains("upstream streaming error"), "{body}");

    // A long prompt: only the role chunk, then nothing for 3 s.
    let chunks = vec![
        (ms(100), role()),
        (ms(3000), text("Hi")),
        (NOW, chunk(serde_json::json!({}), Some("stop"))),
    ];
    let (waited, status, body) = head_after(script(chunks, Ok(()))).await;
    assert!(waited >= ms(600) && waited < ms(700), "{waited:?}");
    assert_eq!(status, StatusCode::OK);
    let (role_at, text_at) = (body.find("\"role\""), body.find("\"Hi\""));
    assert!(role_at.is_some() && role_at < text_at, "{body}");
    assert!(body.trim_end().ends_with("[DONE]"), "{body}");
}

#[tokio::test]
async fn a_client_that_leaves_during_the_wait_is_counted_as_canceled() {
    use flarion::admin::{state::AdminState, types::RequestEvent};
    let mut registry = BackendRegistry::new();
    let silent = MockBackend::timing_out("mock", Duration::from_secs(60));
    registry.insert("mock".into(), Arc::new(silent));
    let registry = Arc::new(registry);
    let config = Arc::new(flarion::config::FlarionConfig::default());
    let admin = Arc::new(AdminState::new(
        registry.clone(),
        Vec::new(),
        config.clone(),
        "127.0.0.1:0".into(),
        100,
    ));
    let app = flarion::server::create_router_with_admin(
        registry,
        admin.clone(),
        &config.server,
        &config.metrics,
        None,
    );
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(chat_request_body(true)))
        .unwrap();
    let gone = tokio::time::timeout(Duration::from_millis(100), app.oneshot(req)).await;
    assert!(gone.is_err(), "the response must still be held back");
    assert_eq!(admin.tracker.in_flight("mock"), 0);
    tokio::time::sleep(Duration::from_millis(10)).await;
    let events = admin.tracker.tail(10).await;
    assert!(
        matches!(
            events[..],
            [RequestEvent::Started { .. }, RequestEvent::Canceled { .. }]
        ),
        "{events:?}"
    );
}

/// The exact bytes that OpenAI clients get, for a stream with every kind of
/// chunk. Written against the code before the handler was split up.
#[tokio::test]
async fn openai_stream_bytes_are_pinned() {
    let call = serde_json::json!({"tool_calls": [{"index": 0, "id": "call_1",
        "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}]});
    let mut usage = chunk(serde_json::json!({}), None);
    usage.id = "u".into();
    usage.choices.clear();
    usage.usage = Some(flarion::api::types::Usage::new(3, 4));
    let chunks = || {
        vec![
            (NOW, role()),
            (NOW, text("Hi \"there\"\n\u{1F680}")),
            (NOW, chunk(call.clone(), None)),
            (NOW, chunk(serde_json::json!({}), Some("tool_calls"))),
            (NOW, usage.clone()),
        ]
    };
    let head = concat!(
        r#"data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#,
        "\n\n",
        r#"data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"content":"Hi \"there\"\n🚀"},"finish_reason":null}]}"#,
        "\n\n",
        r#"data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}]},"finish_reason":null}]}"#,
        "\n\n",
        r#"data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        "\n\n",
    );
    let usage_event = concat!(
        r#"data: {"id":"u","object":"chat.completion.chunk","created":1,"model":"mock","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}"#,
        "\n\n",
    );
    let error_event = concat!(
        "event: error\n",
        r#"data: {"error":{"message":"upstream streaming error","type":"server_error","code":"upstream_error"}}"#,
        "\n\n",
    );
    let done = "data: [DONE]\n\n";

    let (_, body) = stream_text(script(chunks(), Ok(())), include_usage()).await;
    assert_eq!(body, format!("{head}{usage_event}{done}"));
    let (_, body) = stream_text(script(chunks(), Ok(())), serde_json::json!({})).await;
    assert_eq!(body, format!("{head}{done}"));
    let failed = Err(EngineError::Network("gone".into()));
    let (_, body) = stream_text(script(chunks(), failed), include_usage()).await;
    assert_eq!(body, format!("{head}{error_event}"));

    let mock = Arc::new(MockBackend::succeeding("mock", "Hi \"there\""));
    let (_, body) = stream_text(mock, serde_json::json!({"stream": false})).await;
    assert_eq!(
        body,
        concat!(
            r#"{"id":"chatcmpl-mock-mock","object":"chat.completion","created":0,"model":"mock","#,
            r#""choices":[{"index":0,"message":{"role":"assistant","content":"Hi \"there\""},"finish_reason":"stop"}],"#,
            r#""usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#
        )
    );
}
