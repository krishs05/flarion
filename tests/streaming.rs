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
    assert_eq!(resp.status(), StatusCode::OK);
    let mut text = String::new();
    let mut chunks = resp.into_body().into_data_stream();
    while let Some(chunk) = chunks.next().await {
        text.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
    }
    SseBody {
        data: text
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(String::from)
            .collect(),
        error: text.contains("event: error"),
    }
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
        String::new(),
    ] {
        let (backend, _server) = cloud("openai", &sse).await;
        let body = stream(backend, serde_json::json!({})).await;
        assert!(body.error && !body.done(), "{sse:?} gave {:?}", body.data);
    }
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
        String::new(),
    ] {
        let (backend, _server) = cloud("anthropic", &sse).await;
        let body = stream(backend, serde_json::json!({})).await;
        assert!(body.error && !body.done(), "{sse:?} gave {:?}", body.data);
    }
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
