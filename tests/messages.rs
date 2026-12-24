//! `POST /v1/messages` over HTTP: what Anthropic clients send and get back.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode};
use flarion::api::types::ChatCompletionChunk;
use flarion::config::{FlarionConfig, Matchers, ModelConfig, ServerConfig};
use flarion::engine::anthropic::AnthropicBackend;
use flarion::engine::backend::InferenceBackend;
use flarion::engine::openai::OpenAICompatibleBackend;
use flarion::engine::registry::BackendRegistry;
use flarion::engine::testing::MockBackend;
use flarion::error::EngineError;
use flarion::routing::matchers::CompiledMatchers;
use flarion::routing::routed_backend::RoutedBackend;
use flarion::routing::rules::{CompiledRoute, CompiledRule};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

fn app_with(backend: Arc<dyn InferenceBackend>, server: ServerConfig) -> axum::Router {
    let mut registry = BackendRegistry::new();
    registry.insert("mock".into(), backend);
    let metrics = FlarionConfig::default().metrics;
    flarion::server::create_router(Arc::new(registry), &server, &metrics, None)
}

fn app(backend: Arc<dyn InferenceBackend>) -> axum::Router {
    app_with(backend, ServerConfig::default())
}

/// A minimal request with `extra` fields merged in.
fn body(extra: Value) -> String {
    let mut body = json!({"model": "mock", "max_tokens": 9,
        "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body.to_string()
}

fn post(path: &str, headers: &[(&str, &str)], body: String) -> Request<Body> {
    let mut request = Request::post(path)
        .header("content-type", "application/json")
        .header("anthropic-version", "2023-06-01");
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    request.body(Body::from(body)).unwrap()
}

async fn send(app: axum::Router, request: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp = app.oneshot(request).await.unwrap();
    let (status, headers) = (resp.status(), resp.headers().clone());
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8(bytes.to_vec()).unwrap())
}

/// Send `extra` and check the error envelope. Returns status, type and message.
async fn refused(app: axum::Router, request: Request<Body>) -> (u16, String, String) {
    let (status, _, text) = send(app, request).await;
    let body: Value = serde_json::from_str(&text).unwrap_or_else(|_| panic!("{text}"));
    assert_eq!(body["type"], "error", "{body}");
    let field = |name: &str| body["error"][name].as_str().unwrap().to_owned();
    (status.as_u16(), field("type"), field("message"))
}

/// The events of a stream as (name, data).
fn events(text: &str) -> Vec<(String, Value)> {
    let events: Vec<_> = text
        .split("\n\n")
        .filter(|block| !block.is_empty())
        .map(|block| {
            let (name, data) = block.split_once('\n').unwrap();
            let name = name.strip_prefix("event: ").unwrap().to_owned();
            let data: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
            assert_eq!(data["type"], name.as_str());
            (name, data)
        })
        .collect();
    assert!(!text.contains("[DONE]"));
    events
}

fn names(text: &str) -> Vec<String> {
    events(text).into_iter().map(|(name, _)| name).collect()
}

fn mock() -> Arc<dyn InferenceBackend> {
    Arc::new(MockBackend::succeeding("mock", "ok"))
}

fn chunk(delta: Value, finish: Option<&str>) -> ChatCompletionChunk {
    serde_json::from_value(json!({
        "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "mock",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }))
    .unwrap()
}

fn script(
    chunks: Vec<(Duration, ChatCompletionChunk)>,
    end: Result<(), EngineError>,
) -> Arc<dyn InferenceBackend> {
    Arc::new(MockBackend::streaming_script("mock", chunks, end))
}

fn overflow() -> EngineError {
    EngineError::ContextLengthExceeded {
        requested: 5000,
        max: 4096,
    }
}

const NOW: Duration = Duration::ZERO;

#[tokio::test]
async fn a_full_reply() {
    let (status, headers, text) = send(
        app(mock()),
        post("/v1/messages?beta=true", &[], body(json!({}))),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["x-flarion-backend"], "mock");
    assert!(headers.contains_key("request-id"));
    let mut reply: Value = serde_json::from_str(&text).unwrap();
    reply["id"].take();
    assert_eq!(
        reply,
        json!({"id": null, "type": "message", "role": "assistant", "model": "mock",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "stop_sequence": null, "usage": {"input_tokens": 1, "output_tokens": 1}})
    );
}

#[tokio::test]
async fn a_streamed_reply() {
    let request = post("/v1/messages", &[], body(json!({"stream": true})));
    let (status, headers, text) = send(app(mock()), request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["content-type"], "text/event-stream");
    assert!(headers.contains_key("request-id"));
    assert_eq!(
        names(&text),
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    let events = events(&text);
    assert_eq!(events[2].1["delta"]["text"], "ok");
    assert_eq!(
        events[4].1["usage"],
        json!({"input_tokens": 1, "output_tokens": 1})
    );
}

#[tokio::test]
async fn keys_are_accepted_in_either_header() {
    let app = || {
        let server = ServerConfig {
            api_keys: vec!["good".into()],
            ..ServerConfig::default()
        };
        app_with(mock(), server)
    };
    for headers in [("x-api-key", "good"), ("authorization", "Bearer good")] {
        let request = post("/v1/messages", &[headers], body(json!({})));
        assert_eq!(send(app(), request).await.0, StatusCode::OK, "{headers:?}");
    }
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        for headers in [&[("x-api-key", "bad")][..], &[]] {
            assert_eq!(
                refused(app(), post(path, headers, body(json!({})))).await,
                (
                    401,
                    "authentication_error".into(),
                    "missing or invalid API key".into()
                )
            );
        }
    }
    // Other paths keep the OpenAI form.
    let (status, _, text) = send(app(), post("/v1/chat/completions", &[], "{}".into())).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert!(text.contains("invalid_api_key"), "{text}");
}

#[tokio::test]
async fn browsers_may_send_the_anthropic_headers() {
    let server = ServerConfig {
        cors_origins: vec!["https://app.example.com".into()],
        ..ServerConfig::default()
    };
    let request = Request::builder()
        .method(Method::OPTIONS)
        .uri("/v1/messages")
        .header("origin", "https://app.example.com")
        .header("access-control-request-method", "POST")
        .header("access-control-request-headers", "x-api-key")
        .body(Body::empty())
        .unwrap();
    let (_, headers, _) = send(app_with(mock(), server), request).await;
    let allowed = headers["access-control-allow-headers"].to_str().unwrap();
    for name in [
        "authorization",
        "x-api-key",
        "anthropic-version",
        "anthropic-beta",
    ] {
        assert!(allowed.contains(name), "{allowed}");
    }
}

#[tokio::test]
async fn bad_requests_get_the_anthropic_envelope() {
    let count = post("/v1/messages/count_tokens?beta=true", &[], body(json!({})));
    let (status, kind, _) = refused(app(mock()), count).await;
    assert_eq!((status, kind.as_str()), (404, "not_found_error"));

    let image = json!({"messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}]}]});
    for (body, status, kind, needle) in [
        ("{".into(), 400, "invalid_request_error", "JSON"),
        (
            "{}".into(),
            400,
            "invalid_request_error",
            "missing field `model`",
        ),
        (
            body(json!({"max_tokens": null})),
            400,
            "invalid_request_error",
            "max_tokens",
        ),
        (
            body(json!({"messages": []})),
            400,
            "invalid_request_error",
            "messages cannot be empty",
        ),
        (
            body(image),
            400,
            "invalid_request_error",
            "type 'image' is not supported",
        ),
        (
            body(json!({"model": "x"})),
            404,
            "not_found_error",
            "'x' not found",
        ),
        (
            " ".repeat(33 << 20),
            413,
            "request_too_large",
            "max_request_mb",
        ),
    ] {
        let (got, got_kind, message) = refused(app(mock()), post("/v1/messages", &[], body)).await;
        assert_eq!((got, got_kind.as_str()), (status, kind), "{message}");
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
}

#[tokio::test]
async fn a_context_overflow_has_the_wording_clients_compact_on() {
    let role = chunk(json!({"role": "assistant"}), None);
    for (backend, stream) in [
        (
            Arc::new(MockBackend::failing("mock", overflow())) as Arc<dyn InferenceBackend>,
            false,
        ),
        (script(vec![(NOW, role)], Err(overflow())), true),
    ] {
        let request = post("/v1/messages", &[], body(json!({"stream": stream})));
        assert_eq!(
            refused(app(backend), request).await,
            (
                400,
                "invalid_request_error".into(),
                "prompt is too long: 5000 tokens > 4096 maximum".into()
            )
        );
    }
}

#[tokio::test]
async fn errors_after_the_start_end_the_stream() {
    let text = || (NOW, chunk(json!({"content": "Hi"}), None));
    let call = |index: u32, name: Option<&str>| {
        let call =
            json!({"index": index, "id": name, "function": {"name": name, "arguments": "{}"}});
        (NOW, chunk(json!({"tool_calls": [call]}), None))
    };
    for (backend, kind, message) in [
        (
            script(vec![text()], Err(EngineError::BackendDraining)),
            "overloaded_error",
            "service unavailable: server shutting down",
        ),
        (
            script(vec![text()], Err(EngineError::InferenceFailed("kv".into()))),
            "api_error",
            "upstream streaming error",
        ),
        (
            script(
                vec![call(0, Some("a")), call(1, Some("b")), call(0, None)],
                Ok(()),
            ),
            "api_error",
            "the model sent a malformed tool call",
        ),
    ] {
        let request = post("/v1/messages", &[], body(json!({"stream": true})));
        let (status, _, text) = send(app(backend), request).await;
        assert_eq!(status, StatusCode::OK);
        let events = events(&text);
        let (last, data) = events.last().unwrap();
        assert_eq!(last, "error", "{text}");
        assert_eq!(data["error"], json!({"type": kind, "message": message}));
        assert!(events.iter().all(|(name, _)| name != "message_stop"));
    }
    // Before the first output it is an ordinary error.
    let draining = MockBackend::failing("mock", EngineError::BackendDraining);
    let request = post("/v1/messages", &[], body(json!({"stream": true})));
    let (status, kind, _) = refused(app(Arc::new(draining)), request).await;
    assert_eq!((status, kind.as_str()), (503, "overloaded_error"));
}

#[tokio::test(start_paused = true)]
async fn a_silent_backend_gets_pings() {
    let backend = script(
        vec![
            (
                Duration::from_secs(36),
                chunk(json!({"content": "Hi"}), None),
            ),
            (NOW, chunk(json!({}), Some("stop"))),
        ],
        Ok(()),
    );
    let request = post("/v1/messages", &[], body(json!({"stream": true})));
    let (_, _, text) = send(app(backend), request).await;
    let names = names(&text);
    assert_eq!(names[0], "message_start");
    // The headers go out after 5 s, so 31 s of silence remain.
    assert_eq!(names[1..4], ["ping", "ping", "ping"], "{names:?}");
    assert_eq!(names[4], "content_block_start");
    assert_eq!(names.last().unwrap(), "message_stop");
}

#[tokio::test]
async fn a_client_that_leaves_is_counted_as_canceled() {
    use flarion::admin::{state::AdminState, types::RequestEvent};
    let backend = Arc::new(MockBackend::streaming_paced(
        "mock",
        vec!["a".into(); 20],
        Duration::from_millis(20),
    ));
    let mut registry = BackendRegistry::new();
    registry.insert("mock".into(), backend.clone());
    let registry = Arc::new(registry);
    let config = Arc::new(FlarionConfig::default());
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
    let request = post("/v1/messages", &[], body(json!({"stream": true})));
    let mut reply = app.oneshot(request).await.unwrap().into_body();
    reply.frame().await.unwrap().unwrap();
    assert_eq!(admin.tracker.in_flight("mock"), 1);
    drop(reply);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(admin.tracker.in_flight("mock"), 0);
    assert!(backend.cancel_observed());
    let last = admin.tracker.tail(10).await.pop();
    assert!(
        matches!(last, Some(RequestEvent::Canceled { .. })),
        "{last:?}"
    );
}

#[tokio::test]
async fn routing_rules_apply() {
    let rule = |name: &str, matchers: Matchers| CompiledRule {
        name: name.into(),
        matchers: CompiledMatchers::compile(&matchers).unwrap(),
        targets: vec![Arc::new(MockBackend::succeeding(name, name))],
        target_ids: vec![name.into()],
        first_token_timeout: Duration::from_secs(5),
    };
    let route = || {
        let team = [("X-Team".to_string(), "red".to_string())];
        Arc::new(RoutedBackend::new(
            CompiledRoute {
                id: "mock".into(),
                rules: vec![
                    rule(
                        "by-header",
                        Matchers {
                            header_equals: team.into(),
                            ..Matchers::default()
                        },
                    ),
                    rule(
                        "long",
                        Matchers {
                            prompt_tokens_gte: Some(1000),
                            ..Matchers::default()
                        },
                    ),
                    rule("rest", Matchers::default()),
                ],
            },
            4096,
        ))
    };
    let long = json!({"system": "word ".repeat(1000)});
    for (headers, extra, expected) in [
        (&[("x-team", "red")][..], json!({}), "by-header"),
        (&[], long, "long"),
        (&[], json!({}), "rest"),
    ] {
        let request = post("/v1/messages", headers, body(extra));
        let (status, headers, text) = send(app(route()), request).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers["x-flarion-rule"], expected);
        assert_eq!(headers["x-flarion-backend"], expected);
        assert!(text.contains(expected));
    }
}

/// Collects log output of the current thread.
#[derive(Clone, Default)]
struct LogBuffer(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for LogBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn cloud_targets_get_the_billing_line_only_if_it_is_theirs() {
    let line = "x-anthropic-billing-header: cc_version=1; cc_entrypoint=x;";
    let extra = json!({"top_k": 7,
        "system": [{"type": "text", "text": line}, {"type": "text", "text": "Be brief."}],
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "f", "input": {"p": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "one"},
                {"type": "text", "text": "and?"}]},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": ""}]},
            {"role": "user", "content": "go on"}],
        "tools": [{"name": "f", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": true}});
    let config = |kind: &str, url: &str| -> ModelConfig {
        toml::from_str(&format!(
            "id = 'mock'\nbackend = '{kind}'\napi_key = 'k'\nbase_url = '{url}'\n"
        ))
        .unwrap()
    };
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&server)
        .await;

    let log = LogBuffer::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(move || writer.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    let anthropic: Arc<dyn InferenceBackend> =
        Arc::new(AnthropicBackend::new(&config("anthropic", &server.uri())).unwrap());
    for _ in 0..2 {
        let request = post("/v1/messages", &[], body(extra.clone()));
        send(app(anthropic.clone()), request).await;
    }
    let openai = OpenAICompatibleBackend::new(&config("openai", &server.uri()), "openai").unwrap();
    let request = post("/v1/messages", &[], body(extra));
    send(app(Arc::new(openai)), request).await;

    let requests = server.received_requests().await.unwrap();
    let sent: Vec<Value> = requests.iter().map(|r| r.body_json().unwrap()).collect();
    assert_eq!(
        sent[0]["system"],
        json!([{"type": "text", "text": line}, {"type": "text", "text": "Be brief."}])
    );
    assert_eq!(
        sent[0]["messages"],
        json!([
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "a", "name": "f", "input": {"p": 1}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "one"}]},
            {"role": "user", "content": "and?"},
            // Anthropic refuses an empty turn, which is all that is left of
            // one with nothing but thinking.
            {"role": "user", "content": "go on"},
        ])
    );
    assert_eq!(sent[0]["top_k"], 7);
    assert_eq!(
        sent[0]["tool_choice"],
        json!({"type": "auto", "disable_parallel_tool_use": true})
    );
    assert_eq!(sent[2]["messages"][0]["content"], "Be brief.");
    assert!(!sent[2].to_string().contains("billing"));

    let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert_eq!(log.matches("prompt caching").count(), 1, "{log}");
}
