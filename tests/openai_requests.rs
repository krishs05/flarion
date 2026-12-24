//! Request shapes that OpenAI clients send, and the errors they get back.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use flarion::api::types::ChatCompletionRequest;
use flarion::config::{FlarionConfig, ModelConfig};
use flarion::engine::backend::InferenceBackend;
use flarion::engine::llama::LlamaBackend;
use flarion::engine::registry::BackendRegistry;
use flarion::engine::scheduling::Scheduler;
use flarion::engine::testing::MockBackend;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

fn app(backend: Arc<dyn InferenceBackend>) -> axum::Router {
    let mut registry = BackendRegistry::new();
    registry.insert("mock".into(), backend);
    let config = FlarionConfig::default();
    flarion::server::create_router(Arc::new(registry), &config.server, &config.metrics, None)
}

fn model_config(toml: &str) -> ModelConfig {
    toml::from_str(toml).unwrap()
}

/// A local backend whose model file does not exist: requests that pass
/// validation fail later, with a 500.
fn local() -> Arc<dyn InferenceBackend> {
    let cfg = model_config("id = 'mock'\nbackend = 'local'\npath = '/nonexistent/model.gguf'\n");
    Arc::new(
        LlamaBackend::new(
            &cfg,
            Scheduler::new(vec![0]),
            0,
            Arc::new(tokio::sync::Mutex::new(())),
        )
        .unwrap(),
    )
}

async fn send_raw(app: axum::Router, content_type: &str, body: String) -> (StatusCode, Value) {
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", content_type)
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap_or_default())
}

/// Send a one-message request with `extra` fields merged in.
async fn send(backend: Arc<dyn InferenceBackend>, extra: Value) -> (StatusCode, Value) {
    let mut body = json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    send_raw(app(backend), "application/json", body.to_string()).await
}

fn mock() -> Arc<dyn InferenceBackend> {
    Arc::new(MockBackend::succeeding("mock", "ok"))
}

fn assert_rejected((status, body): (StatusCode, Value), needle: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains(needle), "{needle:?} not in {message:?}");
}

fn parse(extra: Value) -> Result<ChatCompletionRequest, String> {
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).map_err(|e| e.to_string())
}

#[test]
fn null_means_default() {
    let req = parse(json!({
        "stream": null, "temperature": null, "top_p": null, "max_tokens": null,
        "max_completion_tokens": null, "stop": null, "seed": null, "response_format": null,
        "top_k": null, "min_p": null, "repeat_penalty": null, "frequency_penalty": null,
        "presence_penalty": null, "n": null, "logprobs": null, "top_logprobs": null,
        "logit_bias": null, "functions": null, "function_call": null,
    }))
    .unwrap();
    let absent = parse(json!({})).unwrap();
    assert_eq!(format!("{req:?}"), format!("{absent:?}"));
    assert_eq!(
        (req.temperature, req.top_p, req.max_tokens, req.stream),
        (0.7, 0.9, 2048, false)
    );
}

#[test]
fn stop_takes_a_string_or_a_list() {
    assert_eq!(parse(json!({"stop": "END"})).unwrap().stop, ["END"]);
    assert_eq!(parse(json!({"stop": ["a", "b"]})).unwrap().stop, ["a", "b"]);
    // "" would match right away and cut the reply to one token.
    assert!(parse(json!({"stop": ""})).unwrap().stop.is_empty());
    let err = parse(json!({"stop": 3})).unwrap_err();
    assert!(
        err.contains("expected a string or a list of strings"),
        "{err}"
    );
}

#[test]
fn max_completion_tokens_wins() {
    let max = |v| parse(v).unwrap().max_tokens;
    assert_eq!(max(json!({"max_completion_tokens": 7})), 7);
    assert_eq!(max(json!({"max_tokens": 9, "max_completion_tokens": 7})), 7);
    assert_eq!(
        max(json!({"max_tokens": 9, "max_completion_tokens": null})),
        9
    );
}

#[test]
fn seeds_beyond_32_bits_are_accepted() {
    assert_eq!(parse(json!({"seed": 42})).unwrap().seed, Some(42));
    let big = |v: i64| parse(json!({"seed": v})).unwrap().seed;
    assert_eq!(big(1 << 40 | 5), Some(5));
    assert_eq!(big(-1), Some(u32::MAX));
}

#[test]
fn a_request_survives_its_own_serialization() {
    let req = parse(json!({"stop": "x", "frequency_penalty": 0.5, "seed": 1})).unwrap();
    let back: ChatCompletionRequest =
        serde_json::from_str(&serde_json::to_string(&req).unwrap()).unwrap();
    assert_eq!(format!("{req:?}"), format!("{back:?}"));

    let full = json!({
        "stream": true, "temperature": 0.5, "top_p": 0.25, "max_tokens": 7, "top_k": 3,
        "min_p": 0.5, "repeat_penalty": 1.5, "presence_penalty": 0.5, "parallel_tool_calls": true,
        "response_format": {"type": "json_object"}, "stream_options": {"include_usage": true},
        "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "auto",
    });
    let sent = serde_json::to_value(parse(full.clone()).unwrap()).unwrap();
    for (key, value) in full.as_object().unwrap() {
        assert_eq!(&sent[key], value, "{key}");
    }
    assert_eq!(
        parse(json!({})).map(|r| serde_json::to_value(r).unwrap()),
        Ok(json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": false}))
    );
}

#[test]
fn message_content_forms() {
    let content =
        |msg: Value| parse(json!({"messages": [msg]})).map(|r| r.messages[0].content.clone());
    let parts = json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]);
    assert_eq!(
        content(json!({"role": "user", "content": parts})).unwrap(),
        "ab"
    );
    assert_eq!(
        content(json!({"role": "assistant", "content": null})).unwrap(),
        ""
    );
    assert_eq!(content(json!({"role": "assistant"})).unwrap(), "");
    let err = content(json!({"role": "user", "content": null})).unwrap_err();
    assert!(err.contains("content: required for role 'user'"), "{err}");
}

#[tokio::test]
async fn harmless_fields_are_accepted() {
    let (status, body) = send(
        mock(),
        json!({
            "n": 1, "logprobs": false, "user": "u", "metadata": {"a": "b"},
            "stream_options": null, "logit_bias": {}, "some_future_field": [1],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], "ok");
}

#[tokio::test]
async fn unsupported_fields_get_a_precise_400() {
    for (extra, needle) in [
        (json!({"n": 2}), "n: only 1 choice"),
        (json!({"logprobs": true}), "logprobs"),
        (json!({"top_logprobs": 3}), "logprobs"),
        (json!({"logit_bias": {"5": 1}}), "logit_bias"),
        (json!({"functions": []}), "use tools"),
        (
            json!({"frequency_penalty": 3}),
            "frequency_penalty: must be",
        ),
        (
            json!({"presence_penalty": -2.5}),
            "presence_penalty: must be",
        ),
        (json!({"temperature": "hot"}), "temperature: invalid type"),
        (
            json!({"response_format": {"type": "xml"}}),
            "unknown variant `xml`",
        ),
        (
            json!({"response_format": {"type": "json_schema"}}),
            "missing field `json_schema`",
        ),
        (
            json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}}),
            "must be a JSON Schema object",
        ),
        (
            json!({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": {"url": "data:"}},
            ]}]}),
            "messages[0]: content[1]: type 'image_url' is not supported",
        ),
        (
            json!({"messages": [{"role": "user", "content": [{"type": "input_audio"}]}]}),
            "type 'input_audio' is not supported",
        ),
    ] {
        assert_rejected(send(mock(), extra).await, needle);
    }
}

#[tokio::test]
async fn body_errors_use_the_openai_envelope() {
    let json = "application/json";
    assert_rejected(send_raw(app(mock()), json, "{".into()).await, "JSON");
    assert_rejected(
        send_raw(app(mock()), json, "{}".into()).await,
        "missing field `model`",
    );

    let (status, body) = send_raw(app(mock()), "text/plain", "{}".into()).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(body["error"]["type"], "invalid_request_error");

    let (status, body) = send_raw(app(mock()), json, " ".repeat(33 << 20)).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn schemas_the_grammar_cannot_express_get_a_400() {
    let format = |schema: Value| {
        json!({"response_format": {"type": "json_schema",
            "json_schema": {"name": "x", "schema": schema}}})
    };
    for schema in [
        json!({"type": "strng"}),
        json!({"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}}),
    ] {
        for stream in [false, true] {
            let mut extra = format(schema.clone());
            extra["stream"] = json!(stream);
            assert_rejected(
                send(local(), extra).await,
                "invalid or unsupported JSON Schema",
            );
        }
    }
    // A good schema passes validation; only the missing model file stops it.
    let (status, _) = send(local(), format(json!({"type": "object"}))).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
}

#[tokio::test]
async fn anthropic_refuses_parameters_it_would_drop() {
    use flarion::engine::anthropic::AnthropicBackend;
    let backend = || -> Arc<dyn InferenceBackend> {
        let cfg = model_config("id = 'mock'\nbackend = 'anthropic'\napi_key = 'k'\n");
        Arc::new(AnthropicBackend::new(&cfg).unwrap())
    };
    for (extra, needle) in [
        (
            json!({"response_format": {"type": "json_object"}}),
            "response_format: not supported",
        ),
        (
            json!({"presence_penalty": 1, "stream": true}),
            "presence_penalty: not supported",
        ),
    ] {
        assert_rejected(send(backend(), extra).await, needle);
    }
}

fn cloud(kind: &str, url: &str, extra: &str) -> Arc<dyn InferenceBackend> {
    use flarion::engine::{anthropic::AnthropicBackend, openai::OpenAICompatibleBackend};
    let cfg = model_config(&format!(
        "id = 'mock'\nbackend = '{kind}'\napi_key = 'k'\nbase_url = '{url}'\n{extra}\n"
    ));
    match kind {
        "anthropic" => Arc::new(AnthropicBackend::new(&cfg).unwrap()),
        "groq" => Arc::new(OpenAICompatibleBackend::new(&cfg, "groq").unwrap()),
        _ => Arc::new(OpenAICompatibleBackend::new(&cfg, "openai").unwrap()),
    }
}

async fn upstream(response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(response)
        .mount(&server)
        .await;
    server
}

/// The body a cloud backend sends upstream for a request with `extra` fields.
async fn sent_upstream(kind: &str, config: &str, extra: Value) -> Value {
    let server = upstream(ResponseTemplate::new(500)).await;
    send(cloud(kind, &server.uri(), config), extra).await;
    server.received_requests().await.unwrap()[0]
        .body_json()
        .unwrap()
}

#[tokio::test]
async fn cloud_models_get_only_what_the_client_set() {
    let nulls = json!({"temperature": null, "top_p": null, "max_tokens": null,
        "max_completion_tokens": null});
    let sampling = [
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
    ];
    for kind in ["openai", "groq"] {
        for extra in [json!({}), nulls.clone(), json!({"stream": true})] {
            let body = sent_upstream(kind, "", extra).await;
            for field in sampling {
                assert!(body.get(field).is_none(), "{kind} got {field}: {body}");
            }
        }
        let set = json!({"temperature": 0.25, "top_p": 0.5, "max_tokens": 77});
        let body = sent_upstream(kind, "", set).await;
        assert_eq!(body["temperature"], 0.25);
        assert_eq!(body["top_p"], 0.5);
        // The test server is not api.openai.com, so the old name.
        assert_eq!(body["max_tokens"], 77);

        let cap = "max_tokens_cap = 1000";
        let max =
            |extra| async move { sent_upstream(kind, cap, extra).await["max_tokens"].clone() };
        assert_eq!(max(json!({})).await, 1000, "the operator's limit holds");
        assert_eq!(max(json!({"max_tokens": 5})).await, 5);
        assert_eq!(max(json!({"max_tokens": 5000})).await, 1000);
    }
}

#[tokio::test]
async fn anthropic_gets_max_tokens_and_at_most_one_sampling_value() {
    let sent = |extra| async move {
        let body = sent_upstream("anthropic", "", extra).await;
        (
            body.get("temperature").cloned(),
            body.get("top_p").cloned(),
            body["max_tokens"].clone(),
        )
    };
    let (t, p) = (json!(0.25), json!(0.5));
    assert_eq!(sent(json!({})).await, (None, None, json!(2048)));
    assert_eq!(
        sent(json!({"top_p": p, "max_tokens": 9})).await,
        (None, Some(p.clone()), json!(9))
    );
    assert_eq!(
        sent(json!({"temperature": t, "top_p": p})).await,
        (Some(t), None, json!(2048))
    );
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
async fn upstream_4xx_reaches_the_client_as_what_it_is() {
    let reject = |status: u16, message: &str| {
        ResponseTemplate::new(status)
            .set_body_json(json!({"error": {"message": message, "code": "some_code"}}))
    };
    for kind in ["openai", "anthropic"] {
        for stream in [false, true] {
            let extra = json!({"stream": stream});
            let server = upstream(reject(400, "temperature is not supported")).await;
            let (status, body) = send(cloud(kind, &server.uri(), ""), extra.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{kind} {stream}");
            assert_eq!(
                body["error"],
                json!({"message": "temperature is not supported",
                    "type": "invalid_request_error", "code": "some_code"})
            );

            let log = LogBuffer::default();
            let writer = log.clone();
            let subscriber = tracing_subscriber::fmt()
                .with_max_level(tracing::Level::TRACE)
                .with_writer(move || writer.clone())
                .finish();
            let guard = tracing::subscriber::set_default(subscriber);
            let server = upstream(reject(401, "Incorrect API key provided: sk-abc")).await;
            let (status, body) = send(cloud(kind, &server.uri(), ""), extra.clone()).await;
            drop(guard);
            assert_eq!(status, StatusCode::BAD_GATEWAY);
            assert_eq!(
                body["error"]["message"],
                "the upstream refused Flarion's credentials for this model"
            );
            let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
            assert!(log.contains("refused the configured credentials"), "{log}");
            assert!(!log.contains("sk-abc") && !body.to_string().contains("sk-abc"));

            let server = upstream(reject(429, "slow down").insert_header("retry-after", "7")).await;
            let request = json!({"model": "mock", "stream": stream,
                "messages": [{"role": "user", "content": "hi"}]});
            let resp = app(cloud(kind, &server.uri(), ""))
                .oneshot(
                    Request::post("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(request.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(resp.headers()["retry-after"], "7");
        }
    }
}
