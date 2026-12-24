//! Tool calling through the HTTP API: request checks, the local template
//! check, and the translation to and from cloud upstreams.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use flarion::config::{FlarionConfig, ModelConfig};
use flarion::engine::anthropic::AnthropicBackend;
use flarion::engine::backend::InferenceBackend;
use flarion::engine::llama::LlamaBackend;
use flarion::engine::openai::OpenAICompatibleBackend;
use flarion::engine::registry::BackendRegistry;
use flarion::engine::scheduling::Scheduler;
use flarion::engine::testing::MockBackend;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

/// Send a request with the weather tool and `extra` fields merged in.
async fn send_text(backend: Arc<dyn InferenceBackend>, extra: Value) -> (StatusCode, String) {
    let mut registry = BackendRegistry::new();
    registry.insert("mock".into(), backend);
    let config = FlarionConfig::default();
    let app =
        flarion::server::create_router(Arc::new(registry), &config.server, &config.metrics, None);
    let mut body = json!({
        "model": "mock",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [weather()],
    });
    let map = body.as_object_mut().unwrap();
    map.extend(extra.as_object().unwrap().clone());
    let resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn send(backend: Arc<dyn InferenceBackend>, extra: Value) -> (StatusCode, Value) {
    let (status, body) = send_text(backend, extra).await;
    (status, serde_json::from_str(&body).unwrap())
}

/// The JSON payloads of a stream that must end cleanly.
async fn stream(backend: Arc<dyn InferenceBackend>) -> Vec<Value> {
    let (status, body) = send_text(backend, json!({"stream": true})).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
    body.lines()
        .filter_map(|l| serde_json::from_str(l.strip_prefix("data: ")?).ok())
        .collect()
}

async fn refused(backend: Arc<dyn InferenceBackend>, extra: Value, needle: &str) {
    let (status, body) = send(backend, extra).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains(needle), "{needle:?} not in {message:?}");
}

fn weather() -> Value {
    json!({"type": "function", "function": {
        "name": "weather",
        "description": "Current weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }})
}

/// A finished tool round trip, ready for the model's final answer.
fn history() -> Value {
    let call = |id: &str, city: &str| {
        json!({"id": id, "type": "function", "function": {
            "name": "weather", "arguments": json!({"city": city}).to_string(),
        }})
    };
    json!([
        {"role": "user", "content": "Paris or Rome?"},
        {"role": "assistant", "content": null, "tool_calls": [call("a", "Paris"), call("b", "Rome")]},
        {"role": "tool", "tool_call_id": "a", "content": "rain"},
        {"role": "tool", "tool_call_id": "b", "content": "sun"},
        {"role": "user", "content": "So?"},
    ])
}

fn mock() -> Arc<dyn InferenceBackend> {
    Arc::new(MockBackend::succeeding("mock", "ok"))
}

#[tokio::test]
async fn request_forms_are_checked() {
    let named = |name: &str| json!({"type": "function", "function": {"name": name}});
    for ok in [
        json!({"tool_choice": "auto", "parallel_tool_calls": true}),
        json!({"tool_choice": "required"}),
        json!({"tool_choice": named("weather")}),
        json!({"tool_choice": null, "parallel_tool_calls": null, "tools": null}),
        json!({"tool_choice": "none", "tools": []}),
        json!({"messages": history()}),
    ] {
        let (status, body) = send(mock(), ok.clone()).await;
        assert_eq!(status, StatusCode::OK, "{ok}: {body}");
    }
    let message = |m: Value| json!({"messages": [m]});
    for (bad, needle) in [
        (
            json!({"tool_choice": "required", "tools": []}),
            "at least one tool",
        ),
        (
            json!({"tool_choice": named("nope")}),
            "no tool is named 'nope'",
        ),
        (json!({"tool_choice": "maybe"}), "unknown mode 'maybe'"),
        (json!({"tool_choice": 3}), "expected 'none', 'auto'"),
        (
            json!({"tools": [{"type": "web_search"}]}),
            "'web_search' is not supported",
        ),
        (
            json!({"tools": [{"type": "function"}]}),
            "missing field `function`",
        ),
        (
            json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": []}}]}),
            "function.parameters",
        ),
        (
            message(json!({"role": "tool", "content": "x"})),
            "tool_call_id",
        ),
        (
            message(
                json!({"role": "user", "content": "x", "tool_calls": history()[1]["tool_calls"]}),
            ),
            "not allowed for role 'user'",
        ),
    ] {
        refused(mock(), bad, needle).await;
    }
}

/// A local backend over a model file that has a header with this chat
/// template and nothing else, so only validation can succeed.
fn local(template: &str) -> (Arc<dyn InferenceBackend>, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend(0u64.to_le_bytes());
    file.extend(1u64.to_le_bytes());
    let key = "tokenizer.chat_template";
    file.extend((key.len() as u64).to_le_bytes());
    file.extend(key.as_bytes());
    file.extend(8u32.to_le_bytes());
    file.extend((template.len() as u64).to_le_bytes());
    file.extend(template.as_bytes());
    std::fs::write(&path, file).unwrap();
    let cfg: ModelConfig = toml::from_str(&format!(
        "id = 'mock'\nbackend = 'local'\npath = '{}'\n",
        path.display()
    ))
    .unwrap();
    let backend = LlamaBackend::new(
        &cfg,
        Scheduler::new(vec![0]),
        0,
        Arc::new(tokio::sync::Mutex::new(())),
    )
    .unwrap();
    (Arc::new(backend), dir)
}

#[tokio::test]
async fn local_models_must_support_what_is_asked() {
    let (plain, _dir) = local("{% for m in messages %}{{ m.content }}{% endfor %}");
    for stream in [false, true] {
        refused(
            plain.clone(),
            json!({"stream": stream}),
            "does not support tools",
        )
        .await;
    }
    let no_tools = json!({"messages": history(), "tools": null});
    refused(plain.clone(), no_tools, "tool calls and results").await;
    // Nothing is offered here, so there is nothing to refuse.
    let request = |extra: Value| {
        let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "x"}],
            "tools": [weather()]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    };
    plain
        .validate(&request(json!({"tool_choice": "none"})))
        .await
        .unwrap();

    let (able, _dir) = local(
        "{{ tools | tojson }}{% for m in messages %}{{ m.content }}{{ m.tool_calls | tojson }}{% endfor %}",
    );
    able.validate(&request(json!({"messages": history()})))
        .await
        .unwrap();
    let bad_schema = json!({"tool_choice": "required", "tools": [{"type": "function", "function": {
        "name": "f", "parameters": {"$ref": "#/$defs/missing"},
    }}]});
    refused(able, bad_schema, "parameters schema").await;
}

/// A cloud backend and the mock upstream that answers it.
async fn cloud(kind: &str, reply: ResponseTemplate) -> (Arc<dyn InferenceBackend>, MockServer) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(reply)
        .mount(&server)
        .await;
    let cfg: ModelConfig = toml::from_str(&format!(
        "id = 'mock'\nbackend = '{kind}'\napi_key = 'k'\nbase_url = '{}'\n",
        server.uri()
    ))
    .unwrap();
    let backend: Arc<dyn InferenceBackend> = match kind {
        "anthropic" => Arc::new(AnthropicBackend::new(&cfg).unwrap()),
        _ => Arc::new(OpenAICompatibleBackend::new(&cfg, "openai").unwrap()),
    };
    (backend, server)
}

fn sse(events: &[Value]) -> ResponseTemplate {
    let body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

async fn sent(server: &MockServer) -> Value {
    let requests = server.received_requests().await.unwrap();
    requests.last().unwrap().body_json().unwrap()
}

#[tokio::test]
async fn openai_upstreams_get_the_fields_as_they_are() {
    let message = json!({"role": "assistant", "content": null, "refusal": null,
        "tool_calls": history()[1]["tool_calls"]});
    let reply = json!({
        "id": "c", "object": "chat.completion", "created": 1, "model": "up",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    });
    let (backend, server) = cloud("openai", ResponseTemplate::new(200).set_body_json(reply)).await;
    let choice = json!({"type": "function", "function": {"name": "weather"}});
    let extra = json!({"messages": history(), "tool_choice": choice, "parallel_tool_calls": false});
    let (_, body) = send(backend.clone(), extra).await;
    let got = &body["choices"][0];
    assert_eq!(got["finish_reason"], "tool_calls");
    assert_eq!(got["message"]["content"], Value::Null);
    assert_eq!(got["message"]["tool_calls"], message["tool_calls"]);

    let body = sent(&server).await;
    assert_eq!(body["tools"], json!([weather()]));
    assert_eq!(body["tool_choice"], choice);
    assert_eq!(body["parallel_tool_calls"], false);
    assert_eq!(body["messages"], history());

    // OpenAI rejects these fields when there are no tools.
    let extra = json!({"tools": [], "tool_choice": "none", "parallel_tool_calls": false});
    send(backend, extra).await;
    let body = sent(&server).await;
    for field in ["tools", "tool_choice", "parallel_tool_calls"] {
        assert!(body.get(field).is_none(), "{field} in {body}");
    }
}

#[tokio::test]
async fn openai_stream_deltas_pass_through() {
    let first = json!({"tool_calls": [{"index": 0, "id": "a", "type": "function",
        "function": {"name": "weather", "arguments": ""}}]});
    let second = json!({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]});
    let chunk = |delta: &Value, finish: Value| {
        json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "up",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    };
    let (backend, _server) = cloud(
        "openai",
        sse(&[
            chunk(&first, Value::Null),
            chunk(&second, Value::Null),
            chunk(&json!({}), "tool_calls".into()),
        ]),
    )
    .await;
    let chunks = stream(backend).await;
    assert_eq!(chunks[0]["choices"][0]["delta"], first);
    assert_eq!(chunks[1]["choices"][0]["delta"], second);
    assert_eq!(chunks[2]["choices"][0]["finish_reason"], "tool_calls");
}

fn anthropic_reply(content: Value, stop: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "m", "model": "up", "content": content, "stop_reason": stop,
        "usage": {"input_tokens": 1, "output_tokens": 2},
    }))
}

#[tokio::test]
async fn anthropic_requests_and_replies_are_translated() {
    let use_block = |id: &str, city: &str| json!({"type": "tool_use", "id": id, "name": "weather", "input": {"city": city}});
    let result =
        |id: &str, text: &str| json!({"type": "tool_result", "tool_use_id": id, "content": text});
    let reply = json!([{"type": "text", "text": "Let me see."}, use_block("x", "Oslo")]);
    let (backend, server) = cloud("anthropic", anthropic_reply(reply, "tool_use")).await;

    let (_, body) = send(backend.clone(), json!({"messages": history()})).await;
    let got = &body["choices"][0];
    assert_eq!(got["finish_reason"], "tool_calls");
    assert_eq!(got["message"]["content"], "Let me see.");
    assert_eq!(
        got["message"]["tool_calls"],
        json!([{"id": "x", "type": "function",
            "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}}])
    );

    let body = sent(&server).await;
    assert_eq!(
        body["messages"],
        json!([
            {"role": "user", "content": "Paris or Rome?"},
            {"role": "assistant", "content": [use_block("a", "Paris"), use_block("b", "Rome")]},
            {"role": "user", "content": [result("a", "rain"), result("b", "sun")]},
            {"role": "user", "content": "So?"},
        ])
    );
    let tool = &weather()["function"];
    assert_eq!(
        body["tools"],
        json!([{"name": "weather", "description": "Current weather",
            "input_schema": tool["parameters"]}])
    );
    assert!(body.get("tool_choice").is_none());

    let named = json!({"type": "function", "function": {"name": "weather"}});
    for (extra, choice) in [
        (json!({"tool_choice": "none"}), json!({"type": "none"})),
        (json!({"tool_choice": "auto"}), json!({"type": "auto"})),
        (json!({"tool_choice": "required"}), json!({"type": "any"})),
        (
            json!({"tool_choice": named}),
            json!({"type": "tool", "name": "weather"}),
        ),
        (
            json!({"parallel_tool_calls": false}),
            json!({"type": "auto", "disable_parallel_tool_use": true}),
        ),
    ] {
        send(backend.clone(), extra).await;
        assert_eq!(sent(&server).await["tool_choice"], choice);
    }

    let mut broken = history();
    broken[1]["tool_calls"][0]["function"]["arguments"] = "{oops".into();
    refused(backend, json!({"messages": broken}), "tool call 'a'").await;
}

#[tokio::test]
async fn anthropic_streams_are_translated() {
    let start = |index: u32, block: Value| json!({"type": "content_block_start", "index": index, "content_block": block});
    let delta = |index: u32, delta: Value| json!({"type": "content_block_delta", "index": index, "delta": delta});
    let input = |part: &str| json!({"type": "input_json_delta", "partial_json": part});
    let stop = |index: u32| json!({"type": "content_block_stop", "index": index});
    let tool = |id: &str| json!({"type": "tool_use", "id": id, "name": "weather", "input": {}});
    let end = |reason: &str| {
        json!({"type": "message_delta", "delta": {"stop_reason": reason},
            "usage": {"output_tokens": 5}})
    };
    let begin = json!({"type": "message_start", "message": {"usage": {"input_tokens": 3}}});
    let (backend, _server) = cloud(
        "anthropic",
        sse(&[
            begin.clone(),
            start(0, json!({"type": "text", "text": ""})),
            delta(0, json!({"type": "text_delta", "text": "Hm."})),
            stop(0),
            start(1, tool("a")),
            delta(1, input("")),
            delta(1, input("{\"city\":")),
            delta(1, input("\"Rome\"}")),
            stop(1),
            start(2, tool("b")),
            stop(2),
            end("tool_use"),
            json!({"type": "message_stop"}),
        ]),
    )
    .await;

    let chunks = stream(backend).await;
    let mut text = String::new();
    let mut calls = vec![(String::new(), String::new()); 2];
    for chunk in &chunks {
        let delta = &chunk["choices"][0]["delta"];
        text.push_str(delta["content"].as_str().unwrap_or(""));
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let slot = &mut calls[call["index"].as_u64().unwrap() as usize];
            slot.0.push_str(call["id"].as_str().unwrap_or(""));
            slot.1
                .push_str(call["function"]["arguments"].as_str().unwrap());
        }
    }
    assert_eq!(text, "Hm.");
    assert_eq!(calls[0], ("a".into(), "{\"city\":\"Rome\"}".into()));
    assert_eq!(calls[1], ("b".into(), "{}".into()));
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");

    // Output that broke its schema must not reach the client as a call.
    let failed = "schema_enforcement_failed";
    let text = [
        start(0, json!({"type": "text", "text": ""})),
        delta(0, json!({"type": "text_delta", "text": "{"})),
        stop(0),
    ];
    let mut events = vec![begin.clone()];
    events.extend(text);
    events.push(end(failed));
    let (backend, _server) = cloud("anthropic", sse(&events)).await;
    let (status, body) = send_text(backend, json!({"stream": true})).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("event: error") && !body.contains("[DONE]"));
    // Without any output before it, the status line can still tell.
    let (backend, _server) = cloud("anthropic", sse(&[begin, end(failed)])).await;
    let (status, body) = send_text(backend, json!({"stream": true})).await;
    assert!(status.is_server_error(), "{body}");
    let (backend, _server) = cloud("anthropic", anthropic_reply(json!([tool("a")]), failed)).await;
    assert!(send(backend, json!({})).await.0.is_server_error());
}
