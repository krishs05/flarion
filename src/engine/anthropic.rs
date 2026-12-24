use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::api::types::{
    ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatMessage, FunctionCall, ResponseFormat, Tool, ToolCall,
    ToolCallDelta, ToolChoice, Usage,
};
use crate::config::ModelConfig;
use crate::engine::backend::{InferenceBackend, ModelInfo};
use crate::error::EngineError;

const ANTHROPIC_DEFAULT_BASE_URL: &str = "https://api.anthropic.com/v1";
const ANTHROPIC_VERSION: &str = "2023-06-01";

pub struct AnthropicBackend {
    id: String,
    upstream_model: String,
    base_url: String,
    api_key: String,
    client: reqwest::Client,
    max_tokens_cap: u32,
    warned: AtomicBool,
}

impl AnthropicBackend {
    pub fn new(cfg: &ModelConfig) -> Result<Self, EngineError> {
        let api_key = cfg.api_key.clone().ok_or_else(|| {
            EngineError::ModelLoadFailed(format!(
                "model '{}': api_key required for anthropic backend",
                cfg.id
            ))
        })?;

        let upstream_model = cfg.upstream_model.clone().unwrap_or_else(|| cfg.id.clone());

        let base_url = cfg
            .base_url
            .clone()
            .unwrap_or_else(|| ANTHROPIC_DEFAULT_BASE_URL.to_string());

        let timeout = Duration::from_secs(cfg.timeout_secs.unwrap_or(300));
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .tcp_nodelay(true)
            .pool_max_idle_per_host(16)
            .build()
            .map_err(|e| {
                EngineError::ModelLoadFailed(format!("reqwest client build failed: {e}"))
            })?;

        let max_tokens_cap = cfg.max_tokens_cap.unwrap_or(8192);

        Ok(Self {
            id: cfg.id.clone(),
            upstream_model,
            base_url,
            api_key,
            client,
            max_tokens_cap,
            warned: AtomicBool::new(false),
        })
    }

    /// Say once per model what a client loses against a direct connection.
    fn warn_about_translation(&self, request: &ChatCompletionRequest) {
        if request.messages_api.is_some() && !self.warned.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                model = %self.id,
                "/v1/messages requests to this Anthropic model are translated: prompt caching, \
                 thinking and beta features are lost, so long sessions cost more than a direct \
                 connection"
            );
        }
    }

    fn endpoint(&self) -> String {
        format!("{}/messages", self.base_url.trim_end_matches('/'))
    }

    fn upstream_error(&self, status: reqwest::StatusCode, body: &str) -> EngineError {
        if status.is_client_error() && status.as_u16() != 429 {
            return EngineError::upstream_rejected(status.as_u16(), body);
        }
        let upstream_message = serde_json::from_str::<serde_json::Value>(body)
            .ok()
            .and_then(|v| {
                v.get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                    .map(String::from)
            })
            .unwrap_or_else(|| body.chars().take(200).collect::<String>());

        let full = format!("upstream anthropic {}: {}", status, upstream_message);

        if status.as_u16() == 429 {
            EngineError::RateLimited { retry_after: None }
        } else if status.is_server_error() {
            EngineError::UpstreamServerError {
                status: status.as_u16(),
                body: full,
            }
        } else {
            EngineError::InferenceFailed(full)
        }
    }

    fn request_error(&self, err: reqwest::Error) -> EngineError {
        if err.is_timeout() {
            EngineError::Timeout
        } else if err.is_connect() || err.is_request() {
            EngineError::Network(err.to_string())
        } else {
            EngineError::InferenceFailed(format!("upstream anthropic request error: {err}"))
        }
    }
}

#[derive(Debug, Serialize)]
struct AnthropicRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// A string, or text blocks.
    system: Option<Value>,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    stream: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<AnthropicTool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
}

#[derive(Debug, Serialize)]
struct AnthropicTool {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    input_schema: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    strict: Option<bool>,
}

#[derive(Debug, Serialize)]
struct AnthropicMessage {
    role: String,
    /// A string, or a list of blocks for tool calls and results.
    content: Value,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct AnthropicResponse {
    id: String,
    model: String,
    content: Vec<AnthropicContent>,
    stop_reason: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Debug, Default, Deserialize)]
struct AnthropicContent {
    #[serde(rename = "type")]
    content_type: String,
    #[serde(default)]
    text: String,
    // Set for `tool_use` blocks.
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    input: Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
#[allow(dead_code)]
enum AnthropicStreamEvent {
    #[serde(rename = "message_start")]
    MessageStart { message: serde_json::Value },
    #[serde(rename = "content_block_start")]
    ContentBlockStart {
        index: u32,
        content_block: AnthropicContent,
    },
    #[serde(rename = "content_block_delta")]
    ContentBlockDelta {
        index: u32,
        delta: AnthropicContentDelta,
    },
    #[serde(rename = "content_block_stop")]
    ContentBlockStop { index: u32 },
    #[serde(rename = "message_delta")]
    MessageDelta {
        delta: AnthropicMessageDelta,
        usage: AnthropicUsageDelta,
    },
    #[serde(rename = "message_stop")]
    MessageStop,
    #[serde(rename = "ping")]
    Ping,
    #[serde(rename = "error")]
    Error { error: serde_json::Value },
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct AnthropicContentDelta {
    #[serde(rename = "type")]
    delta_type: String,
    #[serde(default)]
    text: String,
    /// A fragment of a tool call's arguments.
    #[serde(default)]
    partial_json: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessageDelta {
    stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsageDelta {
    /// Cumulative over the whole message.
    output_tokens: u32,
}

fn to_anthropic_request(
    req: &ChatCompletionRequest,
    upstream_model: &str,
    stream: bool,
) -> Result<AnthropicRequest, EngineError> {
    let mut system: Option<String> = None;
    let mut messages: Vec<AnthropicMessage> = Vec::new();

    for m in &req.messages {
        match m.role.as_str() {
            "system" | "developer" => {
                system = Some(match system.take() {
                    Some(prev) => format!("{prev}\n\n{}", m.content),
                    None => m.content.clone(),
                });
            }
            "tool" => {
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                });
                // All results of one turn belong in a single user message.
                match messages.last_mut().map(|last| &mut last.content) {
                    Some(Value::Array(blocks)) if blocks[0]["type"] == "tool_result" => {
                        blocks.push(block);
                    }
                    _ => messages.push(AnthropicMessage {
                        role: "user".into(),
                        content: vec![block].into(),
                    }),
                }
            }
            // What is left of a turn that only had reasoning. Anthropic refuses
            // empty turns, and joins the user turns around it.
            "assistant" if m.content.trim().is_empty() && m.tool_calls.is_empty() => {}
            other => messages.push(AnthropicMessage {
                role: other.to_string(),
                content: if m.tool_calls.is_empty() {
                    m.content.clone().into()
                } else {
                    tool_use_blocks(m)?.into()
                },
            }),
        }
    }

    let billing = req
        .messages_api
        .as_ref()
        .and_then(|api| api.billing_header.as_ref());
    let system = match billing {
        // Where Anthropic's own client puts the line: first, in its own block.
        Some(line) => {
            let texts = [Some(line), system.as_ref()].into_iter().flatten();
            Some(
                texts
                    .map(|text| json!({"type": "text", "text": text}))
                    .collect(),
            )
        }
        None => system.map(Value::String),
    };

    let temperature = (!req.defaulted.temperature).then_some(req.temperature);
    let mut top_p = (!req.defaulted.top_p).then_some(req.top_p);
    // Current models refuse requests that set both.
    if temperature.is_some() && top_p.take().is_some() {
        tracing::debug!(model = %req.model, "temperature and top_p both set, sending temperature only");
    }

    Ok(AnthropicRequest {
        model: upstream_model.to_string(),
        messages,
        system,
        max_tokens: req.max_tokens,
        temperature,
        top_p,
        // 0 and less mean "off", which is what Anthropic does without it.
        top_k: req.top_k.filter(|k| *k > 0),
        stop_sequences: if req.stop.is_empty() {
            None
        } else {
            Some(req.stop.clone())
        },
        stream,
        tools: req.tools.iter().map(to_anthropic_tool).collect(),
        tool_choice: to_anthropic_tool_choice(req),
    })
}

fn to_anthropic_tool(tool: &Tool) -> AnthropicTool {
    let function = &tool.function;
    AnthropicTool {
        name: function.name.clone(),
        description: function.description.clone(),
        input_schema: function
            .parameters
            .clone()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
        strict: function.strict.filter(|s| *s),
    }
}

fn to_anthropic_tool_choice(req: &ChatCompletionRequest) -> Option<Value> {
    if req.tools.is_empty() {
        return None;
    }
    let one_call = req.parallel_tool_calls == Some(false);
    let mut choice = match &req.tool_choice {
        Some(ToolChoice::None) => return Some(json!({"type": "none"})),
        None if !one_call => return None,
        None | Some(ToolChoice::Auto) => json!({"type": "auto"}),
        Some(ToolChoice::Required) => json!({"type": "any"}),
        Some(ToolChoice::Function(name)) => json!({"type": "tool", "name": name}),
    };
    if one_call {
        choice["disable_parallel_tool_use"] = true.into();
    }
    Some(choice)
}

/// An assistant turn with tool calls, as Anthropic content blocks.
fn tool_use_blocks(m: &ChatMessage) -> Result<Vec<Value>, EngineError> {
    let mut blocks = Vec::new();
    // Anthropic refuses empty text blocks.
    if !m.content.is_empty() {
        blocks.push(json!({"type": "text", "text": m.content}));
    }
    for call in &m.tool_calls {
        let arguments = match call.function.arguments.trim() {
            "" => "{}",
            other => other,
        };
        let input: serde_json::Map<String, Value> =
            serde_json::from_str(arguments).map_err(|e| {
                EngineError::UnsupportedRequest(format!(
                    "messages: arguments of tool call '{}' are not a JSON object: {e}",
                    call.id
                ))
            })?;
        blocks.push(json!({
            "type": "tool_use",
            "id": call.id,
            "name": call.function.name,
            "input": input,
        }));
    }
    Ok(blocks)
}

/// The output broke the tool or reply schema, so none of it may be used.
const SCHEMA_FAILED: &str = "schema_enforcement_failed";

fn schema_failed() -> EngineError {
    EngineError::InferenceFailed(
        "upstream anthropic could not produce output that matches the schema".into(),
    )
}

fn map_stop_reason(reason: Option<&str>) -> String {
    match reason {
        Some("end_turn") => "stop",
        Some("max_tokens") => "length",
        Some("stop_sequence") => "stop",
        Some("tool_use") => "tool_calls",
        Some("refusal") => "content_filter",
        _ => "stop",
    }
    .to_string()
}

fn tool_delta(delta: ToolCallDelta) -> ChatDelta {
    ChatDelta {
        tool_calls: Some(vec![delta]),
        ..Default::default()
    }
}

fn from_anthropic_response(
    resp: AnthropicResponse,
    local_id: String,
    request_id: String,
    created: i64,
) -> ChatCompletionResponse {
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    for block in resp.content {
        match block.content_type.as_str() {
            "text" => content.push_str(&block.text),
            "tool_use" => tool_calls.push(ToolCall {
                id: block.id,
                kind: "function".into(),
                function: FunctionCall {
                    name: block.name,
                    arguments: block.input.to_string(),
                },
            }),
            _ => {}
        }
    }

    let finish_reason = map_stop_reason(resp.stop_reason.as_deref());

    ChatCompletionResponse {
        id: request_id,
        object: "chat.completion".to_string(),
        created,
        model: local_id,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content,
                tool_calls,
                ..Default::default()
            },
            finish_reason,
        }],
        usage: Usage {
            prompt_tokens: resp.usage.input_tokens,
            completion_tokens: resp.usage.output_tokens,
            total_tokens: resp.usage.input_tokens + resp.usage.output_tokens,
        },
    }
}

#[async_trait::async_trait]
impl InferenceBackend for AnthropicBackend {
    async fn load(&self) -> Result<(), EngineError> {
        Ok(())
    }

    async fn validate(&self, request: &ChatCompletionRequest) -> Result<(), EngineError> {
        let unsupported = |what: &str| {
            Err(EngineError::UnsupportedRequest(format!(
                "{what}: not supported for Anthropic models"
            )))
        };
        if !matches!(request.response_format, None | Some(ResponseFormat::Text)) {
            return unsupported("response_format");
        }
        let set = |penalty: Option<f32>| penalty.is_some_and(|p| p != 0.0);
        if set(request.frequency_penalty) || set(request.presence_penalty) {
            return unsupported("frequency_penalty, presence_penalty");
        }
        to_anthropic_request(request, &self.upstream_model, false).map(|_| ())
    }

    async fn chat_completion(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, EngineError> {
        self.warn_about_translation(&request);
        let body = to_anthropic_request(&request, &self.upstream_model, false)?;
        let response = self
            .client
            .post(self.endpoint())
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(&body)
            .send()
            .await
            .map_err(|e| self.request_error(e))?;

        if response.status().as_u16() == 429 {
            let retry_after = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .map(std::time::Duration::from_secs);
            return Err(EngineError::RateLimited { retry_after });
        }

        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(self.upstream_error(status, &text));
        }

        let parsed: AnthropicResponse = response.json().await.map_err(|e| {
            EngineError::InferenceFailed(format!("failed to parse anthropic response: {e}"))
        })?;

        if parsed.stop_reason.as_deref() == Some(SCHEMA_FAILED) {
            return Err(schema_failed());
        }

        let request_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
        let created = chrono::Utc::now().timestamp();

        Ok(from_anthropic_response(
            parsed,
            self.id.clone(),
            request_id,
            created,
        ))
    }

    async fn chat_completion_stream(
        &self,
        request: ChatCompletionRequest,
        tx: tokio::sync::mpsc::Sender<ChatCompletionChunk>,
    ) -> Result<(), EngineError> {
        self.warn_about_translation(&request);
        let body = to_anthropic_request(&request, &self.upstream_model, true)?;
        let response = self
            .client
            .post(self.endpoint())
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(&body)
            .send()
            .await
            .map_err(|e| self.request_error(e))?;

        if response.status().as_u16() == 429 {
            let retry_after = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .map(std::time::Duration::from_secs);
            return Err(EngineError::RateLimited { retry_after });
        }

        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(self.upstream_error(status, &text));
        }

        let request_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
        let created = chrono::Utc::now().timestamp();
        let mut events = response.bytes_stream().eventsource();
        let mut input_tokens = 0;
        let mut finished = false;
        let mut tool_calls = 0;
        // Index of the call being streamed, and whether it has arguments yet.
        let mut open_call: Option<(u32, bool)> = None;

        while let Some(event) = events.next().await {
            let event = match event {
                Ok(e) => e,
                // The reply is complete, only `message_stop` is missing.
                Err(e) if finished => {
                    tracing::warn!(error = %e, "anthropic SSE stream error after the stop reason");
                    break;
                }
                Err(e) => {
                    return Err(EngineError::Network(format!(
                        "upstream anthropic stream failed: {e}"
                    )));
                }
            };

            let parsed: AnthropicStreamEvent = match serde_json::from_str(&event.data) {
                Ok(p) => p,
                Err(e) => {
                    // Never log `event.data` — it may contain prompt echoes
                    // or user content. Length is enough for triage.
                    tracing::warn!(
                        error = %e,
                        data_len = event.data.len(),
                        "failed to parse anthropic event"
                    );
                    continue;
                }
            };

            let mut finish_reason = None;
            let mut usage_total = None;
            let delta = match parsed {
                AnthropicStreamEvent::MessageStart { message } => {
                    input_tokens = message["usage"]["input_tokens"].as_u64().unwrap_or(0) as u32;
                    ChatDelta {
                        role: Some("assistant".to_string()),
                        ..Default::default()
                    }
                }
                AnthropicStreamEvent::ContentBlockStart { content_block, .. } => {
                    if content_block.content_type != "tool_use" {
                        continue;
                    }
                    let index = tool_calls;
                    tool_calls += 1;
                    open_call = Some((index, false));
                    tool_delta(ToolCallDelta::start(
                        index,
                        content_block.id,
                        content_block.name,
                        String::new(),
                    ))
                }
                AnthropicStreamEvent::ContentBlockDelta { delta, .. } => {
                    if let Some((index, has_arguments)) = &mut open_call
                        && !delta.partial_json.is_empty()
                    {
                        *has_arguments = true;
                        tool_delta(ToolCallDelta::arguments(*index, delta.partial_json))
                    } else if !delta.text.is_empty() {
                        ChatDelta {
                            content: Some(delta.text),
                            ..Default::default()
                        }
                    } else {
                        continue;
                    }
                }
                // A call without arguments has no input deltas, but clients
                // expect the pieces to add up to JSON.
                AnthropicStreamEvent::ContentBlockStop { .. } => match open_call.take() {
                    Some((index, false)) => {
                        tool_delta(ToolCallDelta::arguments(index, "{}".into()))
                    }
                    _ => continue,
                },
                AnthropicStreamEvent::MessageDelta { delta, usage } => {
                    let Some(reason) = delta.stop_reason else {
                        continue;
                    };
                    if reason == SCHEMA_FAILED {
                        return Err(schema_failed());
                    }
                    finished = true;
                    finish_reason = Some(map_stop_reason(Some(&reason)));
                    usage_total = Some(Usage::new(input_tokens, usage.output_tokens));
                    ChatDelta::default()
                }
                AnthropicStreamEvent::Error { error } => {
                    tracing::warn!(error = %error, "anthropic stream error event");
                    return Err(EngineError::InferenceFailed(
                        "upstream anthropic reported an error mid-stream".into(),
                    ));
                }
                AnthropicStreamEvent::MessageStop | AnthropicStreamEvent::Ping => continue,
            };
            let chunk = ChatCompletionChunk {
                id: request_id.clone(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: self.id.clone(),
                choices: vec![ChatCompletionChunkChoice {
                    index: 0,
                    delta,
                    finish_reason,
                }],
                usage: usage_total,
            };
            if tx.send(chunk).await.is_err() {
                return Ok(());
            }
        }

        if finished {
            Ok(())
        } else {
            Err(EngineError::Network(
                "upstream anthropic stream ended without a stop reason".into(),
            ))
        }
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.id.clone(),
            context_size: 0,
            loaded: true,
            provider: "anthropic".to_string(),
        }
    }

    fn provider(&self) -> &'static str {
        "anthropic"
    }

    fn max_tokens_cap(&self) -> u32 {
        self.max_tokens_cap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_req(messages: Vec<(&str, &str)>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "claude-x".into(),
            messages: messages
                .into_iter()
                .map(|(role, content)| ChatMessage {
                    role: role.into(),
                    content: content.into(),
                    ..Default::default()
                })
                .collect(),
            stream: false,
            temperature: 0.7,
            top_p: 0.9,
            max_tokens: 100,
            stop: vec![],
            seed: None,
            response_format: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            ..Default::default()
        }
    }

    #[test]
    fn test_to_anthropic_extracts_system() {
        let req = make_req(vec![("system", "You are helpful."), ("user", "Hi")]);
        let translated = to_anthropic_request(&req, "claude-3-opus", false).unwrap();
        assert_eq!(translated.system, Some("You are helpful.".into()));
        assert_eq!(translated.messages.len(), 1);
        assert_eq!(translated.messages[0].role, "user");
        assert_eq!(translated.messages[0].content, "Hi");
    }

    #[test]
    fn test_to_anthropic_combines_multiple_systems() {
        let req = make_req(vec![
            ("system", "First."),
            ("user", "Hi"),
            ("system", "Second."),
        ]);
        let translated = to_anthropic_request(&req, "x", false).unwrap();
        assert_eq!(translated.system, Some("First.\n\nSecond.".into()));
    }

    #[test]
    fn the_billing_line_returns_as_the_first_system_block() {
        let with_line = |messages| ChatCompletionRequest {
            messages_api: Some(crate::api::types::MessagesApi {
                billing_header: Some("x-anthropic-billing-header: v=1;".into()),
            }),
            ..make_req(messages)
        };
        let system = |req| to_anthropic_request(&req, "m", false).unwrap().system;
        let line = json!({"type": "text", "text": "x-anthropic-billing-header: v=1;"});
        assert_eq!(
            system(with_line(vec![("system", "S"), ("user", "U")])),
            Some(json!([line, {"type": "text", "text": "S"}]))
        );
        assert_eq!(system(with_line(vec![("user", "U")])), Some(json!([line])));
    }

    #[test]
    fn test_to_anthropic_no_system_means_none() {
        let req = make_req(vec![("user", "Hi"), ("assistant", "Hey")]);
        let translated = to_anthropic_request(&req, "x", false).unwrap();
        assert!(translated.system.is_none());
        assert_eq!(translated.messages.len(), 2);
    }

    #[test]
    fn test_to_anthropic_maps_stop_sequences() {
        let mut req = make_req(vec![("user", "Hi")]);
        req.stop = vec!["END".to_string(), "STOP".to_string()];
        let translated = to_anthropic_request(&req, "x", false).unwrap();
        assert_eq!(
            translated.stop_sequences,
            Some(vec!["END".to_string(), "STOP".to_string()])
        );
    }

    #[test]
    fn top_k_is_sent_unless_it_means_off() {
        for (top_k, sent) in [(None, None), (Some(0), None), (Some(40), Some(40))] {
            let req = ChatCompletionRequest {
                top_k,
                ..make_req(vec![("user", "Hi")])
            };
            let body = to_anthropic_request(&req, "x", false).unwrap();
            assert_eq!(body.top_k, sent);
        }
    }

    #[test]
    fn test_to_anthropic_empty_stop_omitted() {
        let req = make_req(vec![("user", "Hi")]);
        let translated = to_anthropic_request(&req, "x", false).unwrap();
        assert!(translated.stop_sequences.is_none());
    }

    #[test]
    fn test_to_anthropic_passes_max_tokens() {
        let mut req = make_req(vec![("user", "Hi")]);
        req.max_tokens = 8192;
        let translated = to_anthropic_request(&req, "x", false).unwrap();
        assert_eq!(translated.max_tokens, 8192);
    }

    #[test]
    fn test_to_anthropic_serializes_correctly() {
        let req = make_req(vec![("system", "S"), ("user", "U")]);
        let translated = to_anthropic_request(&req, "claude", false).unwrap();
        let json = serde_json::to_value(&translated).unwrap();
        assert_eq!(json["model"], "claude");
        assert_eq!(json["system"], "S");
        assert_eq!(json["messages"][0]["role"], "user");
        assert!(json.get("stream").is_none());
    }

    #[test]
    fn test_from_anthropic_concatenates_text_blocks() {
        let resp = AnthropicResponse {
            id: "msg_1".into(),
            model: "claude".into(),
            content: vec![
                AnthropicContent {
                    content_type: "text".into(),
                    text: "Hello, ".into(),
                    ..Default::default()
                },
                AnthropicContent {
                    content_type: "text".into(),
                    text: "world!".into(),
                    ..Default::default()
                },
            ],
            stop_reason: Some("end_turn".into()),
            usage: AnthropicUsage {
                input_tokens: 5,
                output_tokens: 3,
            },
        };
        let result =
            from_anthropic_response(resp, "claude-local".into(), "req-id".into(), 1700000000);
        assert_eq!(result.choices[0].message.content, "Hello, world!");
        assert_eq!(result.choices[0].finish_reason, "stop");
        assert_eq!(result.usage.prompt_tokens, 5);
        assert_eq!(result.usage.completion_tokens, 3);
        assert_eq!(result.usage.total_tokens, 8);
        assert_eq!(result.model, "claude-local");
        assert_eq!(result.id, "req-id");
    }

    #[test]
    fn test_from_anthropic_filters_non_text_blocks() {
        let resp = AnthropicResponse {
            id: "x".into(),
            model: "x".into(),
            content: vec![
                AnthropicContent {
                    content_type: "text".into(),
                    text: "keep".into(),
                    ..Default::default()
                },
                AnthropicContent {
                    content_type: "tool_use".into(),
                    text: "drop".into(),
                    ..Default::default()
                },
            ],
            stop_reason: None,
            usage: AnthropicUsage {
                input_tokens: 0,
                output_tokens: 0,
            },
        };
        let result = from_anthropic_response(resp, "x".into(), "x".into(), 0);
        assert_eq!(result.choices[0].message.content, "keep");
    }

    #[test]
    fn test_map_stop_reason() {
        assert_eq!(map_stop_reason(Some("end_turn")), "stop");
        assert_eq!(map_stop_reason(Some("max_tokens")), "length");
        assert_eq!(map_stop_reason(Some("stop_sequence")), "stop");
        assert_eq!(map_stop_reason(None), "stop");
        assert_eq!(map_stop_reason(Some("unknown")), "stop");
    }

    #[test]
    fn test_endpoint_handles_trailing_slash() {
        let cfg = ModelConfig {
            id: "claude-x".into(),
            backend: crate::config::BackendType::Anthropic,
            path: None,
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
            api_key: Some("sk-ant".into()),
            base_url: Some("https://api.anthropic.com/v1/".into()),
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
        };
        let backend = AnthropicBackend::new(&cfg).unwrap();
        assert_eq!(backend.endpoint(), "https://api.anthropic.com/v1/messages");
    }

    #[test]
    fn test_provider_field() {
        let cfg = ModelConfig {
            id: "claude-x".into(),
            backend: crate::config::BackendType::Anthropic,
            path: None,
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
            api_key: Some("sk-ant".into()),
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
        };
        let backend = AnthropicBackend::new(&cfg).unwrap();
        assert_eq!(backend.provider(), "anthropic");
        assert_eq!(backend.model_info().provider, "anthropic");
    }

    #[test]
    fn test_parse_content_block_delta_event() {
        let raw =
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}"#;
        let parsed: AnthropicStreamEvent = serde_json::from_str(raw).unwrap();
        match parsed {
            AnthropicStreamEvent::ContentBlockDelta { delta, .. } => {
                assert_eq!(delta.text, "Hi");
            }
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn test_parse_message_delta_event_with_stop_reason() {
        let raw = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}"#;
        let parsed: AnthropicStreamEvent = serde_json::from_str(raw).unwrap();
        match parsed {
            AnthropicStreamEvent::MessageDelta { delta, .. } => {
                assert_eq!(delta.stop_reason.as_deref(), Some("end_turn"));
            }
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn test_parse_ping_event() {
        let raw = r#"{"type":"ping"}"#;
        let parsed: AnthropicStreamEvent = serde_json::from_str(raw).unwrap();
        assert!(matches!(parsed, AnthropicStreamEvent::Ping));
    }
}
