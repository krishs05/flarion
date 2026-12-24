//! `POST /v1/messages`: the Anthropic Messages API on top of [`run_chat`].
//!
//! A request is translated into the internal chat request, so every model and
//! route works, and the answer is translated back.

use std::convert::Infallible;
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde::de::{Deserializer, SeqAccess, Visitor, value::SeqAccessDeserializer};
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::api::chat::{ChatEvent, ChatOutcome, ChatStream, run_chat};
use crate::api::extract::ApiJson;
use crate::api::types::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, Defaulted,
    FunctionCall, FunctionDef, MessagesApi, Tool, ToolCall, ToolCallDelta, ToolChoice, Usage,
    check_tool_choice,
};
use crate::error::ApiError;
use crate::routing::matchers::estimate_prompt_tokens;
use crate::server::ApiState;

/// Claude Code puts a line for Anthropic's accounting in front of the system
/// prompt. It differs in every conversation.
const BILLING_PREFIX: &str = "x-anthropic-billing-header:";
const PING_INTERVAL: Duration = Duration::from_secs(10);

pub async fn messages(
    State(state): State<ApiState>,
    headers: HeaderMap,
    body: Result<ApiJson<MessagesRequest>, ApiError>,
) -> Response {
    let mut response = match body {
        Ok(ApiJson(request)) => respond(&state, &headers, request).await,
        Err(err) => Err(err),
    }
    .unwrap_or_else(error_response);
    let id = format!("req_{}", uuid::Uuid::new_v4().simple());
    if let Ok(id) = HeaderValue::from_str(&id) {
        response.headers_mut().insert("request-id", id);
    }
    response
}

/// `/v1/messages/count_tokens` and the rest of the API that is not here. An
/// estimate would mislead clients, and they can do without.
pub async fn not_found() -> Response {
    let body = error_body(
        "not_found_error",
        "this endpoint is not supported by Flarion",
    );
    (StatusCode::NOT_FOUND, Json(body)).into_response()
}

async fn respond(
    state: &ApiState,
    headers: &HeaderMap,
    request: MessagesRequest,
) -> Result<Response, ApiError> {
    let request = to_chat_request(request).map_err(ApiError::BadRequest)?;
    let model = request.model.clone();
    let input_tokens = estimate_prompt_tokens(&request);
    match run_chat(state, headers, request).await? {
        ChatOutcome::Full { response, headers } => {
            Ok((headers, Json(from_chat_response(&model, response))).into_response())
        }
        ChatOutcome::Stream(chat) => Ok(sse(chat, StreamEncoder::new(model, input_tokens))),
    }
}

// ── Errors ────────────────────────────────────────────────────────────────

pub fn error_body(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

fn to_error_body(err: &ApiError) -> Value {
    let kind = match err.status().as_u16() {
        400 | 422 => "invalid_request_error",
        401 => "authentication_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        _ => "api_error",
    };
    let message = match err {
        // Clients look for this wording to compact the conversation.
        ApiError::ContextLengthExceeded { requested, max } => {
            format!("prompt is too long: {requested} tokens > {max} maximum")
        }
        // Without the "invalid request: " of the OpenAI text.
        ApiError::BadRequest(message) | ApiError::BodyRejected { message, .. } => message.clone(),
        other => other.to_string(),
    };
    error_body(kind, &message)
}

fn error_response(err: ApiError) -> Response {
    let body = to_error_body(&err);
    err.respond_with(body)
}

// ── Request ───────────────────────────────────────────────────────────────

/// The request body. Fields that are not listed are ignored: `metadata`,
/// `cache_control`, `context_management`, `output_config`, `thinking`, ...
#[derive(Deserialize)]
pub struct MessagesRequest {
    model: String,
    messages: Vec<InputMessage>,
    max_tokens: Option<u32>,
    system: Option<Content>,
    stream: Option<bool>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    stop_sequences: Option<Vec<String>>,
    tools: Option<Vec<InputTool>>,
    tool_choice: Option<InputToolChoice>,
}

#[derive(Deserialize)]
struct InputMessage {
    role: String,
    content: Content,
}

const CONTENT_SHAPE: &str = "a string or a list of content blocks with a type";

enum Content {
    Text(String),
    Blocks(Vec<Block>),
}

/// By hand because an untagged enum keeps a second, much larger copy of all it
/// reads.
impl<'de> Deserialize<'de> for Content {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ContentVisitor;
        impl<'de> Visitor<'de> for ContentVisitor {
            type Value = Content;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(CONTENT_SHAPE)
            }
            fn visit_str<E>(self, text: &str) -> Result<Content, E> {
                Ok(Content::Text(text.to_owned()))
            }
            fn visit_string<E>(self, text: String) -> Result<Content, E> {
                Ok(Content::Text(text))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Content, A::Error> {
                Deserialize::deserialize(SeqAccessDeserializer::new(seq)).map(Content::Blocks)
            }
        }
        deserializer.deserialize_any(ContentVisitor)
    }
}

/// Any content block. Which fields are set depends on `kind`.
#[derive(Default, Deserialize)]
struct Block {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    id: Option<String>,
    name: Option<String>,
    input: Option<Value>,
    tool_use_id: Option<String>,
    /// Read only for `tool_result`. Other blocks put objects here, and parsing
    /// it right away would let a request nest blocks in blocks without end.
    content: Option<Box<RawValue>>,
    is_error: Option<bool>,
}

#[derive(Deserialize)]
struct InputTool {
    #[serde(rename = "type")]
    kind: Option<String>,
    name: Option<String>,
    description: Option<String>,
    input_schema: Option<Value>,
    defer_loading: Option<bool>,
}

#[derive(Deserialize)]
struct InputToolChoice {
    #[serde(rename = "type")]
    kind: String,
    name: Option<String>,
    disable_parallel_tool_use: Option<bool>,
}

impl Content {
    fn into_blocks(self) -> Vec<Block> {
        match self {
            Content::Blocks(blocks) => blocks,
            Content::Text(text) => vec![Block {
                kind: "text".into(),
                text: Some(text),
                ..Default::default()
            }],
        }
    }
}

fn to_chat_request(raw: MessagesRequest) -> Result<ChatCompletionRequest, String> {
    let max_tokens = raw.max_tokens.ok_or("max_tokens: field required")?;
    let (system, billing_header) = match raw.system {
        Some(system) => split_system(system)?,
        None => (String::new(), None),
    };

    let mut messages = Vec::with_capacity(raw.messages.len() + 1);
    let has_messages = !raw.messages.is_empty();
    if has_messages && !system.is_empty() {
        messages.push(message("system", system));
    }
    for (i, msg) in raw.messages.into_iter().enumerate() {
        add_message(&mut messages, msg).map_err(|e| format!("messages[{i}].{e}"))?;
    }

    let mut tools = Vec::new();
    for (i, tool) in raw.tools.unwrap_or_default().into_iter().enumerate() {
        tools.extend(to_tool(tool).map_err(|e| format!("tools[{i}].{e}"))?);
    }
    let one_call = raw
        .tool_choice
        .as_ref()
        .is_some_and(|c| c.disable_parallel_tool_use == Some(true));
    let tool_choice = raw.tool_choice.map(to_tool_choice).transpose()?;
    check_tool_choice(tool_choice.as_ref(), &tools)?;

    let mut stop = raw.stop_sequences.unwrap_or_default();
    // Every text ends with "", so an empty sequence would stop at once.
    stop.retain(|s| !s.is_empty());

    let defaults = ChatCompletionRequest::default();
    Ok(ChatCompletionRequest {
        model: raw.model,
        messages,
        stream: raw.stream.unwrap_or(false),
        temperature: raw.temperature.unwrap_or(defaults.temperature),
        top_p: raw.top_p.unwrap_or(defaults.top_p),
        max_tokens,
        stop,
        top_k: raw.top_k,
        tools,
        tool_choice,
        parallel_tool_calls: one_call.then_some(false),
        defaulted: Defaulted {
            temperature: raw.temperature.is_none(),
            top_p: raw.top_p.is_none(),
            max_tokens: false,
        },
        messages_api: Some(MessagesApi { billing_header }),
        ..defaults
    })
}

fn message(role: &str, content: String) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content,
        ..Default::default()
    }
}

/// Add `text` as a paragraph of its own.
fn append(to: &mut String, text: &str) {
    if !to.is_empty() && !text.is_empty() {
        to.push_str("\n\n");
    }
    to.push_str(text);
}

/// The text of blocks that may only be text.
fn text_of(content: Content) -> Result<String, String> {
    let mut out = String::new();
    for (i, block) in content.into_blocks().into_iter().enumerate() {
        append(&mut out, &text_block(block, i)?);
    }
    Ok(out)
}

fn text_block(block: Block, i: usize) -> Result<String, String> {
    match (block.kind.as_str(), block.text) {
        ("text", Some(text)) => Ok(text),
        ("text", None) => Err(format!("content[{i}]: missing text")),
        (other, _) => Err(format!(
            "content[{i}]: type '{other}' is not supported, only text is accepted here"
        )),
    }
}

/// The system prompt and the billing line. The line has to stay out of the
/// prompt, or no two conversations would share a prefix.
fn split_system(system: Content) -> Result<(String, Option<String>), String> {
    let mut prompt = String::new();
    let mut billing = None;
    for (i, block) in system.into_blocks().into_iter().enumerate() {
        let text = text_block(block, i).map_err(|e| format!("system.{e}"))?;
        if text.starts_with(BILLING_PREFIX) {
            let (line, rest) = text.split_once('\n').unwrap_or((&text, ""));
            append(billing.get_or_insert_default(), line);
            append(&mut prompt, rest);
        } else {
            append(&mut prompt, &text);
        }
    }
    Ok((prompt, billing))
}

fn add_message(out: &mut Vec<ChatMessage>, msg: InputMessage) -> Result<(), String> {
    match msg.role.as_str() {
        "user" => add_user_message(out, msg.content),
        "assistant" => {
            out.push(to_assistant_message(msg.content)?);
            Ok(())
        }
        // Many chat templates refuse a system message that is not the first.
        "system" => {
            let text = text_of(msg.content)?;
            match out.last_mut() {
                Some(last) if last.role == "user" => append(&mut last.content, &text),
                _ => out.push(message("user", text)),
            }
            Ok(())
        }
        other => Err(format!(
            "role: '{other}' is not supported, expected 'user' or 'assistant'"
        )),
    }
}

/// Tool results come first, each as a message of its own, then the text.
fn add_user_message(out: &mut Vec<ChatMessage>, content: Content) -> Result<(), String> {
    let mut texts: Option<String> = None;
    let blocks = content.into_blocks();
    let empty = blocks.is_empty();
    for (i, block) in blocks.into_iter().enumerate() {
        if block.kind != "tool_result" {
            let text = text_block(block, i)?;
            append(texts.get_or_insert_default(), &text);
            continue;
        }
        let id = block
            .tool_use_id
            .ok_or_else(|| format!("content[{i}].tool_use_id: field required"))?;
        let mut result = String::new();
        if block.is_error == Some(true) {
            result.push_str("Error: ");
        }
        let text = tool_result_text(block.content.as_deref())
            .map_err(|e| format!("content[{i}].content: {e}"))?;
        result.push_str(&text);
        out.push(ChatMessage {
            tool_call_id: Some(id),
            ..message("tool", result)
        });
    }
    if texts.is_some() || empty {
        out.push(message("user", texts.unwrap_or_default()));
    }
    Ok(())
}

/// Clients put whatever a tool returned here, so nothing is refused: one image
/// would break the whole session.
fn tool_result_text(content: Option<&RawValue>) -> Result<String, String> {
    let mut out = String::new();
    let Some(content) = content else {
        return Ok(out);
    };
    let content: Content =
        serde_json::from_str(content.get()).map_err(|_| format!("expected {CONTENT_SHAPE}"))?;
    for block in content.into_blocks() {
        match block.text {
            Some(text) if block.kind == "text" => append(&mut out, &text),
            _ => append(
                &mut out,
                &format!("[{} omitted: not supported]", block.kind),
            ),
        }
    }
    Ok(out)
}

fn to_assistant_message(content: Content) -> Result<ChatMessage, String> {
    let mut msg = message("assistant", String::new());
    for (i, block) in content.into_blocks().into_iter().enumerate() {
        match block.kind.as_str() {
            "text" => msg.content.push_str(&text_block(block, i)?),
            "tool_use" => {
                let (Some(id), Some(name)) = (block.id, block.name) else {
                    return Err(format!("content[{i}]: tool_use needs an id and a name"));
                };
                let input = block.input.unwrap_or_else(|| json!({}));
                msg.tool_calls.push(ToolCall {
                    id,
                    kind: "function".into(),
                    function: FunctionCall {
                        name,
                        arguments: input.to_string(),
                    },
                });
            }
            "thinking" | "redacted_thinking" => {}
            other => tracing::debug!(kind = other, "dropping an assistant content block"),
        }
    }
    Ok(msg)
}

/// `None` for tools the model is not meant to see or that run at Anthropic.
fn to_tool(tool: InputTool) -> Result<Option<Tool>, String> {
    let name = tool.name.unwrap_or_default();
    if tool.defer_loading == Some(true) || (tool.kind.is_some() && tool.input_schema.is_none()) {
        tracing::debug!(tool = %name, kind = ?tool.kind, "skipping a deferred or server tool");
        return Ok(None);
    }
    if name.is_empty() {
        return Err("name: must not be empty".into());
    }
    let schema = tool.input_schema.ok_or("input_schema: field required")?;
    if !schema.is_object() {
        return Err("input_schema: must be a JSON Schema object".into());
    }
    Ok(Some(Tool {
        kind: "function".into(),
        function: FunctionDef {
            name,
            description: tool.description,
            parameters: Some(schema),
            strict: None,
        },
    }))
}

fn to_tool_choice(choice: InputToolChoice) -> Result<ToolChoice, String> {
    match (choice.kind.as_str(), choice.name) {
        ("auto", _) => Ok(ToolChoice::Auto),
        ("any", _) => Ok(ToolChoice::Required),
        ("none", _) => Ok(ToolChoice::None),
        ("tool", Some(name)) => Ok(ToolChoice::Function(name)),
        ("tool", None) => Err("tool_choice.name: field required".into()),
        (other, _) => Err(format!(
            "tool_choice.type: unknown type '{other}', expected 'auto', 'any', 'tool' or 'none'"
        )),
    }
}

// ── Response ──────────────────────────────────────────────────────────────

fn stop_reason(finish_reason: &str, has_calls: bool) -> &'static str {
    match finish_reason {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        "content_filter" => "refusal",
        // OpenAI says "stop" when the request forced one particular tool.
        _ if has_calls => "tool_use",
        _ => "end_turn",
    }
}

fn from_chat_response(model: &str, response: ChatCompletionResponse) -> Value {
    let mut content = Vec::new();
    let mut reason = "end_turn";
    if let Some(choice) = response.choices.into_iter().next() {
        let mut parser = ReasoningParser::default();
        let mut parts = parser.push(&choice.message.content);
        parts.extend(parser.finish());
        let (mut thinking, mut text) = (String::new(), String::new());
        for part in parts {
            match part {
                Part::Thinking(s) => thinking.push_str(&s),
                Part::Text(s) => text.push_str(&s),
            }
        }
        if !thinking.is_empty() {
            content.push(json!({"type": "thinking", "thinking": thinking, "signature": ""}));
        }
        if !text.trim().is_empty() {
            content.push(json!({"type": "text", "text": text}));
        }
        let calls = choice.message.tool_calls;
        reason = stop_reason(&choice.finish_reason, !calls.is_empty());
        for call in calls {
            content.push(json!({
                "type": "tool_use",
                "id": call.id,
                "name": call.function.name,
                "input": tool_input(&call.function.arguments),
            }));
        }
    }
    json!({
        "id": message_id(),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": reason,
        "stop_sequence": null,
        "usage": {
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
        },
    })
}

fn tool_input(arguments: &str) -> Map<String, Value> {
    if arguments.trim().is_empty() {
        return Map::new();
    }
    serde_json::from_str(arguments).unwrap_or_else(|e| {
        tracing::warn!(error = %e, "tool call arguments are not a JSON object, sending {{}}");
        Map::new()
    })
}

fn message_id() -> String {
    format!("msg_{}", uuid::Uuid::new_v4().simple())
}

// ── Reasoning ─────────────────────────────────────────────────────────────

#[derive(Debug, PartialEq)]
enum Part {
    Thinking(String),
    Text(String),
}

/// Splits off reasoning that a reply opens with: `<think>...</think>`. The tag
/// means nothing anywhere else.
#[derive(Default)]
struct ReasoningParser {
    state: ReasoningState,
    /// Input that may turn out to be part of a tag, or space to drop.
    held: String,
}

#[derive(Default, Clone, Copy, PartialEq)]
enum ReasoningState {
    #[default]
    Start,
    /// Behind a tag: space before the first word is not content.
    ThinkingStart,
    Thinking,
    TextStart,
    Text,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

impl ReasoningParser {
    fn push(&mut self, text: &str) -> Vec<Part> {
        use ReasoningState::*;
        let mut out = Vec::new();
        self.held.push_str(text);
        loop {
            match self.state {
                Start => {
                    let word = self.held.trim_start();
                    if let Some(rest) = word.strip_prefix(THINK_OPEN) {
                        self.held = rest.to_owned();
                        self.state = ThinkingStart;
                    } else if THINK_OPEN.starts_with(word) {
                        return out; // Includes "": nothing but space so far.
                    } else {
                        self.state = Text;
                    }
                }
                ThinkingStart | TextStart => {
                    self.held = self.held.trim_start().to_owned();
                    if self.held.is_empty() {
                        return out;
                    }
                    self.state = if self.state == TextStart {
                        Text
                    } else {
                        Thinking
                    };
                }
                Thinking => {
                    if let Some(at) = self.held.find(THINK_CLOSE) {
                        let rest = self.held.split_off(at + THINK_CLOSE.len());
                        self.held.truncate(at);
                        self.flush(&mut out, Part::Thinking);
                        self.held = rest;
                        self.state = TextStart;
                        continue;
                    }
                    let keep = partial_suffix(&self.held, THINK_CLOSE);
                    let tail = self.held.split_off(self.held.len() - keep);
                    self.flush(&mut out, Part::Thinking);
                    self.held = tail;
                    return out;
                }
                Text => {
                    self.flush(&mut out, Part::Text);
                    return out;
                }
            }
        }
    }

    /// The input is over: what was held back is ordinary output.
    fn finish(&mut self) -> Vec<Part> {
        let mut out = Vec::new();
        match self.state {
            ReasoningState::Thinking => self.flush(&mut out, Part::Thinking),
            _ => self.flush(&mut out, Part::Text),
        }
        self.state = ReasoningState::Text;
        out
    }

    fn flush(&mut self, out: &mut Vec<Part>, part: fn(String) -> Part) {
        if !self.held.is_empty() {
            out.push(part(std::mem::take(&mut self.held)));
        }
    }
}

/// Length of the longest end of `text` that `tag` starts with.
fn partial_suffix(text: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&n| text.ends_with(&tag[..n]))
        .unwrap_or(0)
}

// ── Stream ────────────────────────────────────────────────────────────────

/// Name and data of one SSE event.
type Frame = (&'static str, Value);

#[derive(Clone, Copy, PartialEq)]
enum BlockKind {
    Thinking,
    Text,
    /// The index the call has in the OpenAI stream.
    Tool(u32),
}

/// Turns OpenAI-style chunks into Anthropic stream events. Does no I/O.
struct StreamEncoder {
    model: String,
    input_tokens: u32,
    reasoning: ReasoningParser,
    /// Space that opens no block by itself.
    space: String,
    open: Option<BlockKind>,
    blocks: u32,
    calls: Vec<u32>,
    finish_reason: String,
}

impl StreamEncoder {
    fn new(model: String, input_tokens: u32) -> Self {
        Self {
            model,
            input_tokens,
            reasoning: ReasoningParser::default(),
            space: String::new(),
            open: None,
            blocks: 0,
            calls: Vec::new(),
            finish_reason: String::new(),
        }
    }

    fn start(&self) -> Frame {
        let message = json!({
            "id": message_id(),
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": self.input_tokens, "output_tokens": 0},
        });
        frame("message_start", json!({"message": message}))
    }

    /// `Err` when the chunk cannot be expressed; the stream is over then.
    fn chunk(&mut self, chunk: ChatCompletionChunk, out: &mut Vec<Frame>) -> Result<(), ApiError> {
        let Some(choice) = chunk.choices.into_iter().find(|c| c.index == 0) else {
            return Ok(());
        };
        if let Some(text) = choice.delta.content {
            let parts = self.reasoning.push(&text);
            self.parts(parts, out);
        }
        for call in choice.delta.tool_calls.unwrap_or_default() {
            self.tool_call(call, out)?;
        }
        if let Some(reason) = choice.finish_reason {
            self.finish_reason = reason;
        }
        Ok(())
    }

    fn parts(&mut self, parts: Vec<Part>, out: &mut Vec<Frame>) {
        for part in parts {
            let (kind, name, field, text) = match part {
                Part::Thinking(s) => (BlockKind::Thinking, "thinking_delta", "thinking", s),
                Part::Text(s) => (BlockKind::Text, "text_delta", "text", s),
            };
            let text = if self.open == Some(kind) {
                text
            } else {
                self.space.push_str(&text);
                if self.space.trim().is_empty() {
                    continue;
                }
                let block = match kind {
                    BlockKind::Thinking => {
                        json!({"type": "thinking", "thinking": "", "signature": ""})
                    }
                    _ => json!({"type": "text", "text": ""}),
                };
                self.open_block(kind, block, out);
                std::mem::take(&mut self.space)
            };
            self.delta(json!({"type": name, field: text}), out);
        }
    }

    fn tool_call(&mut self, call: ToolCallDelta, out: &mut Vec<Frame>) -> Result<(), ApiError> {
        let (name, arguments) = match call.function {
            Some(f) => (f.name, f.arguments),
            None => (None, None),
        };
        let kind = BlockKind::Tool(call.index);
        if self.open != Some(kind) {
            let broken = |what: &str| {
                tracing::warn!(index = call.index, "tool call stream: {what}");
                ApiError::BadGateway("the model sent a malformed tool call".into())
            };
            if self.calls.contains(&call.index) {
                return Err(broken("a delta for a call that is already closed"));
            }
            let name = name.ok_or_else(|| broken("a call without a name"))?;
            let held = self.reasoning.finish();
            self.parts(held, out);
            self.space.clear();
            self.calls.push(call.index);
            let id = call
                .id
                .unwrap_or_else(|| format!("toolu_{}", uuid::Uuid::new_v4().simple()));
            let block = json!({"type": "tool_use", "id": id, "name": name, "input": {}});
            self.open_block(kind, block, out);
        }
        if let Some(json) = arguments.filter(|a| !a.is_empty()) {
            self.delta(
                json!({"type": "input_json_delta", "partial_json": json}),
                out,
            );
        }
        Ok(())
    }

    fn open_block(&mut self, kind: BlockKind, block: Value, out: &mut Vec<Frame>) {
        self.close_block(out);
        self.open = Some(kind);
        out.push(frame(
            "content_block_start",
            json!({"index": self.blocks, "content_block": block}),
        ));
        self.blocks += 1;
    }

    fn delta(&self, delta: Value, out: &mut Vec<Frame>) {
        out.push(frame(
            "content_block_delta",
            json!({"index": self.blocks - 1, "delta": delta}),
        ));
    }

    fn close_block(&mut self, out: &mut Vec<Frame>) {
        if self.open.take().is_some() {
            out.push(frame(
                "content_block_stop",
                json!({"index": self.blocks - 1}),
            ));
        }
    }

    fn finish(&mut self, usage: Option<&Usage>, out: &mut Vec<Frame>) {
        let held = self.reasoning.finish();
        self.parts(held, out);
        self.close_block(out);
        let (input, output) = usage.map_or((self.input_tokens, 0), |u| {
            (u.prompt_tokens, u.completion_tokens)
        });
        let reason = stop_reason(&self.finish_reason, !self.calls.is_empty());
        out.push(frame(
            "message_delta",
            json!({
                "delta": {"stop_reason": reason, "stop_sequence": null},
                "usage": {"input_tokens": input, "output_tokens": output},
            }),
        ));
        out.push(frame("message_stop", json!({})));
    }
}

/// `data` with the event name as its first field, `type`.
fn frame(name: &'static str, data: Value) -> Frame {
    let mut object = Map::new();
    object.insert("type".into(), name.into());
    if let Value::Object(fields) = data {
        object.extend(fields);
    }
    (name, Value::Object(object))
}

fn sse(chat: ChatStream, encoder: StreamEncoder) -> Response {
    let first = vec![encoder.start()];
    let rest = futures_util::stream::unfold(Some((chat, encoder)), |state| async move {
        let (mut chat, mut encoder) = state?;
        let mut frames = Vec::new();
        let state = match chat.next().await? {
            ChatEvent::Chunk(chunk) => match encoder.chunk(chunk, &mut frames) {
                Ok(()) => Some((chat, encoder)),
                Err(err) => {
                    frames.push(("error", to_error_body(&err)));
                    chat.fail(err).await;
                    None
                }
            },
            ChatEvent::Finished { usage } => {
                let usage = usage.and_then(|chunk| chunk.usage);
                encoder.finish(usage.as_ref(), &mut frames);
                None
            }
            ChatEvent::Failed(err) => {
                frames.push(("error", to_error_body(&err)));
                None
            }
        };
        Some((frames, state))
    });
    let frames = futures_util::StreamExt::chain(futures_util::stream::iter([first]), rest);
    let events = futures_util::StreamExt::flat_map(frames, |frames| {
        futures_util::stream::iter(frames.into_iter().map(|(name, data)| {
            Ok::<_, Infallible>(Event::default().event(name).data(data.to_string()))
        }))
    });
    let ping = Event::default().event("ping").data(r#"{"type":"ping"}"#);
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(PING_INTERVAL).event(ping))
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(body: Value) -> Result<ChatCompletionRequest, String> {
        let raw: MessagesRequest = serde_json::from_value(body).map_err(|e| e.to_string())?;
        to_chat_request(raw)
    }

    /// Parse a minimal request with `extra` fields merged in.
    fn with(extra: Value) -> Result<ChatCompletionRequest, String> {
        let mut body = json!({"model": "m", "max_tokens": 9,
            "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        parse(body)
    }

    /// The translated messages in OpenAI form.
    fn mapped(messages: Value) -> Value {
        let req = with(json!({"messages": messages})).unwrap();
        serde_json::to_value(req.messages).unwrap()
    }

    #[test]
    fn plain_parameters_are_copied() {
        let req = with(
            json!({"stream": true, "temperature": 0.5, "top_p": 0.25, "top_k": 3,
            "stop_sequences": ["a", "", "b"]}),
        )
        .unwrap();
        assert_eq!((req.model.as_str(), req.stream), ("m", true));
        assert_eq!(
            (req.temperature, req.top_p, req.top_k),
            (0.5, 0.25, Some(3))
        );
        assert_eq!(
            (req.max_tokens, req.stop),
            (9, vec!["a".into(), "b".into()])
        );
        assert_eq!(req.defaulted, Defaulted::default());

        let req = with(json!({"stream": null, "temperature": null})).unwrap();
        assert!(!req.stream && req.defaulted.temperature && req.defaulted.top_p);
        assert!(!req.defaulted.max_tokens);
    }

    #[test]
    fn unknown_fields_are_ignored() {
        with(
            json!({"metadata": {"user_id": "u"}, "thinking": {"type": "adaptive"},
            "context_management": {"edits": []}, "output_config": {"effort": "high"},
            "service_tier": "auto", "cache_control": {"type": "ephemeral"}, "new": [1],
            "messages": [{"role": "user", "extra": 1, "content": [
                {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]}),
        )
        .unwrap();
    }

    #[test]
    fn max_tokens_is_required() {
        let err = parse(json!({"model": "m", "messages": []})).unwrap_err();
        assert_eq!(err, "max_tokens: field required");
    }

    #[test]
    fn system_blocks_become_one_message_without_the_billing_line() {
        let system = |value: Value| {
            let req = with(json!({"system": value})).unwrap();
            let first = req.messages[0].clone();
            let text = (first.role == "system").then_some(first.content);
            (text, req.messages_api.unwrap().billing_header)
        };
        let text = |s: &str| json!({"type": "text", "text": s});
        let line = "x-anthropic-billing-header: cc_version=1; x=y;";
        let some = |s: &str| Some(s.to_string());

        assert_eq!(system(json!("Be brief.")), (some("Be brief."), None));
        assert_eq!(
            system(json!([text("A"), text("B")])),
            (some("A\n\nB"), None)
        );
        assert_eq!(
            system(json!([text(line), text("A"), text("B")])),
            (some("A\n\nB"), some(line))
        );
        assert_eq!(system(json!([text(line)])), (None, some(line)));
        // Nothing else of such a block may be lost.
        assert_eq!(
            system(json!(format!("{line}\nBe brief."))),
            (some("Be brief."), some(line))
        );
        assert_eq!(system(json!([])), (None, None));
    }

    #[test]
    fn system_messages_in_the_middle_join_the_user_turn() {
        assert_eq!(
            mapped(json!([
                {"role": "user", "content": "hi"},
                {"role": "system", "content": [{"type": "text", "text": "note"}]},
                {"role": "assistant", "content": "yes"},
                {"role": "system", "content": "other"},
            ])),
            json!([
                {"role": "user", "content": "hi\n\nnote"},
                {"role": "assistant", "content": "yes"},
                {"role": "user", "content": "other"},
            ])
        );
    }

    #[test]
    fn tool_results_come_before_the_text() {
        assert_eq!(
            mapped(json!([
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hm", "signature": "s"},
                    {"type": "redacted_thinking", "data": "x"},
                    {"type": "text", "text": "Let me "}, {"type": "text", "text": "look."},
                    {"type": "tool_use", "id": "a", "name": "read", "input": {"p": 1, "b": 2}},
                    {"type": "tool_use", "id": "b", "name": "list", "input": {}},
                ]},
                {"role": "user", "content": [
                    {"type": "text", "text": "and"},
                    {"type": "tool_result", "tool_use_id": "a", "content": "one"},
                    {"type": "tool_result", "tool_use_id": "b", "is_error": true, "content": [
                        {"type": "text", "text": "two"},
                        {"type": "image", "source": {"type": "base64", "data": ""}}]},
                    {"type": "tool_result", "tool_use_id": "c"},
                    {"type": "text", "text": "now?"},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "d", "content": "only"}]},
            ])),
            json!([
                {"role": "assistant", "content": "Let me look.", "tool_calls": [
                    {"id": "a", "type": "function",
                     "function": {"name": "read", "arguments": "{\"p\":1,\"b\":2}"}},
                    {"id": "b", "type": "function",
                     "function": {"name": "list", "arguments": "{}"}},
                ]},
                {"role": "tool", "content": "one", "tool_call_id": "a"},
                {"role": "tool", "tool_call_id": "b",
                 "content": "Error: two\n\n[image omitted: not supported]"},
                {"role": "tool", "content": "", "tool_call_id": "c"},
                {"role": "user", "content": "and\n\nnow?"},
                {"role": "tool", "content": "only", "tool_call_id": "d"},
            ])
        );
    }

    /// Conversations that began at Anthropic carry results of server tools,
    /// whose content may be an object.
    #[test]
    fn history_with_server_tool_results_is_accepted() {
        assert_eq!(
            mapped(json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}},
                    {"type": "web_search_tool_result", "tool_use_id": "s", "content":
                        {"type": "web_search_tool_result_error", "error_code": "unavailable"}},
                    {"type": "web_search_tool_result", "tool_use_id": "s", "content":
                        [{"type": "web_search_result", "url": "u", "encrypted_content": "e"}]},
                    {"type": "tool_search_tool_result", "tool_use_id": "s", "content":
                        {"type": "tool_search_tool_search_result", "tool_references": []}},
                    {"type": "text", "text": "Hm."}]},
            ])),
            json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hm."},
            ])
        );
    }

    /// Every level that is parsed costs memory, so a request must not be able
    /// to choose how many there are. JSON this deep fails if all are parsed.
    #[test]
    fn nested_content_is_not_parsed() {
        let nested = |kind: &str| {
            let open = r#"{"type":"text","text":"x","content":["#.repeat(500);
            let body = format!(
                r#"{{"model":"m","max_tokens":9,"messages":[{{"role":"user","content":[
                {{"type":"{kind}","text":"a","tool_use_id":"t","content":[{open}{}]}}]}}]}}"#,
                "]}".repeat(500)
            );
            let raw: MessagesRequest = serde_json::from_str(&body).unwrap();
            to_chat_request(raw).unwrap().messages.remove(0).content
        };
        assert_eq!(nested("text"), "a");
        assert_eq!(nested("tool_result"), "x");
    }

    #[test]
    fn tools_become_functions_and_foreign_ones_are_skipped() {
        let schema = json!({"type": "object", "properties": {"p": {"type": "string"}}});
        let req = with(json!({"tools": [
            {"name": "read", "description": "Reads", "input_schema": schema,
             "cache_control": {"type": "ephemeral"}},
            {"type": "custom", "name": "list", "input_schema": {"type": "object"}},
            {"name": "later", "input_schema": {"type": "object"}, "defer_loading": true},
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 5},
        ]}))
        .unwrap();
        assert_eq!(
            serde_json::to_value(req.tools).unwrap(),
            json!([
                {"type": "function", "function":
                    {"name": "read", "description": "Reads", "parameters": schema}},
                {"type": "function", "function":
                    {"name": "list", "parameters": {"type": "object"}}},
            ])
        );
    }

    #[test]
    fn tool_choice_is_translated() {
        let choice = |value: Value| {
            let req = with(json!({"tool_choice": value,
                "tools": [{"name": "f", "input_schema": {"type": "object"}}]}))
            .unwrap();
            (req.tool_choice.unwrap(), req.parallel_tool_calls)
        };
        assert_eq!(choice(json!({"type": "auto"})), (ToolChoice::Auto, None));
        assert_eq!(choice(json!({"type": "none"})), (ToolChoice::None, None));
        assert_eq!(
            choice(json!({"type": "any", "disable_parallel_tool_use": true})),
            (ToolChoice::Required, Some(false))
        );
        assert_eq!(
            choice(json!({"type": "tool", "name": "f", "disable_parallel_tool_use": false})),
            (ToolChoice::Function("f".into()), None)
        );
    }

    #[test]
    fn requests_that_cannot_be_served_name_the_field() {
        let user = |block: Value| json!({"messages": [{"role": "user", "content": [block]}]});
        for (extra, needle) in [
            (
                user(json!({"type": "image", "source": {}})),
                "messages[0].content[0]: type 'image' is not supported",
            ),
            (
                user(json!({"type": "document", "source": {}})),
                "messages[0].content[0]: type 'document' is not supported",
            ),
            (
                user(json!({"type": "tool_result", "content": "x"})),
                "messages[0].content[0].tool_use_id: field required",
            ),
            (
                user(json!({"type": "tool_result", "tool_use_id": "t", "content": {"a": 1}})),
                "messages[0].content[0].content: expected a string or a list of content blocks",
            ),
            (
                json!({"messages": [{"role": "wizard", "content": "x"}]}),
                "messages[0].role: 'wizard'",
            ),
            (
                json!({"messages": [{"role": "user", "content": 3}]}),
                "expected a string or a list of content blocks",
            ),
            (
                json!({"tools": [{"name": "f"}]}),
                "tools[0].input_schema: field required",
            ),
            (json!({"tool_choice": {"type": "any"}}), "at least one tool"),
            (
                json!({"tool_choice": {"type": "tool", "name": "x"}}),
                "no tool is named 'x'",
            ),
            (json!({"tool_choice": {"type": "maybe"}}), "'maybe'"),
        ] {
            let err = with(extra).unwrap_err();
            assert!(err.contains(needle), "{needle:?} not in {err:?}");
        }
    }

    /// The shape of the first request of a Claude Code conversation.
    fn claude_code_request(billing: &str) -> Value {
        let text = |s: &str| json!({"type": "text", "text": s});
        let mut tools: Vec<Value> = (0..11)
            .map(|i| {
                json!({"name": format!("Tool{i}"), "description": "Does things.",
                "input_schema": {"$schema": "x", "type": "object",
                    "properties": {"arg": {"type": "string"}}, "required": ["arg"],
                    "additionalProperties": false}})
            })
            .collect();
        tools.push(json!({"name": "Placeholder", "description": "",
            "input_schema": {"type": "object"}, "defer_loading": true}));
        json!({
            "model": "m",
            "max_tokens": 32000,
            "stream": true,
            "system": [text(billing), text("You are an agent."), text("\nWork carefully.")],
            "messages": [
                {"role": "user", "content": [text("<reminder>x</reminder>"), text("Read a.txt")]},
                {"role": "system", "content": [text("Today is a day.")]},
            ],
            "tools": tools,
            "metadata": {"user_id": "u"},
            "thinking": {"type": "adaptive", "display": "omitted"},
            "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
            "output_config": {"effort": "high"},
        })
    }

    #[test]
    fn claude_code_conversations_share_their_prefix() {
        let line =
            |v: &str| format!("x-anthropic-billing-header: cc_version={v}; cc_entrypoint=x;");
        let a = parse(claude_code_request(&line("1.266"))).unwrap();
        let b = parse(claude_code_request(&line("1.dd5"))).unwrap();
        assert_eq!(a.tools.len(), 11);
        assert_eq!(
            serde_json::to_value(&a.messages).unwrap(),
            json!([
                {"role": "system", "content": "You are an agent.\n\n\nWork carefully."},
                {"role": "user",
                 "content": "<reminder>x</reminder>\n\nRead a.txt\n\nToday is a day."},
            ])
        );
        // Everything a local or OpenAI-type model gets is the same.
        assert_eq!(
            serde_json::to_string(&a).unwrap(),
            serde_json::to_string(&b).unwrap()
        );
        assert_eq!(a.messages_api.unwrap().billing_header, Some(line("1.266")));
    }

    // ── Replies ──

    fn delta(delta: Value, finish: Option<&str>) -> ChatCompletionChunk {
        serde_json::from_value(
            json!({"id": "c", "object": "x", "created": 1, "model": "up",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}),
        )
        .unwrap()
    }

    fn text(s: &str) -> ChatCompletionChunk {
        delta(json!({"content": s}), None)
    }

    fn call(index: u32, name: Option<&str>, arguments: &str) -> ChatCompletionChunk {
        let id = name.map(|n| format!("id_{n}"));
        delta(
            json!({"tool_calls": [{"index": index, "id": id,
                "function": {"name": name, "arguments": arguments}}]}),
            None,
        )
    }

    fn done(reason: &str) -> ChatCompletionChunk {
        delta(json!({}), Some(reason))
    }

    /// Run the encoder and check the rules that hold for every stream: each
    /// block is opened, filled and closed before the next, numbered from 0.
    fn encode(chunks: Vec<ChatCompletionChunk>) -> Result<Vec<Value>, Vec<Value>> {
        let mut encoder = StreamEncoder::new("m".into(), 5);
        let mut frames = vec![encoder.start()];
        let mut failed = false;
        for chunk in chunks {
            if encoder.chunk(chunk, &mut frames).is_err() {
                failed = true;
                break;
            }
        }
        if !failed {
            encoder.finish(Some(&Usage::new(11, 7)), &mut frames);
        }
        let (mut open, mut next) = (None, 0);
        for (name, data) in &frames {
            assert_eq!(data["type"], *name);
            let index = data["index"].as_u64();
            match *name {
                "content_block_start" => {
                    assert_eq!((open, index), (None, Some(next)), "{frames:?}");
                    open = index;
                    next += 1;
                }
                "content_block_delta" => assert!(open.is_some() && open == index),
                "content_block_stop" => {
                    assert!(open.is_some() && open == index);
                    open = None;
                }
                _ => {}
            }
        }
        let frames: Vec<Value> = frames.into_iter().map(|(_, data)| data).collect();
        if failed {
            return Err(frames);
        }
        assert_eq!(open, None, "{frames:?}");
        Ok(frames)
    }

    /// The finished message as a client puts it together: content and reason.
    fn assemble(frames: &[Value]) -> (Vec<Value>, Value) {
        let mut blocks: Vec<Value> = Vec::new();
        let mut json = String::new();
        let mut reason = Value::Null;
        for frame in frames {
            match frame["type"].as_str().unwrap() {
                "content_block_start" => {
                    blocks.push(frame["content_block"].clone());
                    json.clear();
                }
                "content_block_delta" => {
                    let block = blocks.last_mut().unwrap();
                    for field in ["text", "thinking"] {
                        if let Some(piece) = frame["delta"][field].as_str() {
                            let so_far = block[field].as_str().unwrap().to_owned();
                            block[field] = (so_far + piece).into();
                        }
                    }
                    if let Some(piece) = frame["delta"]["partial_json"].as_str() {
                        json.push_str(piece);
                    }
                }
                "content_block_stop" if !json.is_empty() => {
                    blocks.last_mut().unwrap()["input"] = serde_json::from_str(&json).unwrap();
                    json.clear();
                }
                "message_delta" => reason = frame["delta"]["stop_reason"].clone(),
                _ => {}
            }
        }
        (blocks, reason)
    }

    fn reply(chunks: Vec<ChatCompletionChunk>) -> (Vec<Value>, Value) {
        assemble(&encode(chunks).unwrap())
    }

    fn text_block(s: &str) -> Value {
        json!({"type": "text", "text": s})
    }

    fn thinking_block(s: &str) -> Value {
        json!({"type": "thinking", "thinking": s, "signature": ""})
    }

    #[test]
    fn a_text_stream_has_exactly_these_events() {
        let role = delta(json!({"role": "assistant"}), None);
        let mut frames = encode(vec![role, text("Hi"), text(" you"), done("stop")]).unwrap();
        let id = frames[0]["message"]["id"].take();
        assert!(id.as_str().unwrap().starts_with("msg_"));
        assert_eq!(
            Value::from(frames),
            json!([
                {"type": "message_start", "message": {"id": null, "type": "message",
                    "role": "assistant", "model": "m", "content": [], "stop_reason": null,
                    "stop_sequence": null, "usage": {"input_tokens": 5, "output_tokens": 0}}},
                {"type": "content_block_start", "index": 0,
                    "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0,
                    "delta": {"type": "text_delta", "text": "Hi"}},
                {"type": "content_block_delta", "index": 0,
                    "delta": {"type": "text_delta", "text": " you"}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": null},
                    "usage": {"input_tokens": 11, "output_tokens": 7}},
                {"type": "message_stop"},
            ])
        );
    }

    #[test]
    fn text_and_tools_get_blocks_of_their_own() {
        let use_block = |name: &str, input: Value| {
            json!({"type": "tool_use",
            "id": format!("id_{name}"), "name": name, "input": input})
        };
        let (blocks, reason) = reply(vec![
            text("Let me look."),
            call(0, Some("read"), ""),
            call(0, None, "{\"p\":"),
            call(0, None, "1}"),
            text("\n"),
            call(1, Some("list"), "{}"),
            done("tool_calls"),
        ]);
        assert_eq!(reason, "tool_use");
        assert_eq!(
            blocks,
            [
                text_block("Let me look."),
                use_block("read", json!({"p": 1})),
                use_block("list", json!({})),
            ]
        );
        // Forced calls end in "stop" at OpenAI.
        let (blocks, reason) = reply(vec![call(0, Some("read"), "{}"), done("stop")]);
        assert_eq!((blocks.len(), reason), (1, json!("tool_use")));
    }

    #[test]
    fn an_empty_reply_has_no_blocks() {
        for chunks in [
            vec![done("stop")],
            vec![text(""), text(" \n"), done("stop")],
        ] {
            assert_eq!(reply(chunks), (vec![], json!("end_turn")));
        }
        assert_eq!(reply(vec![done("length")]).1, "max_tokens");
        assert_eq!(reply(vec![done("content_filter")]).1, "refusal");
    }

    #[test]
    fn leading_reasoning_is_found_wherever_the_text_is_cut() {
        for (reply_text, expected) in [
            (
                "\n<think>\nfirst < </thin that\n</think>\n\nThe é answer </think> <think>",
                vec![
                    thinking_block("first < </thin that\n"),
                    text_block("The é answer </think> <think>"),
                ],
            ),
            ("<think>\n\n</think>\n\nPlain", vec![text_block("Plain")]),
            ("<think>cut o</th", vec![thinking_block("cut o</th")]),
            ("  <thinker>", vec![text_block("  <thinker>")]),
            (" <thi", vec![text_block(" <thi")]),
            (
                "No <think>x</think>",
                vec![text_block("No <think>x</think>")],
            ),
        ] {
            for cut in (0..=reply_text.len()).filter(|&i| reply_text.is_char_boundary(i)) {
                let (a, b) = reply_text.split_at(cut);
                let (blocks, _) = reply(vec![text(a), text(b), done("stop")]);
                assert_eq!(blocks, expected, "cut at {cut}: {a:?} {b:?}");
            }
            let chars = reply_text.chars().map(|c| text(&c.to_string()));
            assert_eq!(reply(chars.chain([done("stop")]).collect()).0, expected);
        }
        // Text is held back only while it can still become a tag.
        let mut parser = ReasoningParser::default();
        assert_eq!(parser.push("<thi"), []);
        assert_eq!(parser.push("nk>ab</t"), [Part::Thinking("ab".into())]);
        assert_eq!(parser.push("x"), [Part::Thinking("</tx".into())]);
    }

    #[test]
    fn reasoning_then_a_tool() {
        let (blocks, _) = reply(vec![
            text("<think>hm</think>\n\n"),
            call(0, Some("read"), "{}"),
            done("tool_calls"),
        ]);
        assert_eq!(blocks[0], thinking_block("hm"));
        assert_eq!(blocks[1]["type"], "tool_use");
        assert_eq!(blocks.len(), 2);
    }

    #[test]
    fn a_delta_for_a_closed_call_is_an_error() {
        let frames = encode(vec![
            call(0, Some("a"), "{"),
            call(1, Some("b"), "{}"),
            call(0, None, "}"),
        ])
        .unwrap_err();
        assert!(frames.iter().all(|f| f["type"] != "message_stop"));
        encode(vec![call(0, None, "{}")]).unwrap_err();
    }

    #[test]
    fn full_replies_match_streamed_ones() {
        let response = |message: Value, finish: &str| {
            let response = serde_json::from_value(json!({"id": "x", "object": "x", "created": 1,
                "model": "up", "choices": [{"index": 0, "message": message,
                "finish_reason": finish}], "usage":
                {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}))
            .unwrap();
            from_chat_response("m", response)
        };
        let call = |arguments: &str| {
            json!({"id": "c", "type": "function",
            "function": {"name": "f", "arguments": arguments}})
        };
        let mut body = response(
            json!({"role": "assistant", "content": "<think>\nhm</think>\n\nOk.",
                "tool_calls": [call("{\"a\":1}"), call("[1]"), call("")]}),
            "tool_calls",
        );
        assert!(body["id"].take().as_str().unwrap().starts_with("msg_"));
        let tool =
            |input: Value| json!({"type": "tool_use", "id": "c", "name": "f", "input": input});
        assert_eq!(
            body,
            json!({"id": null, "type": "message", "role": "assistant", "model": "m",
                "content": [thinking_block("hm"), text_block("Ok."), tool(json!({"a": 1})),
                    tool(json!({})), tool(json!({}))],
                "stop_reason": "tool_use", "stop_sequence": null,
                "usage": {"input_tokens": 11, "output_tokens": 7}})
        );
        let empty = response(json!({"role": "assistant", "content": ""}), "stop");
        assert_eq!(empty["content"], json!([]));
        assert_eq!(empty["stop_reason"], "end_turn");
    }

    #[test]
    fn errors_have_the_types_clients_branch_on() {
        let upstream = |status| ApiError::UpstreamRejected {
            status,
            message: "m".into(),
            code: None,
        };
        for (err, status, kind, message) in [
            (
                ApiError::BadRequest("x: bad".into()),
                400,
                "invalid_request_error",
                "x: bad",
            ),
            (
                ApiError::ContextLengthExceeded {
                    requested: 9,
                    max: 4,
                },
                400,
                "invalid_request_error",
                "prompt is too long: 9 tokens > 4 maximum",
            ),
            (upstream(StatusCode::NOT_FOUND), 404, "not_found_error", "m"),
            (
                upstream(StatusCode::PAYLOAD_TOO_LARGE),
                413,
                "request_too_large",
                "m",
            ),
            (upstream(StatusCode::BAD_GATEWAY), 502, "api_error", "m"),
            (
                ApiError::RateLimited {
                    retry_after_secs: Some(1),
                },
                429,
                "rate_limit_error",
                "upstream rate limited",
            ),
            (
                ApiError::ServiceUnavailable {
                    message: "busy".into(),
                    retry_after_secs: None,
                },
                503,
                "overloaded_error",
                "service unavailable: busy",
            ),
            (
                ApiError::Internal("x".into()),
                500,
                "api_error",
                "internal error: x",
            ),
        ] {
            assert_eq!(to_error_body(&err), error_body(kind, message));
            assert_eq!(err.status().as_u16(), status);
        }
    }
}
