//! Tool calling for local models.
//!
//! The chat template tells the model how to write a call; this module turns
//! what comes back into OpenAI `tool_calls`. Two notations are understood:
//! Hermes/Qwen `<tool_call>{...}</tool_call>` anywhere in the reply, and the
//! bare JSON object of Llama 3.x at its start. A forced call (`tool_choice`
//! "required" or a named function) is constrained to the bare form by grammar.
//!
//! Anything that turns out not to be a call is passed on as plain text.

use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::api::types::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatDelta, FunctionCall,
    JsonSchemaSpec, ResponseFormat, Tool, ToolCall, ToolCallDelta, ToolChoice,
};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
/// Llama 3.x may announce a bare call with this token.
const PYTHON_TAG: &str = "<|python_tag|>";
/// A buffer below this size is parsed again on every new piece of text, a
/// larger one only when a brace closes, which keeps long arguments cheap.
const EAGER_PARSE_BYTES: usize = 4096;

/// Prepare `request` for the engine: offer only the tools the model may call
/// and force a call where one is required. Returns the parser for the reply,
/// or `None` when it cannot contain calls.
pub(super) fn prepare(request: &mut ChatCompletionRequest) -> Option<ToolParser> {
    if request.offered_tools().is_empty() {
        // The template would show them to the model otherwise.
        request.tools.clear();
        return None;
    }
    if let Some(format) = constraint(request) {
        request.response_format = Some(format);
    }
    Some(ToolParser::new(
        &request.tools,
        request.parallel_tool_calls != Some(false),
    ))
}

/// The output format that tool use imposes on the reply, if any.
pub(super) fn constraint(request: &ChatCompletionRequest) -> Option<ResponseFormat> {
    let tools = request.offered_tools();
    if tools.is_empty() {
        return None;
    }
    let mut defs = serde_json::Map::new();
    let mut choices = Vec::new();
    let wanted: Vec<&Tool> = match &request.tool_choice {
        Some(ToolChoice::Function(name)) => {
            tools.iter().filter(|t| t.function.name == *name).collect()
        }
        _ => tools.iter().collect(),
    };
    for (i, tool) in wanted.into_iter().enumerate() {
        let key = format!("tool{i}");
        choices.push(json!({
            "type": "object",
            "properties": {
                "name": {"const": tool.function.name},
                "arguments": {"$ref": format!("#/$defs/{key}")},
            },
            "required": ["name", "arguments"],
            "additionalProperties": false,
        }));
        defs.insert(key.clone(), hoist(arguments_schema(tool), &key));
    }

    let forced = matches!(
        request.tool_choice,
        Some(ToolChoice::Required | ToolChoice::Function(_))
    );
    if !forced {
        // A JSON-only reply must still leave room for a call.
        let reply = match &request.response_format {
            None | Some(ResponseFormat::Text) => return None,
            Some(ResponseFormat::JsonObject) => json!({"type": "object"}),
            Some(ResponseFormat::JsonSchema { json_schema }) => json_schema.schema.clone(),
        };
        defs.insert("reply".into(), hoist(reply, "reply"));
        choices.push(json!({"$ref": "#/$defs/reply"}));
    }
    Some(ResponseFormat::JsonSchema {
        json_schema: JsonSchemaSpec {
            name: "tool_call".into(),
            schema: json!({"anyOf": choices, "$defs": defs}),
            strict: None,
        },
    })
}

fn arguments_schema(tool: &Tool) -> Value {
    let mut schema = tool
        .function
        .parameters
        .clone()
        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
    // Without a type the grammar would accept any JSON value.
    if let Some(map) = schema.as_object_mut()
        && !["type", "$ref", "anyOf", "oneOf", "allOf"]
            .iter()
            .any(|k| map.contains_key(*k))
    {
        map.insert("type".into(), "object".into());
    }
    schema
}

/// Point the local references of a schema at its new place, `#/$defs/{key}`.
fn hoist(mut schema: Value, key: &str) -> Value {
    fn walk(v: &mut Value, key: &str) {
        match v {
            Value::Object(map) => {
                for (k, v) in map.iter_mut() {
                    match v {
                        Value::String(s) if k == "$ref" && s.starts_with('#') => {
                            *s = format!("#/$defs/{key}{}", &s[1..]);
                        }
                        _ => walk(v, key),
                    }
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|v| walk(v, key)),
            _ => {}
        }
    }
    walk(&mut schema, key);
    schema
}

#[derive(Debug, PartialEq)]
pub(super) enum Piece {
    Text(String),
    Call(FunctionCall),
}

enum State {
    /// Nothing but whitespace or bare calls so far: a bare call may follow.
    Start,
    Text,
    /// The buffer begins with `<tool_call>`.
    Tagged,
}

/// Splits generated text into plain text and tool calls. Text is held back
/// only while it could still become a call.
pub(super) struct ToolParser {
    names: Vec<String>,
    parallel: bool,
    state: State,
    buf: String,
    /// Drop the whitespace that separates calls.
    after_call: bool,
    calls: u32,
}

impl ToolParser {
    fn new(tools: &[Tool], parallel: bool) -> Self {
        Self {
            names: tools.iter().map(|t| t.function.name.clone()).collect(),
            parallel,
            state: State::Start,
            buf: String::new(),
            after_call: false,
            calls: 0,
        }
    }

    fn push(&mut self, text: &str) -> Vec<Piece> {
        self.buf.push_str(text);
        let parse = self.buf.len() < EAGER_PARSE_BYTES || text.contains(['}', '>']);
        self.advance(parse, false)
    }

    /// The reply is over: whatever is still held back is decided now.
    fn finish(&mut self) -> Vec<Piece> {
        self.advance(true, true)
    }

    fn advance(&mut self, parse: bool, end: bool) -> Vec<Piece> {
        let mut out = Vec::new();
        loop {
            if self.after_call {
                let rest = self.buf.trim_start().len();
                self.buf.drain(..self.buf.len() - rest);
                if self.buf.is_empty() {
                    return out;
                }
                self.after_call = false;
            }
            let wait = match self.state {
                State::Start => self.at_start(&mut out, parse, end),
                State::Text => self.in_text(&mut out, end),
                State::Tagged => self.in_tag(&mut out, parse, end),
            };
            if wait {
                return out;
            }
        }
    }

    // Each step returns true when it needs more text to go on.

    fn at_start(&mut self, out: &mut Vec<Piece>, parse: bool, end: bool) -> bool {
        let mut body = self.buf.trim_start();
        if let Some(rest) = body.strip_prefix(PYTHON_TAG) {
            body = rest.trim_start();
        } else if !end && PYTHON_TAG.starts_with(body) {
            return true;
        }
        // Llama separates several calls with semicolons.
        if self.calls > 0 {
            body = body.strip_prefix(';').unwrap_or(body).trim_start();
        }
        if !end && body.is_empty() {
            return true;
        }
        if self.may_be_bare_call(body) {
            if !parse {
                return true;
            }
            match read_call(body) {
                Read::Call(call, len) if self.names.contains(&call.name) => {
                    let used = self.buf.len() - body.len() + len;
                    self.buf.drain(..used);
                    self.found(call, out);
                    return false;
                }
                Read::Incomplete if !end => return true,
                _ => {}
            }
        }
        self.state = State::Text;
        false
    }

    fn in_text(&mut self, out: &mut Vec<Piece>, end: bool) -> bool {
        if let Some(at) = self.buf.find(OPEN) {
            push_text(out, self.buf.drain(..at).as_str());
            self.state = State::Tagged;
            return false;
        }
        // Keep a tail that may be the beginning of a tag.
        let held = if end {
            0
        } else {
            (1..OPEN.len())
                .rev()
                .find(|n| self.buf.ends_with(&OPEN[..*n]))
                .unwrap_or(0)
        };
        let ready = self.buf.len() - held;
        push_text(out, self.buf.drain(..ready).as_str());
        true
    }

    fn in_tag(&mut self, out: &mut Vec<Piece>, parse: bool, end: bool) -> bool {
        let body = self.buf[OPEN.len()..].trim_start();
        if body.is_empty() && !end {
            return true;
        }
        if body.starts_with('{') && !parse {
            return true;
        }
        match read_call(body) {
            Read::Call(call, len) => {
                let mut rest = body[len..].trim_start();
                match rest.strip_prefix(CLOSE) {
                    Some(after) => rest = after,
                    None if !end && CLOSE.starts_with(rest) => return true,
                    // Some models forget the closing tag.
                    None => {}
                }
                let used = self.buf.len() - rest.len();
                self.buf.drain(..used);
                self.state = State::Text;
                self.found(call, out);
            }
            Read::Incomplete if !end => return true,
            _ => {
                // Not a call after all. Release the tag, then look at the rest.
                self.buf.drain(..OPEN.len());
                push_text(out, OPEN);
                self.state = State::Text;
            }
        }
        false
    }

    fn found(&mut self, call: FunctionCall, out: &mut Vec<Piece>) {
        self.after_call = true;
        self.calls += 1;
        if self.calls == 1 || self.parallel {
            out.push(Piece::Call(call));
        }
    }

    /// Whether `body` can still turn out to be a call to a known tool. A JSON
    /// reply that is not one should not be held back until it is complete.
    fn may_be_bare_call(&self, body: &str) -> bool {
        let Some(body) = body.strip_prefix('{') else {
            return false;
        };
        let body = body.trim_start();
        let known_key = ["name", "type", "function", "parameters", "arguments"]
            .iter()
            .any(|key| {
                let key = format!("\"{key}\"");
                key.starts_with(body) || body.starts_with(&key)
            });
        let name = body
            .strip_prefix("\"name\"")
            .and_then(|b| b.trim_start().strip_prefix(':'))
            .and_then(|b| b.trim_start().strip_prefix('"'));
        let known_name = match name.map(|n| n.split_once('"').ok_or(n)) {
            None => true,
            Some(Ok((name, _))) => self.names.iter().any(|n| n == name),
            Some(Err(partial)) => self.names.iter().any(|n| n.starts_with(partial)),
        };
        known_key && known_name
    }
}

fn push_text(out: &mut Vec<Piece>, text: &str) {
    if text.is_empty() {
        return;
    }
    match out.last_mut() {
        Some(Piece::Text(last)) => last.push_str(text),
        _ => out.push(Piece::Text(text.into())),
    }
}

enum Read {
    /// A call and the length of its JSON.
    Call(FunctionCall, usize),
    Incomplete,
    NotACall,
}

/// Read one call from the start of `text`.
fn read_call(text: &str) -> Read {
    if !text.starts_with('{') {
        return if text.is_empty() {
            Read::Incomplete
        } else {
            Read::NotACall
        };
    }
    let mut values = serde_json::Deserializer::from_str(text).into_iter::<WrittenCall>();
    match values.next() {
        Some(Ok(written)) => match written.into_call() {
            Some(call) => Read::Call(call, values.byte_offset()),
            None => Read::NotACall,
        },
        Some(Err(e)) if e.is_eof() => Read::Incomplete,
        // serde calls a number cut off at one of these invalid, not incomplete.
        Some(Err(_)) if text.ends_with(['-', '+', '.', 'e', 'E']) => Read::Incomplete,
        _ => Read::NotACall,
    }
}

/// The ways models write a call: `{"name", "arguments"}`, Llama's
/// `{"name", "parameters"}` and `{"type": "function", "function": ...}`, where
/// the function is a name or another such object.
#[derive(Deserialize)]
struct WrittenCall {
    name: Option<String>,
    function: Option<Box<RawValue>>,
    #[serde(alias = "parameters")]
    arguments: Option<Box<RawValue>>,
}

impl WrittenCall {
    fn into_call(self) -> Option<FunctionCall> {
        let name = match (self.name, self.function) {
            (Some(name), _) => name,
            (None, Some(function)) => match serde_json::from_str(function.get()) {
                Ok(name) => name,
                Err(_) => {
                    let inner: WrittenCall = serde_json::from_str(function.get()).ok()?;
                    // One level only.
                    inner.name.as_ref()?;
                    return inner.into_call();
                }
            },
            (None, None) => return None,
        };
        let arguments = match self.arguments {
            None => "{}".into(),
            Some(raw) => match raw.get() {
                "null" => "{}".into(),
                object if object.starts_with('{') => object.into(),
                // Some models quote the arguments, as OpenAI's own API does.
                other => serde_json::from_str::<String>(other).ok().filter(|s| {
                    serde_json::from_str::<serde_json::Map<String, Value>>(s).is_ok()
                })?,
            },
        };
        Some(FunctionCall { name, arguments })
    }
}

fn call_id() -> String {
    format!("call_{}", uuid::Uuid::new_v4().simple())
}

/// Move the calls in a complete reply from its text to `tool_calls`.
pub(super) fn parse_response(
    mut parser: ToolParser,
    mut response: ChatCompletionResponse,
) -> ChatCompletionResponse {
    let Some(choice) = response.choices.first_mut() else {
        return response;
    };
    let mut pieces = parser.push(&choice.message.content);
    pieces.extend(parser.finish());
    let mut text = String::new();
    for piece in pieces {
        match piece {
            Piece::Text(t) => text.push_str(&t),
            Piece::Call(function) => choice.message.tool_calls.push(ToolCall {
                id: call_id(),
                kind: "function".into(),
                function,
            }),
        }
    }
    if !choice.message.tool_calls.is_empty() {
        text.truncate(text.trim_end().len());
        mark_finished(&mut choice.finish_reason);
    }
    choice.message.content = text;
    response
}

/// A reply that ran into the token limit stays "length".
fn mark_finished(reason: &mut String) {
    if reason == "stop" {
        *reason = "tool_calls".into();
    }
}

/// Forward a stream from the worker to the client, turning calls into
/// `tool_calls` deltas on the way. Dropping `rx` cancels the generation, so
/// return as soon as the client is gone, even while text is held back.
pub(super) async fn forward_stream(
    mut parser: ToolParser,
    mut rx: mpsc::Receiver<ChatCompletionChunk>,
    tx: mpsc::Sender<ChatCompletionChunk>,
) {
    loop {
        let chunk = tokio::select! {
            _ = tx.closed() => return,
            chunk = rx.recv() => chunk,
        };
        let Some(chunk) = chunk else { return };
        for chunk in parser.split_chunk(chunk) {
            if tx.send(chunk).await.is_err() {
                return;
            }
        }
    }
}

impl ToolParser {
    fn split_chunk(&mut self, mut chunk: ChatCompletionChunk) -> Vec<ChatCompletionChunk> {
        let Some(choice) = chunk.choices.first_mut() else {
            return vec![chunk];
        };
        let first_call = self.calls;
        let mut pieces = match choice.delta.content.take() {
            Some(text) => self.push(&text),
            // The role chunk.
            None if choice.finish_reason.is_none() => return vec![chunk],
            None => Vec::new(),
        };
        if let Some(reason) = &mut choice.finish_reason {
            pieces.extend(self.finish());
            if self.calls > 0 {
                mark_finished(reason);
            }
        }

        let mut out = Vec::with_capacity(pieces.len() + 1);
        let mut index = first_call;
        for piece in pieces {
            let delta = match piece {
                Piece::Text(text) => ChatDelta {
                    content: Some(text),
                    ..Default::default()
                },
                Piece::Call(call) => {
                    let delta = ToolCallDelta::start(index, call_id(), call.name, call.arguments);
                    index += 1;
                    ChatDelta {
                        tool_calls: Some(vec![delta]),
                        ..Default::default()
                    }
                }
            };
            let mut part = chunk.clone();
            part.usage = None;
            part.choices[0].delta = delta;
            part.choices[0].finish_reason = None;
            out.push(part);
        }
        if chunk.choices[0].finish_reason.is_some() {
            out.push(chunk);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::{ChatCompletionChoice, ChatCompletionChunkChoice, ChatMessage, Usage};

    fn request(extra: Value) -> ChatCompletionRequest {
        let mut body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "weather", "parameters": {
                    "type": "object",
                    "properties": {"city": {"$ref": "#/$defs/city"}},
                    "required": ["city"],
                    "$defs": {"city": {"enum": ["Paris", "Rome"]}},
                }}},
                {"type": "function", "function": {"name": "now"}},
            ],
        });
        let map = body.as_object_mut().unwrap();
        map.extend(extra.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    }

    fn parser() -> ToolParser {
        prepare(&mut request(json!({}))).unwrap()
    }

    /// Feed `parts` and join neighbouring text pieces.
    fn run(parser: &mut ToolParser, parts: &[&str]) -> Vec<Piece> {
        let mut pieces: Vec<Piece> = parts.iter().flat_map(|p| parser.push(p)).collect();
        pieces.extend(parser.finish());
        let mut joined = Vec::new();
        for piece in pieces {
            match piece {
                Piece::Text(t) => push_text(&mut joined, &t),
                call => joined.push(call),
            }
        }
        joined
    }

    fn text(t: &str) -> Piece {
        Piece::Text(t.into())
    }

    fn call(name: &str, arguments: &str) -> Piece {
        Piece::Call(FunctionCall {
            name: name.into(),
            arguments: arguments.into(),
        })
    }

    /// The result must not depend on where the text is split.
    fn check(input: &str, expected: &[Piece]) {
        assert_eq!(run(&mut parser(), &[input]), expected, "{input}");
        let chars: Vec<&str> = input.split_inclusive(|_| true).collect();
        assert_eq!(run(&mut parser(), &chars), expected, "by char: {input}");
        for (at, _) in input.char_indices() {
            let (a, b) = input.split_at(at);
            assert_eq!(run(&mut parser(), &[a, b]), expected, "at {at}: {input}");
        }
    }

    #[test]
    fn tagged_calls() {
        let paris = r#"{"city": "Paris"}"#;
        let one =
            format!("<tool_call>\n{{\"name\": \"weather\", \"arguments\": {paris}}}\n</tool_call>");
        check(&one, &[call("weather", paris)]);
        check(
            &format!("<think>é</think>\n\n{one}\n{one}\n"),
            &[
                text("<think>é</think>\n\n"),
                call("weather", paris),
                call("weather", paris),
            ],
        );
        check(
            &format!("{one} done"),
            &[call("weather", paris), text("done")],
        );
        // No closing tag, tags inside a string, no arguments, unknown name.
        check(
            r#"<tool_call>{"name":"weather","arguments":{"city":"</tool_call>}"}}"#,
            &[call("weather", r#"{"city":"</tool_call>}"}"#)],
        );
        check(
            r#"<tool_call>{"name":"other"}</tool_call>"#,
            &[call("other", "{}")],
        );
    }

    #[test]
    fn bare_calls() {
        check(
            r#"{"name": "weather", "parameters": {"city": "Rome"}}"#,
            &[call("weather", r#"{"city": "Rome"}"#)],
        );
        check(
            "\n<|python_tag|>{\"name\":\"now\",\"parameters\":{}}; {\"name\":\"now\",\"parameters\":null}\n",
            &[call("now", "{}"), call("now", "{}")],
        );
        for form in [
            r#"{"type":"function","function":{"name":"weather","parameters":{"a":1.0}}}"#,
            r#"{"type":"function","function":"weather","parameters":{"a":1.0}}"#,
            r#"{"name":"weather","arguments":"{\"a\":1.0}"}"#,
        ] {
            check(form, &[call("weather", r#"{"a":1.0}"#)]);
        }
        let numbers = r#"{"a":[-1.5e-7,true,null,"\ud83d\ude80 \\"]}"#;
        check(
            &format!(r#"{{"name":"weather","parameters":{numbers}}}"#),
            &[call("weather", numbers)],
        );
    }

    #[test]
    fn everything_else_stays_text() {
        for plain in [
            "",
            "  hello <b> <tool",
            "a <tool_calls> b",
            "<tool_call>",
            "<tool_call>not json</tool_call> after",
            "<tool_call>{\"name\": \"weather\", \"arguments\": {\"city\": </tool_call>",
            "<tool_call>{\"name\": \"weather\", \"argum",
            r#"<tool_call>{"name":"weather","arguments":[1]}</tool_call>"#,
            r#"<tool_call>{"arguments":{}}</tool_call>"#,
            // A JSON answer that only looks like a call.
            r#"{"name": "Ada", "parameters": {}}"#,
            r#"{"name": "weather", "parameters": {"#,
            r#"{"answer": 42}"#,
            r#"Use {"name": "weather", "parameters": {}}"#,
            "{",
        ] {
            let expected: Vec<Piece> = Some(plain)
                .filter(|p| !p.is_empty())
                .map(text)
                .into_iter()
                .collect();
            check(plain, &expected);
        }
    }

    #[test]
    fn text_is_released_as_soon_as_it_cannot_be_a_call() {
        let mut p = parser();
        assert_eq!(p.push("Hello"), [text("Hello")]);
        assert_eq!(p.push(" a < b <tool"), [text(" a < b ")]);
        assert_eq!(p.push("box"), [text("<toolbox")]);
        // JSON replies are not held back until they are complete.
        assert_eq!(parser().push(r#"{"ans"#), [text(r#"{"ans"#)]);
        assert_eq!(parser().push(r#"{"name": "A"#), [text(r#"{"name": "A"#)]);
        assert_eq!(parser().push(r#"{"name": "we"#), []);
        assert_eq!(parser().push("<tool_call>oops"), [text("<tool_call>oops")]);
    }

    #[test]
    fn long_arguments_are_parsed_across_many_chunks() {
        let body = "x{y}".repeat(20_000);
        let input = format!(
            r#"<tool_call>{{"name":"weather","arguments":{{"city":"{body}"}}}}</tool_call>"#
        );
        let parts: Vec<&str> = input
            .as_bytes()
            .chunks(1000)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect();
        let expected = format!(r#"{{"city":"{body}"}}"#);
        assert_eq!(run(&mut parser(), &parts), [call("weather", &expected)]);
    }

    #[test]
    fn parallel_calls_can_be_turned_off() {
        let one = r#"<tool_call>{"name":"now"}</tool_call>"#;
        let two = format!("{one}\n{one}");
        let mut p = prepare(&mut request(json!({"parallel_tool_calls": false}))).unwrap();
        assert_eq!(run(&mut p, &[&two]), [call("now", "{}")]);
        assert_eq!(run(&mut parser(), &[&two]).len(), 2);
    }

    #[test]
    fn tool_choice_decides_what_the_model_sees() {
        let mut none = request(json!({"tool_choice": "none"}));
        assert!(prepare(&mut none).is_none());
        assert!(none.tools.is_empty());

        let mut auto = request(json!({"tool_choice": "auto"}));
        assert!(prepare(&mut auto).is_some());
        assert_eq!(auto.tools.len(), 2);
        assert!(auto.response_format.is_none());

        let mut required = request(json!({"tool_choice": "required"}));
        prepare(&mut required).unwrap();
        assert!(required.response_format.is_some());
    }

    fn grammar(extra: Value) -> Option<String> {
        super::super::inference::resolve_grammar_gbnf(constraint(&request(extra)).as_ref()).unwrap()
    }

    #[test]
    fn forced_calls_get_a_grammar() {
        let required = grammar(json!({"tool_choice": "required"})).unwrap();
        for word in ["weather", "now", "Paris", "Rome"] {
            assert!(required.contains(word), "{word} missing in {required}");
        }
        let named = json!({"type": "function", "function": {"name": "now"}});
        let named = grammar(json!({"tool_choice": named})).unwrap();
        assert!(
            named.contains("now") && !named.contains("weather"),
            "{named}"
        );

        // A JSON reply format leaves room for calls.
        assert!(grammar(json!({})).is_none());
        let format = json!({"type": "json_schema", "json_schema": {"name": "r", "schema": {
            "$ref": "#/definitions/r",
            "definitions": {"r": {"type": "object", "properties": {"mood": {"type": "string"}}}},
        }}});
        let mixed = grammar(json!({"response_format": format})).unwrap();
        assert!(
            mixed.contains("weather") && mixed.contains("mood"),
            "{mixed}"
        );
    }

    #[test]
    fn complete_replies() {
        let reply = |content: &str, reason: &str| ChatCompletionResponse {
            id: "r".into(),
            object: "chat.completion".into(),
            created: 0,
            model: "m".into(),
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".into(),
                    content: content.into(),
                    ..Default::default()
                },
                finish_reason: reason.into(),
            }],
            usage: Usage::new(1, 1),
        };
        let tagged = r#"<tool_call>{"name":"now"}</tool_call>"#;

        let out = parse_response(parser(), reply(&format!("\n{tagged}"), "stop"));
        assert_eq!(out.choices[0].finish_reason, "tool_calls");
        let message = serde_json::to_value(&out.choices[0].message).unwrap();
        assert_eq!(message["content"], Value::Null);
        assert_eq!(message["tool_calls"][0]["type"], "function");
        assert_eq!(message["tool_calls"][0]["function"]["arguments"], "{}");
        assert!(
            message["tool_calls"][0]["id"]
                .as_str()
                .unwrap()
                .starts_with("call_")
        );

        let out = parse_response(parser(), reply(&format!("{tagged} and"), "length"));
        assert_eq!(out.choices[0].finish_reason, "length");
        assert_eq!(out.choices[0].message.content, "and");

        let out = parse_response(parser(), reply("hi ", "stop"));
        assert_eq!(out.choices[0].finish_reason, "stop");
        assert_eq!(out.choices[0].message.content, "hi ");
    }

    fn chunk(content: Option<&str>, finish: Option<&str>) -> ChatCompletionChunk {
        ChatCompletionChunk {
            id: "s".into(),
            object: "chat.completion.chunk".into(),
            created: 0,
            model: "m".into(),
            choices: vec![ChatCompletionChunkChoice {
                index: 0,
                delta: ChatDelta {
                    content: content.map(Into::into),
                    ..Default::default()
                },
                finish_reason: finish.map(Into::into),
            }],
            usage: finish.map(|_| Usage::new(3, 4)),
        }
    }

    #[tokio::test]
    async fn streams_carry_calls_as_deltas() {
        let (worker, rx) = mpsc::channel(32);
        let (tx, mut client) = mpsc::channel(32);
        for part in ["Hi <tool", "_call>{\"name\":\"now\"}</tool_", "call>\n"] {
            worker.send(chunk(Some(part), None)).await.unwrap();
        }
        let second = r#"<tool_call>{"name":"weather","arguments":{"city":"Rome"}}"#;
        worker.send(chunk(Some(second), None)).await.unwrap();
        worker.send(chunk(None, Some("stop"))).await.unwrap();
        drop(worker);
        forward_stream(parser(), rx, tx).await;

        let mut chunks = Vec::new();
        while let Some(c) = client.recv().await {
            chunks.push(c);
        }
        let deltas: Vec<Value> = chunks
            .iter()
            .map(|c| serde_json::to_value(&c.choices[0].delta).unwrap())
            .collect();
        assert_eq!(deltas.len(), 4, "{deltas:?}");
        assert_eq!(deltas[0], json!({"content": "Hi "}));
        for (i, name, args) in [(0, "now", "{}"), (1, "weather", r#"{"city":"Rome"}"#)] {
            let call = &deltas[i + 1]["tool_calls"][0];
            assert_eq!(call["index"], i);
            assert_eq!(call["function"], json!({"name": name, "arguments": args}));
        }
        assert_ne!(
            deltas[1]["tool_calls"][0]["id"],
            deltas[2]["tool_calls"][0]["id"]
        );
        let last = chunks.last().unwrap();
        assert_eq!(last.choices[0].finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(last.usage.as_ref().unwrap().total_tokens, 7);
        assert!(chunks[..3].iter().all(|c| c.usage.is_none()));
    }

    #[tokio::test]
    async fn a_client_that_leaves_cancels_while_text_is_held_back() {
        let (worker, rx) = mpsc::channel(4);
        let (tx, client) = mpsc::channel(4);
        worker
            .send(chunk(Some("<tool_call>{\"name\""), None))
            .await
            .unwrap();
        let forward = tokio::spawn(forward_stream(parser(), rx, tx));
        drop(client);
        // The worker watches for this to stop generating.
        worker.closed().await;
        forward.await.unwrap();
    }
}
