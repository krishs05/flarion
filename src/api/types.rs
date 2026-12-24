use serde::{Deserialize, Serialize};

/// A validated chat request with defaults applied. Clients send the looser
/// [`RawChatRequest`] form.
#[derive(Debug, Deserialize, Clone)]
#[serde(try_from = "RawChatRequest")]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub stream: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: u32,
    pub stop: Vec<String>,
    pub seed: Option<u32>,
    pub response_format: Option<ResponseFormat>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub stream_options: Option<StreamOptions>,
    pub tools: Vec<Tool>,
    pub tool_choice: Option<ToolChoice>,
    pub parallel_tool_calls: Option<bool>,
    /// Which of the values above the client left out.
    pub defaulted: Defaulted,
    /// Set when the request came in through `/v1/messages`.
    pub messages_api: Option<MessagesApi>,
}

/// What a `/v1/messages` request carries that only Anthropic understands.
#[derive(Debug, Clone, Default)]
pub struct MessagesApi {
    /// A line for Anthropic's accounting, taken out of the system prompt.
    pub billing_header: Option<String>,
}

/// Values that Flarion filled in because the client sent none. Some cloud
/// models refuse any value for these, so cloud backends leave them out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Defaulted {
    pub temperature: bool,
    pub top_p: bool,
    pub max_tokens: bool,
}

/// Writes what the client set and nothing else, so that a forwarded request
/// means the same at the other end.
impl Serialize for ChatCompletionRequest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("model", &self.model)?;
        map.serialize_entry("messages", &self.messages)?;
        map.serialize_entry("stream", &self.stream)?;
        if !self.defaulted.temperature {
            map.serialize_entry("temperature", &self.temperature)?;
        }
        if !self.defaulted.top_p {
            map.serialize_entry("top_p", &self.top_p)?;
        }
        if !self.defaulted.max_tokens {
            map.serialize_entry("max_tokens", &self.max_tokens)?;
        }
        if !self.stop.is_empty() {
            map.serialize_entry("stop", &self.stop)?;
        }
        if !self.tools.is_empty() {
            map.serialize_entry("tools", &self.tools)?;
        }
        macro_rules! if_set {
            ($($field:ident),*) => {$(
                if let Some(value) = &self.$field {
                    map.serialize_entry(stringify!($field), value)?;
                }
            )*};
        }
        if_set!(
            seed,
            response_format,
            top_k,
            min_p,
            repeat_penalty,
            frequency_penalty,
            presence_penalty,
            stream_options,
            tool_choice,
            parallel_tool_calls
        );
        map.end()
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

impl ChatCompletionRequest {
    /// Whether the client asked for a usage chunk at the end of the stream.
    pub fn wants_stream_usage(&self) -> bool {
        self.stream_options.and_then(|o| o.include_usage) == Some(true)
    }

    /// The tools the model may call: none when `tool_choice` is "none".
    pub fn offered_tools(&self) -> &[Tool] {
        match self.tool_choice {
            Some(ToolChoice::None) => &[],
            _ => &self.tools,
        }
    }

    /// Whether the model has to understand tools to answer: some are offered,
    /// or the conversation already contains calls.
    pub fn uses_tools(&self) -> bool {
        !self.offered_tools().is_empty()
            || self
                .messages
                .iter()
                .any(|m| m.role == "tool" || !m.tool_calls.is_empty())
    }
}

impl Default for ChatCompletionRequest {
    fn default() -> Self {
        Self {
            model: String::new(),
            messages: Vec::new(),
            stream: false,
            temperature: 0.7,
            top_p: 0.9,
            max_tokens: 2048,
            stop: Vec::new(),
            seed: None,
            response_format: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            stream_options: None,
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: None,
            defaulted: Defaulted::default(),
            messages_api: None,
        }
    }
}

/// The request as OpenAI clients send it: every optional field may be absent
/// or `null`. Fields that would change the output but have no support here are
/// listed so they can be refused; unknown fields are ignored.
#[derive(Deserialize)]
struct RawChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: Option<bool>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    stop: Option<StopSequences>,
    seed: Option<i64>,
    response_format: Option<ResponseFormat>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    stream_options: Option<StreamOptions>,
    tools: Option<Vec<Tool>>,
    tool_choice: Option<ToolChoice>,
    parallel_tool_calls: Option<bool>,
    n: Option<u32>,
    logprobs: Option<bool>,
    top_logprobs: Option<u32>,
    logit_bias: Option<serde_json::Map<String, serde_json::Value>>,
    functions: Option<serde_json::Value>,
    function_call: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(untagged, expecting = "expected a string or a list of strings")]
enum StopSequences {
    One(String),
    Many(Vec<String>),
}

impl TryFrom<RawChatRequest> for ChatCompletionRequest {
    type Error = String;

    fn try_from(raw: RawChatRequest) -> Result<Self, String> {
        if let Some(n) = raw.n
            && n != 1
        {
            return Err(format!(
                "n: only 1 choice per request is supported, got {n}"
            ));
        }
        if raw.logprobs == Some(true) || raw.top_logprobs.is_some_and(|n| n > 0) {
            return Err("logprobs: log probabilities are not supported".into());
        }
        if raw.logit_bias.is_some_and(|m| !m.is_empty()) {
            return Err("logit_bias: not supported".into());
        }
        if raw.functions.is_some() || raw.function_call.is_some() {
            return Err("functions, function_call: deprecated, use tools and tool_choice".into());
        }
        for (name, value) in [
            ("frequency_penalty", raw.frequency_penalty),
            ("presence_penalty", raw.presence_penalty),
        ] {
            if value.is_some_and(|v| !(-2.0..=2.0).contains(&v)) {
                return Err(format!("{name}: must be between -2 and 2"));
            }
        }
        if let Some(ResponseFormat::JsonSchema { json_schema }) = &raw.response_format
            && !json_schema.schema.is_object()
        {
            return Err("response_format.json_schema.schema: must be a JSON Schema object".into());
        }

        let tools = raw.tools.unwrap_or_default();
        check_tool_choice(raw.tool_choice.as_ref(), &tools)?;

        let defaults = Self::default();
        let max_tokens = raw.max_completion_tokens.or(raw.max_tokens);
        let defaulted = Defaulted {
            temperature: raw.temperature.is_none(),
            top_p: raw.top_p.is_none(),
            max_tokens: max_tokens.is_none(),
        };
        let mut stop = match raw.stop {
            None => Vec::new(),
            Some(StopSequences::One(s)) => vec![s],
            Some(StopSequences::Many(list)) => list,
        };
        // Every text ends with "", so an empty sequence would stop at once.
        stop.retain(|s| !s.is_empty());

        Ok(Self {
            model: raw.model,
            messages: raw.messages,
            stream: raw.stream.unwrap_or(defaults.stream),
            temperature: raw.temperature.unwrap_or(defaults.temperature),
            top_p: raw.top_p.unwrap_or(defaults.top_p),
            max_tokens: max_tokens.unwrap_or(defaults.max_tokens),
            stop,
            // Samplers take 32 bits. Truncating keeps equal seeds equal.
            seed: raw.seed.map(|s| s as u32),
            response_format: raw.response_format,
            top_k: raw.top_k,
            min_p: raw.min_p,
            repeat_penalty: raw.repeat_penalty,
            frequency_penalty: raw.frequency_penalty,
            presence_penalty: raw.presence_penalty,
            stream_options: raw.stream_options,
            tools,
            tool_choice: raw.tool_choice,
            parallel_tool_calls: raw.parallel_tool_calls,
            defaulted,
            messages_api: None,
        })
    }
}

/// A forced tool call needs a tool to call.
pub(crate) fn check_tool_choice(choice: Option<&ToolChoice>, tools: &[Tool]) -> Result<(), String> {
    match choice {
        Some(ToolChoice::Required) if tools.is_empty() => {
            Err("tool_choice: 'required' needs at least one tool".into())
        }
        Some(ToolChoice::Function(name)) if !tools.iter().any(|t| t.function.name == *name) => {
            Err(format!("tool_choice: no tool is named '{name}'"))
        }
        _ => Ok(()),
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: JsonSchemaSpec },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JsonSchemaSpec {
    pub name: String,
    #[serde(default)]
    pub schema: serde_json::Value,
    #[serde(default)]
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "RawTool")]
pub struct Tool {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionDef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema of the arguments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

#[derive(Deserialize)]
struct RawTool {
    #[serde(rename = "type")]
    kind: String,
    function: Option<FunctionDef>,
}

impl TryFrom<RawTool> for Tool {
    type Error = String;

    fn try_from(raw: RawTool) -> Result<Self, String> {
        if raw.kind != "function" {
            return Err(format!(
                "tool type '{}' is not supported, only 'function' is",
                raw.kind
            ));
        }
        let function = raw.function.ok_or("missing field `function`")?;
        if function.name.is_empty() {
            return Err("function.name: must not be empty".into());
        }
        if function.parameters.as_ref().is_some_and(|p| !p.is_object()) {
            return Err("function.parameters: must be a JSON Schema object".into());
        }
        Ok(Self {
            kind: raw.kind,
            function,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawToolChoice", into = "RawToolChoice")]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    /// The model must call the tool with this name.
    Function(String),
}

#[derive(Serialize, Deserialize)]
#[serde(
    untagged,
    expecting = "expected 'none', 'auto', 'required' or a named function"
)]
enum RawToolChoice {
    Mode(String),
    Named {
        #[serde(rename = "type")]
        kind: String,
        function: NamedFunction,
    },
}

#[derive(Serialize, Deserialize)]
struct NamedFunction {
    name: String,
}

impl TryFrom<RawToolChoice> for ToolChoice {
    type Error = String;

    fn try_from(raw: RawToolChoice) -> Result<Self, String> {
        match raw {
            RawToolChoice::Mode(mode) => match mode.as_str() {
                "none" => Ok(Self::None),
                "auto" => Ok(Self::Auto),
                "required" => Ok(Self::Required),
                other => Err(format!(
                    "unknown mode '{other}', expected 'none', 'auto' or 'required'"
                )),
            },
            RawToolChoice::Named { kind, function } if kind == "function" => {
                Ok(Self::Function(function.name))
            }
            RawToolChoice::Named { kind, .. } => Err(format!("type '{kind}' is not supported")),
        }
    }
}

impl From<ToolChoice> for RawToolChoice {
    fn from(choice: ToolChoice) -> Self {
        let mode = match choice {
            ToolChoice::None => "none",
            ToolChoice::Auto => "auto",
            ToolChoice::Required => "required",
            ToolChoice::Function(name) => {
                return Self::Named {
                    kind: "function".into(),
                    function: NamedFunction { name },
                };
            }
        };
        Self::Mode(mode.into())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "function_kind")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// The arguments as JSON text, exactly as the model wrote them.
    pub arguments: String,
}

fn function_kind() -> String {
    "function".into()
}

/// One piece of a streamed tool call. The first piece carries the id and the
/// name; `arguments` pieces with the same `index` are concatenated.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionCallDelta>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FunctionCallDelta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

impl ToolCallDelta {
    /// The first piece of a call.
    pub fn start(index: u32, id: String, name: String, arguments: String) -> Self {
        Self {
            index,
            id: Some(id),
            kind: Some(function_kind()),
            function: Some(FunctionCallDelta {
                name: Some(name),
                arguments: Some(arguments),
            }),
        }
    }

    pub fn arguments(index: u32, arguments: String) -> Self {
        Self {
            index,
            function: Some(FunctionCallDelta {
                name: None,
                arguments: Some(arguments),
            }),
            ..Default::default()
        }
    }
}

#[derive(Debug, Deserialize, Clone, Default)]
#[serde(try_from = "RawChatMessage")]
pub struct ChatMessage {
    pub role: String,
    /// Empty when the message has no content.
    pub content: String,
    /// Who is speaking, among several participants with the same role.
    pub name: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    /// For role `tool`: the call this message answers.
    pub tool_call_id: Option<String>,
}

impl Serialize for ChatMessage {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("role", &self.role)?;
        // OpenAI sends null, not "", next to tool calls.
        if self.content.is_empty() && !self.tool_calls.is_empty() {
            map.serialize_entry("content", &())?;
        } else {
            map.serialize_entry("content", &self.content)?;
        }
        if let Some(name) = &self.name {
            map.serialize_entry("name", name)?;
        }
        if !self.tool_calls.is_empty() {
            map.serialize_entry("tool_calls", &self.tool_calls)?;
        }
        if let Some(id) = &self.tool_call_id {
            map.serialize_entry("tool_call_id", id)?;
        }
        map.end()
    }
}

#[derive(Deserialize)]
struct RawChatMessage {
    role: String,
    content: Option<MessageContent>,
    name: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
    tool_call_id: Option<String>,
    function_call: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(untagged, expecting = "expected a string or a list of content parts")]
enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Deserialize)]
struct ContentPart {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
}

impl MessageContent {
    fn into_text(self) -> Result<String, String> {
        let parts = match self {
            MessageContent::Text(text) => return Ok(text),
            MessageContent::Parts(parts) => parts,
        };
        let mut out = String::new();
        for (i, part) in parts.into_iter().enumerate() {
            match (part.kind.as_str(), part.text) {
                ("text", Some(text)) => out.push_str(&text),
                ("text", None) => return Err(format!("content[{i}]: missing text")),
                (other, _) => {
                    return Err(format!(
                        "content[{i}]: type '{other}' is not supported, only text parts are accepted"
                    ));
                }
            }
        }
        Ok(out)
    }
}

impl TryFrom<RawChatMessage> for ChatMessage {
    type Error = String;

    fn try_from(raw: RawChatMessage) -> Result<Self, String> {
        let content = match raw.content {
            Some(content) => content.into_text()?,
            // Assistant turns that only call tools have no content.
            None if raw.role == "assistant" => String::new(),
            None => return Err(format!("content: required for role '{}'", raw.role)),
        };
        if raw.function_call.is_some() {
            return Err("function_call: deprecated, use tool_calls".into());
        }
        let tool_calls = raw.tool_calls.unwrap_or_default();
        if !tool_calls.is_empty() && raw.role != "assistant" {
            return Err(format!("tool_calls: not allowed for role '{}'", raw.role));
        }
        if raw.role == "tool" && raw.tool_call_id.is_none() {
            return Err("tool_call_id: required for role 'tool'".into());
        }
        Ok(Self {
            role: raw.role,
            content,
            name: raw.name,
            tool_calls,
            tool_call_id: raw.tool_call_id,
        })
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

impl Usage {
    pub fn new(prompt_tokens: u32, completion_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatCompletionChunkChoice>,
    /// Backends attach token counts to the finish chunk or to a later chunk
    /// without choices. The HTTP layer decides whether the client sees them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionChunkChoice {
    pub index: u32,
    pub delta: ChatDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelObject>,
}

#[derive(Debug, Serialize)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub owned_by: String,
    /// Whether this backend currently has weights resident (lazy models are false until loaded).
    pub loaded: bool,
}

// /health intentionally emits an ad-hoc JSON literal (see `src/api/health.rs`);
// the previous typed responses leaked version + per-model load state to
// unauthenticated callers.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deserialize_minimal_request() {
        let json = r#"{"model": "test-model", "messages": [{"role": "user", "content": "hello"}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "test-model");
        assert_eq!(req.messages.len(), 1);
        assert!(!req.stream);
        assert_eq!(req.temperature, 0.7);
        assert_eq!(req.top_p, 0.9);
        assert_eq!(req.max_tokens, 2048);
        assert!(req.stop.is_empty());
        assert!(req.seed.is_none());
        assert!(req.response_format.is_none());
        assert!(req.top_k.is_none());
        assert!(req.min_p.is_none());
        assert!(req.repeat_penalty.is_none());
    }

    #[test]
    fn test_deserialize_full_request() {
        let json = r#"{"model":"qwen3-8b","messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Hi"}],"stream":true,"temperature":0.5,"top_p":0.95,"max_tokens":1024,"stop":["\n\n"],"seed":42}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(req.stream);
        assert_eq!(req.temperature, 0.5);
        assert_eq!(req.max_tokens, 1024);
        assert_eq!(req.seed, Some(42));
        assert_eq!(req.stop, vec!["\n\n"]);
    }

    #[test]
    fn test_serialize_response() {
        let resp = ChatCompletionResponse {
            id: "chatcmpl-123".to_string(),
            object: "chat.completion".to_string(),
            created: 1700000000,
            model: "test".to_string(),
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: "Hello!".to_string(),
                    ..Default::default()
                },
                finish_reason: "stop".to_string(),
            }],
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            },
        };
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["object"], "chat.completion");
        assert_eq!(json["choices"][0]["finish_reason"], "stop");
        assert_eq!(json["usage"]["total_tokens"], 15);
    }

    #[test]
    fn test_serialize_chunk_skips_none_fields() {
        let chunk = ChatCompletionChunk {
            id: "chatcmpl-123".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1700000000,
            model: "test".to_string(),
            choices: vec![ChatCompletionChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: None,
                    content: Some("Hi".to_string()),
                    ..Default::default()
                },
                finish_reason: None,
            }],
            usage: None,
        };
        let json = serde_json::to_string(&chunk).unwrap();
        assert!(!json.contains("\"role\""));
        assert!(json.contains("\"content\":\"Hi\""));
    }

    #[test]
    fn test_serialize_models_response() {
        let resp = ModelsResponse {
            object: "list".to_string(),
            data: vec![ModelObject {
                id: "qwen3-8b".to_string(),
                object: "model".to_string(),
                created: 1700000000,
                owned_by: "local".to_string(),
                loaded: true,
            }],
        };
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["object"], "list");
        assert_eq!(json["data"][0]["owned_by"], "local");
    }

    #[test]
    fn test_response_format_text_roundtrip() {
        let json = r#"{"type":"text"}"#;
        let fmt: ResponseFormat = serde_json::from_str(json).unwrap();
        assert!(matches!(fmt, ResponseFormat::Text));
        let val = serde_json::to_value(&fmt).unwrap();
        assert_eq!(val, serde_json::json!({"type": "text"}));
    }

    #[test]
    fn test_response_format_json_object_roundtrip() {
        let json = r#"{"type":"json_object"}"#;
        let fmt: ResponseFormat = serde_json::from_str(json).unwrap();
        assert!(matches!(fmt, ResponseFormat::JsonObject));
        let val = serde_json::to_value(&fmt).unwrap();
        assert_eq!(val, serde_json::json!({"type": "json_object"}));
    }

    #[test]
    fn test_response_format_json_schema_roundtrip() {
        let json = r#"{"type":"json_schema","json_schema":{"name":"person","schema":{"type":"object","properties":{"name":{"type":"string"}}},"strict":true}}"#;
        let fmt: ResponseFormat = serde_json::from_str(json).unwrap();
        match &fmt {
            ResponseFormat::JsonSchema { json_schema } => {
                assert_eq!(json_schema.name, "person");
                assert_eq!(json_schema.schema["type"], "object");
                assert_eq!(json_schema.strict, Some(true));
            }
            _ => panic!("expected JsonSchema variant"),
        }
        let val = serde_json::to_value(&fmt).unwrap();
        assert_eq!(val["type"], "json_schema");
        assert_eq!(val["json_schema"]["name"], "person");
        assert_eq!(val["json_schema"]["strict"], true);
    }

    #[test]
    fn test_response_format_json_schema_defaults() {
        let json = r#"{"type":"json_schema","json_schema":{"name":"empty"}}"#;
        let fmt: ResponseFormat = serde_json::from_str(json).unwrap();
        match fmt {
            ResponseFormat::JsonSchema { json_schema } => {
                assert_eq!(json_schema.name, "empty");
                assert_eq!(json_schema.schema, serde_json::Value::Null);
                assert!(json_schema.strict.is_none());
            }
            _ => panic!("expected JsonSchema variant"),
        }
    }

    #[test]
    fn test_deserialize_sampling_and_response_format_fields() {
        let json = r#"{
            "model": "qwen3-8b",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"},
            "top_k": 40,
            "min_p": 0.05,
            "repeat_penalty": 1.1
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(matches!(
            req.response_format,
            Some(ResponseFormat::JsonObject)
        ));
        assert_eq!(req.top_k, Some(40));
        assert_eq!(req.min_p, Some(0.05));
        assert_eq!(req.repeat_penalty, Some(1.1));
    }
}
