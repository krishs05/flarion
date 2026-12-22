use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub stop: Vec<String>,
    pub seed: Option<u32>,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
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

fn default_temperature() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.9
}
fn default_max_tokens() -> u32 {
    2048
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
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

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatCompletionChunkChoice>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionChunkChoice {
    pub index: u32,
    pub delta: ChatDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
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
                },
                finish_reason: None,
            }],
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
        assert!(matches!(req.response_format, Some(ResponseFormat::JsonObject)));
        assert_eq!(req.top_k, Some(40));
        assert_eq!(req.min_p, Some(0.05));
        assert_eq!(req.repeat_penalty, Some(1.1));
    }
}
