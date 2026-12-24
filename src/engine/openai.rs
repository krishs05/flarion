use std::time::Duration;

use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use serde::Serialize;
use serde_json::Value;

use crate::api::types::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatMessage,
    ResponseFormat, StreamOptions, Tool, ToolChoice,
};
use crate::config::ModelConfig;
use crate::engine::backend::{InferenceBackend, ModelInfo};
use crate::error::EngineError;

const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
const GROQ_DEFAULT_BASE_URL: &str = "https://api.groq.com/openai/v1";

#[derive(Serialize)]
struct OpenAIRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<&'a ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    tools: &'a [Tool],
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'a ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parallel_tool_calls: Option<bool>,
}

pub struct OpenAICompatibleBackend {
    id: String,
    upstream_model: String,
    provider_name: &'static str,
    base_url: String,
    api_key: String,
    client: reqwest::Client,
    /// The operator's limit, if the config has one.
    max_tokens_cap: Option<u32>,
    /// OpenAI's newer models refuse `max_tokens`; most compatible servers know
    /// only that name.
    renamed_max_tokens: bool,
}

fn uses_max_completion_tokens(provider: &str, base_url: &str) -> bool {
    provider == "openai"
        && url::Url::parse(base_url).is_ok_and(|u| u.host_str() == Some("api.openai.com"))
}

impl OpenAICompatibleBackend {
    /// `provider` must be one of "openai" or "groq".
    pub fn new(cfg: &ModelConfig, provider: &'static str) -> Result<Self, EngineError> {
        let api_key = cfg.api_key.clone().ok_or_else(|| {
            EngineError::ModelLoadFailed(format!(
                "model '{}': api_key required for {} backend",
                cfg.id, provider
            ))
        })?;

        let upstream_model = cfg.upstream_model.clone().unwrap_or_else(|| cfg.id.clone());

        let base_url = cfg.base_url.clone().unwrap_or_else(|| match provider {
            "openai" => OPENAI_DEFAULT_BASE_URL.to_string(),
            "groq" => GROQ_DEFAULT_BASE_URL.to_string(),
            other => panic!("OpenAICompatibleBackend constructed with unknown provider: {other}"),
        });

        let timeout = Duration::from_secs(cfg.timeout_secs.unwrap_or(300));
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .tcp_nodelay(true)
            .pool_max_idle_per_host(16)
            .build()
            .map_err(|e| {
                EngineError::ModelLoadFailed(format!("reqwest client build failed: {e}"))
            })?;

        Ok(Self {
            id: cfg.id.clone(),
            upstream_model,
            provider_name: provider,
            renamed_max_tokens: uses_max_completion_tokens(provider, &base_url),
            base_url,
            api_key,
            client,
            max_tokens_cap: cfg.max_tokens_cap,
        })
    }

    fn endpoint(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }

    fn build_body<'a>(
        &'a self,
        request: &'a ChatCompletionRequest,
        stream: bool,
    ) -> OpenAIRequest<'a> {
        let has_tools = !request.tools.is_empty();
        let defaulted = request.defaulted;
        // Without a client limit the provider's own applies, unless the
        // operator set one to bound the cost.
        let limit = if defaulted.max_tokens {
            self.max_tokens_cap
        } else {
            Some(request.max_tokens)
        };
        OpenAIRequest {
            model: &self.upstream_model,
            messages: &request.messages,
            temperature: (!defaulted.temperature).then_some(request.temperature),
            top_p: (!defaulted.top_p).then_some(request.top_p),
            max_tokens: limit.filter(|_| !self.renamed_max_tokens),
            max_completion_tokens: limit.filter(|_| self.renamed_max_tokens),
            stream,
            stop: if request.stop.is_empty() {
                None
            } else {
                Some(&request.stop)
            },
            seed: request.seed,
            response_format: request.response_format.as_ref(),
            frequency_penalty: request.frequency_penalty,
            presence_penalty: request.presence_penalty,
            // Always ask: metrics need the counts even if the client does not.
            stream_options: stream.then_some(StreamOptions {
                include_usage: Some(true),
            }),
            tools: &request.tools,
            // OpenAI refuses these two without tools.
            tool_choice: request.tool_choice.as_ref().filter(|_| has_tools),
            parallel_tool_calls: request.parallel_tool_calls.filter(|_| has_tools),
        }
    }

    fn upstream_error(&self, status: reqwest::StatusCode, body: &str) -> EngineError {
        if status.is_client_error() && status.as_u16() != 429 {
            return EngineError::upstream_rejected(status.as_u16(), body);
        }
        let upstream_message = serde_json::from_str::<Value>(body)
            .ok()
            .and_then(|v| {
                v.get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                    .map(String::from)
            })
            .unwrap_or_else(|| body.chars().take(200).collect::<String>());

        let full = format!(
            "upstream {} {}: {}",
            self.provider_name, status, upstream_message
        );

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
            EngineError::InferenceFailed(format!(
                "upstream {} request error: {err}",
                self.provider_name
            ))
        }
    }
}

/// OpenAI-compatible servers report failures inside a stream as
/// `{"error": ...}`.
fn is_error_event(data: &str) -> bool {
    serde_json::from_str::<Value>(data).is_ok_and(|v| v.get("error").is_some())
}

#[async_trait::async_trait]
impl InferenceBackend for OpenAICompatibleBackend {
    async fn load(&self) -> Result<(), EngineError> {
        Ok(())
    }

    async fn chat_completion(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, EngineError> {
        let body = self.build_body(&request, false);
        let response = self
            .client
            .post(self.endpoint())
            .bearer_auth(&self.api_key)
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

        let mut parsed: ChatCompletionResponse = response.json().await.map_err(|e| {
            EngineError::InferenceFailed(format!("failed to parse upstream response: {e}"))
        })?;
        // Rewrite upstream id to the local id before returning to the client.
        parsed.model = self.id.clone();
        Ok(parsed)
    }

    async fn chat_completion_stream(
        &self,
        request: ChatCompletionRequest,
        tx: tokio::sync::mpsc::Sender<ChatCompletionChunk>,
    ) -> Result<(), EngineError> {
        let body = self.build_body(&request, true);
        let response = self
            .client
            .post(self.endpoint())
            .bearer_auth(&self.api_key)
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

        let mut events = response.bytes_stream().eventsource();
        let mut finished = false;
        while let Some(event) = events.next().await {
            let event = match event {
                Ok(e) => e,
                // The reply is complete, only the usage may be missing.
                Err(e) if finished => {
                    tracing::warn!(error = %e, "upstream SSE stream error after the finish chunk");
                    break;
                }
                Err(e) => {
                    return Err(EngineError::Network(format!(
                        "upstream {} stream failed: {e}",
                        self.provider_name
                    )));
                }
            };

            if event.data == "[DONE]" {
                break;
            }

            match serde_json::from_str::<ChatCompletionChunk>(&event.data) {
                Ok(mut chunk) => {
                    chunk.model = self.id.clone();
                    finished |= chunk.choices.iter().any(|c| c.finish_reason.is_some());
                    if tx.send(chunk).await.is_err() {
                        return Ok(());
                    }
                }
                Err(_) if is_error_event(&event.data) => {
                    return Err(EngineError::InferenceFailed(format!(
                        "upstream {} reported an error mid-stream",
                        self.provider_name
                    )));
                }
                Err(e) => {
                    // Never log `event.data` — it may contain prompt echoes
                    // or user content. Length is enough for triage.
                    tracing::warn!(
                        error = %e,
                        data_len = event.data.len(),
                        "failed to parse upstream chunk"
                    );
                }
            }
        }

        if finished {
            Ok(())
        } else {
            Err(EngineError::Network(format!(
                "upstream {} stream ended without a finish reason",
                self.provider_name
            )))
        }
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.id.clone(),
            context_size: 0,
            loaded: true,
            provider: self.provider_name.to_string(),
        }
    }

    fn provider(&self) -> &'static str {
        self.provider_name
    }

    fn max_tokens_cap(&self) -> u32 {
        self.max_tokens_cap.unwrap_or(8192)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::ChatMessage;

    fn cfg(
        id: &str,
        backend_str: crate::config::BackendType,
        api_key: Option<&str>,
    ) -> ModelConfig {
        ModelConfig {
            id: id.to_string(),
            backend: backend_str,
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
            api_key: api_key.map(String::from),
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
        }
    }

    #[test]
    fn test_openai_default_base_url() {
        let backend = OpenAICompatibleBackend::new(
            &cfg("gpt-4o", crate::config::BackendType::Openai, Some("sk-x")),
            "openai",
        )
        .unwrap();
        assert_eq!(backend.base_url, OPENAI_DEFAULT_BASE_URL);
    }

    #[test]
    fn test_groq_default_base_url() {
        let backend = OpenAICompatibleBackend::new(
            &cfg("llama-x", crate::config::BackendType::Groq, Some("gsk-x")),
            "groq",
        )
        .unwrap();
        assert_eq!(backend.base_url, GROQ_DEFAULT_BASE_URL);
    }

    #[test]
    fn test_explicit_base_url_wins() {
        let mut c = cfg("gpt-4o", crate::config::BackendType::Openai, Some("sk-x"));
        c.base_url = Some("https://my-proxy.test/v1".into());
        let backend = OpenAICompatibleBackend::new(&c, "openai").unwrap();
        assert_eq!(backend.base_url, "https://my-proxy.test/v1");
    }

    #[test]
    fn test_upstream_model_defaults_to_id() {
        let backend = OpenAICompatibleBackend::new(
            &cfg("gpt-4o", crate::config::BackendType::Openai, Some("sk-x")),
            "openai",
        )
        .unwrap();
        assert_eq!(backend.upstream_model, "gpt-4o");
    }

    #[test]
    fn test_explicit_upstream_model_used() {
        let mut c = cfg("local-id", crate::config::BackendType::Groq, Some("gsk-x"));
        c.upstream_model = Some("llama-3.3-70b-versatile".into());
        let backend = OpenAICompatibleBackend::new(&c, "groq").unwrap();
        assert_eq!(backend.upstream_model, "llama-3.3-70b-versatile");
    }

    #[test]
    fn test_missing_api_key_errors() {
        let result = OpenAICompatibleBackend::new(
            &cfg("gpt-4o", crate::config::BackendType::Openai, None),
            "openai",
        );
        assert!(matches!(result, Err(EngineError::ModelLoadFailed(_))));
    }

    #[test]
    fn test_endpoint_handles_trailing_slash() {
        let mut c = cfg("gpt-4o", crate::config::BackendType::Openai, Some("sk-x"));
        c.base_url = Some("https://api.openai.com/v1/".into());
        let backend = OpenAICompatibleBackend::new(&c, "openai").unwrap();
        assert_eq!(
            backend.endpoint(),
            "https://api.openai.com/v1/chat/completions"
        );
    }

    #[test]
    fn test_provider_field() {
        let backend = OpenAICompatibleBackend::new(
            &cfg("gpt-4o", crate::config::BackendType::Openai, Some("sk-x")),
            "openai",
        )
        .unwrap();
        assert_eq!(backend.provider(), "openai");
        assert_eq!(backend.model_info().provider, "openai");
    }

    #[test]
    fn only_openai_itself_gets_max_completion_tokens() {
        for (provider, url, renamed) in [
            ("openai", OPENAI_DEFAULT_BASE_URL, true),
            ("openai", "https://API.OpenAI.com/v1/", true),
            ("openai", "https://openrouter.ai/api/v1", false),
            ("openai", "http://127.0.0.1:8000/v1", false),
            ("openai", "https://api.openai.com.example.test/v1", false),
            ("groq", GROQ_DEFAULT_BASE_URL, false),
            ("groq", OPENAI_DEFAULT_BASE_URL, false),
        ] {
            let mut c = cfg("m", crate::config::BackendType::Openai, Some("k"));
            c.base_url = Some(url.into());
            let backend = OpenAICompatibleBackend::new(&c, provider).unwrap();
            let request = ChatCompletionRequest {
                max_tokens: 5,
                ..Default::default()
            };
            let body = serde_json::to_value(backend.build_body(&request, false)).unwrap();
            let (used, unused) = if renamed {
                ("max_completion_tokens", "max_tokens")
            } else {
                ("max_tokens", "max_completion_tokens")
            };
            assert_eq!(body[used], 5, "{provider} {url}");
            assert!(body.get(unused).is_none(), "{provider} {url}");
        }
    }

    #[test]
    fn test_build_body_basic() {
        let backend = OpenAICompatibleBackend::new(
            &cfg("gpt-4o", crate::config::BackendType::Openai, Some("sk-x")),
            "openai",
        )
        .unwrap();
        let req = ChatCompletionRequest {
            model: "gpt-4o".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
                ..Default::default()
            }],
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
        };
        let body = serde_json::to_value(backend.build_body(&req, false)).unwrap();
        assert_eq!(body["model"], "gpt-4o");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hi");
        assert_eq!(body["stream"], false);
        assert!(body.get("stream_options").is_none());
        assert!(body.get("stop").is_none(), "empty stop should not be sent");
        assert!(body.get("seed").is_none(), "absent seed should not be sent");
        assert!(
            body.get("response_format").is_none(),
            "absent response_format should not be sent"
        );
    }

    #[test]
    fn test_build_body_includes_optional_fields() {
        let backend = OpenAICompatibleBackend::new(
            &cfg("gpt-4o", crate::config::BackendType::Openai, Some("sk-x")),
            "openai",
        )
        .unwrap();
        let req = ChatCompletionRequest {
            model: "gpt-4o".into(),
            messages: vec![],
            stream: true,
            temperature: 0.5,
            top_p: 0.95,
            max_tokens: 256,
            stop: vec!["END".into()],
            seed: Some(42),
            response_format: Some(ResponseFormat::JsonObject),
            frequency_penalty: Some(0.5),
            presence_penalty: Some(-0.25),
            ..Default::default()
        };
        let body = serde_json::to_value(backend.build_body(&req, true)).unwrap();
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert_eq!(body["stop"][0], "END");
        assert_eq!(body["seed"], 42);
        assert_eq!(body["response_format"]["type"], "json_object");
        assert_eq!(body["frequency_penalty"], 0.5);
        assert_eq!(body["presence_penalty"], -0.25);
    }
}
