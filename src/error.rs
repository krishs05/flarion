use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("model not found: {0}")]
    #[allow(dead_code)]
    ModelNotFound(String),
    #[error("failed to load model: {0}")]
    ModelLoadFailed(String),
    #[error("inference failed: {0}")]
    InferenceFailed(String),
    #[error("context length exceeded: requested {requested}, max {max}")]
    ContextLengthExceeded { requested: usize, max: usize },
    #[error("request timed out")]
    Timeout,
    #[error("network error: {0}")]
    Network(String),
    #[error("upstream server error ({status}): {body}")]
    UpstreamServerError { status: u16, body: String },
    /// A 4xx from a cloud provider. The message is the provider's own and safe
    /// to log and to show; build it with [`EngineError::upstream_rejected`].
    #[error("upstream rejected the request ({status}): {message}")]
    UpstreamRejected {
        status: u16,
        message: String,
        code: Option<String>,
    },
    #[error("rate limited{}", match .retry_after {
        Some(d) => format!(" (retry after {}s)", d.as_secs()),
        None => String::new(),
    })]
    RateLimited {
        retry_after: Option<std::time::Duration>,
    },
    #[error("all backends failed for route '{route_id}' ({} attempts)", attempts.len())]
    #[allow(dead_code)]
    AllBackendsFailed {
        route_id: String,
        attempts: Vec<(String, Box<EngineError>)>,
    },
    #[error("backend poisoned by worker panic")]
    BackendPoisoned,

    #[error("backend draining (server shutting down)")]
    BackendDraining,

    #[error("model unavailable: {0}")]
    ModelUnavailable(String),

    #[error("backend busy (in-flight request prevents eviction/unload)")]
    BackendBusy,

    #[error("not implemented: {0}")]
    NotImplemented(String),

    /// The request is well-formed but this backend cannot honor it. The
    /// message is shown to the client, so it must not carry internals.
    #[error("{0}")]
    UnsupportedRequest(String),
}

impl EngineError {
    /// A provider's 4xx answer. Only `error.message` and `error.code` of the
    /// body are used, and neither for 401 and 403: those texts can quote parts
    /// of the API key.
    pub fn upstream_rejected(status: u16, body: &str) -> Self {
        let error = match status {
            401 | 403 => None,
            _ => serde_json::from_str::<serde_json::Value>(body).ok(),
        };
        let field = |name: &str, max: usize| {
            let text = error.as_ref()?.get("error")?.get(name)?.as_str()?;
            let printable = text.replace(|c: char| c.is_control(), " ");
            let short: String = printable.trim().chars().take(max).collect();
            (!short.is_empty()).then_some(short)
        };
        Self::UpstreamRejected {
            status,
            message: match status {
                401 | 403 => "credentials refused".into(),
                _ => field("message", 1000)
                    .unwrap_or_else(|| "the upstream gave no usable reason".into()),
            },
            code: field("code", 100),
        }
    }
}

/// Whether another target of a route may still serve the request.
pub fn is_retryable(err: &EngineError) -> bool {
    matches!(
        err,
        EngineError::Timeout
            | EngineError::Network(_)
            | EngineError::UpstreamServerError { .. }
            // Another provider may know the model or allow the parameter.
            | EngineError::UpstreamRejected { .. }
            | EngineError::RateLimited { .. }
            | EngineError::ModelUnavailable(_) // new in 2G — eviction makes retry meaningful
    )
    // BackendPoisoned / BackendDraining / BackendBusy: not retryable by clients
    // (BackendBusy is an internal eviction-driver signal that should not leak).
}

#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("invalid request: {0}")]
    BadRequest(String),
    /// The body never reached JSON parsing (too large, wrong content type).
    #[error("invalid request: {message}")]
    BodyRejected { status: StatusCode, message: String },
    #[error("{}", format_model_not_found(.requested, .available))]
    ModelNotFound {
        requested: String,
        available: Vec<String>,
    },
    #[error("invalid request: context length exceeded: requested {requested}, max {max}")]
    ContextLengthExceeded { requested: usize, max: usize },
    /// What a cloud provider's 4xx means for the client.
    #[error("{message}")]
    UpstreamRejected {
        status: StatusCode,
        message: String,
        code: Option<String>,
    },
    #[error("upstream rate limited")]
    RateLimited { retry_after_secs: Option<u64> },
    #[error("internal error: {0}")]
    Internal(String),
    #[error("{0}")]
    BadGateway(String),
    #[error("service unavailable: {message}")]
    ServiceUnavailable {
        message: String,
        retry_after_secs: Option<u64>,
    },
}

fn format_model_not_found(requested: &str, available: &[String]) -> String {
    if available.is_empty() {
        format!("model '{requested}' not found; no models loaded")
    } else {
        format!(
            "model '{requested}' not found. available models: {}",
            available.join(", ")
        )
    }
}

impl From<EngineError> for ApiError {
    /// Maps engine errors to client-facing API errors. Internal details
    /// (upstream bodies, backend ids, per-attempt errors, engine strings) are
    /// logged at `error` level but never included in the client response.
    /// Clients get a stable, opaque message plus a stable `code` field they
    /// can branch on; operators get the full story in `tracing` output.
    fn from(err: EngineError) -> Self {
        match err {
            EngineError::ModelNotFound(id) => ApiError::ModelNotFound {
                requested: id,
                available: Vec::new(),
            },
            EngineError::ModelLoadFailed(msg) => {
                tracing::error!(error = %msg, "model load failed");
                ApiError::Internal("internal server error".into())
            }
            EngineError::InferenceFailed(msg) => {
                tracing::error!(error = %msg, "inference failed");
                ApiError::Internal("internal server error".into())
            }
            EngineError::ContextLengthExceeded { requested, max } => {
                ApiError::ContextLengthExceeded { requested, max }
            }
            EngineError::Timeout => ApiError::BadGateway("upstream request timed out".into()),
            EngineError::Network(msg) => {
                tracing::error!(error = %msg, "upstream network error");
                ApiError::BadGateway("upstream unreachable".into())
            }
            EngineError::UpstreamServerError { status, body } => {
                tracing::error!(status = status, body = %body, "upstream server error");
                ApiError::BadGateway(format!("upstream error {status}"))
            }
            EngineError::UpstreamRejected {
                status,
                message,
                code,
            } => match status {
                400 | 404 | 413 | 422 => ApiError::UpstreamRejected {
                    status: StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
                    message,
                    code,
                },
                401 | 403 => {
                    tracing::error!(status, "upstream refused the configured credentials");
                    ApiError::UpstreamRejected {
                        status: StatusCode::BAD_GATEWAY,
                        message: "the upstream refused Flarion's credentials for this model".into(),
                        code: None,
                    }
                }
                _ => {
                    tracing::error!(status, error = %message, "upstream rejected the request");
                    ApiError::UpstreamRejected {
                        status: StatusCode::BAD_GATEWAY,
                        message: format!("upstream error {status}"),
                        code: None,
                    }
                }
            },
            EngineError::RateLimited { retry_after } => ApiError::RateLimited {
                retry_after_secs: retry_after.map(|d| d.as_secs()),
            },
            EngineError::AllBackendsFailed { route_id, attempts } => {
                let summary = attempts
                    .iter()
                    .map(|(id, e)| format!("{id}: {e}"))
                    .collect::<Vec<_>>()
                    .join("; ");
                tracing::error!(route = %route_id, attempts = %summary, "all backends in route failed");
                ApiError::BadGateway(format!("all backends failed for route '{route_id}'"))
            }
            EngineError::BackendPoisoned => {
                tracing::error!("backend poisoned, rejecting request");
                ApiError::ServiceUnavailable {
                    message: "model backend temporarily unavailable".into(),
                    retry_after_secs: None,
                }
            }
            EngineError::BackendDraining => {
                tracing::warn!("backend draining, rejecting request");
                ApiError::ServiceUnavailable {
                    message: "server shutting down".into(),
                    retry_after_secs: None,
                }
            }
            EngineError::ModelUnavailable(detail) => {
                tracing::warn!(%detail, "request rejected: model unavailable");
                ApiError::ServiceUnavailable {
                    message: "model temporarily unavailable, retry shortly".into(),
                    retry_after_secs: Some(5),
                }
            }
            EngineError::BackendBusy => {
                tracing::warn!("backend busy, rejecting request");
                ApiError::ServiceUnavailable {
                    message: "backend busy".into(),
                    retry_after_secs: Some(1),
                }
            }
            EngineError::NotImplemented(detail) => {
                tracing::error!(detail = %detail, "stub backend method called");
                ApiError::Internal("internal server error".into())
            }
            EngineError::UnsupportedRequest(msg) => ApiError::BadRequest(msg),
        }
    }
}

impl ApiError {
    /// Status, OpenAI error type, error code and seconds for `Retry-After`.
    fn parts(&self) -> (StatusCode, &'static str, &str, Option<u64>) {
        match self {
            ApiError::BadRequest(_) | ApiError::ContextLengthExceeded { .. } => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "bad_request",
                None,
            ),
            ApiError::BodyRejected { status, .. } => {
                (*status, "invalid_request_error", "bad_request", None)
            }
            ApiError::ModelNotFound { .. } => (
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "model_not_found",
                None,
            ),
            ApiError::UpstreamRejected { status, code, .. } if status.is_client_error() => (
                *status,
                "invalid_request_error",
                code.as_deref().unwrap_or("upstream_rejected"),
                None,
            ),
            ApiError::UpstreamRejected { status, .. } => {
                (*status, "server_error", "upstream_error", None)
            }
            ApiError::RateLimited { retry_after_secs } => (
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "rate_limit_exceeded",
                *retry_after_secs,
            ),
            ApiError::Internal(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "internal_error",
                None,
            ),
            ApiError::BadGateway(_) => (
                StatusCode::BAD_GATEWAY,
                "server_error",
                "upstream_error",
                None,
            ),
            ApiError::ServiceUnavailable {
                retry_after_secs, ..
            } => (
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "service_unavailable",
                *retry_after_secs,
            ),
        }
    }

    /// The OpenAI error envelope.
    pub fn openai_body(&self) -> serde_json::Value {
        let (_, error_type, code, _) = self.parts();
        json!({
            "error": {
                "message": self.to_string(),
                "type": error_type,
                "code": code,
            }
        })
    }

    pub fn status(&self) -> StatusCode {
        self.parts().0
    }

    /// The error as a response with this body.
    pub fn respond_with(&self, body: serde_json::Value) -> Response {
        let (status, _, _, retry_after) = self.parts();
        let mut resp = (status, Json(body)).into_response();
        if let Some(secs) = retry_after {
            resp.headers_mut()
                .insert(axum::http::header::RETRY_AFTER, secs.into());
        }
        resp
    }

    /// What may be said about an error after the stream has started. Most
    /// failures stay opaque there.
    pub fn for_running_stream(self) -> Self {
        match self {
            ApiError::BadRequest(_)
            | ApiError::ContextLengthExceeded { .. }
            | ApiError::UpstreamRejected { .. }
            | ApiError::RateLimited { .. }
            | ApiError::ServiceUnavailable { .. } => self,
            _ => ApiError::BadGateway("upstream streaming error".into()),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        self.respond_with(self.openai_body())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;

    #[tokio::test]
    async fn test_bad_request_returns_400() {
        let err = ApiError::BadRequest("missing messages".into());
        let response = err.into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        let body = response.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["type"], "invalid_request_error");
        assert_eq!(json["error"]["code"], "bad_request");
    }

    #[tokio::test]
    async fn test_model_not_found_returns_404() {
        let err = ApiError::ModelNotFound {
            requested: "nonexistent".into(),
            available: Vec::new(),
        };
        let response = err.into_response();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_internal_error_returns_500() {
        let err = ApiError::Internal("something broke".into());
        let response = err.into_response();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[test]
    fn test_engine_error_converts_to_api_error() {
        let engine_err = EngineError::ModelNotFound("test-model".into());
        let api_err: ApiError = engine_err.into();
        assert!(matches!(api_err, ApiError::ModelNotFound { .. }));

        let engine_err = EngineError::ContextLengthExceeded {
            requested: 8000,
            max: 4096,
        };
        let api_err: ApiError = engine_err.into();
        assert_eq!(
            api_err.openai_body(),
            json!({"error": {
                "message": "invalid request: context length exceeded: requested 8000, max 4096",
                "type": "invalid_request_error",
                "code": "bad_request",
            }})
        );
        assert_eq!(api_err.into_response().status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_model_not_found_lists_available_models() {
        let err = ApiError::ModelNotFound {
            requested: "gpt-4o".to_string(),
            available: vec!["qwen3-8b".to_string(), "codellama-13b".to_string()],
        };
        let response = err.into_response();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);

        let body = response.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let message = json["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("gpt-4o"),
            "message missing requested id: {message}"
        );
        assert!(
            message.contains("qwen3-8b"),
            "message missing available model: {message}"
        );
        assert!(
            message.contains("codellama-13b"),
            "message missing available model: {message}"
        );
    }

    #[tokio::test]
    async fn test_model_not_found_empty_available_list() {
        let err = ApiError::ModelNotFound {
            requested: "x".to_string(),
            available: Vec::new(),
        };
        let response = err.into_response();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);

        let body = response.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let message = json["error"]["message"].as_str().unwrap();
        assert!(message.contains("no models loaded"), "got: {message}");
    }

    #[test]
    fn test_is_retryable_true_for_retryable_variants() {
        assert!(is_retryable(&EngineError::Timeout));
        assert!(is_retryable(&EngineError::Network("conn reset".into())));
        assert!(is_retryable(&EngineError::UpstreamServerError {
            status: 503,
            body: "".into(),
        }));
        assert!(is_retryable(&EngineError::RateLimited {
            retry_after: None
        }));
    }

    #[test]
    fn test_is_retryable_false_for_terminal_variants() {
        assert!(!is_retryable(&EngineError::InferenceFailed("x".into())));
        assert!(!is_retryable(&EngineError::ModelNotFound("x".into())));
        assert!(!is_retryable(&EngineError::ModelLoadFailed("x".into())));
        assert!(!is_retryable(&EngineError::ContextLengthExceeded {
            requested: 10,
            max: 4,
        }));
    }

    #[tokio::test]
    async fn test_all_backends_failed_returns_502() {
        let err = EngineError::AllBackendsFailed {
            route_id: "chat".into(),
            attempts: vec![("backend-a".into(), Box::new(EngineError::Timeout))],
        };
        let api: ApiError = err.into();
        let response = api.into_response();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);

        let body = response.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["type"], "server_error");
        assert_eq!(json["error"]["code"], "upstream_error");
        let msg = json["error"]["message"].as_str().unwrap();
        assert!(msg.contains("chat"));
        // Per-attempt errors and backend ids must NOT be leaked to the client
        // — they are logged server-side. Only the route id should appear.
        assert!(!msg.contains("backend-a"));
    }

    #[tokio::test]
    async fn test_timeout_returns_502_bad_gateway() {
        let api: ApiError = EngineError::Timeout.into();
        let response = api.into_response();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    }

    #[tokio::test]
    async fn test_rate_limited_returns_429_with_retry_after() {
        let api: ApiError = EngineError::RateLimited {
            retry_after: Some(std::time::Duration::from_secs(5)),
        }
        .into();
        assert_eq!(api.openai_body()["error"]["type"], "rate_limit_error");
        assert_eq!(api.openai_body()["error"]["code"], "rate_limit_exceeded");
        let response = api.into_response();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()["retry-after"], "5");
    }

    fn rejected(status: u16, body: &str) -> (StatusCode, serde_json::Value) {
        let api: ApiError = EngineError::upstream_rejected(status, body).into();
        let json = api.openai_body()["error"].clone();
        (api.into_response().status(), json)
    }

    #[test]
    fn upstream_4xx_keeps_status_message_and_code_when_the_request_is_at_fault() {
        let body = r#"{"error":{"message":"no such\nmodel","code":"model_not_found"}}"#;
        for status in [400, 404, 413, 422] {
            let (got, error) = rejected(status, body);
            assert_eq!(got.as_u16(), status);
            assert_eq!(
                error,
                json!({"message": "no such model", "type": "invalid_request_error", "code": "model_not_found"})
            );
        }
        let (got, error) = rejected(418, body);
        assert_eq!(got, StatusCode::BAD_GATEWAY);
        assert_eq!(error["message"], "upstream error 418");
        assert_eq!(error["type"], "server_error");
    }

    #[test]
    fn upstream_messages_are_bounded_and_never_the_raw_body() {
        let long = json!({"error": {"message": "x".repeat(5000)}}).to_string();
        assert_eq!(rejected(400, &long).1["message"], "x".repeat(1000));
        for body in [
            "<html>secret page</html>",
            "",
            r#"{"error":"text"}"#,
            r#"{"detail":"x"}"#,
        ] {
            let (status, error) = rejected(400, body);
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(
                error["message"], "the upstream gave no usable reason",
                "{body}"
            );
        }
    }

    #[test]
    fn refused_credentials_drop_the_provider_text_at_once() {
        for status in [401, 403] {
            let err = EngineError::upstream_rejected(
                status,
                r#"{"error":{"message":"bad key sk-abc","code":"sk-abc"}}"#,
            );
            assert!(!format!("{err} {err:?}").contains("sk-abc"));
            let api: ApiError = err.into();
            assert_eq!(
                api.to_string(),
                "the upstream refused Flarion's credentials for this model"
            );
            assert_eq!(api.into_response().status(), StatusCode::BAD_GATEWAY);
        }
    }

    #[test]
    fn test_backend_poisoned_is_not_retryable() {
        assert!(!is_retryable(&EngineError::BackendPoisoned));
    }

    #[test]
    fn test_backend_draining_is_not_retryable() {
        assert!(!is_retryable(&EngineError::BackendDraining));
    }

    #[tokio::test]
    async fn test_backend_poisoned_maps_to_503_body() {
        let api_err: ApiError = EngineError::BackendPoisoned.into();
        let resp = api_err.into_response();
        assert_eq!(resp.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("model backend temporarily unavailable"));
    }

    #[tokio::test]
    async fn test_backend_draining_maps_to_503_body() {
        let api_err: ApiError = EngineError::BackendDraining.into();
        let resp = api_err.into_response();
        assert_eq!(resp.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("server shutting down"));
    }

    #[tokio::test]
    async fn test_model_unavailable_maps_to_503_body() {
        let api_err: ApiError = EngineError::ModelUnavailable("budget exceeded".into()).into();
        let resp = api_err.into_response();
        assert_eq!(resp.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let s = std::str::from_utf8(&body).unwrap();
        assert!(s.contains("model temporarily unavailable"));
    }

    #[test]
    fn test_backend_busy_is_not_retryable_at_outer_layer() {
        // BackendBusy is an internal signal for the eviction driver; it never
        // propagates to clients directly. If it ever leaks, is_retryable=false
        // is the safer default.
        assert!(!is_retryable(&EngineError::BackendBusy));
    }

    #[tokio::test]
    async fn test_backend_busy_maps_to_503_body() {
        let api_err: ApiError = EngineError::BackendBusy.into();
        let resp = api_err.into_response();
        assert_eq!(resp.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn test_model_unavailable_is_retryable_in_2g() {
        assert!(is_retryable(&EngineError::ModelUnavailable("x".into())));
    }

    #[tokio::test]
    async fn test_model_unavailable_emits_retry_after_header() {
        let api_err: ApiError = EngineError::ModelUnavailable("budget exceeded".into()).into();
        let resp = api_err.into_response();
        assert_eq!(resp.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
        let hdr = resp
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .expect("Retry-After header missing");
        assert_eq!(hdr.to_str().unwrap(), "5");
    }

    #[tokio::test]
    async fn test_backend_poisoned_has_no_retry_after_header() {
        let api_err: ApiError = EngineError::BackendPoisoned.into();
        let resp = api_err.into_response();
        assert!(
            resp.headers()
                .get(axum::http::header::RETRY_AFTER)
                .is_none()
        );
    }

    #[test]
    fn test_not_implemented_maps_to_api_internal() {
        let engine_err = EngineError::NotImplemented("hf backend wave 1 stub".into());
        let api_err: ApiError = engine_err.into();
        assert!(matches!(api_err, ApiError::Internal(_)));
    }

    #[test]
    fn test_not_implemented_display_contains_context() {
        let e = EngineError::NotImplemented("hf.load".into());
        assert!(e.to_string().contains("not implemented"));
        assert!(e.to_string().contains("hf.load"));
    }

    #[test]
    fn test_not_implemented_is_not_retryable() {
        assert!(!is_retryable(&EngineError::NotImplemented("x".into())));
    }
}
