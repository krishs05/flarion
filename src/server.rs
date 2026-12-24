use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::http::{HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::from_fn_with_state;
use axum::routing::{any, get, post};
use metrics_exporter_prometheus::PrometheusHandle;
use std::sync::Arc;
use std::time::Duration;
use tower_http::cors::CorsLayer;
use tower_http::timeout::TimeoutLayer;
use tower_http::trace::TraceLayer;

use crate::admin::admin_router;
use crate::auth::{AuthState, auth_middleware};
use crate::config::{MetricsConfig, ServerConfig};
use crate::engine::registry::BackendRegistry;

#[derive(Clone)]
pub struct ApiState {
    pub registry: Arc<BackendRegistry>,
    pub admin: Option<Arc<crate::admin::state::AdminState>>,
    /// Most messages one request may have.
    pub max_messages: usize,
}

impl axum::extract::FromRef<ApiState> for Arc<BackendRegistry> {
    fn from_ref(input: &ApiState) -> Self {
        input.registry.clone()
    }
}

/// Build a CORS layer from server config. Three branches, in order:
/// 1. Non-empty `cors_origins` → that allow-list verbatim, GET/POST/OPTIONS.
/// 2. Empty list + loopback bind → permissive (dev UX).
/// 3. Empty list + public bind → deny all cross-origin.
fn build_cors_layer(server: &ServerConfig) -> CorsLayer {
    if !server.cors_origins.is_empty() {
        let origins: Vec<HeaderValue> = server
            .cors_origins
            .iter()
            .filter_map(|o| HeaderValue::from_str(o).ok())
            .collect();
        return CorsLayer::new()
            .allow_origin(origins)
            .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
            .allow_headers([
                header::CONTENT_TYPE,
                header::AUTHORIZATION,
                HeaderName::from_static("x-api-key"),
                HeaderName::from_static("anthropic-version"),
                HeaderName::from_static("anthropic-beta"),
            ]);
    }
    if server.binds_loopback() {
        return CorsLayer::permissive();
    }
    CorsLayer::new()
}

/// Build the API sub-router with state already resolved to `Router<()>`.
///
/// Mounts `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`, and — when
/// `metrics_cfg` says so — the metrics endpoint on the main listener.
/// Returning `Router<()>` lets callers merge additional routers (e.g. admin)
/// before adding shared middleware layers.
fn api_sub_router(
    state: ApiState,
    metrics_cfg: &MetricsConfig,
    metrics_handle: Option<Arc<PrometheusHandle>>,
) -> Router {
    let mut app = Router::new()
        .route("/health", get(crate::api::health::health_check))
        .route("/v1/models", get(crate::api::models::list_models))
        .route(
            "/v1/chat/completions",
            post(crate::api::chat::chat_completions),
        )
        .route("/v1/messages", post(crate::api::messages::messages))
        .route("/v1/messages/{*rest}", any(crate::api::messages::not_found));

    // Only mount /metrics here if no dedicated bind is configured; otherwise
    // main.rs owns a separate listener and gates it accordingly.
    if metrics_cfg.enabled
        && metrics_cfg.bind.is_none()
        && let Some(handle) = metrics_handle
    {
        app = app.route(
            metrics_cfg.path.as_str(),
            get(crate::metrics::metrics_handler).with_state(handle),
        );
    }

    app.with_state(state)
}

fn apply_shared_layers(app: Router, server_cfg: &ServerConfig) -> Router {
    let max_body = server_cfg.max_request_mb.saturating_mul(1024 * 1024);
    let app = app.layer(DefaultBodyLimit::max(max_body));
    let app = if server_cfg.api_keys.is_empty() {
        app
    } else {
        let auth_state = AuthState {
            api_keys: Arc::new(server_cfg.api_keys.clone()),
        };
        app.layer(from_fn_with_state(auth_state, auth_middleware))
    };
    app.layer(TraceLayer::new_for_http())
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            Duration::from_secs(300),
        ))
        .layer(build_cors_layer(server_cfg))
}

pub fn create_router(
    registry: Arc<BackendRegistry>,
    server_cfg: &ServerConfig,
    metrics_cfg: &MetricsConfig,
    metrics_handle: Option<Arc<PrometheusHandle>>,
) -> Router {
    let state = ApiState {
        registry,
        admin: None,
        max_messages: server_cfg.max_messages,
    };
    apply_shared_layers(
        api_sub_router(state, metrics_cfg, metrics_handle),
        server_cfg,
    )
}

pub fn create_router_with_admin(
    registry: Arc<BackendRegistry>,
    admin_state: Arc<crate::admin::state::AdminState>,
    server_cfg: &ServerConfig,
    metrics_cfg: &MetricsConfig,
    metrics_handle: Option<Arc<PrometheusHandle>>,
) -> Router {
    let state = ApiState {
        registry,
        admin: Some(admin_state.clone()),
        max_messages: server_cfg.max_messages,
    };
    // Merge the admin router into the already-state-resolved API sub-router,
    // producing a single `Router<()>` before shared middleware is applied.
    let app = api_sub_router(state, metrics_cfg, metrics_handle).merge(admin_router(admin_state));

    apply_shared_layers(app, server_cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    // CorsLayer's internals aren't introspectable, so these only exercise the
    // three selection branches. End-to-end CORS is covered in tests/security.rs.

    #[test]
    fn build_cors_explicit_list_branch() {
        let s = ServerConfig {
            cors_origins: vec!["https://app.example.com".into()],
            ..ServerConfig::default()
        };
        let _ = build_cors_layer(&s);
    }

    #[test]
    fn build_cors_loopback_permissive_branch() {
        let s = ServerConfig {
            host: "127.0.0.1".into(),
            cors_origins: Vec::new(),
            ..ServerConfig::default()
        };
        let _ = build_cors_layer(&s);
    }

    #[test]
    fn build_cors_public_deny_branch() {
        let s = ServerConfig {
            host: "0.0.0.0".into(),
            cors_origins: Vec::new(),
            ..ServerConfig::default()
        };
        let _ = build_cors_layer(&s);
    }
}
