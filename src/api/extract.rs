use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::http::StatusCode;
use serde::de::DeserializeOwned;

use crate::error::ApiError;

/// `Json` whose rejections use the OpenAI error envelope instead of axum's
/// plain text.
pub struct ApiJson<T>(pub T);

impl<S, T> FromRequest<S> for ApiJson<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, ApiError> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(value)) => Ok(Self(value)),
            Err(rejection) => Err(to_api_error(&rejection)),
        }
    }
}

fn to_api_error(rejection: &JsonRejection) -> ApiError {
    let text = rejection.body_text();
    match rejection {
        // axum answers 422 when the JSON has the wrong shape; OpenAI uses 400.
        JsonRejection::JsonDataError(_) => ApiError::BadRequest(
            text.strip_prefix("Failed to deserialize the JSON body into the target type: ")
                .unwrap_or(&text)
                .to_string(),
        ),
        JsonRejection::JsonSyntaxError(_) => ApiError::BadRequest(text),
        _ => ApiError::BodyRejected {
            status: rejection.status(),
            message: match rejection.status() {
                StatusCode::PAYLOAD_TOO_LARGE => {
                    "the request body is larger than [server].max_request_mb allows".into()
                }
                _ => text,
            },
        },
    }
}
