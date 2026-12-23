use std::collections::HashMap;
use std::sync::Arc;

use crate::engine::backend::{InferenceBackend, ModelInfo};

pub struct BackendRegistry {
    backends: HashMap<String, Arc<dyn InferenceBackend>>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self {
            backends: HashMap::new(),
        }
    }

    pub fn insert(&mut self, id: String, backend: Arc<dyn InferenceBackend>) {
        self.backends.insert(id, backend);
    }

    pub fn get(&self, model_id: &str) -> Option<Arc<dyn InferenceBackend>> {
        self.backends.get(model_id).cloned()
    }

    pub fn ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.backends.keys().cloned().collect();
        ids.sort();
        ids
    }

    pub fn model_infos(&self) -> Vec<ModelInfo> {
        let mut infos: Vec<ModelInfo> = self.backends.values().map(|b| b.model_info()).collect();
        infos.sort_by(|a, b| a.id.cmp(&b.id));
        infos
    }

    pub fn len(&self) -> usize {
        self.backends.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }

    /// All registered backends, used for coordinated shutdown. Cloud
    /// backends keep the default no-op `shutdown`, so it's safe to call on
    /// every entry including routes.
    pub fn backends(&self) -> Vec<Arc<dyn InferenceBackend>> {
        self.backends.values().cloned().collect()
    }

    /// Sweep all registered backends that advertise an `idle_keep_alive` TTL
    /// and attempt to unload each if idle for at least its TTL. Errors are
    /// logged at `warn` and skipped. Returns the number of backends unloaded.
    pub async fn sweep_idle(&self) -> usize {
        let mut unloaded = 0;
        for (id, backend) in &self.backends {
            let Some(ttl) = backend.idle_keep_alive() else {
                continue;
            };
            match backend.unload_if_idle(ttl).await {
                Ok(true) => unloaded += 1,
                Ok(false) => {}
                Err(e) => {
                    tracing::warn!(
                        model_id = %id,
                        error = %e,
                        "idle sweeper failed to unload model"
                    );
                }
            }
        }
        unloaded
    }
}

impl Default for BackendRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl crate::engine::backend::Evictor for BackendRegistry {
    async fn unload(&self, model_id: &str) -> Result<(), crate::error::EngineError> {
        let backend = self.get(model_id).ok_or_else(|| {
            crate::error::EngineError::ModelNotFound(model_id.to_string())
        })?;
        backend.unload().await
    }

    fn can_suspend(&self, model_id: &str) -> bool {
        self.get(model_id).is_some_and(|b| b.can_suspend())
    }

    async fn suspend(&self, model_id: &str) -> Result<(), crate::error::EngineError> {
        let backend = self.get(model_id).ok_or_else(|| {
            crate::error::EngineError::ModelNotFound(model_id.to_string())
        })?;
        backend.suspend().await?;
        tokio::spawn(async move { backend.resume().await });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::testing::MockBackend;

    fn mock(id: &str) -> Arc<dyn InferenceBackend> {
        Arc::new(MockBackend::succeeding(id, "hi"))
    }

    #[test]
    fn test_registry_get_returns_backend_for_known_id() {
        let mut registry = BackendRegistry::new();
        registry.insert("qwen3-8b".to_string(), mock("qwen3-8b"));
        let backend = registry.get("qwen3-8b");
        assert!(backend.is_some());
        assert_eq!(backend.unwrap().model_info().id, "qwen3-8b");
    }

    #[test]
    fn test_registry_get_returns_none_for_unknown_id() {
        let registry = BackendRegistry::new();
        assert!(registry.get("does-not-exist").is_none());
    }

    #[test]
    fn test_registry_ids_returns_sorted_list() {
        let mut registry = BackendRegistry::new();
        registry.insert("qwen3-8b".to_string(), mock("qwen3-8b"));
        registry.insert("codellama-13b".to_string(), mock("codellama-13b"));
        let ids = registry.ids();
        assert_eq!(ids, vec!["codellama-13b", "qwen3-8b"]);
    }

    #[test]
    fn test_registry_model_infos_returns_one_per_backend() {
        let mut registry = BackendRegistry::new();
        registry.insert("qwen3-8b".to_string(), mock("qwen3-8b"));
        registry.insert("codellama-13b".to_string(), mock("codellama-13b"));
        let infos = registry.model_infos();
        assert_eq!(infos.len(), 2);
        assert_eq!(infos[0].id, "codellama-13b");
        assert_eq!(infos[1].id, "qwen3-8b");
    }

    #[test]
    fn test_empty_registry_is_empty() {
        let registry = BackendRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
    }

    #[tokio::test]
    async fn test_evictor_unload_known_model_returns_ok() {
        use crate::engine::backend::Evictor;
        let mut reg = BackendRegistry::new();
        reg.insert("m".into(), mock("m"));
        let reg = Arc::new(reg);
        // Default no-op unload returns Ok.
        reg.unload("m").await.unwrap();
    }

    #[tokio::test]
    async fn test_evictor_unload_unknown_model_returns_not_found() {
        use crate::engine::backend::Evictor;
        let reg = Arc::new(BackendRegistry::new());
        let err = reg.unload("nope").await.unwrap_err();
        assert!(matches!(err, crate::error::EngineError::ModelNotFound(_)));
    }

    struct IdleMockBackend {
        id: String,
        ttl: Option<std::time::Duration>,
        outcome: Result<bool, crate::error::EngineError>,
    }

    #[async_trait::async_trait]
    impl InferenceBackend for IdleMockBackend {
        async fn load(&self) -> Result<(), crate::error::EngineError> {
            Ok(())
        }
        async fn chat_completion(
            &self,
            _req: crate::api::types::ChatCompletionRequest,
        ) -> Result<crate::api::types::ChatCompletionResponse, crate::error::EngineError> {
            unreachable!()
        }
        async fn chat_completion_stream(
            &self,
            _req: crate::api::types::ChatCompletionRequest,
            _tx: tokio::sync::mpsc::Sender<crate::api::types::ChatCompletionChunk>,
        ) -> Result<(), crate::error::EngineError> {
            unreachable!()
        }
        fn model_info(&self) -> ModelInfo {
            ModelInfo {
                id: self.id.clone(),
                context_size: 128,
                loaded: true,
                provider: "mock".into(),
            }
        }
        fn provider(&self) -> &'static str {
            "mock"
        }
        fn idle_keep_alive(&self) -> Option<std::time::Duration> {
            self.ttl
        }
        async fn unload_if_idle(
            &self,
            max_idle: std::time::Duration,
        ) -> Result<bool, crate::error::EngineError> {
            assert_eq!(Some(max_idle), self.ttl);
            match &self.outcome {
                Ok(b) => Ok(*b),
                Err(_) => Err(crate::error::EngineError::BackendBusy),
            }
        }
    }

    #[tokio::test]
    async fn test_sweep_idle_counts_unloaded_and_skips_errors_and_none() {
        use std::time::Duration;
        let mut reg = BackendRegistry::new();
        reg.insert(
            "unloaded".into(),
            Arc::new(IdleMockBackend {
                id: "unloaded".into(),
                ttl: Some(Duration::from_secs(10)),
                outcome: Ok(true),
            }),
        );
        reg.insert(
            "kept".into(),
            Arc::new(IdleMockBackend {
                id: "kept".into(),
                ttl: Some(Duration::from_secs(20)),
                outcome: Ok(false),
            }),
        );
        reg.insert(
            "busy-err".into(),
            Arc::new(IdleMockBackend {
                id: "busy-err".into(),
                ttl: Some(Duration::from_secs(5)),
                outcome: Err(crate::error::EngineError::BackendBusy),
            }),
        );
        reg.insert(
            "no-ttl".into(),
            Arc::new(IdleMockBackend {
                id: "no-ttl".into(),
                ttl: None,
                outcome: Ok(true),
            }),
        );
        assert_eq!(reg.sweep_idle().await, 1);
    }
}
