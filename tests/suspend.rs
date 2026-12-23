//! Suspends a real model in the middle of a reply. Needs a small GGUF file:
//! `FLARION_TEST_GGUF=/path/model.gguf cargo test --release --test suspend`.
//! Passes without doing anything when the variable is not set.

use std::sync::Arc;
use std::time::Duration;

use flarion::api::types::ChatCompletionRequest;
use flarion::config::{FlarionConfig, ModelConfig};
use flarion::engine::backend::Evictor;
use flarion::engine::llama::LlamaBackend;
use flarion::engine::registry::BackendRegistry;
use flarion::engine::scheduling::Scheduler;

/// Two models of 600 MB with a budget for one.
async fn two_models(path: &str) -> Arc<BackendRegistry> {
    let config: FlarionConfig = toml::from_str(&format!(
        "[server]\nsuspend_replies = true\nsuspend_min_run_secs = 1\nvram_wait_secs = 120\n{}{}",
        model("a", path),
        model("b", path)
    ))
    .unwrap();
    let limits = config.server.local_limits();
    let scheduler = Scheduler::new(vec![1000]);
    let coordinator = Arc::new(tokio::sync::Mutex::new(()));
    let mut registry = BackendRegistry::new();
    for m in &config.models {
        let m: &ModelConfig = m;
        let backend = LlamaBackend::new(m, scheduler.clone(), 600, coordinator.clone())
            .unwrap()
            .with_limits(limits.clone());
        registry.insert(m.id.clone(), Arc::new(backend));
    }
    let registry = Arc::new(registry);
    let evictor: Arc<dyn Evictor> = registry.clone();
    for b in registry.backends() {
        b.bind_evictor(Arc::downgrade(&evictor)).await;
    }
    registry
}

fn model(id: &str, path: &str) -> String {
    format!(
        "[[models]]\nid = \"{id}\"\nbackend = \"local\"\npath = \"{path}\"\ncontext_size = 1024\ngpu_layers = 0\n"
    )
}

fn request(model: &str, prompt: &str, max_tokens: u32, temperature: f32) -> ChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 7,
    }))
    .unwrap()
}

/// Stream a reply from "a"; `after_token` runs once `at` chunks have arrived.
async fn stream<F: Future<Output = ()>>(
    registry: &BackendRegistry,
    temperature: f32,
    at: usize,
    after_token: impl FnOnce() -> F,
) -> (String, usize) {
    let a = registry.get("a").unwrap();
    // Same size as in the server: the worker must reach a token boundary while
    // `after_token` runs and nobody reads.
    let (tx, mut rx) = tokio::sync::mpsc::channel(256);
    let req = request("a", "Tell me about rivers and lakes.", 60, temperature);
    let reply = tokio::spawn(async move { a.chat_completion_stream(req, tx).await });
    let (mut text, mut chunks, mut finished) = (String::new(), 0, 0);
    let mut after_token = Some(after_token);
    while let Some(chunk) = rx.recv().await {
        for choice in chunk.choices {
            finished += usize::from(choice.finish_reason.is_some());
            if let Some(content) = choice.delta.content {
                text.push_str(&content);
                chunks += 1;
            }
        }
        if chunks == at
            && let Some(f) = after_token.take()
        {
            f().await;
        }
    }
    reply.await.unwrap().unwrap();
    assert_eq!(finished, 1);
    (text, chunks)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_suspended_reply_continues_unchanged() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    for temperature in [0.0, 0.8] {
        // Fresh servers, so both runs read the prompt the same way.
        let registry = two_models(&path).await;
        let expected = stream(&registry, temperature, 0, || async {}).await;

        let registry = two_models(&path).await;
        let got = stream(&registry, temperature, 10, || async {
            let b = registry.get("b").unwrap();
            let answer = b
                .chat_completion(request("b", "Say hello.", 4, 0.0))
                .await
                .unwrap();
            assert!(answer.usage.completion_tokens > 0);
        })
        .await;
        assert_eq!(got, expected, "temperature {temperature}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_leaves_while_suspended_frees_everything() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let registry = two_models(&path).await;
    let (a, b) = (registry.get("a").unwrap(), registry.get("b").unwrap());
    let (tx, mut rx) = tokio::sync::mpsc::channel(4);
    let req = request("a", "Count to one thousand.", 500, 0.0);
    let task = tokio::spawn({
        let a = a.clone();
        async move { a.chat_completion_stream(req, tx).await }
    });
    for _ in 0..5 {
        rx.recv().await.unwrap();
    }
    let load_b = tokio::spawn({
        let b = b.clone();
        async move { b.chat_completion(request("b", "Say hello.", 40, 0.0)).await }
    });
    while !a.is_suspended() {
        // Keep reading, or the worker blocks on a full channel.
        let _ = tokio::time::timeout(Duration::from_millis(5), rx.recv()).await;
    }
    drop(rx);
    task.await.unwrap().unwrap();
    load_b.await.unwrap().unwrap();

    // The worker is torn down in the background; "a" then works as before.
    let answer = a
        .chat_completion(request("a", "Say hello.", 4, 0.0))
        .await
        .unwrap();
    assert!(answer.usage.completion_tokens > 0);
    assert!(!a.is_suspended());
}
