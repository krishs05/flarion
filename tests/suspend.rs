//! Suspends a real model in the middle of a reply. Needs a small GGUF file:
//! `FLARION_TEST_GGUF=/path/model.gguf cargo test --release --test suspend`.
//! Passes without doing anything when the variable is not set.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use flarion::api::types::ChatCompletionRequest;
use flarion::config::{FlarionConfig, ModelConfig};
use flarion::engine::backend::Evictor;
use flarion::engine::llama::{LlamaBackend, LocalLimits};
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
    registry(&config, &limits, &Scheduler::new(vec![1000])).await
}

/// All models of `config`, 600 MB each.
async fn registry(
    config: &FlarionConfig,
    limits: &LocalLimits,
    scheduler: &Arc<Scheduler>,
) -> Arc<BackendRegistry> {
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

// ---- parallel slots ----
//
// The replies count upwards, so a token that is lost or sent twice shows up as
// a gap. Batched replies are not bit-identical between runs, so they are not
// compared with an uninterrupted one.

/// Everything flarion logs, to look at what happened inside the worker.
static LOG: Mutex<Vec<u8>> = Mutex::new(Vec::new());

struct LogWriter;

impl std::io::Write for LogWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        LOG.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// One of these tests at a time: they depend on what runs while.
static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Model "a" with parallel slots, model "b" with one, and memory for one model.
struct Slots {
    /// Distinguishes the log lines of this test.
    a: String,
    registry: Arc<BackendRegistry>,
    scheduler: Arc<Scheduler>,
    limits: LocalLimits,
    _alone: tokio::sync::MutexGuard<'static, ()>,
}

impl Slots {
    async fn new(name: &str, path: &str, slots: usize, server: &str) -> Self {
        let alone = ONE_AT_A_TIME.lock().await;
        let _ = tracing_subscriber::fmt()
            .with_env_filter("flarion=debug")
            .with_ansi(false)
            .with_writer(|| LogWriter)
            .try_init();
        let a = format!("a-{name}");
        let config: FlarionConfig = toml::from_str(&format!(
            "[server]\nsuspend_replies = true\nsuspend_min_run_secs = 1\nvram_wait_secs = 120\n{server}\n\
             [[models]]\nid = \"{a}\"\nbackend = \"local\"\npath = \"{path}\"\ncontext_size = 6144\n\
             gpu_layers = 0\nparallel_slots = {slots}\n{}",
            model("b", path)
        ))
        .unwrap();
        let limits = config.server.local_limits();
        let scheduler = Scheduler::new(vec![1000]);
        let registry = registry(&config, &limits, &scheduler).await;
        Self {
            a,
            registry,
            scheduler,
            limits,
            _alone: alone,
        }
    }

    fn start(&self, prompt: &str, max_tokens: u32) -> Running {
        self.start_with(prompt, max_tokens, serde_json::json!({}))
    }

    /// To "a", with the system prompt all of these tests share.
    fn request(
        &self,
        prompt: &str,
        max_tokens: u32,
        extra: serde_json::Value,
    ) -> ChatCompletionRequest {
        let mut body = serde_json::json!({
            "model": self.a,
            "messages": [
                {"role": "system", "content": system_prompt()},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    }

    fn start_with(&self, prompt: &str, max_tokens: u32, extra: serde_json::Value) -> Running {
        let request = self.request(prompt, max_tokens, extra);
        let a = self.registry.get(&self.a).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::channel(256);
        let (leave, mut left) = tokio::sync::oneshot::channel::<()>();
        let seen = Arc::new(AtomicUsize::new(0));
        let task = tokio::spawn({
            let seen = seen.clone();
            async move {
                let reply =
                    tokio::spawn(async move { a.chat_completion_stream(request, tx).await });
                let mut got = Got::default();
                loop {
                    let chunk = tokio::select! {
                        chunk = rx.recv() => chunk,
                        Ok(()) = &mut left => break,
                    };
                    let Some(chunk) = chunk else { break };
                    got.tokens = chunk.usage.map_or(got.tokens, |u| u.completion_tokens);
                    for choice in chunk.choices {
                        got.finished.extend(choice.finish_reason);
                        if let Some(text) = choice.delta.content {
                            got.text.push_str(&text);
                            seen.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                drop(rx);
                got.error = reply.await.unwrap().err().map(|e| e.to_string());
                got
            }
        });
        Running { task, seen, leave }
    }

    /// Counts from `from`, with exactly `max_tokens` tokens.
    fn count(&self, from: u32, max_tokens: u32) -> Running {
        self.start(&count_prompt(from), max_tokens)
    }

    /// Ask "b", which needs the memory of "a".
    fn ask_b(&self) -> tokio::task::JoinHandle<()> {
        let b = self.registry.get("b").unwrap();
        tokio::spawn(async move {
            let answer = b.chat_completion(request("b", "Say hello.", 12, 0.0));
            assert!(answer.await.unwrap().usage.completion_tokens > 0);
        })
    }

    async fn until_suspended(&self) {
        let a = self.registry.get(&self.a).unwrap();
        wait_for("suspended", || a.is_suspended()).await;
    }

    /// Log lines about this test's model that contain `what`.
    fn log(&self, what: &str) -> Vec<String> {
        let log = String::from_utf8_lossy(&LOG.lock().unwrap()).into_owned();
        log.lines()
            .filter(|l| l.contains(&format!("model_id={}", self.a)) && l.contains(what))
            .map(String::from)
            .collect()
    }
}

#[derive(Default, Debug)]
struct Got {
    text: String,
    finished: Vec<String>,
    tokens: u32,
    error: Option<String>,
}

impl Got {
    /// Ended because of `max_tokens`, once, without an error.
    fn assert_complete(&self, max_tokens: u32) {
        assert_eq!(self.error, None);
        assert_eq!(self.finished, ["length"], "{self:?}");
        assert_eq!(self.tokens, max_tokens);
    }

    fn assert_counts(&self, from: u32) {
        let text = self.text.rsplit("</think>").next().unwrap();
        let numbers: Vec<u32> = text
            .split(|c: char| !c.is_ascii_digit())
            .filter_map(|n| n.parse().ok())
            .collect();
        // The last one may be cut off by `max_tokens`.
        let whole = &numbers[..numbers.len().saturating_sub(1)];
        assert!(whole.len() > 10, "{text}");
        assert!(
            whole.iter().zip(from..).all(|(&n, expected)| n == expected),
            "{text}"
        );
    }
}

struct Running {
    task: tokio::task::JoinHandle<Got>,
    seen: Arc<AtomicUsize>,
    leave: tokio::sync::oneshot::Sender<()>,
}

impl Running {
    fn seen(&self) -> usize {
        self.seen.load(Ordering::Relaxed)
    }
}

async fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    for _ in 0..6000 {
        if done() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("not {what} within a minute");
}

/// Everyone has text and "a" has run long enough to be suspended.
async fn until_running(replies: &[Running]) {
    wait_for("answering", || replies.iter().all(|r| r.seen() >= 5)).await;
}

fn system_prompt() -> String {
    let rules = "You follow instructions exactly and never explain anything. ";
    rules.repeat(12)
}

/// Small models follow this reliably from three-digit numbers on.
fn count_prompt(from: u32) -> String {
    let (second, third) = (from + 1, from + 2);
    format!(
        "Count upwards from {from} in steps of one, separated by commas: {from}, {second}, {third}, and so on. Never stop. /no_think"
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn three_streams_pause_and_continue_together() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("three", &path, 3, "").await;
    let replies = [t.count(501, 200), t.count(101, 200), t.count(301, 200)];
    until_running(&replies).await;
    t.ask_b().await.unwrap();
    assert!(replies.iter().all(|r| !r.task.is_finished()));
    for (reply, from) in replies.into_iter().zip([501, 101, 301]) {
        let got = reply.task.await.unwrap();
        got.assert_complete(200);
        got.assert_counts(from);
    }
    let suspended = t.log("replies suspended");
    assert_eq!(suspended.len(), 1);
    assert!(suspended[0].contains("replies=3"), "{suspended:?}");
    assert_eq!(t.log("outcome=\"resumed\"").len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_that_is_being_read_pauses_too() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("reading", &path, 3, "").await;
    let replies = [t.count(501, 200)];
    until_running(&replies).await;
    // The minimum run time must be over, or the prompt is read by then.
    tokio::time::sleep(Duration::from_secs(1)).await;
    let filler = "The river runs past the old mill and on to the sea. ".repeat(270);
    let long = t.start(&format!("{filler}\n{}", count_prompt(301)), 100);
    wait_for("admitted", || t.log("KV prefix lookup").len() == 2).await;
    let b = t.ask_b();
    t.until_suspended().await;
    assert_eq!(long.seen(), 0, "its prompt was read before the pause");
    b.await.unwrap();
    let got = long.task.await.unwrap();
    got.assert_complete(100);
    got.assert_counts(301);
    for reply in replies {
        let got = reply.task.await.unwrap();
        got.assert_complete(200);
        got.assert_counts(501);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn one_client_leaves_during_the_pause() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("one-leaves", &path, 3, "").await;
    let [gone, second, third] = [t.count(501, 200), t.count(101, 200), t.count(301, 200)];
    let replies = [gone, second, third];
    until_running(&replies).await;
    let b = t.ask_b();
    t.until_suspended().await;
    let [gone, second, third] = replies;
    gone.leave.send(()).unwrap();
    assert_eq!(gone.task.await.unwrap().error, None);
    b.await.unwrap();
    for (reply, from) in [(second, 101), (third, 301)] {
        let got = reply.task.await.unwrap();
        got.assert_complete(200);
        got.assert_counts(from);
    }
}

/// Returns after "a" was unloaded in the middle of a pause.
async fn everyone_leaves(t: &Slots, streams: u32) {
    let replies: Vec<_> = (0..streams).map(|i| t.count(101 + 200 * i, 400)).collect();
    until_running(&replies).await;
    let b = t.ask_b();
    t.until_suspended().await;
    for reply in replies {
        reply.leave.send(()).unwrap();
        assert_eq!(reply.task.await.unwrap().error, None);
    }
    let a = t.registry.get(&t.a).unwrap();
    wait_for("unloaded", || !a.is_suspended()).await;
    b.await.unwrap();
    assert!(!a.model_info().loaded);
    // Only "b" holds memory.
    assert_eq!(t.scheduler.set(0).unwrap().total_reserved_mb(), 600);
}

#[tokio::test(flavor = "multi_thread")]
async fn all_clients_leave_during_the_pause() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("all-leave", &path, 3, "").await;
    everyone_leaves(&t, 3).await;

    let got = t.count(101, 60).task.await.unwrap();
    got.assert_complete(60);
    got.assert_counts(101);
    // The conversation came back from RAM: nearly all of the prompt is reused.
    let lookups = t.log("KV prefix lookup");
    let field = |name: &str| -> u32 {
        let (_, rest) = lookups[3].split_once(name).unwrap();
        rest.split(' ').next().unwrap().parse().unwrap()
    };
    assert_eq!(lookups.len(), 4);
    assert_eq!(
        field("cache_hit_tokens=") + 1,
        field(" prompt_tokens="),
        "{lookups:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_that_arrives_during_the_pause_is_answered_afterwards() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("arrives", &path, 3, "").await;
    let mut replies = vec![t.count(501, 200), t.count(101, 200)];
    until_running(&replies).await;
    let b = t.ask_b();
    t.until_suspended().await;
    replies.push(t.count(301, 200));
    b.await.unwrap();
    for (reply, from) in replies.into_iter().zip([501, 101, 301]) {
        let got = reply.task.await.unwrap();
        got.assert_complete(200);
        got.assert_counts(from);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_during_the_pause_ends_every_stream() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("shutdown", &path, 3, "").await;
    let mut replies = vec![t.count(501, 400), t.count(101, 400)];
    until_running(&replies).await;
    let b = t.ask_b();
    t.until_suspended().await;
    replies.push(t.count(301, 400)); // waits for the model
    tokio::time::sleep(Duration::from_millis(200)).await;
    let a = t.registry.get(&t.a).unwrap();
    let started = std::time::Instant::now();
    a.shutdown(Duration::from_secs(20)).await;
    for reply in replies {
        let got = reply.task.await.unwrap();
        assert!(got.finished.is_empty());
        assert!(got.error.unwrap().contains("shutting down"));
    }
    assert!(started.elapsed() < Duration::from_secs(3));
    b.await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn state_that_does_not_fit_is_not_suspended() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("refused", &path, 3, "saved_state_max_mb = 1").await;
    let replies = [t.count(501, 200), t.count(101, 200)];
    until_running(&replies).await;
    t.ask_b().await.unwrap();
    // "b" had to wait for both of them.
    for (reply, from) in replies.into_iter().zip([501, 101]) {
        assert!(reply.task.is_finished());
        let got = reply.task.await.unwrap();
        got.assert_complete(200);
        got.assert_counts(from);
    }
    assert!(t.log("replies suspended").is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_grammar_request_keeps_all_slots_running() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("grammar", &path, 3, "").await;
    let numbers = serde_json::json!({"response_format": {"type": "json_schema", "json_schema": {
        "name": "numbers",
        "schema": {"type": "array", "items": {"type": "integer"}, "minItems": 200}
    }}});
    let replies = [
        t.start_with("Count upwards from 1.", 150, numbers),
        t.count(101, 500),
    ];
    until_running(&replies).await;
    let b = t.ask_b();
    let [grammar, normal] = replies;
    let suspended_before = {
        let got = grammar.task.await.unwrap();
        let suspended = t.log("replies suspended").len();
        got.assert_complete(150);
        suspended
    };
    assert_eq!(suspended_before, 0);
    b.await.unwrap();
    let got = normal.task.await.unwrap();
    got.assert_complete(500);
    got.assert_counts(101);
}

#[tokio::test(flavor = "multi_thread")]
async fn replies_are_read_again_when_their_state_is_rejected() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("recompute", &path, 3, "").await;
    t.limits.saved_state.reject_restores();
    let replies = [t.count(501, 200), t.count(101, 200), t.count(301, 200)];
    until_running(&replies).await;
    t.ask_b().await.unwrap();
    for (reply, from) in replies.into_iter().zip([501, 101, 301]) {
        let got = reply.task.await.unwrap();
        got.assert_complete(200);
        got.assert_counts(from);
    }
    assert_eq!(t.log("outcome=\"recomputed\"").len(), 1);
}

/// A request to "a" whose client takes nothing until `read_all`. The channel
/// holds one chunk, so the reply soon waits for it.
struct Unread {
    rx: tokio::sync::mpsc::Receiver<flarion::api::types::ChatCompletionChunk>,
    task: tokio::task::JoinHandle<Result<(), flarion::error::EngineError>>,
}

impl Unread {
    fn new(t: &Slots, prompt: &str, max_tokens: u32) -> Self {
        let a = t.registry.get(&t.a).unwrap();
        let request = t.request(prompt, max_tokens, serde_json::json!({}));
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let task = tokio::spawn(async move { a.chat_completion_stream(request, tx).await });
        Self { rx, task }
    }

    async fn read_all(mut self) -> Got {
        let mut got = Got::default();
        while let Some(chunk) = self.rx.recv().await {
            got.tokens = chunk.usage.map_or(got.tokens, |u| u.completion_tokens);
            for choice in chunk.choices {
                got.finished.extend(choice.finish_reason);
                got.text.extend(choice.delta.content);
            }
        }
        got.error = self.task.await.unwrap().err().map(|e| e.to_string());
        got
    }
}

/// A reply of "b" that takes several times the minimum run time.
async fn long_answer_of_b(t: &Slots) {
    let b = t.registry.get("b").unwrap();
    let answer = b.chat_completion(request("b", &count_prompt(101), 400, 0.0));
    let answer = tokio::time::timeout(Duration::from_secs(60), answer)
        .await
        .expect("\"b\" hangs");
    assert_eq!(answer.unwrap().usage.completion_tokens, 400);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_finished_reply_nobody_reads_does_not_take_the_memory_back() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("finished-unread", &path, 3, "").await;
    let a = t.registry.get(&t.a).unwrap();
    let unread = Unread::new(&t, "Say hello.", 1);
    wait_for("admitted", || t.log("KV prefix lookup").len() == 1).await;
    long_answer_of_b(&t).await;
    assert!(a.is_suspended());
    assert!(t.log("replies continue").is_empty());

    // The model comes back for a request that needs it.
    let got = t.count(101, 60).task.await.unwrap();
    got.assert_complete(60);
    got.assert_counts(101);
    assert!(!unread.task.is_finished());
    unread.read_all().await.assert_complete(1);
}

#[tokio::test(flavor = "multi_thread")]
async fn running_replies_nobody_reads_do_not_take_the_memory_back() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("running-unread", &path, 2, "").await;
    let a = t.registry.get(&t.a).unwrap();
    let unread = [501, 301].map(|from| Unread::new(&t, &count_prompt(from), 200));
    wait_for("admitted", || t.log("KV prefix lookup").len() == 2).await;
    // Both slots are taken, so the model could do nothing for this one either.
    let waiting = t.count(101, 200);
    long_answer_of_b(&t).await;
    assert!(a.is_suspended());
    assert_eq!(t.log("replies suspended").len(), 1);

    let [first, second] = unread.map(|u| tokio::spawn(u.read_all()));
    for (reply, from) in [(first, 501), (second, 301), (waiting.task, 101)] {
        let got = reply.await.unwrap();
        got.assert_complete(200);
        got.assert_counts(from);
    }
    assert_eq!(t.log("replies suspended").len(), 1);
    assert_eq!(t.log("outcome=\"resumed\"").len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_during_the_pause_ends_a_reply_nobody_reads() {
    let Ok(path) = std::env::var("FLARION_TEST_GGUF") else {
        return;
    };
    let t = Slots::new("shutdown-unread", &path, 2, "").await;
    let unread = Unread::new(&t, &count_prompt(501), 200);
    wait_for("admitted", || t.log("KV prefix lookup").len() == 1).await;
    let b = t.ask_b();
    t.until_suspended().await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let started = std::time::Instant::now();
    let a = t.registry.get(&t.a).unwrap();
    a.shutdown(Duration::from_secs(20)).await;
    assert!(started.elapsed() < Duration::from_secs(3));
    let got = unread.read_all().await;
    assert!(got.finished.is_empty());
    assert!(got.error.unwrap().contains("shutting down"));
    b.await.unwrap();
}

/// Recurrent state is saved with the rest. Needs a hybrid model such as LFM2:
/// `FLARION_TEST_HYBRID_GGUF=/path/model.gguf`.
#[tokio::test(flavor = "multi_thread")]
async fn a_hybrid_model_pauses_and_continues() {
    let Ok(path) = std::env::var("FLARION_TEST_HYBRID_GGUF") else {
        return;
    };
    let t = Slots::new("hybrid", &path, 2, "").await;
    let replies = [t.count(501, 200), t.count(101, 200)];
    until_running(&replies).await;
    t.ask_b().await.unwrap();
    assert!(replies.iter().all(|r| !r.task.is_finished()));
    for (reply, from) in replies.into_iter().zip([501, 101]) {
        let got = reply.task.await.unwrap();
        got.assert_complete(200);
        got.assert_counts(from);
    }
    assert_eq!(t.log("outcome=\"resumed\"").len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn all_clients_of_a_hybrid_model_leave_during_the_pause() {
    let Ok(path) = std::env::var("FLARION_TEST_HYBRID_GGUF") else {
        return;
    };
    let t = Slots::new("hybrid-leave", &path, 2, "").await;
    everyone_leaves(&t, 2).await;
    let got = t.count(101, 60).task.await.unwrap();
    got.assert_complete(60);
    got.assert_counts(101);
}
