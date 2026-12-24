<p align="center">
  <img src="assets/flarion-mark.svg" alt="Flarion" width="180" />
</p>

<h1 align="center">Flarion</h1>

<p align="center">
  <strong>One binary. Every model. Zero compromise.</strong><br/>
  A Rust-native LLM inference gateway — local GGUF serving, cloud backends, smart routing, and production observability in a single process.
</p>

<p align="center">
  <a href="#quick-start"><img alt="license" src="https://img.shields.io/badge/license-MIT-0ea5e9?style=flat-square" /></a>
  <a href="#building"><img alt="rust" src="https://img.shields.io/badge/rust-edition%202024-orange?style=flat-square&logo=rust" /></a>
  <a href="#building"><img alt="cuda" src="https://img.shields.io/badge/cuda-optional-76b900?style=flat-square&logo=nvidia" /></a>
  <a href="#api"><img alt="openai compatible" src="https://img.shields.io/badge/api-OpenAI%20compatible-111?style=flat-square" /></a>
  <a href="#metrics"><img alt="prometheus" src="https://img.shields.io/badge/metrics-Prometheus-e6522c?style=flat-square&logo=prometheus" /></a>
</p>

---

## Contents

- [Why Flarion](#why-flarion)
- [Features](#features)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Local Models & File Formats](#local-models--file-formats)
- [Cloud Backends](#cloud-backends)
- [Smart Routing](#smart-routing)
- [CLI](#cli)
- [Dashboard UI](#dashboard-ui)
- [API](#api)
- [Streaming](#streaming)
- [Authentication](#authentication)
- [Operational Hardening](#operational-hardening)
- [Metrics](#metrics)
- [Building](#building)
- [GPU Support](#gpu-support)
- [Migration Guides](#migration-guides)
- [Roadmap](#roadmap)
- [License](#license)

---

## Why Flarion

Most teams either run **one model in one process** (llama.cpp server, Ollama) or reach for a **full-fat inference cluster** (vLLM, TGI). Flarion sits between them: **one process** that can serve **multiple local GGUF models** *and* **upstream cloud APIs** through the **same OpenAI-compatible endpoint**, with **routing**, **metrics**, **VRAM scheduling**, and **multi-GPU placement** built in.

**Designed for:** self-hosters, internal teams, lab workstations with one or more GPUs, and anyone who wants a production-grade control plane without a Kubernetes commitment.

## Features

| Area | What you get |
| --- | --- |
| **Local inference** | llama.cpp (`llama-cpp-2`) backend with GGUF weights, full GPU offload, multi-GPU tensor split, lazy loading, LRU eviction, model pinning. |
| **Suspend and resume** | A model can pause in the middle of a streamed reply, make room for another model, and continue the same stream afterwards. [Details](#suspending-replies). |
| **Cloud backends** | OpenAI, Groq, Anthropic — `backend = "openai" \| "groq" \| "anthropic"` behind the same API, with env-var interpolation for secrets. |
| **Smart routing** | Per-request rules (prompt length, streaming flag, headers, content regex) with ordered backend fallback. |
| **Observability** | Prometheus metrics: request counters, TTFT & duration histograms, VRAM budget/reservation gauges, eviction counters, build info. |
| **Security** | Bearer token auth, SSRF guards on cloud `base_url`, CORS allow-list, opt-in plaintext upstream, dedicated metrics listener. |
| **Multi-GPU** | Explicit `gpus = [N, M, ...]` tensor split, per-GPU VRAM budgets, best-fit auto-placement. |
| **Graceful ops** | Configurable shutdown grace, in-flight drain, cancel-on-disconnect for streams, worker-thread inference isolation. |
| **Dashboard** | First-party SvelteKit UI — chat, model registry, API tester, per-GPU VRAM view. |

## Quick Start

```bash
# 1. Build (CPU-only)
cargo build --release

# 2. Configure
cp flarion.toml my-config.toml
# edit [[models]].path to point at a .gguf file

# 3. Run
./target/release/flarion -c my-config.toml
```

Then:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"my-model","messages":[{"role":"user","content":"hello"}]}'
```

Launch the dashboard:

```bash
cd ui && npm install && npm run dev
# open http://localhost:5173 · point it at http://127.0.0.1:8080 in Settings
```

## Configuration

A minimal `my-config.toml`:

```toml
[server]
host = "127.0.0.1"
port = 8080

[[models]]
id      = "my-model"
backend = "local"
path    = "/models/my-model.gguf"
context_size = 4096
gpu_layers   = 99

[logging]
level = "info"

[metrics]
enabled = true
path    = "/metrics"
```

See `flarion.toml` for a complete, commented reference (routes, cloud backends, VRAM budgets, multi-GPU placement, per-model caps).

## Local Models & File Formats

`backend = "local"` uses **llama.cpp** under the hood and loads **GGUF** weights via `path = "…"`. Flarion does **not** natively read Hugging Face folders, `safetensors`, or PyTorch `.bin` checkpoints.

If your weights are not GGUF:

1. **Convert to GGUF** using the upstream [llama.cpp](https://github.com/ggerganov/llama.cpp) conversion and quantization tooling, then point `path` at the resulting file.
2. **Delegate inference** — run Ollama, LM Studio, vLLM, TGI, or any **OpenAI-compatible** server, and front it with a `[[models]]` entry using `backend = "openai"`, `base_url = "http://127.0.0.1:…"`, and the appropriate `upstream_model` / `api_key`.

**Long prompts.** If the formatted prompt exceeds the configured `batch_size` (default `512`), Flarion raises the effective batch size for that request up to `context_size` so the prompt fits in a single decode. No configuration change required for typical chat workloads.

## Cloud Backends

Declare cloud-hosted models alongside local ones:

```toml
[[models]]
id             = "gpt-4o"
backend        = "openai"
api_key        = "${OPENAI_API_KEY}"
upstream_model = "gpt-4o"           # optional; defaults to `id`
# base_url     = "https://openrouter.ai/api/v1"   # optional override
# timeout_secs = 300                              # optional

[[models]]
id             = "groq-llama-3.3-70b"
backend        = "groq"
api_key        = "${GROQ_API_KEY}"
upstream_model = "llama-3.3-70b-versatile"

[[models]]
id             = "claude-sonnet"
backend        = "anthropic"
api_key        = "${ANTHROPIC_API_KEY}"
upstream_model = "claude-sonnet-4-5-20250929"
```

Clients see only the local `id`. Each request's `model` field selects which configured backend serves it.

**Sampling values.** `temperature`, `top_p` and the token limit go upstream only if the client set them, because some newer models refuse any value. If the client sets no limit, an explicit `max_tokens_cap` is sent instead, so it still bounds the cost. Anthropic requires a limit (2048 when the client gives none) and gets `temperature` alone when a client sets both `temperature` and `top_p`. The limit is called `max_completion_tokens` for `api.openai.com` and `max_tokens` everywhere else.

## Smart Routing

A **route** is a client-facing model id that resolves to one of several backends based on request shape, with ordered fallback on failure:

```toml
[[routes]]
id                     = "chat"
first_token_timeout_ms = 5000

  [[routes.rules]]
  name     = "long-prompt"
  matchers = { prompt_tokens_gte = 4000 }
  targets  = ["cloud-long"]

  [[routes.rules]]
  name     = "streaming-default"
  matchers = { stream = true }
  targets  = ["local-qwen", "cloud-small"]

  [[routes.rules]]
  name     = "fallback"
  matchers = {}
  targets  = ["cloud-small"]
```

**Matcher keys** (all optional, AND-combined):

| Key | Type | Description |
| --- | --- | --- |
| `stream` | bool | matches request's `stream` flag |
| `prompt_tokens_gte` / `_lte` | u32 | approximate token count (`chars / 4`) |
| `message_count_gte` / `_lte` | u32 | number of messages |
| `has_system_prompt` | bool | whether any message has `role = "system"` |
| `content_regex` | string | regex matched against the last user message |
| `header_equals` | table | exact match on request headers |

**Fallback behavior.** On a timeout, a network error or any HTTP 4xx or 5xx from a provider the router tries the next target. Other errors surface immediately. If all targets fail and one of them found fault with the request itself (400, 404, 413, 422 or a context overflow), the client gets the first such error, otherwise a 502. A provider that refuses its API key is logged as a warning and counted with `reason="upstream_auth"`, since the next target hides it from clients. Streaming: the fallback window closes at the first chunk; mid-stream failures surface as an error.

**Response headers (non-streaming):**

- `X-Flarion-Route` — route id that served (or `direct`)
- `X-Flarion-Rule` — rule name that matched
- `X-Flarion-Backend` — the real backend that served
- `X-Flarion-Fallback-Count` — how many backends failed before this one

**Validation.** Route and model ids share one namespace; startup fails on collisions. Every route must include a catch-all (`matchers = {}`) rule.

## CLI

The `flarion` binary is both the server and a first-class client for inspecting and controlling a running server.

### Setup

```bash
# Save a named endpoint (interactive wizard, or --url directly)
flarion login home
# or:
flarion endpoints add home --url http://127.0.0.1:8080
flarion endpoints list
```

Endpoints persist in `~/.config/flarion/config.toml` (Unix) or `%APPDATA%\flarion\config.toml` (Windows). Secrets can come from env vars (`api_key = "${MY_KEY}"`) or a shell command (`api_key_cmd = "op read op://vault/flarion/key"`).

### Inspect

```bash
flarion status                     # human-readable snapshot
flarion status --watch             # refresh every 1s
flarion status --json | jq         # pipeable JSON
flarion gpu                        # all GPUs
flarion models list --loaded       # filter
flarion models show gemma-4-e2b    # detail view
flarion routes list
flarion requests tail -n 100 --follow   # live SSE stream
flarion config show                # effective server config, redacted
flarion version                    # client + server + features
```

### Mutate

```bash
flarion models load gemma-4-e2b
flarion models pin gemma-4-e2b
flarion models unload gemma-4-e2b --yes
```

### Chat

```bash
# One-shot, streams tokens as they arrive when stdout is a TTY
flarion chat "summarize transformers in one sentence" --model gemma-4-e2b

# Interactive REPL with arrow-key history and slash commands
flarion chat --repl --model gemma-4-e2b
# /exit · /clear · /model <id> · /help

# Pipe-friendly (forces non-streaming)
echo "how tall is Mt Everest?" | flarion chat - --model gemma-4-e2b --no-stream
```

### Scripting

All read commands accept `--json` with a deterministic schema. Exit codes:
`0` success, `1` generic, `2` unauthorized, `3` server unreachable, `4` not found, `5` conflict (busy / already-loaded).

### Shell completions

```bash
# bash
flarion completions bash > ~/.local/share/bash-completion/completions/flarion
# zsh
flarion completions zsh > ~/.zfunc/_flarion
# powershell
flarion completions powershell | Out-String | Invoke-Expression
```

See [CHANGELOG.md](CHANGELOG.md) for the full 0.11.0 changelog.

## Dashboard UI

A SvelteKit app under `ui/` provides:

- **Overview** — cluster status, request volume, TTFT p50/p95, per-GPU VRAM, evictions
- **Chat** — streaming OpenAI-compatible chat with model selector, sampling popover, abortable streams, persistent history
- **Models** — registry with loaded / pinned / lazy chips, per-model VRAM bar, aggregate budget utilization
- **API Tester** — `/health`, `/v1/models`, and `/v1/chat/completions` sandboxes
- **Settings** — endpoint, sampling defaults, local data management

See [`ui/README.md`](ui/README.md) for run & build instructions.

## API

OpenAI-compatible surface:

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | Chat completions (streaming + non-streaming) |
| `POST` | `/v1/messages` | The same in the format of the [Anthropic Messages API](#anthropic-messages-api) |
| `GET`  | `/v1/models` | List loaded models |
| `GET`  | `/health` | Liveness check (always public) |
| `GET`  | `/metrics` | Prometheus exposition (when enabled) |

**Tool calling.** `tools`, `tool_choice` and `parallel_tool_calls` work for local and cloud models, streaming included. Local models need a chat template with tool support and must write calls as `<tool_call>{...}</tool_call>` (Hermes, Qwen) or bare JSON (Llama 3.x). `tool_choice` `"required"` or a named function constrains a local model by grammar to exactly one call.

Parameters that Flarion cannot honor (`n > 1`, `logprobs`, image or audio content, ...) get a `400` instead of being ignored.

**Upstream errors.** A provider's 400, 404, 413 and 422 reach the client with their status, message and code, and a 429 with its `Retry-After`. Refused credentials become a 502 without the provider's text, which can quote the key. Everything else is an opaque 502.

### Anthropic Messages API

`/v1/messages` lets Anthropic SDK clients and Claude Code use any model or route of Flarion, with streaming, tools and the same limits, rules and metrics as `/v1/chat/completions`:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=your-flarion-key   # any text if api_keys is empty
claude --model qwen3-coder                  # an id from [[models]] or [[routes]]
```

Coding agents need more than the defaults:

- Set `context_size` to at least `32768`. The first request of Claude Code is about 49 KB, and the default context of 4096 tokens cannot hold it. A prompt that is too long gets the error that tells such clients to compact the conversation.
- Claude Code asks for up to 32000 tokens per reply. `max_tokens_cap` (default 8192) shortens that silently.
- On a CPU, reading that first prompt takes minutes: about 3 for its 12,000 tokens with a 1.7B model on 4 cores. The stream sends a `ping` every 10 seconds meanwhile. Later requests of the conversation reuse the prompt, and new conversations in the same directory reuse the system prompt and the tools.
- Small models handle a large set of tools poorly.

Not supported: images and documents, server tools such as web search, and `/v1/messages/count_tokens` (404). Other fields are ignored, among them `thinking`, `cache_control` and `output_config` with its structured outputs. A reply that opens with `<think>` text gets a `thinking` block.

**Anthropic models.** Requests to a `backend = "anthropic"` model are translated as well, so prompt caching, thinking and beta features are lost and long sessions cost more than a direct connection. Assistant turns that hold nothing but thinking are left out. Flarion logs one warning per model.

## Streaming

Failures that happen before the first output are ordinary HTTP errors: Flarion holds the status line back until there is output, for at most 5 seconds, or half a second once the model has started on a long prompt. Later failures arrive as an SSE `error` event, without `[DONE]`.

v0.6.0 switched to true token-by-token streaming. Chunks arrive progressively as tokens are generated, matching the OpenAI streaming contract. OpenAI SDK, LangChain, raw SSE parsers — all work unchanged.

**Cancel-on-disconnect.** If the HTTP connection drops mid-stream, Flarion aborts generation within ~1 token between decodes. Saves GPU cycles under flaky-client traffic. Canceled requests increment `flarion_requests_total{status="canceled"}`.

## Authentication

Flarion accepts unauthenticated requests by default — convenient for local development. To require auth, add keys to `[server]`:

```toml
[server]
api_keys = ["${FLARION_KEY_DEV}", "${FLARION_KEY_TEAM}"]
```

When `api_keys` is set:

- All `/v1/*` endpoints require `Authorization: Bearer <key>` or `x-api-key: <key>` matching one of the configured keys.
- `/health` stays open so monitoring / load balancers can probe.
- Missing or invalid keys return `401` with an OpenAI-style error body, or an Anthropic-style one under `/v1/messages`.

Keys are compared in constant time.

## Operational Hardening

### Authentication posture

Flarion refuses to start when all three are true:

- Server binds to a non-loopback interface (e.g. `host = "0.0.0.0"`)
- `[server].api_keys` is empty
- `[server].allow_unauthenticated` is not set to `true`

Fix by setting one of:

```toml
[server]
api_keys = ["${FLARION_KEY}"]        # preferred
# OR
allow_unauthenticated = true         # only if an upstream proxy handles auth
```

Loopback binds (`127.0.0.1`, `::1`, `localhost`) retain today's open-by-default behavior for dev UX and emit a warning at startup.

### CORS

- Empty `cors_origins` + loopback bind → permissive for dev.
- Empty list + public bind → all cross-origin requests denied.
- Explicit list wins:

  ```toml
  [server]
  cors_origins = ["https://app.example.com", "https://staging.example.com"]
  ```

### SSRF protection on cloud backends

`base_url` on `openai` / `groq` / `anthropic` entries is validated at startup. Plaintext `http://`, loopback hosts, link-local, and RFC-1918 private ranges are rejected by default. Override for legitimate dev use:

```toml
[server]
allow_plaintext_upstream = true      # enables http://, 127.0.0.1, 192.168.x.x, etc.
```

### Dedicated metrics listener

Move `/metrics` off the main listener to bypass auth for Prometheus scrapers on a trusted interface:

```toml
[metrics]
enabled = true
bind    = "127.0.0.1:9091"
```

### Request limits

```toml
[server]
max_messages   = 10000   # default
max_request_mb = 4       # default, per request body
```

Long agent sessions fit into this. Raise `max_request_mb` only if your clients need it:

- A local model tokenizes the whole prompt before it can tell that it is too long, and all other requests to that model wait meanwhile. On 4 CPU cores a prompt of 4 MB took 1.7 seconds, or 6.5 with unusual text such as one repeated letter. With a limit of 32 it was up to 37 seconds. If this takes longer than half a second, a streaming client gets the error as an event in the stream instead of a `400`.
- On a public address the limit also bounds the memory of one request. Most need a few times the size of their body, but JSON made of tiny values can need about 70 times as much, or 270 MB at the default.

### Per-model request caps

Each `[[models]]` entry can override the global 8192 `max_tokens` ceiling:

```toml
[[models]]
id             = "gpt-5.4-long"
backend        = "openai"
api_key        = "${OPENAI_API_KEY}"
max_tokens_cap = 16384
```

Requests above the effective cap are silently clamped.

### Graceful shutdown

On SIGTERM / Ctrl+C the server stops accepting connections and waits for in-flight inferences to finish:

```toml
[server]
shutdown_grace_secs = 30
```

- `0` — abort all in-flight; streams terminate abruptly.
- `1..=3600` — wait up to N seconds, then abandon workers and exit.
- Default `30`. Values above `3600` are clamped with a startup warning.

### Lazy loading & VRAM budgets

Mark rarely-used models with `lazy = true`; combine with `[server].vram_budget_mb` to declare more local models than fit in VRAM:

```toml
[server]
vram_budget_mb = 22000               # or "auto" (NVML, minus headroom)

[[models]]
id           = "small"
backend      = "local"
path         = "/models/qwen3-8b-q4.gguf"
gpu_layers   = 99
context_size = 8192

[[models]]
id           = "big"
backend      = "local"
path         = "/models/llama3-70b-q4.gguf"
gpu_layers   = 99
context_size = 8192
lazy         = true                  # loaded on first request
```

- First request to a lazy model pays a 3–10 s cold-start cost.
- If loading would exceed the budget, Flarion evicts the least-recently-used unpinned, non-busy model. If no candidate exists (all pinned or all busy), the request returns 503 with `Retry-After: 5`.
- VRAM footprint is computed from the GGUF header (offloaded weights, KV cache for `context_size`, compute buffers) unless `vram_mb` overrides it.
- Conversations survive an eviction: their KV state stays in RAM and is used again when the model returns, so a follow-up does not read the whole history again. `saved_state_max_mb` (default 2048) limits this memory across all local models.
- `vram_wait_secs = N` makes a request wait for busy models instead of failing at once.

### Suspending replies

Two models that do not fit together, and one of them is busy writing a long answer. By default the other request gets a 503. With `suspend_replies`, Flarion pauses the answer, runs the other model, then continues:

```toml
[server]
vram_budget_mb       = 22000
suspend_replies      = true
suspend_min_run_secs = 10    # a model runs at least this long before it can be paused
vram_wait_secs       = 60    # default with suspend_replies
```

1. The running reply stops at a token boundary. Its KV state moves to RAM, its context and weights are freed.
2. The other model loads and answers.
3. Once that model is idle (or has itself run for `suspend_min_run_secs`), the first one loads again, its state is copied back, and the reply continues on the same connection. The client sees a pause, no error and no repeated text.

With one slot the reply comes out as if it had never been interrupted, sampled replies included, because the sampler state is kept too. If the saved state cannot be restored, the conversation is read again from its tokens and `flarion_reply_suspends_total{outcome="recomputed"}` counts it.

A reply is not suspended when it uses a grammar (`response_format` or a forced tool call), when its model is pinned, or when its state would exceed `saved_state_max_mb`. With one slot it is not suspended either while its prompt is still being read or while its client has stopped reading the stream. The other request then waits up to `vram_wait_secs`. Non-streaming replies can be suspended as well and count the pause against the 300 s request timeout.

With `parallel_slots > 1` all replies of a model pause and continue together:

- Prompts that are still being read pause too, and new requests that arrive during the pause wait until the model is back.
- One request with a grammar keeps the whole model running until that request is done.
- The state of all slots moves to RAM as one block, in which a prompt prefix shared between slots is stored once. It has to fit into `saved_state_max_mb`; if it does not, cached conversations of idle slots are dropped first.
- A paused model takes the memory back only when it has something to compute. A reply whose client has stopped reading does not count; it continues once the client reads again.
- Every reply continues correctly from the same token, but batched output is not guaranteed to be bit-identical between runs, paused or not.

## Metrics

Enable Prometheus exposition:

```toml
[metrics]
enabled = true
path    = "/metrics"
```

#### Counters

- `flarion_requests_total{route, backend, status}`
- `flarion_route_rule_matches_total{route, rule}`
- `flarion_fallbacks_total{route, from_backend, to_backend, reason}`
- `flarion_route_exhausted_total{route}`
- `flarion_model_loads_total{model, result}` — `{success, over_budget, load_failed}`
- `flarion_model_evictions_total{gpu, model, reason}`
- `flarion_model_unloads_total{model, result}`
- `flarion_reply_suspends_total{model, outcome}` — `{resumed, recomputed, refused, client_gone, failed}`
- `flarion_saved_state_skipped_total`

#### Histograms

- `flarion_first_token_seconds{route, backend}`
- `flarion_request_duration_seconds{route, backend}`
- `flarion_prompt_tokens{route, backend}`
- `flarion_completion_tokens{route, backend}`
- `flarion_reply_suspended_seconds`

#### Gauges

- `flarion_build_info{version}`
- `flarion_vram_budget_mb{gpu}`
- `flarion_vram_reserved_mb{gpu, model}`
- `flarion_backend_poisoned{model}`
- `flarion_saved_state_bytes`

## Building

```bash
# CPU-only
cargo build --release
```

Requires Rust edition 2024. Build produces `target/release/flarion` (`.exe` on Windows).

This single binary uses AVX2. On CPUs with AVX-512 or AMX, prompts are read about twice as fast with:

```bash
cargo build --release --features cpu-dispatch
```

It builds llama.cpp's CPU code once per instruction set and picks the best one at startup, so the same build runs on old and new CPUs. The binary then needs the `libggml*` and `libllama*` files next to it: copy them along when you deploy, and do not use `cargo install`. Tested on Linux only.

### Patched AMX kernels

Builds from this repository compile llama.cpp with a changed copy of one file, `ggml-cpu/amx/mmq.cpp`. It reads weights ahead of time, which makes replies faster on CPUs with AMX, and fixes a crash when a hybrid model such as LFM2 answers two requests at once. On other CPUs nothing changes. `patches/llama.cpp/` holds the copy, the readable diff (`amx-mmq.patch`) and the CMake script that swaps the file in. `.cargo/config.toml` passes that script to CMake, so the crate in the cargo registry stays as it is.

- **After updating from an older checkout**, cargo does not notice that llama.cpp needs a rebuild. Run `cargo clean --release -p llama-cpp-sys-2` once (without `--release` for debug builds). `cpu-dispatch` builds for x86-64 Linux warn `AMX patch missing or outdated` when this was forgotten.
- **Going back to a version without `patches/`** in the same target directory stops with `could not find requested file: .../overlay.cmake`, because CMake remembers the script. Run the same `cargo clean` command there. After a `cpu-dispatch` build use `cargo clean` without `-p`, since old versions fail on library links that `-p` leaves behind. If two checkouts share one `CARGO_TARGET_DIR`, the older one builds without an error but keeps the patched kernels, so give each its own directory when you compare speeds.
- **Without the patch**: `cargo install --git`, builds started outside the repository, CMake older than 3.19 and builds with your own `CMAKE_PROJECT_INCLUDE` get the original file. They still work, except `cpu-dispatch` with Rust 1.100 or newer: there the script also creates a directory that `llama-cpp-sys-2` expects and cargo no longer makes.
- **New `llama-cpp-sys-2` version**: the build stops with `llama.cpp changed, renew patches/llama.cpp` if the original file is a different one. Then, from the repository root:

  ```bash
  orig=$(ls ~/.cargo/registry/src/*/llama-cpp-sys-2-NEW_VERSION/llama.cpp/ggml/src/ggml-cpu/amx/mmq.cpp)
  patch -o patches/llama.cpp/mmq.cpp "$orig" patches/llama.cpp/amx-mmq.patch   # resolve rejects by hand
  diff -u --label a/ggml/src/ggml-cpu/amx/mmq.cpp --label b/ggml/src/ggml-cpu/amx/mmq.cpp \
      "$orig" patches/llama.cpp/mmq.cpp > patches/llama.cpp/amx-mmq.patch
  sha256sum "$orig"   # goes into FLARION_MMQ_SHA256 in overlay.cmake
  ```

  After this and any other change in `patches/llama.cpp/`, raise `GGML_FLARION_PATCH` in `.cargo/config.toml`, which makes cargo rebuild llama.cpp. Raise the number in `flarion-amx-patch-N` in `mmq.cpp` with it and run the `diff` command once more: the `AMX patch` warning compares the two, and `cargo test` fails if they differ. Nothing notices when you raise neither.

### GPU Support

```bash
# CUDA (NVIDIA)
cargo build --release --features cuda
```

The `cuda` feature links llama.cpp against your local CUDA toolkit. Match your toolkit version to what `llama-cpp-sys` expects; see `.cargo/config.toml` for any pinned `CUDA_PATH`.

**Windows runtime:** prepend the toolkit `bin` to `PATH` so CUDA DLLs (e.g. `cublas64_*.dll`) resolve:

```powershell
$env:Path = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin;" + $env:Path
.\target\release\flarion.exe -c my-config.toml
```

**If `cargo build` fails with "Access denied" replacing `flarion.exe`:** stop the running process, or build into a separate tree:

```powershell
cargo build --release --features cuda --target-dir target/cuda-release
.\target\cuda-release\release\flarion.exe -c my-config.toml
```

## Migration Guides

### From 0.8.x → 0.9.0 — multi-GPU scheduling

All additive; single-GPU configs run unchanged.

1. **Explicit placement.** Add `gpus = [0]` (or `[1]`, etc.) to any `[[models]]` entry to pin it.
2. **Tensor-parallel split.** For models bigger than any single GPU's VRAM, use `gpus = [0, 1, 2, ...]`. Flarion invokes `llama-cpp-2` with `with_devices(&[...]) + with_split_mode(LlamaSplitMode::Layer)`.
3. **Mixed hardware.** Set `vram_budget_overrides = { 0 = N, 1 = M }` in `[server]` to give specific GPUs different budgets.
4. **Auto-placement.** Leave `gpus` unset (or `[]`) to let Flarion pick the GPU with the most free budget at first load. Decision is sticky for the model's lifetime (reset on unload).

Metric label changes: `flarion_vram_budget_mb`, `flarion_vram_reserved_mb`, and `flarion_model_evictions_total` all gained a `gpu` label.

### From 0.7.x → 0.8.0 — LRU hot-swap, pinning, NVML auto-budget

- Set `vram_budget_mb = "auto"` (+ `vram_budget_headroom_mb = 2048`) to derive the budget from NVML at startup.
- Mark always-on models with `pin = true`. Flarion refuses to start if pinned local models exceed the budget.
- When a lazy model's load would exceed the budget, Flarion now **evicts** the LRU unpinned non-busy model instead of returning 503.
- 503 `model_unavailable` now carries `Retry-After: 5`; OpenAI-compatible clients retry automatically.
- New metrics: `flarion_model_evictions_total`, `flarion_model_unloads_total`.

### From 0.6.x → 0.7.0 — lazy loading & VRAM budgets

Opt-in; default behavior identical to 0.6.x.

1. Set `[server].vram_budget_mb` to your GPU's usable VRAM.
2. Mark infrequently-used models with `lazy = true`.
3. Lazy models pay a 3–10 s cold-start on first hit.
4. Budget exceedance → 503 `model_unavailable`.

New metrics: `flarion_vram_budget_mb`, `flarion_vram_reserved_mb{model}`, `flarion_model_loads_total{model, result}`.

### From 0.5.x → 0.6.0 — streaming & worker-thread isolation

No API/config breaks, but:

- Streaming is now truly token-by-token (was batched in 0.5.x).
- New: `[server].shutdown_grace_secs` (default 30).
- New metrics: `flarion_requests_total{status="canceled"}`, `flarion_backend_poisoned{model}`.
- Internal `unsafe impl Send/Sync` for `LlamaBackend` removed in favor of a worker-thread model.

### From 0.4.x → 0.5.0 — secure defaults **(breaking)**

- Empty `api_keys` on a public bind **refuses to start**. Set `api_keys = [...]` (recommended) or `allow_unauthenticated = true`.
- `base_url` on cloud models is validated; `http://`, loopback, and private-range URLs require `allow_plaintext_upstream = true`.
- CORS is no longer permissive on public binds — configure `cors_origins`.

Loopback deployments are unaffected.

### From Phase 1 — multi-model config format

```diff
- [model]
+ [[models]]
  id = "my-model"
+ backend = "local"
  path = "/models/my-model.gguf"
  context_size = 4096
  gpu_layers = 99
```

## Roadmap

Upcoming features, in rough dependency order. Each is designed and tracked as its own spec; see individual release notes for details as they ship.

- **HF / safetensors backend.** A second first-class local backend built on [Candle](https://github.com/huggingface/candle), serving Hugging Face-native safetensors models without GGUF conversion. Launch coverage: Llama 3.x, Qwen 2.5/3, Mistral, Gemma 2 / 3 / 4-dense, Phi-3 / Phi-4. Supports bf16/fp16 and GGUF-flavor Q4 / Q8 quantization, local paths and HF Hub auto-download, LoRA adapter loading, and tensor-parallel multi-GPU. Runs alongside the llama.cpp backend — both remain first-class.
- **Prefix / paged KV cache.** Gateway-level LRU of KV cache pages keyed by token-hash, so shared prompt prefixes (system prompts, few-shots, RAG context) skip prefill entirely. Large first-token latency win for workloads with repeated context.
- **Continuous batching.** Token-interleaved scheduler that packs requests from many concurrent clients into a single decode pass. Targets the throughput gap against vLLM/TGI at concurrency > 4.
- **Speculative decoding.** Per-model draft/target pairing (`draft_model = "..."`) for 2–3× tokens/sec on most workloads. Rust's low-latency verify-and-accept loop is a genuine advantage here.
- **Finetuning.** In-process LoRA finetuning on the HF backend, single- and multi-GPU. Trained adapters load directly into the inference path — same binary, same weights, closed dev loop.

Positioning stays the same: single binary, every model, production observability. New features extend that surface; they don't fork it.

## License

[MIT](LICENSE)
