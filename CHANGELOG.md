# Changelog

All notable changes to Flarion. Format loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow SemVer-ish pre-1.0 rules (minor = feature add, patch = fix).

## Unreleased

### Added

- **Suspend and resume of running replies** (`suspend_replies`, off by default): when only a half-finished reply is in the way of another model, it pauses at a token boundary, frees its weights and context, and continues the same stream afterwards. With `parallel_slots > 1` all replies of the model pause and continue together.
- **`vram_wait_secs`**: wait for busy models instead of failing with 503.
- **`saved_state_max_mb`**: one RAM budget for all saved conversations. It replaces the fixed 256 MB limit per snapshot, above which long chats were never cached. Conversations now also survive eviction and idle unloads.
- **`cpu-dispatch` feature**: AVX-512 and AMX kernels, chosen at startup.
- **Faster AMX decode**: builds from this repository patch llama.cpp's AMX kernels (`patches/llama.cpp`, see README). A single reply on Qwen3-1.7B Q4_K_M went from 13.4 to 22.6 tok/s on a virtualized 4-core Xeon, with unchanged prompt speed. No effect on CPUs without AMX. Existing checkouts need `cargo clean --release -p llama-cpp-sys-2` once.
- **Faster sampling**: the two most common settings, greedy and `top_p` without `top_k` or penalties, no longer copy and sort the whole vocabulary for every token. Picking a token of Qwen3-1.7B takes 0.2 ms instead of 2.7 ms, and 0.04 instead of 0.9 ms when greedy. Seeds keep their meaning. With four users on a 4-core CPU the total throughput changed by about 1%, which is within the noise. GPUs, where sampling is a larger share of the time, were not tested.
- Speculative decoding while batching (`parallel_slots > 1`) and for sampled, grammar-constrained and penalized requests. Drafts grow up to 32 tokens while they are accepted.
- **Tool calling** for local models, OpenAI-compatible upstreams and Anthropic, streaming included.
- `stop` as a string, content part lists, `null` for defaults, `max_completion_tokens`, `frequency_penalty`, `presence_penalty`, the `developer` role and `stream_options.include_usage`.
- **`POST /v1/messages`**: Claude Code and Anthropic SDK clients work with every model and route. API keys are also accepted in the `x-api-key` header.
- `max_messages` (default 10000) and `max_request_mb` (default 4) in `[server]`. They replace the fixed limits of 100 messages and 1 MiB, which long agent sessions exceeded.

### Changed

- VRAM estimates come from the GGUF header and include the KV cache, and eviction frees only the missing amount. The old `file size × 1.2` was far too low for large contexts, so models that seemed to fit may now evict others.
- Requests without a `seed` use a random one instead of 0.
- Chat templates render through a Jinja engine and always get exactly one BOS token.
- llama-cpp-2 0.1.161.
- Cloud models get `temperature`, `top_p` and a token limit only if the client set them, or `max_tokens_cap` if the operator did. The filled-in defaults made newer OpenAI and Anthropic models refuse every request. `api.openai.com` gets the limit as `max_completion_tokens`.
- A provider's 400, 404, 413 and 422 reach the client as such, and a 429 as 429 with `Retry-After`. They were 500 and 502.
- `top_k` is passed on to Anthropic models. It was dropped without a word.
- Routes try the next target after any provider 4xx. A refused API key is logged as a warning.
- Parameters that cannot be honored get a `400` instead of being ignored. Malformed JSON bodies get an OpenAI-style error body.

### Fixed

- Two requests at once to a hybrid model such as LFM2 crashed the server on CPUs with AMX.
- `cpu-dispatch` builds failed with Rust 1.100 and newer, which changed the layout of the target directory.
- Stop sequences are found inside a token, and a partial one is no longer streamed.
- Closing the connection stops prompt reading and non-streaming generation. The model counts as busy until the work has really ended.
- A full KV cache in batching mode drops all idle conversations before it fails a request.
- A client that disconnects while its model loads no longer leaves that model stuck in loading until a restart.
- A model that is unloading keeps its VRAM reservation until the memory is free, so a new request cannot load a second copy next to it.
- JSON schemas with self-referencing or very deep `$ref` chains get a `400`. They could crash the server.
- Speculative decoding is off for recurrent and hybrid models, which cannot undo rejected drafts.
- With `parallel_slots > 1`, recurrent and hybrid models (and those with `swa_full = false`) copied a shared prompt prefix together with the other user's newest state, which leaked into the reply. They now share a prefix only when it matches completely.
- A stream that fails before its first output, for example because the prompt is too long, returns an HTTP error status instead of a 200 with an error event.
- Cloud streams that break off or report an error no longer end in a clean `[DONE]`.
- Streamed requests are recorded with their real token counts instead of 0.

## 0.11.0 — 2026-04-19

Completes the headless CLI surface and adds the branded splash banner and chat subcommand. No breaking changes from 0.10.0.

### Added

- **`flarion version`** — client + server version info with a branded splash banner rasterized from `assets/flarion-mark.svg` via `resvg` + unicode half-blocks. Gracefully falls back to an ASCII fallback (committed alongside the SVG) under `NO_COLOR`, `FLARION_ASCII=1`, or non-TTY stdout.
- **`flarion health`** — `/health` probe with latency.
- **`flarion gpu [<id>]`** — per-GPU inspection with optional id filter.
- **`flarion models list|show|load|unload|pin|unpin`** — full model-lifecycle surface, with confirmation prompts on destructive operations (skippable via `--yes`).
- **`flarion routes list|show`** — route configuration + hit counts.
- **`flarion requests tail [-n N] [--follow]`** — request log with optional SSE live streaming.
- **`flarion config show [--raw]`** and **`flarion config validate [-c path]`** — server-effective config (redacted by default) and local-file validation.
- **`flarion status --watch`** — 1 Hz refresh-in-place loop, Ctrl+C to exit.
- **`flarion chat "prompt"`** — one-shot chat, streams by default when stdout is a TTY (`--no-stream` to disable). Reads prompt from stdin with `-`.
- **`flarion chat --repl`** — interactive REPL with arrow-key history (persisted to `$XDG_DATA_HOME/flarion/chat_history` on Unix, `%LOCALAPPDATA%\flarion\chat_history` on Windows), slash commands (`/exit`, `/clear`, `/model <id>`, `/help`), and mid-stream Ctrl+C cancel.
- **`flarion completions <bash|zsh|fish|powershell>`** — shell completion script generator.

### Changed

- Endpoint resolution consolidated behind an `EndpointArgs` trait in `src/cli/resolve.rs` — no more per-command boilerplate.

### Internal

- New deps: `rustyline` (REPL input), `resvg` + `tiny-skia` + `fontdb` (SVG rasterization), `clap_complete` (shell completions).
- New client methods: `FlarionClient::chat_nonstream`, `chat_stream`, `stream_requests`.
- Baseline tests 400 → 417.

### Deferred (Phase 3)

- Full TUI dashboard (ratatui with tabs, command palette, live request log view).
- Dynamic value completion (model IDs in `flarion models unload <TAB>`).
- Light theme.

## 0.10.0 — 2026-04-18

First-class observability and control surface on top of Flarion's inference gateway.

### Added

- **Admin API at `/v1/admin/*`** (bearer-auth gated, same key as `/v1/*`):
  - `GET version`, `status`, `gpus`, `models`, `routes`, `config` (redacted), `requests?tail=N`
  - `GET requests/stream` — SSE stream of lifecycle events, with `Gap` events for lagged subscribers
  - `POST models/{id}/{load,unload,pin,unpin}` — 404 unknown, 409 busy, 200 on success
- **Request lifecycle tracking.** Every chat request emits `Started`/`Completed`/`Failed`/`Canceled` events into a 1000-entry ring buffer plus a `tokio::sync::broadcast` channel. Non-streaming and streaming paths both instrumented. Captures route/backend/matched-rule/fallback-count/duration/token counts. RAII guards keep counters balanced on panic and client disconnect.
- **Per-model in-flight counters.** Atomic per-backend, surfaced at `/admin/status` and `/admin/models`. Gates `unload` (returns 409 if in-flight > 0).
- **`flarion` subcommand dispatch.**
  - `flarion serve` — today's server (unchanged behavior, all existing flags preserved).
  - `flarion status [--url --api-key --endpoint --json --client-config]` — human or JSON snapshot.
  - `flarion endpoints list|add|remove|use|test` — manage named endpoints.
  - `flarion login <name>` — interactive first-run wizard.
  - `flarion -c file.toml` (no subcommand) — compat shim, routes to `serve` with a stderr deprecation warning.
  - Bare `flarion` — prints TUI-placeholder hint and exits with code 2.
- **Client library** (`src/cli/`): `FlarionClient` + `CachedClient` (1 s TTL + mutation invalidation) over `reqwest`. Error enum covers `Unreachable`/`Unauthorized`/`NotFound`/`Conflict`/`Timeout`/`Server`/`Decode`/`Stream`.
- **Endpoint config file.** `~/.config/flarion/config.toml` (Unix) or `%APPDATA%\flarion\config.toml` (Windows). Supports `${ENV_VAR}` interpolation and `api_key_cmd` shell-exec for password manager integration. Files are created 0600 on Unix.
- **Resolution precedence.** Flags → env vars (`FLARION_URL`, `FLARION_API_KEY`) → `--endpoint <name>` in client config → client-config `default` → local `flarion.toml` → loopback fallback `http://127.0.0.1:8080`.
- **`[admin]` config section** (additive, optional): `request_history_size` (default 1000).
- **Exit codes.** `0` success, `1` generic, `2` unauthorized, `3` unreachable, `4` not found, `5` conflict. Scripts can branch on these.
- **`CHANGELOG.md`** — you're reading it.

### Fixed

- `flarion serve` now actually mounts the admin router. The initial CLI split extracted `main()` verbatim and left the server using the non-admin `create_router`; admin routes were defined and unit-tested but 404'd against the real binary. Caught on first live walkthrough, fixed in the same release.

### Changed

- `create_router` and `create_router_with_admin` both delegate to a private `api_sub_router` helper, eliminating route-table duplication introduced earlier in the CLI branch.
- `ApiState` threads the optional admin handle through to chat request handlers. Sibling handlers (`list_models`, `health_check`) continue to extract `State<Arc<BackendRegistry>>` via `FromRef`.

### Test coverage

- Baseline 325 tests → **400 tests** (408 with `hf_cuda`), zero regressions.
- New: 11 admin API integration tests, 16 client HTTP tests (wiremock), 4 cache tests, 4 resolution tests, 9 endpoint-file tests, 3 status renderer tests, 3 CLI dispatch smoke tests, 3 chat-handler emission tests (non-streaming + streaming + no-admin).

### Deferred (Phase 2)

- Branded TUI dashboard (tabbed Overview / Models / GPUs / Routes / Requests / Chat), splash rasterized from `assets/flarion-mark.svg`.
- `flarion chat` streaming REPL.
- `flarion status --watch` and `flarion requests tail --follow`.
- Remaining read/mutation subcommands (`gpu`, `models list/show/load/unload/pin/unpin`, `routes`, `config show`).

### Upgrading

Drop-in for 0.9.x configs. No action required; admin endpoints become available automatically when you start `flarion serve`.

## 0.9.0 — Multi-GPU scheduling

See git log for detail. Explicit per-model `gpus = [0, 1, ...]` placement with tensor-parallel split, per-device VRAM budget overrides, best-fit auto-placement.

## 0.8.0 — LRU hot-swap, pinning, NVML auto-budget

## 0.7.0 — Lazy loading & VRAM budgets

## 0.6.0 — Streaming, worker-thread isolation, cancel-on-disconnect

## 0.5.0 — Secure defaults (breaking)

## 0.4.x — Cloud backends (OpenAI / Groq / Anthropic)

## Phase 1 — Multi-model config format
