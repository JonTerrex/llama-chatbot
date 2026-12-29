# Contract between orchestrator and LLM providers

Originally written in Spanish; translated in December 2026.

> **Note:** user-facing messages (the error message texts emitted by the services) are still in Spanish for now; the examples show them as the services emit them today.

> **Status:** reviewed draft (Phase 1). Already implementing this contract, **without streaming**: the **mock** provider (`src/providers/mock/`), the **orchestrator** (`src/orchestrator/`) and the GPU provider **llama-local** (`src/providers/llama_local/`, section 10b). Streaming (SSE, section 5) is still pending.
> **Verification marks:** ✅ verified with a source · ⚠️ own convention or indirect evidence · ❓ pending decision · no mark: decision made.

## 1. Principles

1. **OpenAI compatibility** as the common language: all services speak the same format (`/v1/chat/completions`).
2. **Optional, isolated extensions.** Everything non-standard travels in fields prefixed with `x_` (`x_metrics`, `x_debug`, `x_provider`). They are optional, only appear when they apply, and removing them must not change anything standard. If they cause problems with some client, they are removed.
3. **"Dumb" providers:** they receive `messages`, generate, return. They do not touch a database or decide the system prompt.
4. **Streaming by design:** the design goal is for every provider to support `stream: true` and `stream: false`. Today none implements streaming: with `stream: true`, the providers (and the orchestrator) return `501 streaming_not_supported` (section 6).

## 2. Services and endpoints

| Service | Endpoints |
|---|---|
| **Orchestrator** | `POST /v1/chat/completions`, `GET /v1/models`, `GET /health` |
| **Provider** (local, mock, online) | `POST /v1/chat/completions`, `GET /health` |
| **Mock** (development only) | the provider's + `GET /debug/requests` |

## 3. Request

`POST /v1/chat/completions`

```json
{
  "model": "llama3-8b-local",
  "messages": [{"role": "user", "content": "Hola"}],
  "stream": false,
  "temperature": 0.7,
  "max_tokens": 256
}
```

- Parameter set: `model`, `messages`, `stream`, `temperature`, `max_tokens`.
- Unsupported parameters (`top_p`, `n`, etc.) **are ignored**, not rejected with `400`: OpenAI-compatible clients send many of them and rejecting them would break those clients. The orchestrator logs a warning when it drops one; the mock ignores them silently.
- `messages[].role` ∈ `system`, `user`, `assistant`, and `content` is text. ⚠️ A `content` in the form of a list of parts, or the roles `developer`/`tool`, return `400` for now (see section 11).

## 4. Non-streaming response

```json
{
  "id": "chatcmpl-<uuid>",
  "object": "chat.completion",
  "created": 1762170000,
  "model": "llama3-8b-local",
  "choices": [
    {"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}
  ],
  "usage": {"prompt_tokens": 42, "completion_tokens": 128, "total_tokens": 170},
  "x_metrics": {
    "tokens_per_s": 27.4,
    "latency_s": 4.7,
    "vram_peak_mb": 5900,
    "vram_reserved_mb": 6050
  }
}
```

- `usage` is **standard and tokens only**. ✅ The names `prompt_tokens`, `completion_tokens` and `total_tokens` match the sample output of the OpenAI Cookbook (section 12). The mock **simulates** them by counting words: stable figures, not real tokens.
- `x_metrics` is optional. Each key appears **only if it applies**: `vram_*` only in GPU providers; the mock and the online ones do not send them. `tokens_per_s` is omitted when `latency_s`, rounded to milliseconds, is 0: there is no meaningful speed to report.
- `x_metrics` keys: `latency_s`, `tokens_per_s`, `vram_peak_mb` and `vram_reserved_mb` (English and snake_case, consistent with `usage`). Whoever consumes them must tolerate their absence.
- Change from today: `tokens_prompt` and `tokens_generados` become `usage.prompt_tokens` and `usage.completion_tokens`.

## 5. Streaming (SSE)

`stream: true` → `Content-Type: text/event-stream`. Sequence (the request includes `stream_options: {"include_usage": true}` to receive the final chunk):

1. First chunk: `delta` with `{"role": "assistant"}`.
2. Text chunks: `choices[0].delta.content`.
3. Last text chunk: empty `delta` and `finish_reason` (`stop` or `length`).
4. **Final metrics chunk** (only if the client sent `stream_options: {"include_usage": true}`): `choices: []`, plus `usage` and `x_metrics`. ✅ This is OpenAI's behavior: the `usage` chunk is emitted only when requested, and its `choices` is always an empty array (section 12).
5. `data: [DONE]`.

```
data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Ho"},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":42,"completion_tokens":128,"total_tokens":170},"x_metrics":{"tokens_per_s":27.4}}

data: [DONE]
```

- **Providers:** follow the standard to the letter and emit the final chunk only if they receive `stream_options.include_usage`. Without it, the stream ends with the `finish_reason` chunk and `[DONE]`.
- **Orchestrator → providers:** the orchestrator **always** requests `include_usage` from the providers, to get the metrics. ❓ What it forwards to the client when the client did not request it (proposal: forward the chunk only if requested, and have our own UI always request it).
- **Why it is not always emitted:** OpenAI warns that code reading `choices[0]` must first check that it is not the `usage` chunk, which comes with an empty `choices` (section 12). Always emitting it, as the previous version of this document proposed, would break clients that did not request it.
- ⚠️ With `include_usage` active, OpenAI includes `"usage": null` in the rest of the chunks; the example above does not show it. Detail to decide when implementing streaming.
- Parked for Phase 2: time to first token, and how tokens/s is measured with `TextIteratorStreamer` in `transformers`.

## 6. Errors

OpenAI format plus an optional extension. ✅ The four fields `message`, `type`, `param` and `code` are required in OpenAI's schema; `param` and `code` may be `null` (section 12).

```json
{
  "error": {
    "message": "El proveedor 'llama3-8b-local' no está disponible.",
    "type": "provider_error",
    "param": null,
    "code": "provider_unavailable",
    "x_provider": {"name": "llama3-8b-local"}
  }
}
```

| Situation | HTTP | `code` |
|---|---|---|
| Malformed request | 400 | `invalid_request` |
| Unknown `model` | 404 | `model_not_found` |
| The provider responds `400` with `context_length_exceeded` | 400 | `context_length_exceeded` (`type: "invalid_request_error"`, `param: "messages"`) |
| With memory, the system and the new message do not fit even if the whole history is dropped (detected by the orchestrator, without calling the provider; see memory contract, 4.2) | 400 | `context_length_exceeded` |
| The provider responds `503` with `provider_unavailable` (it is loading or its load failed) or with `insufficient_vram`, and the orchestrator translates it into its own `503` | 503 | the same `code` (`type: "provider_error"`) |
| The provider responds `500` with `inference_error` | 502 | `provider_error` (the provider's `code` goes in the message) |
| Connection failure or invalid response from the provider; any other non-2xx status, a (status, `code`) pair that does not match the ones above, or an error body that is not JSON | 502 | `provider_error` |
| The provider does not respond in time | 504 | `provider_timeout` |

- ⚠️ The code table is **our own proposal**. 502 and 503 match OpenRouter's practice, but it is not an OpenAI standard.
- **Provider errors the orchestrator propagates** ⚠️: only the (status, `code`) pairs in a fixed allowlist: `400 context_length_exceeded` and `503 insufficient_vram` / `provider_unavailable`. From the provider's body **only** `error.code` is read; `message`, `param`, `type` and `x_provider.state` never reach the client or the log. The message to the client is built by the orchestrator, and `x_provider` carries only `{"name": <modelo>}`. A WARNING is logged with the model, the status and the `code`; a `code` outside the list is not logged, because it is provider text. With `x_conversation_id`, a provider error saves nothing (memory contract, 4.2 step 4).
- The `400 context_length_exceeded` that the orchestrator itself generates when trimming the history (row above) uses the same `code`, `type` and `param` as the propagated one, but does **not** carry `x_provider`: the provider never received the request.
- `type`: `invalid_request_error` for malformed requests ✅ (value OpenAI returns in its real errors) and `provider_error` for provider failures ⚠️ (own convention).
- `param` names the field that failed (for example `messages`) or is `null`; never a position inside the body. With unparseable JSON, FastAPI reports the position of the failure and the mock discards it (covered by a test).
- Nonexistent routes or methods (404/405) use the same `error` object, with `code: null` ✅ (OpenAI also returns `code: null` when there is no code).
- **Temporary, in the mock, the orchestrator and llama-local:** `stream: true` returns `501` with `code: "streaming_not_supported"` and `type: "provider_error"` until streaming is implemented. ⚠️ The orchestrator responds this way without forwarding anything to the provider. In llama-local it is evaluated before the state (section 10b).
- `x_provider.state` ∈ `loading`, `failed`: emitted by llama-local in its `503 provider_unavailable` (section 10b). The orchestrator does not forward it: its `x_provider` carries only `name`. ❓ final list of states.
- **Errors in the middle of a stream** (the HTTP status is already 200): a `data:` chunk is sent with the same `error` object and the stream is closed with `data: [DONE]`. ⚠️ **Own convention inspired by OpenRouter**, which uses a top-level `error` field; I did not find an official OpenAI format. ❓ Whether to also add a choice with `finish_reason: "error"` as OpenRouter does.

## 7. Health and availability

- `GET /health` means **"ready to serve"**, not "alive":
  - `200` with `{"status": "ready"}`.
  - `503` with `{"status": "loading"}` while the model loads.
- **llama-local load time:**
  - 120.4 s in the live test of 2026-11-24. ❓ No raw output.
  - 122.0 to 169.0 s in `benchmarks/vram/3e_barrido` (`carga_s` from the 4 outputs) ✅.
  - From 194 to 375 s according to the comment in `docker-compose.gpu.yml`, "over a Windows bind mount". ❓ No raw output.
- ❓ **Pending, not implemented:** the orchestrator **periodically polling** the providers (interval configurable via environment variable) and caching the state, without querying them on every `/v1/models` request. Today the orchestrator's `/health` responds `ready` as soon as it starts and does not poll the providers: the code says that "belongs to another stage".
- ❓ **Passive marking (planned, not implemented):** if a real request fails due to connection, the orchestrator would mark that provider as down immediately and would list it again once a poll sees it healthy. ❓ Which errors count as "down" and which are normal request errors.
- A small lag is acceptable: if a provider is shown as available and it is not, the corresponding error is returned (section 6).

## 8. Provider selection

- The standard `model` field decides which provider the request goes to, through a **registry in configuration** (model name → provider URL) written in a **YAML** file (`providers.yaml`) mounted as a volume. If `model` is missing, the model given in the `DEFAULT_MODEL` environment variable is used; if that is not defined either, the response is `400`.
- Structure of `providers.yaml`: a `providers` key with a map of model name → entry. Each entry has `url` (required, `http://` or `https://`; stored without a trailing slash) and `context_tokens` (optional). `context_tokens` is an integer ≥ 1 (bool, `null`, strings and decimals are rejected): the prompt + `max_tokens` cap the orchestrator uses to trim the memory history (memory contract, 4.2). Without the key, the history is not trimmed. An invalid registry prevents the orchestrator from starting. Today `llama3-8b-local` declares `context_tokens: 1700` and `mock` declares nothing.
- `GET /v1/models` responds in OpenAI list format (`object: "list"`, `data: [...]`). The UI uses it for the selector and to offer a model switch when one fails. ❓ Today it lists **all registered providers**, in the order of `providers.yaml`, not only the active ones: the code itself marks this as pending, because polling is missing (section 7).
- Hardware constraint: with ~5.9 GB of peak VRAM for Llama 3 8B in 4 bits on 8 GB, two GPU providers of that size probably do not fit at the same time (inference from the author's measurements, untested). The registry may contain providers that are configured but not started.

## 9. System prompt

- It is injected **by the orchestrator** as the first `{"role": "system"}` message before forwarding. Providers do not know it.
- Initially it is **static**, read from `prompts/system_prompt.txt`. Can be extended later (by access level, etc.).
- If the client already sends a `system` message, the orchestrator **prepends its own** and keeps the client's (two `system` messages, ours first). ⚠️ This will need review once access by information level exists: a client `system` should not be able to override the orchestrator's rules.
- The chat template format (Llama 3 special tokens) is each provider's responsibility, not the orchestrator's.

## 10. Mock (development-only provider)

- Its own service (`src/providers/mock/`), with its own image (`Dockerfile.mock`, about 200 MB on disk, **without torch**). It meets the same contract as any provider: `usage`, errors and `/health`. **Streaming: pending**; meanwhile `stream: true` returns the temporary `501` from section 6. It imports nothing from the rest of `src/`.
- Response with **fixed, predictable** content, so it serves as a performance baseline and for quick tests.
- Returns `x_debug` with the `messages` and the `params` it received (`model`, `stream`, `temperature`, `max_tokens`), so the real context (system prompt included) can be seen before a model touches it. In streaming it will travel in the final chunk.
- Keeps the last N requests, including those with `stream: true`, and exposes them at `GET /debug/requests` as `{"count", "max", "requests": [...]}`, in chronological order (newest last). Each entry: `{"received_at", "request": {"model", "messages", "params"}}`.
- Configuration via environment variables, read at startup: `MOCK_HISTORY_SIZE` (N, default 20) and `MOCK_LATENCY` (seconds of simulated wait per request, default 0).
- **Never for production:** `x_debug` and the endpoint expose the full conversation.
- Removing `x_debug` and `/debug/requests` must not change the standard behavior.

## 10b. llama-local provider (GPU)

Its own service (`src/providers/llama_local/`, image `Dockerfile.llama`, profile `llama` in `docker-compose.gpu.yml`, published only on `127.0.0.1:8004`): Llama 3 8B in 4 bits (NF4) on GPU. It meets this contract **without streaming** and without `x_debug`. It does not add a system prompt: it generates with the `messages` it receives.

- **`/health`:** `200 {"status": "ready"}` with the model loaded; `503` with `{"status": "loading"}` while loading, in a separate thread, and with `{"status": "failed"}` if loading failed (the reason stays in the log). **There is no CPU fallback:** without CUDA or with less than 5 GB of free VRAM at startup, the state stays `failed`. In compose, `restart: "no"`, so it does not restart in a loop.
- **Warm-up:** when loading finishes, a short, fixed generation (8 tokens) before measuring VRAM, so its consumption is already deducted from the cap and the first real request does not pay the startup cost. If it fails, the state stays `failed`.
- **Context cap (prompt + `max_tokens`)** ⚠️: computed **only once**, when loading finishes, from the free VRAM at that moment. Budget = free + PyTorch reusable cache − 256 MiB margin − 150 MiB per-request reserve, at ~0.25 MiB per token, without exceeding the model's context (8192). If VRAM is freed later, the cap does not rise until the provider restarts. `CONTEXTO_MAX_TOKENS` can only lower it. It is a conservative estimate, not a guarantee. In addition, the process has a VRAM limit (`set_per_process_memory_fraction`), so that an excess gives OOM instead of spilling into system RAM. Measured range: **1759 to 3234 tokens**, depending on free VRAM at startup:
  - The 1759 comes from `benchmarks/vram/3h_oom_repetido/salida_oom3h.txt` ✅. In that run, nvidia-smi showed 7557 MiB in use on the idle GPU, provider included: 684 MiB more than in the run that gave 1938 (`salida_oom3h_b.txt`, 6873 MiB).
  - The 3234 comes from the step 3e sweep (`benchmarks/vram/3e_barrido/salida_b.txt`) ✅, with an earlier formula that did not yet deduct the 150 MiB per-request reserve.
  - In the live test of 2026-11-24, with heavy applications closed, it gave 2527 ❓ (no raw output).
- **Validations** (fail with `400 invalid_request`, `type: "invalid_request_error"`): `model` is required, `messages` has at least one message, `temperature` goes from 0 to 2 and `max_tokens` is ≥ 1. Without values, `temperature` 0.6 and `max_tokens` 256 are used; `temperature` 0 means greedy. Unsupported parameters are ignored, as in section 3.

| Situation | HTTP | `code` |
|---|---|---|
| `stream: true` (evaluated before the state) | 501 | `streaming_not_supported` |
| State other than `ready`; `x_provider` = `{"name", "state": "loading" \| "failed"}` | 503 | `provider_unavailable` |
| Prompt + `max_tokens` exceed the context cap (`param: "messages"`) | 400 | `context_length_exceeded` |
| **Real** OOM while generating (there is no prior per-request check); VRAM is released before responding | 503 | `insufficient_vram` |
| Any other exception while generating (the log carries only the exception class) | 500 | `inference_error` |

- **One generation at a time:** a lock serializes generations, because the GPU does not have VRAM for two. `x_metrics.latency_s` is measured **inside the lock**: tokenization plus generation, without the queue wait (that wait goes to the log as `espera_s`).
- **`x_metrics.tokens_per_s`** = `completion_tokens` / duration of `model.generate`: it **includes the prefill** of the prompt, not tokenization. Omitted if that duration, rounded to milliseconds, is 0. It also sends `vram_peak_mb` and `vram_reserved_mb`.
- **Environment variables**, read at startup; an invalid value prevents the service from starting:
  - `MODEL_PATH`: default `modelos/llama3`.
  - `TOP_P`: default 0.9; greater than 0 and at most 1.
  - `LOG_LEVEL`: default `INFO`. ⚠️ With `DEBUG`, tracebacks of generation failures are printed, and they may include user text.
  - `CONTEXTO_MAX_TOKENS`: integer > 0; empty means automatic.
- ⚠️ **Known limitation:** under WSL2/WDDM, `mem_get_info` does not see the VRAM used by other processes, and VRAM can spill into system RAM without being detected. That is why the per-request VRAM check was removed: with ±200 MiB of noise between consecutive readings, 9 identical requests at the cap gave 5 false rejections and no real OOM. If another process takes VRAM after startup, the protection is the process limit plus the `503 insufficient_vram`.
- ❓ **Not verified:**
  - the `503 insufficient_vram` over HTTP: it is only covered by tests; the real OOM was triggered by calling the engine directly;
  - native Linux (only Windows with WSL2 was tested);
  - VRAM spilling under WDDM with a game or another heavy application actually open.

## 11. Pending items

- ❓ Final list of `x_provider.state` states. llama-local uses `loading` and `failed` today (sections 6 and 10b). `down` and `timeout`, which an earlier version of this document proposed, are not emitted by any service.
- ❓ Whether errors in the middle of a stream also add `finish_reason: "error"`, as OpenRouter does.
- ❓ Which errors count as "provider down" for passive marking (section 7) and which are normal request errors.
- Structure of `providers.yaml` (section 8): per provider, `url` (required) and `context_tokens` (optional, integer ≥ 1; bool, `null` and strings are rejected). It is the prompt + `max_tokens` cap the orchestrator uses to trim the memory history; without the key it is not trimmed.
- ❓ `503 provider_unavailable` does not distinguish `loading` from `failed` when it reaches the client (the orchestrator does not copy `x_provider.state`) and carries no `Retry-After`: the client does not know whether to retry or when.
- ❓ The orchestrator does not validate `max_tokens` ≤ 0: it forwards it, the provider rejects it with a `400 invalid_request` and the client receives `502 provider_error`. In addition, a negative value enlarges the budget for memory trimming.
- ❓ What the orchestrator forwards to the client when the client did not request `include_usage` (section 5).
- ⚠️ Compatibility with external clients: today `content` must be text and roles are limited to `system`, `user` and `assistant`; a `content` in the form of a list of parts or the roles `developer`/`tool` return `400`.
- ❓ Translation of this document into English (the repo is a portfolio): it will be done once the specification stabilizes; for now, Spanish.

## 12. Evidence consulted

| Item | Status | Source |
|---|---|---|
| `error` object: `message`, `type`, `param` and `code` required; `param` and `code` nullable | ✅ indirect | Schemas generated from OpenAI's OpenAPI: [ex_openai](https://hexdocs.pm/ex_openai/2.0.0-beta2/ExOpenAI.Components.Error.html), [openai-struct](https://docs.rs/openai-struct/latest/src/openai_struct/models/error.rs.html) |
| `type: "invalid_request_error"` and `code: null` in real errors | ✅ indirect | [Error message quoted in the OpenAI Developer Community](https://community.openai.com/t/improve-the-error-messages-for-json-schema-structured-output/1126645) |
| `usage` chunk only with `include_usage`; `choices` always empty | ✅ indirect | [OpenAI Cookbook, "How to stream completions"](https://nbviewer.org/format/script/github/openai/openai-cookbook/blob/main/examples/How_to_stream_completions.ipynb); [announcement in the OpenAI Developer Community](https://community.openai.com/t/usage-stats-now-available-when-using-streaming-with-the-chat-completions-api-or-completions-api/738156); [openai-struct, `ChatCompletionStreamOptions`](https://docs.rs/crate/openai-struct/latest/source/src/models/chat_completion_stream_options.rs) |
| Warning: code reading `choices[0]` must check for the `usage` chunk; `"usage": null` in the rest of the chunks | ✅ indirect | Announcement in the OpenAI Developer Community (previous link) |
| Names `prompt_tokens`, `completion_tokens`, `total_tokens` | ✅ indirect | Sample output from the OpenAI Cookbook (previous link) |
| Clients that fail with empty `choices` | ✅ indirect | OpenRouter streaming documentation, and OpenAI's warning above |
| Extra fields tolerated by the `openai` SDK | ⚠️ circumstantial | OpenRouter adds its own fields and recommends that SDK; there is no direct proof |
| Error format in the middle of the stream | ⚠️ convention | OpenRouter; no confirmed official format |
| Official OpenAI page | ❌ not verified | `platform.openai.com` was not on the list of allowed sites in the work environment (2026-11-05). The sources above are OpenAI's but secondary; cross-check when implementing streaming |

**Live verification (2026-11-24)** ✅, with orchestrator, memory, PostgreSQL and llama-local in Docker with GPU (context cap of 2527 in that run; declared `context_tokens`: 1800):
- A request while the provider was loading (`/health` 503 `loading`) received `503 provider_unavailable` with `x_provider.name`.
- 14 turns with memory gave 14/14 with `200`.
- A request of about 2800 estimated tokens received `400 context_length_exceeded` from the orchestrator, without the provider receiving the request.

❓ It was a single run, with a single context cap.
