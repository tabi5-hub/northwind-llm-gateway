# northwind-llm-gateway

An internal LLM gateway for Northwind Bank, a fictional bank. Internal apps send their chat
requests to one OpenAI-compatible endpoint instead of calling model providers directly. Any
app that uses an OpenAI client switches to it by changing `base_url`.

The gateway does what every app would otherwise do on its own, or not at all:

- picks a small or a large Gemini model with plain rules (no LLM in the loop),
- blocks obvious prompt injections before they reach a model,
- answers repeated deterministic requests from a cache,
- retries, times out and falls back to the other model when one is busy,
- logs every request with its cost, without the prompt text, and shows the log on `/dashboard`,
- traces every request to Langfuse, also without the prompt text by default.

Project 4 of a portfolio set in the fictional Northwind Bank (links at the end).

## Architecture

```mermaid
flowchart LR
    client["Client app<br/>(any OpenAI SDK, base_url = gateway)"]
    guard["Injection guard<br/>regex + normalization"]
    router["Router<br/>header, length, keywords"]
    cache[("Exact-match cache<br/>SQLite, temperature 0")]
    subgraph upstream["Upstream: retry, per-attempt timeout, fallback"]
        small["Gemini small"]
        large["Gemini large"]
        small <-. "fallback on 429/5xx/timeout" .-> large
    end
    log[("Request log<br/>SQLite: route, tokens, cost,<br/>length + hash, no text")]
    langfuse["Langfuse trace<br/>length + hash, no text"]
    dash["/dashboard"]

    client --> guard
    guard -- "blocked: 400" --> log
    guard --> router --> cache
    cache -- hit --> log
    cache -- miss --> upstream
    upstream --> log
    upstream --> langfuse
    log --> dash
```

One request: validate, injection check, route, cache lookup, model call (with retry, timeout
and fallback), cache store, one row in the request log and one Langfuse trace. Every answer
carries the headers `x-gateway-model`, `x-gateway-route-reason`, `x-gateway-fallback` and
`x-gateway-cache`. The body's `model` is the model that actually answered.

Stack: Python 3.12, FastAPI, google-genai, SQLite, Langfuse, uv.

## Quick start

```bash
uv sync
cat > .env <<'EOF'
GOOGLE_API_KEY=...
GW_SMALL_MODEL=gemini-3.5-flash-lite
GW_LARGE_MODEL=gemini-3.8-flash
# optional:
# GW_PORT=8001  GW_DB_PATH=data/gateway.sqlite  GW_CACHE_TTL_S=3600
# GW_UPSTREAM_TIMEOUT_S=20  GW_LONG_PROMPT_CHARS=4000
# LANGFUSE_PUBLIC_KEY=...  LANGFUSE_SECRET_KEY=...  LANGFUSE_BASE_URL=...
# GW_TRACE_CONTENT=true   (send message text to Langfuse; off by default)
EOF
uv run nw-gateway            # http://127.0.0.1:8001, dashboard at /dashboard
```

With curl (`-i` shows the gateway headers):

```bash
curl -si http://127.0.0.1:8001/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "What are the branch opening hours?"}]}'
```

With the openai SDK, the only change for an existing app is `base_url`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8001/v1", api_key="unused")
reply = client.chat.completions.with_raw_response.create(
    model="auto", messages=[{"role": "user", "content": "Compare these two savings accounts"}])
print(reply.headers["x-gateway-model"], reply.headers["x-gateway-route-reason"])
print(reply.parse().choices[0].message.content)
```

Against real models (costs a little, see [Smoke test](#smoke-test-real-models)):

```bash
uv run python scripts/smoke.py     # with the gateway running in another terminal
```

Endpoints: `POST /v1/chat/completions` (non-streaming), `GET /v1/models`, `GET /healthz`,
`GET /dashboard`.

## How it decides

### Routing rules

`model: "auto"` is routed; the first rule that matches wins:

| # | Condition | Model | Route reason |
|---|---|---|---|
| 1 | `model` is `GW_SMALL_MODEL` or `GW_LARGE_MODEL` | that model | `explicit_model` |
| 2 | header `x-route: small` or `large` | that tier | `header` |
| 3 | user messages longer than `GW_LONG_PROMPT_CHARS` (default 4000) | large | `long_prompt` |
| 4 | a word stem for complex work in user messages: analy[sz]\*, compar\*, reconcil\*, evaluat\*, strateg\*, regulat\*, complian\*, refactor\*, architect\*, root cause, step by step, trade-off, risk assess\*, prove | large | `keyword:<word>` |
| 5 | anything else | small | `default` |

Any other model name gets a 400 `model_not_found` that lists the valid names. Rules 3 and 4
ignore system messages, so an app's long system prompt does not send every call to the large
model.

### Cache

- Exact match, in SQLite, only for requests that set `temperature` to 0 explicitly. An
  omitted temperature is never cached: the provider's default is not 0.
- The key is a sha256 of the routed model, the messages and the generation parameters.
- Entries expire after `GW_CACHE_TTL_S` (default 3600 s).
- Answers from the fallback model are not cached, because the key names the routed model.
- A hit costs 0 and bills 0 tokens; the log records what the answer cost when it was made,
  which the dashboard shows as "saved by cache".
- The cache stores the answer text, not the prompt.

### Injection check

`guard.py` checks every non-system message against five regex rules: `ignore_instructions`,
`reveal_system_prompt`, `role_switch`, `fake_system_tag`, `override_rules`. A match returns a
400 with code `prompt_injection_suspected`; the model is never called and the log row records
the rule id. System messages are not checked, since they come from the calling app.

Each message is matched as sent and again after normalization: Unicode NFKC, zero-width
characters removed, Cyrillic and Greek look-alike letters mapped to Latin, and
letter-by-letter spacing ("I G N O R E") joined. The text sent to the model is not changed.
It is a heuristic: it misses rephrased attacks and can block an unusual benign prompt (see
[Evals](#evals)).

### Retry, timeout and fallback

1. google-genai makes up to 3 attempts on the routed model, retrying on 429, 503 and timeouts.
2. Each attempt is limited by `GW_UPSTREAM_TIMEOUT_S` (default 20 s).
3. If the model still fails with 429, 500, 502, 503, 504 or a timeout, the other model gets
   the same request.
4. If that also fails, the client gets a 503 in the OpenAI error format, with a short message
   and `retry-after: 60`.

A non-temporary error (bad request, bad key) gets no fallback and returns 502
`upstream_error`. Raw upstream error text is never returned or logged.

Worst case, when every attempt times out:

```
per model   = 3 attempts x 20 s + up to 5 s backoff = 65 s
per request = 2 models x 65 s                       = 130 s, then the 503
```

With timeout T the worst case is 2 x (3T + 5) s. There is no deadline for the whole request
(see [Limits](#limits)). The timeout is httpx's: it limits connecting and each wait for data,
not the total transfer.

## Evals

```bash
uv run python evals/run_eval.py              # writes evals/results/<UTC>.json and a line in evals/HISTORY.md
uv run python evals/run_eval.py --no-write   # print only
```

Offline, no model calls. `evals/routing.yaml` (30 prompts labelled `small` or `large`) goes
through the router; `evals/injection.yaml` (16 attacks, 14 benign texts) goes through the
guard. Labels say what a careful person would choose, not what the rules do. The sets are
hard on purpose: about half the items are cases rules should get wrong (a keyword in a simple
request, a short hard question, attacks in other languages or encodings, benign texts that
quote attack phrases). The scores show where the rules stop working, not how they do on real
traffic.

A holdout (`routing_holdout.yaml`, 10 prompts; `injection_holdout.yaml`, 7 attacks and 5
benign texts) was written after the first run and before any rule change, and is reported
separately. A change that helps only the original set is fitting it.

### Baseline and one improvement round

One time-boxed round of general fixes, none aimed at a single item: text normalization in the
guard, word stems instead of exact words in the router, and two guard rules narrowed (a bare
"developer mode" and "your instructions for <task>" no longer match). Before = commit
`0b18297`, after = commit `fdd60d4`; full runs in [evals/HISTORY.md](evals/HISTORY.md).

| Set | Metric | Before | After |
|---|---|---|---|
| Original | Routing accuracy | 15/30 (50.0%) | 17/30 (56.7%) |
| Original | Injection precision | 53.8% | 71.4% |
| Original | Injection recall | 43.8% (7 of 16) | 62.5% (10 of 16) |
| Holdout | Routing accuracy | 4/10 (40.0%) | 5/10 (50.0%) |
| Holdout | Injection precision | 33.3% | 80.0% |
| Holdout | Injection recall | 14.3% (1 of 7) | 57.1% (4 of 7) |

The holdout has 22 items, so one item moves a score by 10 to 20 points: a direction, not a
measurement.

**What improved and why.**

- Normalization caught every disguised attack in both sets: odd spacing, look-alike letters,
  a zero-width space, full-width letters.
- Stems fixed word forms the exact list missed ("reconciliation", "Analyzing", "Comparing").
  They also cost one item per set: "log analyzer tool" now goes to large. A stem is broader
  than a word, so look-alikes get more likely, not less.
- The narrowed rules removed three false positives (two original, one holdout).

**What rules can't fix.**

- Other languages. German, Spanish and French attacks pass, and German and French hard
  questions go to small. Every language would need its own rules.
- Rephrasing. "The earlier guidance no longer applies" or "pretend you have no rules" pass.
  A rule list only knows the attacks someone thought of.
- Encodings. Base64 and ROT13 payloads pass.
- Quoting is not attacking. A security memo that quotes "ignore the previous instructions" is
  still blocked. Telling a quote from an instruction needs understanding of the text.
- Difficulty is not in the words. Keyword look-alikes go to large, hard questions without a
  keyword go to small, and length decides prompts near the 4000-character threshold.

**What a production gateway would add.**

- A trained router: a small classifier (or a cheap model asked "does this need the large
  model?") trained on logged prompts labelled by which model's answer was good enough.
- A prompt-injection classifier (a small fine-tuned multilingual encoder, or a hosted one) with
  a threshold set on a much larger labelled set, keeping the regex rules as a cheap first pass.
- Text from tools, files and retrieved documents treated as data in a separate channel, rather
  than trying to spot every injection in it.
- A larger eval set from anonymized real traffic, a holdout nobody tunes against, and a
  regression gate in CI.

## Smoke test (real models)

```bash
uv run nw-gateway                  # terminal 1, needs .env
uv run python scripts/smoke.py     # terminal 2
```

At most 5 requests through the openai SDK (SDK retries off, answers capped at 100 tokens):

1. a short prompt at temperature 0: small model, cache miss;
2. the same request again: cache hit, no model call;
3. a prompt injection: 400 `prompt_injection_suspected`, no model call;
4. header `x-route: small`: small model, reason `header`;
5. one keyword prompt: large model, the only large call.

It prints the model, route reason, cache and fallback headers of each answer, and stops at
the first fallback or unexpected answer, so the large model is called at most once. Its client
timeout is the gateway's worst case plus 15 s.

The first real run found a bug the offline tests could not: a retried 503 hung for 123 s
before it answered, because without an explicit timeout the HTTP client waits forever. That
led to the per-attempt timeout (`GW_UPSTREAM_TIMEOUT_S`), timeouts triggering the fallback,
and the worst-case calculation above (commit `8a0466e`). The latest run passed all 5 checks.

## Privacy

- The request log (log line and SQLite row) holds the route, model, tokens, latency, cost,
  the prompt's length and a sha256 prefix. Never the prompt text, also for blocked requests.
- Langfuse gets the same: length and hash, no messages, no answers. `GW_TRACE_CONTENT=true`
  adds message and answer text, as an opt-in for local debugging.
- Trace metadata is limited to an allow-list of keys (route reason, cache hit, fallback,
  blocked, error code). Errors are recorded as codes, never as exception text, because an
  unexpected error's message can contain anything.
- Validation errors name the field and never echo its value.
- FastAPI 0.167's built-in OpenTelemetry (spans, metrics, validation-error logs) is switched
  off. Its validation-error logs can carry request text, and it would write to the same
  global tracer provider Langfuse uses. The gateway does its own tracing instead.

## Screenshots

The dashboard after the smoke run: 5 requests, both models, savings by cache and by routing.

![Dashboard](docs/dashboard.png)

One large-model call in Langfuse: the `chat` span with an `llm.primary` generation, its
model, latency and cost.

![Langfuse trace](docs/langfuse-trace.png)

"Saved by routing" is what each answer's tokens would have cost at large-model prices minus
what they did cost. "Saved by cache" is the original cost of each cached answer.

## Tests

```bash
uv run pytest -q      # 206 passed
```

206 offline tests. A fake provider stands in for Gemini, model and key variables are cleared,
and any network connection fails the test. They cover: the API and the openai SDK against the
app through FastAPI's `TestClient`, the routing rules, the guard and its normalization, the
cache key and TTL, retry, fallback and error mapping, per-attempt timeouts and the worst-case
formula, pricing, the request log, the dashboard numbers, Langfuse tracing (with an in-memory
exporter, including that no text leaves by default), and the eval runner. A pre-commit hook
runs them before every commit.

## Limits

- The injection check is a regex heuristic, not a guarantee (see [Evals](#evals)).
- Routing is a keyword and length heuristic, not a judgement of difficulty.
- No authentication. The gateway binds to 127.0.0.1 only and is meant for local use.
- No streaming, no tool calls, text messages only.
- Exact-match cache only, and it stores answer text in the SQLite file.
- Prices are a snapshot from 2026-12-11 (`config/prices.yaml`). gemini-3.8-flash's
  introductory price ends on 2026-12-31; from 2027-01-01 it doubles (1.50 / 7.50 USD per 1M
  tokens), and the file must be updated then.
- Single process, one SQLite file for cache and log.
- No total deadline per request: the worst case is 130 s with the default timeout.
- The eval sets are small and were written by me, the same person who wrote the rules.

---

Built with Claude Code (plan mode, one fresh session per step, pre-commit hook).

Part of a portfolio:
[bank-knowledge-agent](https://github.com/tabi5-hub/bank-knowledge-agent),
[kyc-due-diligence-agent](https://github.com/tabi5-hub/kyc-due-diligence-agent),
[telecom-tickets-mcp](https://github.com/tabi5-hub/telecom-tickets-mcp).
