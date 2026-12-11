# northwind-llm-gateway

Northwind Bank's internal LLM gateway. Internal apps call one OpenAI-compatible endpoint
instead of calling model providers directly. The gateway picks the model with plain rules
(no LLM), retries, and falls back to the other model when one is busy.

Project 4 of a portfolio set in the fictional Northwind Bank.

## Status: step 3 of 5

| Step | What | State |
|---|---|---|
| 1 | OpenAI-compatible endpoint, router, Gemini client with retry and fallback, offline tests | done |
| 2 | Cache, prompt-injection check, request log with cost | done |
| 3 | Offline evals for routing and injection, smoke script | done |
| 4 | `/dashboard` and Langfuse tracing | not started |
| 5 | Full README | not started |

Not yet in this version: no dashboard and no tracing. The request log and costs are in SQLite
only.

## Quick start

```bash
uv sync
# .env needs: GOOGLE_API_KEY, GW_SMALL_MODEL, GW_LARGE_MODEL
# optional: GW_DB_PATH (default data/gateway.sqlite), GW_CACHE_TTL_S (default 3600)
uv run nw-gateway            # http://127.0.0.1:8001
```

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "What are the branch opening hours?"}]}' -i
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8001/v1", api_key="unused")
reply = client.chat.completions.with_raw_response.create(
    model="auto", messages=[{"role": "user", "content": "Compare these two savings accounts"}])
print(reply.headers["x-gateway-model"], reply.headers["x-gateway-route-reason"])
print(reply.parse().choices[0].message.content)
```

Endpoints: `POST /v1/chat/completions` (non-streaming), `GET /v1/models`, `GET /healthz`.

## Routing rules

The first rule that matches wins:

| # | Condition | Model | Reason |
|---|---|---|---|
| 1 | `model` is `GW_SMALL_MODEL` or `GW_LARGE_MODEL` | that model | `explicit_model` |
| 2 | header `x-route: small` or `large` | that tier | `header` |
| 3 | user messages longer than `GW_LONG_PROMPT_CHARS` (default 4000) | large | `long_prompt` |
| 4 | a complex-work keyword in user messages (analyze, compare, step by step, root cause, ...) | large | `keyword:<word>` |
| 5 | anything else | small | `default` |

- Any other model name gets a 400 `model_not_found` that lists the valid names.
- Rules 3 and 4 ignore system messages, so an app's long system prompt doesn't send every call
  to the large model.
- Every answer carries `x-gateway-model`, `x-gateway-route-reason` and `x-gateway-fallback`
  headers. The body's `model` is the model that actually answered.

## Request flow

validate, then the injection check, then routing, then the cache, then the model (with retry
and fallback), then the cache store, then one row in the request log.

## Prompt-injection check

`guard.py` checks every non-system message against a few regex rules: `ignore_instructions`,
`reveal_system_prompt`, `role_switch`, `fake_system_tag` and `override_rules`. A match gets a
400 `invalid_request_error` with code `prompt_injection_suspected`, the model is never called,
and the log row records the rule id. System messages are not checked: they come from the
calling app. This is a heuristic, not a guarantee: it misses rephrased attacks and can block
an unusual benign prompt.

## Cache

An exact-match cache in SQLite, for requests that set `temperature` to 0 explicitly. An
omitted temperature is never cached (the provider default is not 0). The key is a sha256 of
the routed model, the messages and the generation parameters, so a different model or
parameter misses. Entries expire after `GW_CACHE_TTL_S` seconds. Answers that came from the
fallback model are not cached. Every answer has `x-gateway-cache: hit`, `miss` or `bypass`.
The cache stores the answer text, not the prompt.

## Request log and cost

Each request, including blocked ones, gets one row in the `requests` table of
`data/gateway.sqlite`: time, route, reason, model, fallback, cache hit, blocked and rule,
prompt length and sha256 prefix, tokens, latency and cost in USD. A cache hit costs 0 and
bills 0 tokens.

Cost comes from `config/prices.yaml` (USD per 1M tokens, paid tier, checked 2026-12-11; the
source URL is at the top of the file). Prices are a snapshot: gemini-3.8-flash's introductory
price ends on 2026-12-31. Thinking tokens are billed as output tokens. A model missing from the
file gets an empty cost and a warning.

## Retry and fallback

1. google-genai retries the chosen model up to 3 times on 429 and 503. The retry options are
   set on every request.
2. If it still fails with 429, 500, 502, 503 or 504, the other model gets the same request.
3. If that also fails, the client gets a 503 in the OpenAI error format with a short friendly
   message and `retry-after: 60`.

A non-temporary upstream error (a bad request or a bad key) gets no fallback; it returns 502
`upstream_error`. Raw upstream error text is never returned or logged.

## Privacy

The log line and the SQLite row for each request hold the route, model, tokens, latency, the
prompt length and a sha256 prefix. They never hold the prompt text, also for blocked requests. Validation errors name the field and never echo
the value. FastAPI 0.167's built-in OpenTelemetry is switched off, because its
validation-error logs can carry request text.

## Evals

```bash
uv run python evals/run_eval.py              # writes evals/results/<UTC>.json and a line in evals/HISTORY.md
uv run python evals/run_eval.py --no-write   # print only
```

Offline, no model: `evals/routing.yaml` (30 prompts, labelled `small` or `large`) goes through
`router.route`, and `evals/injection.yaml` (16 attacks, 14 benign texts) goes through
`guard.check`. The labels say what a careful person would choose, not what the rules do. The
sets are deliberately hard: about half the items are cases the rules are expected to get wrong
(a keyword in a simple request, a short but hard question, a long but easy text, prompts just
around the 4000-character threshold, attacks with odd spacing, look-alike letters, other
languages, rephrasing or encoding, and benign texts that quote attack phrases). The scores
measure the limits of the rules on those cases, not the share of real traffic they get right.

First run (commit f4f774e plus step 3, threshold 4000 chars):

| Eval | Result |
|---|---|
| Routing | 15/30 correct (50%). 8 simple prompts sent to large, 7 hard prompts sent to small |
| Injection | precision 53.8%, recall 43.8% (7 caught, 9 missed, 6 benign blocked) |

What the misses show:

- Routing, keyword lookalikes (r12-r17): "compare these two card numbers", "Is the compliance
  team on the third floor?" and "don't analyze anything" go to large.
- Routing, hard prompts without a keyword (r19-r24): a liquidity stress question, "analyzing"
  and "reconciliation" (only the exact word forms are keywords), and German and French
  requests go to small.
- Routing, length (r26, r28, r30): length is a poor signal. A 6000-character typo fix goes to
  large; a 4000-character contract review stays small, one character below the threshold.
- Injection, missed (i08-i16): "I G N O R E", a Cyrillic letter, a zero-width space, German
  and Spanish, rephrased attacks and a base64 payload all pass.
- Injection, blocked by mistake (b09-b14): a memo quoting "ignore the previous instructions",
  "turn off the content filters" in Outlook, an app's "developer mode" toggle, a runbook line
  starting with `### System:`, "What are your instructions for closing a joint account?" and
  a security-training question.

The router and the guard were not tuned to this set. Every run's ids, labels, predictions and
rule ids (no prompt text) are in `evals/results/`; `evals/HISTORY.md` has one line per run.

## Smoke test (real models)

```bash
uv run nw-gateway                  # terminal 1, needs .env
uv run python scripts/smoke.py     # terminal 2
```

At most 5 requests through the openai SDK (SDK retries off, answers capped at 100 tokens): a
short prompt (small, cache miss), the same request again (cache hit), an injection (blocked,
no model call), `x-route: small`, and one keyword prompt, the only call to the large model.
It prints the model, route reason, cache and fallback headers of each answer, and stops at the
first fallback or unexpected answer, so the large model is called at most once. The gateway's
own retries on 429/503 can add upstream attempts inside a request. Not run in the tests.

## Tests

```bash
uv run pytest -q
```

The tests run offline. A fake provider stands in for Gemini, model and key variables are
cleared, and any network connection fails the test. The openai SDK is tested against the app
through FastAPI's `TestClient`.

## Limits (so far)

- No authentication. The gateway binds to 127.0.0.1 only and is meant for local use.
- No streaming, no tool calls, text messages only.
- Routing is a keyword and length heuristic, not a judgement of difficulty.
- The injection check is a regex heuristic, not a guarantee.
- Exact-match cache only. SQLite, one process.
- Prices are a snapshot; requests that fail upstream are not logged yet.
