# northwind-llm-gateway

Northwind Bank's internal LLM gateway. Internal apps call one OpenAI-compatible endpoint
instead of calling model providers directly. The gateway picks the model with plain rules
(no LLM), retries, and falls back to the other model when one is busy.

Project 4 of a portfolio set in the fictional Northwind Bank.

## Status: step 1 of 5

| Step | What | State |
|---|---|---|
| 1 | OpenAI-compatible endpoint, router, Gemini client with retry and fallback, offline tests | done |
| 2 | Cache, prompt-injection check, request log with cost | not started |
| 3 | Offline evals for routing and injection, smoke script | not started |
| 4 | `/dashboard` and Langfuse tracing | not started |
| 5 | Full README | not started |

Not yet in this version: there's no cache, no injection check, no request log, no cost
figures, no dashboard and no tracing. Every request goes to a model.

## Quick start

```bash
uv sync
# .env needs: GOOGLE_API_KEY, GW_SMALL_MODEL, GW_LARGE_MODEL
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

## Retry and fallback

1. google-genai retries the chosen model up to 3 times on 429 and 503. The retry options are
   set on every request.
2. If it still fails with 429, 500, 502, 503 or 504, the other model gets the same request.
3. If that also fails, the client gets a 503 in the OpenAI error format with a short friendly
   message and `retry-after: 60`.

A non-temporary upstream error (a bad request or a bad key) gets no fallback; it returns 502
`upstream_error`. Raw upstream error text is never returned or logged.

## Privacy

The log line for each request holds the route, model, tokens, latency, the prompt length and a
sha256 prefix. It never holds the prompt text. Validation errors name the field and never echo
the value. FastAPI 0.167's built-in OpenTelemetry is switched off, because its
validation-error logs can carry request text.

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
