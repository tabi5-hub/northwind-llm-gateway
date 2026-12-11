"""The gateway: one OpenAI-compatible endpoint in front of Gemini.

    uv run nw-gateway          # http://127.0.0.1:8001 (GW_PORT to change)

Request flow: validate -> guard.check -> route -> cache -> upstream -> cache store -> log.
GET /dashboard shows the request log as one HTML page (see dashboard.py).

Every answer carries the chosen model, the route reason and the cache state in response
headers (x-gateway-model, x-gateway-route-reason, x-gateway-fallback, x-gateway-cache), in one
log line and in one row of the SQLite request log. Both hold the prompt's length and a hash,
never its text. A failed request (400 unknown model, 502, 503, timeout) gets a row too, with
an error code. With Langfuse keys set, each request is also traced (see tracing.py).
"""

import hashlib
import logging
import time

from fastapi import FastAPI, Header
from fastapi.responses import HTMLResponse, JSONResponse

from . import config, dashboard, guard, tracing
from .cache import BYPASS, HIT, MISS, CacheStore, cache_key, is_cacheable
from .config import ModelNotConfigured, Settings
from .errors import GatewayError, install_handlers
from .pricing import Pricing, default_pricing
from .providers import ChatProvider, GeminiProvider
from .requestlog import RequestLog, RequestRecord
from .router import AUTO, route
from .schemas import ChatRequest, to_openai_response
from .upstream import call_with_fallback

logger = logging.getLogger("northwind_gateway")

# FastAPI 0.167 records OpenTelemetry spans, metrics and validation-error logs by default,
# on the same global provider Langfuse uses (Langfuse sets one when tracing is on). Validation logs can carry request text, so all
# of it is off; the gateway does its own tracing.
TELEMETRY_OFF = {"tracing": False, "metrics": False, "logs": False, "operation_spans": False,
                 "auto_configure": False}


def prompt_fingerprint(request: ChatRequest) -> tuple[int, str]:
    """(characters, first 16 hex chars of sha256) over all message contents."""
    text = "\n".join(f"{m.role}:{m.content}" for m in request.messages)
    return len(text), hashlib.sha256(text.encode()).hexdigest()[:16]


BLOCKED_MESSAGE = ("The request was blocked because it looks like a prompt injection. "
                   "Rephrase it, or contact the gateway team if this is a mistake.")


def create_app(provider: ChatProvider | None = None, settings: Settings | None = None, *,
               cache: CacheStore | None = None, log: RequestLog | None = None,
               pricing: Pricing | None = None) -> FastAPI:
    """`settings=None` reads the environment on each request, so a missing model name is a
    clear error on the first call, not an import failure. Cache and log default to one SQLite
    file (GW_DB_PATH, default data/gateway.sqlite); prices to config/prices.yaml."""
    app = FastAPI(title="Northwind LLM Gateway", telemetry=TELEMETRY_OFF)
    install_handlers(app)
    provider = provider or GeminiProvider()
    cache = cache or CacheStore(config.db_path(), ttl_s=config.cache_ttl_s())
    log = log or RequestLog(config.db_path())
    pricing = pricing or default_pricing()

    def current_settings() -> Settings:
        if settings is not None:
            return settings
        try:
            return Settings.from_env()
        except ModelNotConfigured as error:
            raise GatewayError(500, str(error), type="server_error", code="model_not_configured") from None

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models():
        s = current_settings()
        return {"object": "list", "data": [
            {"id": name, "object": "model", "owned_by": "northwind-gateway"}
            for name in (AUTO, s.small_model, s.large_model)]}

    @app.get("/dashboard", response_class=HTMLResponse)
    def show_dashboard():
        try:
            large_model = current_settings().large_model
        except GatewayError:
            large_model = None  # the page still renders; "saved by routing" shows n/a
        return HTMLResponse(dashboard.render(log.rows(), pricing, large_model))

    @app.post("/v1/chat/completions")
    def chat_completions(request: ChatRequest, x_route: str | None = Header(default=None)):
        # A plain def: FastAPI runs it in a thread pool, so the blocking model call is fine.
        started = time.perf_counter()
        chars, sha = prompt_fingerprint(request)

        def elapsed_ms() -> int:
            return round((time.perf_counter() - started) * 1000)

        if request.stream:
            log.record(RequestRecord(prompt_chars=chars, prompt_sha=sha, latency_ms=elapsed_ms(),
                                     error="stream_not_supported"))
            raise GatewayError(400, "Streaming is not supported by this gateway. Send stream=false.",
                               code="stream_not_supported", param="stream")

        verdict = guard.check(request.messages)
        if verdict.blocked:
            tracing.record_blocked()
            log.record(RequestRecord(prompt_chars=chars, prompt_sha=sha, latency_ms=elapsed_ms(),
                                     blocked=True, block_rule=verdict.rule_id))
            logger.warning("blocked rule=%s prompt_chars=%d prompt_sha=%s", verdict.rule_id, chars, sha)
            raise GatewayError(400, BLOCKED_MESSAGE, code="prompt_injection_suspected")

        decision = None
        with tracing.request_span(request.messages, chars, sha) as span:
            try:
                s = current_settings()
                decision = route(request, s, x_route)
                span.set("route_reason", decision.reason)
                return answer(request, decision, s, span, chars, sha, elapsed_ms)
            except Exception as error:
                code = error.log_code if isinstance(error, GatewayError) else "internal_error"
                span.fail(code)
                log.record(RequestRecord(prompt_chars=chars, prompt_sha=sha, latency_ms=elapsed_ms(),
                                         route=decision.tier if decision else None,
                                         reason=decision.reason if decision else None, error=code))
                logger.warning("failed error=%s latency_ms=%d prompt_chars=%d prompt_sha=%s",
                               code, elapsed_ms(), chars, sha)
                raise

    def answer(request: ChatRequest, decision, s: Settings, span: tracing.Observation,
               chars: int, sha: str, elapsed_ms) -> JSONResponse:
        params = request.params()
        key = cache_key(decision.model, request.messages, params) if is_cacheable(request.temperature) else None
        cached = cache.get(key) if key else None

        if cached is not None:
            completion, model, fallback_used, cache_state = cached, decision.model, False, HIT
            billed_in = billed_out = 0
            cost = 0.0
            # What this answer cost when it was made (the routed model: fallbacks are not cached).
            cost_avoided = pricing.cost(model, cached.tokens_in, cached.tokens_out)
            span.answer(completion.text)
        else:
            result = call_with_fallback(provider, decision, s, request.messages, params, pricing)
            completion, model, fallback_used = result.completion, result.model, result.fallback_used
            cache_state = MISS if key else BYPASS
            # A fallback answer came from the other model; the key names the routed one.
            if key and not fallback_used:
                cache.put(key, completion)
            billed_in, billed_out = completion.tokens_in, completion.tokens_out
            cost, cost_avoided = result.cost_usd, None
        span.set("cache_hit", cached is not None)
        span.set("fallback_used", fallback_used)

        latency_ms = elapsed_ms()
        log.record(RequestRecord(prompt_chars=chars, prompt_sha=sha, latency_ms=latency_ms,
                                 route=decision.tier, reason=decision.reason, model=model,
                                 fallback_used=fallback_used, cache_hit=cached is not None,
                                 tokens_in=billed_in, tokens_out=billed_out, cost_usd=cost,
                                 cost_avoided=cost_avoided))
        logger.info("route=%s reason=%s model=%s fallback=%s cache=%s tokens_in=%d tokens_out=%d "
                    "latency_ms=%d prompt_chars=%d prompt_sha=%s",
                    decision.tier, decision.reason, model, fallback_used, cache_state,
                    billed_in, billed_out, latency_ms, chars, sha)
        headers = {"x-gateway-model": model, "x-gateway-route-reason": decision.reason,
                   "x-gateway-fallback": str(fallback_used).lower(), "x-gateway-cache": cache_state}
        return JSONResponse(to_openai_response(completion, model), headers=headers)

    return app


def main() -> None:
    import uvicorn
    from dotenv import load_dotenv

    load_dotenv()  # values stay in the environment; nothing is printed
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    tracing.init_tracing()  # a no-op without LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY
    try:
        # Loopback only: the gateway has no authentication (see the README).
        uvicorn.run(create_app(), host="127.0.0.1", port=config.port())
    finally:
        tracing.shutdown()


if __name__ == "__main__":
    main()
