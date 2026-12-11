"""The gateway: one OpenAI-compatible endpoint in front of Gemini.

    uv run nw-gateway          # http://127.0.0.1:8001 (GW_PORT to change)

Every answer carries the chosen model and the route reason in response headers
(x-gateway-model, x-gateway-route-reason, x-gateway-fallback) and in one log line. The log
line holds the prompt's length and a hash, never its text.
"""

import hashlib
import logging
import time

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse

from . import config
from .config import ModelNotConfigured, Settings
from .errors import GatewayError, install_handlers
from .providers import ChatProvider, GeminiProvider
from .router import AUTO, route
from .schemas import ChatRequest, to_openai_response
from .upstream import call_with_fallback

logger = logging.getLogger("northwind_gateway")

# FastAPI 0.167 records OpenTelemetry spans, metrics and validation-error logs by default,
# on the same global provider Langfuse uses. Validation logs can carry request text, so all
# of it is off; the gateway does its own tracing.
TELEMETRY_OFF = {"tracing": False, "metrics": False, "logs": False, "operation_spans": False,
                 "auto_configure": False}


def prompt_fingerprint(request: ChatRequest) -> tuple[int, str]:
    """(characters, first 16 hex chars of sha256) over all message contents."""
    text = "\n".join(f"{m.role}:{m.content}" for m in request.messages)
    return len(text), hashlib.sha256(text.encode()).hexdigest()[:16]


def create_app(provider: ChatProvider | None = None, settings: Settings | None = None) -> FastAPI:
    """`settings=None` reads the environment on each request, so a missing model name is a
    clear error on the first call, not an import failure."""
    app = FastAPI(title="Northwind LLM Gateway", telemetry=TELEMETRY_OFF)
    install_handlers(app)
    provider = provider or GeminiProvider()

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

    @app.post("/v1/chat/completions")
    def chat_completions(request: ChatRequest, x_route: str | None = Header(default=None)):
        # A plain def: FastAPI runs it in a thread pool, so the blocking model call is fine.
        started = time.perf_counter()
        if request.stream:
            raise GatewayError(400, "Streaming is not supported by this gateway. Send stream=false.",
                               code="stream_not_supported", param="stream")
        s = current_settings()
        decision = route(request, s, x_route)
        result = call_with_fallback(provider, decision, s, request.messages, request.params())
        latency_ms = round((time.perf_counter() - started) * 1000)
        chars, sha = prompt_fingerprint(request)
        logger.info("route=%s reason=%s model=%s fallback=%s tokens_in=%d tokens_out=%d "
                    "latency_ms=%d prompt_chars=%d prompt_sha=%s",
                    decision.tier, decision.reason, result.model, result.fallback_used,
                    result.completion.tokens_in, result.completion.tokens_out, latency_ms, chars, sha)
        headers = {"x-gateway-model": result.model, "x-gateway-route-reason": decision.reason,
                   "x-gateway-fallback": str(result.fallback_used).lower()}
        return JSONResponse(to_openai_response(result.completion, result.model), headers=headers)

    return app


def main() -> None:
    import uvicorn
    from dotenv import load_dotenv

    load_dotenv()  # values stay in the environment; nothing is printed
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # Loopback only: the gateway has no authentication (see the README).
    uvicorn.run(create_app(), host="127.0.0.1", port=config.port())


if __name__ == "__main__":
    main()
