"""Fallback: the chosen model first, then the other one (the pattern from project 3, copied).

1. The chosen model is called. google-genai retries 429, 503 and timeouts inside that call.
2. If it still fails with a temporary error (429, 500, 502, 503, 504, or a timeout), the
   other model gets the same request.
3. If that fails too, the caller gets a friendly 503 in the OpenAI error format.
A non-temporary error (bad request, bad key) gets no fallback: it is a 502 with a generic
message. Raw upstream error text is never returned and never logged; logs get
error=timeout, or the error class and HTTP code, only.

Each model call is one Langfuse generation (llm.primary, then llm.fallback), with usage and
the cost from `pricing`; a failed call gets the same error code as the log line.
A failure the caller logs carries `log_code`: upstream_timeout when the last call timed out.
"""

import importlib
import logging
from dataclasses import dataclass

from google.genai import errors

from . import tracing
from .config import Settings
from .errors import FRIENDLY_UNAVAILABLE, GatewayError
from .pricing import Pricing
from .providers import ChatProvider
from .router import RouteDecision
from .schemas import Completion, Message

logger = logging.getLogger(__name__)

TRANSIENT_CODES = {429, 500, 502, 503, 504}


def _timeout_errors() -> tuple[type[BaseException], ...]:
    """google-genai sends through httpx or httpx2 (a fork with its own classes), whichever is
    installed; both raise their TimeoutException when HttpOptions.timeout runs out."""
    found: list[type[BaseException]] = [TimeoutError]
    for name in ("httpx", "httpx2"):
        try:
            found.append(importlib.import_module(name).TimeoutException)
        except ImportError:
            pass
    return tuple(found)


TIMEOUT_ERRORS = _timeout_errors()


@dataclass
class UpstreamResult:
    completion: Completion
    model: str  # the model that answered
    fallback_used: bool
    cost_usd: float | None = None  # None: no pricing given, or the model has no price


def is_timeout(error: BaseException) -> bool:
    return isinstance(error, TIMEOUT_ERRORS)


def is_transient(error: BaseException) -> bool:
    return is_timeout(error) or (isinstance(error, errors.APIError) and error.code in TRANSIENT_CODES)


def error_code(error: BaseException) -> str:
    """'timeout' or '<class> <code>': never the exception's text."""
    if is_timeout(error):
        return "timeout"
    code = getattr(error, "code", None)
    return f"{type(error).__name__}{f' {code}' if code else ''}"


def _describe(error: BaseException) -> str:
    return f"error={error_code(error)}"


def _upstream_failed() -> GatewayError:
    return GatewayError(502, "The model provider rejected the request.", type="upstream_error",
                        code="upstream_error")


def _unavailable(last_error: BaseException) -> GatewayError:
    error = GatewayError(503, FRIENDLY_UNAVAILABLE, type="server_error", code="model_unavailable",
                         headers={"retry-after": "60"})
    if is_timeout(last_error):
        error.log_code = "upstream_timeout"
    return error


def _attempt(provider: ChatProvider, model: str, attempt: str, messages: list[Message],
             params: dict, pricing: Pricing | None) -> tuple[Completion | None, float | None, Exception | None]:
    """One traced model call: (completion, cost, None) or (None, None, error)."""
    with tracing.generation(model, attempt, messages) as generation:
        try:
            completion = provider.complete(model, messages, params)
        except Exception as error:  # noqa: BLE001 - the caller sorts it
            generation.fail(error_code(error))
            return None, None, error
        cost = pricing.cost(model, completion.tokens_in, completion.tokens_out) if pricing else None
        generation.usage(completion.tokens_in, completion.tokens_out, cost)
        generation.answer(completion.text)
        return completion, cost, None


def call_with_fallback(provider: ChatProvider, decision: RouteDecision, settings: Settings,
                       messages: list[Message], params: dict,
                       pricing: Pricing | None = None) -> UpstreamResult:
    completion, cost, error = _attempt(provider, decision.model, "primary", messages, params, pricing)
    if completion is not None:
        return UpstreamResult(completion, decision.model, False, cost)
    if not is_transient(error):
        logger.error("Model %s failed, no fallback: %s", decision.model, _describe(error))
        raise _upstream_failed() from None
    logger.warning("Model %s failed (%s). Trying the other model.", decision.model, _describe(error))

    fallback = settings.model_for(settings.other_tier(decision.tier))
    completion, cost, error = _attempt(provider, fallback, "fallback", messages, params, pricing)
    if completion is None:
        logger.error("Fallback model %s failed too: %s", fallback, _describe(error))
        raise _unavailable(error) from None
    logger.warning("Fallback model %s answered.", fallback)
    return UpstreamResult(completion, fallback, True, cost)
