"""Fallback: the chosen model first, then the other one (the pattern from project 3, copied).

1. The chosen model is called. google-genai retries 429 and 503 inside that call.
2. If it still fails with a temporary error (429, 500, 502, 503, 504), the other model gets
   the same request.
3. If that fails too, the caller gets a friendly 503 in the OpenAI error format.
A non-temporary error (bad request, bad key) gets no fallback: it is a 502 with a generic
message. Raw upstream error text is never returned and never logged; logs get the error
class and HTTP code only.
"""

import logging
from dataclasses import dataclass

from google.genai import errors

from .config import Settings
from .errors import FRIENDLY_UNAVAILABLE, GatewayError
from .providers import ChatProvider
from .router import RouteDecision
from .schemas import Completion, Message

logger = logging.getLogger(__name__)

TRANSIENT_CODES = {429, 500, 502, 503, 504}


@dataclass
class UpstreamResult:
    completion: Completion
    model: str  # the model that answered
    fallback_used: bool


def is_transient(error: BaseException) -> bool:
    return isinstance(error, errors.APIError) and error.code in TRANSIENT_CODES


def _describe(error: BaseException) -> str:
    code = getattr(error, "code", None)
    return f"{type(error).__name__}{f' {code}' if code else ''}"


def _upstream_failed() -> GatewayError:
    return GatewayError(502, "The model provider rejected the request.", type="upstream_error",
                        code="upstream_error")


def call_with_fallback(provider: ChatProvider, decision: RouteDecision, settings: Settings,
                       messages: list[Message], params: dict) -> UpstreamResult:
    try:
        return UpstreamResult(provider.complete(decision.model, messages, params), decision.model, False)
    except Exception as error:  # noqa: BLE001 - sorted into transient / not below
        if not is_transient(error):
            logger.error("Model %s failed, no fallback: %s", decision.model, _describe(error))
            raise _upstream_failed() from None
        logger.warning("Model %s failed (%s). Trying the other model.", decision.model, _describe(error))

    fallback = settings.model_for(settings.other_tier(decision.tier))
    try:
        completion = provider.complete(fallback, messages, params)
    except Exception as error:  # noqa: BLE001 - any failure here ends in the friendly error
        logger.error("Fallback model %s failed too: %s", fallback, _describe(error))
        raise GatewayError(503, FRIENDLY_UNAVAILABLE, type="server_error", code="model_unavailable",
                           headers={"retry-after": "60"}) from None
    logger.warning("Fallback model %s answered.", fallback)
    return UpstreamResult(completion, fallback, True)
