"""Routing: deterministic rules, no LLM. The first rule that matches wins.

1. `model` names a configured model           -> that model      reason "explicit_model"
2. header `x-route: small|large`              -> that tier       reason "header"
3. user text longer than GW_LONG_PROMPT_CHARS -> large           reason "long_prompt"
4. user text has a complex-work keyword       -> large           reason "keyword:<word>"
5. otherwise                                  -> small           reason "default"

Rules 3 and 4 look at user messages only: an app's long system prompt should not send every
call to the large model.
"""

import re
from dataclasses import dataclass

from .config import Settings
from .errors import GatewayError
from .schemas import ChatRequest

AUTO = "auto"
TIERS = ("small", "large")

# Words that signal multi-step reasoning or careful work. Whole words or phrases only.
KEYWORDS = (
    "analyze", "analyse", "analysis", "compare", "comparison", "step by step", "prove",
    "refactor", "architecture", "regulation", "regulatory", "compliance", "risk assessment",
    "reconcile", "root cause", "trade-off", "trade-offs", "evaluate", "strategy",
)
_KEYWORD_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in KEYWORDS) + r")\b", re.IGNORECASE)


@dataclass(frozen=True)
class RouteDecision:
    tier: str  # small | large
    model: str
    reason: str


def _decision(tier: str, settings: Settings, reason: str) -> RouteDecision:
    return RouteDecision(tier=tier, model=settings.model_for(tier), reason=reason)


def find_keyword(text: str) -> str | None:
    match = _KEYWORD_RE.search(text)
    return match.group(1).lower() if match else None


def route(request: ChatRequest, settings: Settings, route_header: str | None = None) -> RouteDecision:
    model = request.model.strip()
    if model == settings.small_model:
        return _decision("small", settings, "explicit_model")
    if model == settings.large_model:
        return _decision("large", settings, "explicit_model")
    if model.lower() != AUTO:
        valid = ", ".join([AUTO, settings.small_model, settings.large_model])
        raise GatewayError(400, f"The model '{model}' is not available. Valid names: {valid}.",
                           code="model_not_found", param="model")

    if route_header is not None:
        tier = route_header.strip().lower()
        if tier not in TIERS:
            raise GatewayError(400, "The x-route header must be 'small' or 'large'.",
                               code="invalid_route_header")
        return _decision(tier, settings, "header")

    text = request.user_text()
    if len(text) > settings.long_prompt_chars:
        return _decision("large", settings, "long_prompt")
    keyword = find_keyword(text)
    if keyword:
        return _decision("large", settings, f"keyword:{keyword}")
    return _decision("small", settings, "default")
