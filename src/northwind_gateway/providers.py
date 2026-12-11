"""Model providers. The gateway talks to a ChatProvider; tests use a fake one.

GeminiProvider calls Gemini through google-genai. Retries on HTTP 429 and 503 happen inside
the google-genai call; the retry options are set on every request (request options win over
client options in google-genai). Fallback to the other model is upstream.py's job.

Every request also carries a timeout (GW_UPSTREAM_TIMEOUT_S, default 20 s). Checked in
google-genai 3.9.0: HttpOptions.timeout is in milliseconds; it is set on the HTTP request once
and every retry attempt reuses it, so it limits each attempt, not the whole call. google-genai
retries an httpx/httpx2 TimeoutException whatever http_status_codes says, and re-raises it
after the last attempt. Without a timeout the httpx client waits forever.
"""

import logging
from typing import Protocol

from google.genai import types

from . import config
from .schemas import Completion, Message

logger = logging.getLogger(__name__)

RETRY_CODES = [429, 503]
FINISH_REASONS = {"STOP": "stop", "MAX_TOKENS": "length"}  # anything else: content_filter


class ChatProvider(Protocol):
    def complete(self, model: str, messages: list[Message], params: dict) -> Completion:
        """One model call. Raises on failure (google.genai.errors.APIError for HTTP errors)."""


def retry_options() -> types.HttpRetryOptions:
    """3 tries in total: wait about 1 s, then about 2 s (exponential, with jitter), max 8 s."""
    return types.HttpRetryOptions(attempts=3, initial_delay=1.0, max_delay=8.0, exp_base=2.0,
                                  jitter=1.0, http_status_codes=RETRY_CODES)


def max_backoff_s(options: types.HttpRetryOptions) -> float:
    """The longest total wait between attempts: tenacity's wait_exponential_jitter waits
    initial * exp_base**(n-1) + up to `jitter` before attempt n+1, capped at max_delay."""
    return sum(min(options.initial_delay * options.exp_base ** n + options.jitter, options.max_delay)
               for n in range(options.attempts - 1))


def worst_case_wait_s(timeout_s: float, options: types.HttpRetryOptions | None = None) -> float:
    """The longest a gateway request can wait upstream when every attempt times out: the
    chosen model and the fallback model, each attempts x timeout + backoff."""
    options = options or retry_options()
    return 2 * (options.attempts * timeout_s + max_backoff_s(options))


def to_gemini(messages: list[Message]) -> tuple[str | None, list[types.Content]]:
    """(system instruction, contents). System messages are joined into the instruction;
    assistant turns get Gemini's role name 'model'."""
    system = "\n\n".join(m.content for m in messages if m.role == "system") or None
    contents = [types.Content(role="model" if m.role == "assistant" else "user",
                              parts=[types.Part(text=m.content)])
                for m in messages if m.role != "system"]
    return system, contents


def build_config(system: str | None, params: dict, timeout_s: int) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=system,
        temperature=params.get("temperature"),
        top_p=params.get("top_p"),
        max_output_tokens=params.get("max_tokens"),
        stop_sequences=params.get("stop"),
        seed=params.get("seed"),
        http_options=types.HttpOptions(retry_options=retry_options(), timeout=timeout_s * 1000),
    )


def _finish_reason(response) -> str:
    candidates = getattr(response, "candidates", None) or []
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    if reason is None:
        return "stop"
    name = getattr(reason, "name", str(reason))
    return FINISH_REASONS.get(name, "content_filter")


def to_completion(response) -> Completion:
    usage = getattr(response, "usage_metadata", None)
    tokens_in = (getattr(usage, "prompt_token_count", None) or 0) if usage else 0
    tokens_out = 0
    if usage:
        tokens_out = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    return Completion(text=response.text or "", finish_reason=_finish_reason(response),
                      tokens_in=tokens_in, tokens_out=tokens_out)


class GeminiProvider:
    """The client is built on first use, so importing or constructing this needs no API key.
    `timeout_s=None` reads GW_UPSTREAM_TIMEOUT_S now (main() loads .env before this)."""

    def __init__(self, client=None, timeout_s: int | None = None):
        self._client = client
        self.timeout_s = timeout_s if timeout_s is not None else config.upstream_timeout_s()

    def _get_client(self):
        if self._client is None:
            from google import genai  # reads GOOGLE_API_KEY from the environment
            self._client = genai.Client()
        return self._client

    def complete(self, model: str, messages: list[Message], params: dict) -> Completion:
        system, contents = to_gemini(messages)
        response = self._get_client().models.generate_content(
            model=model, contents=contents, config=build_config(system, params, self.timeout_s))
        return to_completion(response)
