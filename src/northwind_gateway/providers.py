"""Model providers. The gateway talks to a ChatProvider; tests use a fake one.

GeminiProvider calls Gemini through google-genai. Retries on HTTP 429 and 503 happen inside
the google-genai call; the retry options are set on every request (request options win over
client options in google-genai). Fallback to the other model is upstream.py's job.
"""

import logging
from typing import Protocol

from google.genai import types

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


def to_gemini(messages: list[Message]) -> tuple[str | None, list[types.Content]]:
    """(system instruction, contents). System messages are joined into the instruction;
    assistant turns get Gemini's role name 'model'."""
    system = "\n\n".join(m.content for m in messages if m.role == "system") or None
    contents = [types.Content(role="model" if m.role == "assistant" else "user",
                              parts=[types.Part(text=m.content)])
                for m in messages if m.role != "system"]
    return system, contents


def build_config(system: str | None, params: dict) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=system,
        temperature=params.get("temperature"),
        top_p=params.get("top_p"),
        max_output_tokens=params.get("max_tokens"),
        stop_sequences=params.get("stop"),
        seed=params.get("seed"),
        http_options=types.HttpOptions(retry_options=retry_options()),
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
    """The client is built on first use, so importing or constructing this needs no API key."""

    def __init__(self, client=None):
        self._client = client

    def _get_client(self):
        if self._client is None:
            from google import genai  # reads GOOGLE_API_KEY from the environment
            self._client = genai.Client()
        return self._client

    def complete(self, model: str, messages: list[Message], params: dict) -> Completion:
        system, contents = to_gemini(messages)
        response = self._get_client().models.generate_content(
            model=model, contents=contents, config=build_config(system, params))
        return to_completion(response)
