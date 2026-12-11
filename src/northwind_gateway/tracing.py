"""Langfuse tracing for the gateway, started once per process.

The approach from project 3 (telecom-tickets-mcp), copied, not imported:
- `init_tracing()` is safe to call many times. Without both Langfuse keys it does nothing, so
  tests and a fresh clone run without tracing, and every helper here is a no-op.
- `shutdown()` flushes pending spans. `main()` calls it, and atexit is the backup.

What one request records:
- a blocked request: one `guardrail` observation with metadata only (no input, no output);
- any other request: one span `chat`, and inside it one `generation` per model call
  (`llm.primary`, then `llm.fallback` if the first one failed), with the model, token usage
  and the gateway's own cost from config/prices.yaml. A cache hit has no generation.

Custom metadata goes only through span attributes named `langfuse.observation.metadata.<key>`,
and only these keys: route_reason, cache_hit, fallback_used, blocked, error. `error` holds an
error code ("timeout", "ServerError 503", "model_unavailable"), never an error message.

Privacy: by default Langfuse gets the prompt's length and a sha256 prefix, never message text
(the same as the SQLite log). GW_TRACE_CONTENT=true adds messages and answers, for local
debugging only. Keys are never written anywhere: the Langfuse client reads them itself.

Exceptions do not reach the OpenTelemetry span: OTel would record the exception's text, and
text from an unexpected error may contain anything. The span gets level ERROR and an error
code instead.
"""

import atexit
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace

from .schemas import Message

logger = logging.getLogger(__name__)

REQUIRED = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
LANGFUSE_META = "langfuse.observation.metadata."
METADATA_KEYS = frozenset({"route_reason", "cache_hit", "fallback_used", "blocked", "error"})

_client = None  # the Langfuse client once tracing is on


def enabled() -> bool:
    return _client is not None


def trace_content() -> bool:
    """GW_TRACE_CONTENT=true sends message text to Langfuse. Off by default."""
    return os.environ.get("GW_TRACE_CONTENT", "").strip().lower() == "true"


def init_tracing(*, client=None) -> bool:
    """Turn tracing on. Returns True if tracing is on after the call. `client` lets a test pass
    a Langfuse client wired to an in-memory exporter."""
    global _client
    if _client is not None:
        return True  # already on: do nothing
    if client is None:
        if not all(os.environ.get(name) for name in REQUIRED):
            logger.info("Langfuse keys not set: tracing is off")
            return False
        from langfuse import get_client  # reads LANGFUSE_* from the environment
        client = get_client()
    _client = client
    atexit.register(shutdown)
    logger.info("Langfuse tracing is on (message text: %s)", "on" if trace_content() else "off")
    return True


def shutdown() -> None:
    """Flush pending spans and stop the client. Safe to call many times."""
    global _client
    client, _client = _client, None
    if client is None:
        return
    try:
        client.shutdown()
    except Exception as error:  # noqa: BLE001 - tracing must never break the gateway's exit
        logger.warning("Langfuse flush failed: %s", type(error).__name__)


def _messages(messages: list[Message]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in messages]


class Observation:
    """One Langfuse observation. Every method does nothing when tracing is off."""

    def __init__(self, observation=None, span: trace.Span | None = None):
        self._observation, self._span = observation, span
        self.error: str | None = None

    def set(self, key: str, value: Any) -> None:
        if key not in METADATA_KEYS:
            raise ValueError(f"metadata key {key!r} is not allowed")
        if key == "error":
            self.error = value
        if self._span is None or value is None:
            return
        self._span.set_attribute(LANGFUSE_META + key, value)

    def fail(self, code: str) -> None:
        """Mark the observation as failed with an error code (not a message)."""
        self.set("error", code)
        if self._observation is not None:
            self._observation.update(level="ERROR", status_message=code)

    def answer(self, text: str) -> None:
        """The model's answer, sent only with GW_TRACE_CONTENT=true."""
        if self._observation is not None and trace_content():
            self._observation.update(output=text)

    def usage(self, tokens_in: int, tokens_out: int, cost_usd: float | None) -> None:
        """Token usage and the gateway's own cost (generations only)."""
        if self._observation is None:
            return
        update: dict[str, Any] = {"usage_details": {"input": tokens_in, "output": tokens_out}}
        if cost_usd is not None:
            update["cost_details"] = {"total": cost_usd}
        self._observation.update(**update)


@contextmanager
def _observe(name: str, as_type: str, **kwargs) -> Iterator[Observation]:
    if _client is None:
        yield Observation()
        return
    caught: BaseException | None = None
    with _client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as observation:
        current = Observation(observation, trace.get_current_span())
        try:
            yield current
        except BaseException as error:  # noqa: BLE001 - re-raised below, outside the span
            caught = error
            current.fail(current.error or getattr(error, "code", None) or type(error).__name__)
    if caught is not None:
        raise caught


@contextmanager
def request_span(messages: list[Message], prompt_chars: int, prompt_sha: str) -> Iterator[Observation]:
    """The span for one request that passed the guard."""
    request_input: Any = (_messages(messages) if trace_content()
                          else {"prompt_chars": prompt_chars, "prompt_sha": prompt_sha})
    with _observe("chat", "span", input=request_input) as span:
        yield span


@contextmanager
def generation(model: str, attempt: str, messages: list[Message]) -> Iterator[Observation]:
    """One model call. `attempt` is primary or fallback."""
    kwargs: dict[str, Any] = {"model": model}
    if trace_content():
        kwargs["input"] = _messages(messages)
    with _observe(f"llm.{attempt}", "generation", **kwargs) as observation:
        yield observation


def record_blocked() -> None:
    """A blocked request: one guardrail observation with metadata only."""
    with _observe("guardrail", "guardrail") as observation:
        observation.set("blocked", True)
