"""Fakes for offline tests: no network, no API key."""

from types import SimpleNamespace

from google.genai import errors

from northwind_gateway.schemas import Completion


def api_error(code, status="UNAVAILABLE"):
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "status": status,
                                "message": "UPSTREAM-RAW-TEXT This model is currently experiencing high demand."}})


def completion(text="Hello from the fake model.", tokens_in=12, tokens_out=7):
    return Completion(text=text, finish_reason="stop", tokens_in=tokens_in, tokens_out=tokens_out)


class FakeProvider:
    """Answers from `replies`: a dict {model: Completion or exception}, or a callable
    (model, messages, params) -> Completion or exception. A missing model answers with a
    default completion. Records every call."""

    def __init__(self, replies=None):
        self.replies = replies or {}
        self.calls = []

    def complete(self, model, messages, params):
        self.calls.append((model, messages, params))
        reply = (self.replies(model, messages, params) if callable(self.replies)
                 else self.replies.get(model, completion(f"answer from {model}")))
        if isinstance(reply, BaseException):
            raise reply
        return reply

    @property
    def models_called(self):
        return [c[0] for c in self.calls]


class FakeGenaiClient:
    """Stands in for google.genai.Client: client.models.generate_content(**kwargs).
    Records the kwargs and returns `response`."""

    def __init__(self, response):
        self.response = response
        self.requests = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs):
        self.requests.append(kwargs)
        return self.response


def gemini_response(text="Hi", finish="STOP", prompt=10, candidates=5, thoughts=None):
    usage = SimpleNamespace(prompt_token_count=prompt, candidates_token_count=candidates,
                            thoughts_token_count=thoughts)
    candidate = SimpleNamespace(finish_reason=SimpleNamespace(name=finish) if finish else None)
    return SimpleNamespace(text=text, candidates=[candidate], usage_metadata=usage)


def upstream_timeout():
    """What google-genai re-raises after its last attempt runs out of HttpOptions.timeout."""
    import httpx
    return httpx.ReadTimeout("The read operation timed out")
