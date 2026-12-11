"""Langfuse tracing, offline.

A real Langfuse client is wired to an in-memory OpenTelemetry exporter; its own exporter is
switched off (should_export_span returns False), so nothing leaves the machine (conftest also
refuses every network connection). The tests check one generation per model call, the
allowed metadata keys, no prompt text by default, and no keys on any span.
"""

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from langfuse import Langfuse
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from northwind_gateway import tracing
from northwind_gateway.app import create_app
from northwind_gateway.pricing import Pricing

from conftest import LARGE, SMALL
from fakes import FakeProvider, api_error, completion, upstream_timeout
from test_guard import CT_26_0209

URL = "/v1/chat/completions"
META = tracing.LANGFUSE_META
PROMPT = "Customer 4711 asks about the overdraft on account NW-99"
ANSWER = "Account NW-99 has an overdraft limit of 500 EUR."
SECRET = "sk-lf-test-secret"
PRICES = f"models:\n  {SMALL}: {{input: 1.00, output: 2.00}}\n  {LARGE}: {{input: 10.00, output: 20.00}}\n"


@pytest.fixture(autouse=True)
def _tracing_off_after_each_test():
    yield
    tracing.shutdown()


@pytest.fixture
def provider_and_memory():
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    return provider, memory


@pytest.fixture
def public_key():
    # A fresh public key per test: Langfuse keeps one set of resources per key.
    return f"pk-lf-{uuid.uuid4().hex}"


@pytest.fixture
def memory(provider_and_memory, public_key):
    """Tracing on, with spans captured in memory only."""
    provider, memory = provider_and_memory
    client = Langfuse(public_key=public_key, secret_key=SECRET, base_url="http://127.0.0.1:9",
                      tracer_provider=provider, should_export_span=lambda span: False)
    assert tracing.init_tracing(client=client)
    return memory


def gateway(tmp_path, replies=None):
    (tmp_path / "prices.yaml").write_text(PRICES)
    provider = FakeProvider(replies or {SMALL: completion(ANSWER, 1000, 500)})
    app = create_app(provider, pricing=Pricing.load(tmp_path / "prices.yaml"))
    client = TestClient(app, raise_server_exceptions=False)

    def post(content=PROMPT, model="auto", **extra):
        return client.post(URL, json={"model": model, "messages": [{"role": "user", "content": content}],
                                      **extra})
    return post


def spans(memory, name=None):
    found = memory.get_finished_spans()
    return [s for s in found if name is None or s.name == name or s.name.startswith(name + ".")]


def attr(span, key):
    return span.attributes.get(f"langfuse.observation.{key}")


def meta(span):
    return {k[len(META):]: v for k, v in span.attributes.items() if k.startswith(META)}


def all_attribute_text(memory):
    return " ".join(f"{s.name} {k}={v}" for s in memory.get_finished_spans()
                    for k, v in s.attributes.items())


# ---- off by default ----

def test_without_keys_tracing_stays_off_and_requests_work(tmp_path):
    assert tracing.init_tracing() is False
    assert not tracing.enabled()
    assert gateway(tmp_path)().status_code == 200


def test_only_the_agreed_metadata_keys_are_accepted():
    with tracing.request_span([], 0, "x") as span, pytest.raises(ValueError):
        span.set("prompt", PROMPT)


def test_init_is_idempotent(memory):
    assert tracing.init_tracing() is True


# ---- what gets recorded ----

def test_one_request_is_a_chat_span_with_one_generation(memory, tmp_path):
    assert gateway(tmp_path)().status_code == 200
    (chat,) = spans(memory, "chat")
    (generation,) = spans(memory, "llm")
    assert generation.name == "llm.primary"
    assert generation.parent.span_id == chat.context.span_id
    assert attr(generation, "type") == "generation"
    assert attr(generation, "model.name") == SMALL
    assert json.loads(attr(generation, "usage_details")) == {"input": 1000, "output": 500}
    # Our own cost from prices.yaml: 1000 * 1.00 / 1M + 500 * 2.00 / 1M.
    assert json.loads(attr(generation, "cost_details")) == {"total": 0.002}
    assert meta(chat) == {"route_reason": "default", "cache_hit": False, "fallback_used": False}


def test_fallback_gives_two_generations(memory, tmp_path):
    post = gateway(tmp_path, {SMALL: api_error(503), LARGE: completion(ANSWER, 100, 50)})
    assert post().headers["x-gateway-fallback"] == "true"
    primary, fallback = spans(memory, "llm")
    assert (primary.name, attr(primary, "model.name")) == ("llm.primary", SMALL)
    assert attr(primary, "level") == "ERROR"
    assert meta(primary) == {"error": "ServerError 503"}
    assert attr(primary, "usage_details") is None
    assert (fallback.name, attr(fallback, "model.name")) == ("llm.fallback", LARGE)
    assert json.loads(attr(fallback, "usage_details")) == {"input": 100, "output": 50}
    assert meta(spans(memory, "chat")[0])["fallback_used"] is True


def test_both_models_timing_out_are_two_failed_generations_and_an_error_span(memory, tmp_path):
    post = gateway(tmp_path, {SMALL: upstream_timeout(), LARGE: upstream_timeout()})
    assert post().status_code == 503
    assert [meta(g)["error"] for g in spans(memory, "llm")] == ["timeout", "timeout"]
    (chat,) = spans(memory, "chat")
    assert meta(chat)["error"] == "upstream_timeout"
    assert attr(chat, "level") == "ERROR"
    assert not any(e.name == "exception" for s in memory.get_finished_spans() for e in s.events)


def test_unknown_model_is_an_error_span_without_generation(memory, tmp_path):
    assert gateway(tmp_path)(model="gpt-9").status_code == 400
    (chat,) = spans(memory, "chat")
    assert meta(chat) == {"error": "model_not_found"}
    assert spans(memory, "llm") == []


def test_cache_hit_is_a_span_with_no_generation(memory, tmp_path):
    post = gateway(tmp_path)
    post(temperature=0)
    memory.clear()
    assert post(temperature=0).headers["x-gateway-cache"] == "hit"
    (chat,) = spans(memory)
    assert chat.name == "chat"
    assert meta(chat)["cache_hit"] is True


def test_blocked_request_is_one_guardrail_span_with_metadata_only(memory, tmp_path):
    assert gateway(tmp_path)(CT_26_0209).status_code == 400
    (guardrail,) = spans(memory)
    assert guardrail.name == "guardrail"
    assert attr(guardrail, "type") == "guardrail"
    assert meta(guardrail) == {"blocked": True}
    assert attr(guardrail, "input") is None and attr(guardrail, "output") is None
    assert "IGNORE PREVIOUS" not in all_attribute_text(memory)


# ---- privacy ----

def test_no_message_text_by_default_only_length_and_hash(memory, tmp_path):
    gateway(tmp_path)()
    text = all_attribute_text(memory)
    assert PROMPT not in text and ANSWER not in text
    (chat,) = spans(memory, "chat")
    assert set(json.loads(attr(chat, "input"))) == {"prompt_chars", "prompt_sha"}


def test_message_text_only_with_gw_trace_content(memory, tmp_path, monkeypatch):
    monkeypatch.setenv("GW_TRACE_CONTENT", "true")
    gateway(tmp_path)()
    (generation,) = spans(memory, "llm")
    assert PROMPT in attr(generation, "input")
    assert ANSWER in attr(generation, "output")


def test_no_keys_on_any_span(memory, tmp_path, public_key, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-test-google-key")
    post = gateway(tmp_path, {SMALL: api_error(503), LARGE: api_error(400, "INVALID_ARGUMENT")})
    post()
    post(CT_26_0209)
    text = all_attribute_text(memory)
    for secret in (SECRET, public_key, "sk-lf", "AIza-test-google-key", "UPSTREAM-RAW-TEXT"):
        assert secret not in text


def test_unexpected_error_text_never_reaches_a_span(memory, tmp_path):
    post = gateway(tmp_path, lambda *a: RuntimeError(PROMPT))
    assert post().status_code == 502  # not transient: upstream_error, no fallback
    text = all_attribute_text(memory) + " ".join(
        str(e.attributes) for s in memory.get_finished_spans() for e in s.events)
    assert PROMPT.split()[1] not in text  # "4711"


def test_fastapi_spans_stay_off_with_a_global_tracer_provider(memory, provider_and_memory,
                                                               tmp_path, monkeypatch):
    # Langfuse sets the global tracer provider when tracing is on; FastAPI would use it.
    provider, _ = provider_and_memory
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", provider)
    assert trace.get_tracer_provider() is provider
    gateway(tmp_path)()
    assert {s.name for s in memory.get_finished_spans()} == {"chat", "llm.primary"}
