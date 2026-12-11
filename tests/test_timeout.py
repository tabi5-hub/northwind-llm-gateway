"""Upstream timeout: set on every request, retried by google-genai, then fallback, then 503.
All offline: a fake provider raises the timeout google-genai would re-raise."""

import importlib.util
import logging
from pathlib import Path

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from google.genai import _api_client

from northwind_gateway.app import create_app
from northwind_gateway.config import upstream_timeout_s
from northwind_gateway.errors import GatewayError
from northwind_gateway.providers import GeminiProvider, max_backoff_s, retry_options, worst_case_wait_s
from northwind_gateway.router import RouteDecision
from northwind_gateway.schemas import Message
from northwind_gateway.upstream import call_with_fallback, is_transient

from conftest import LARGE, SMALL
from fakes import FakeGenaiClient, FakeProvider, completion, gemini_response, upstream_timeout

SECRET_PROMPT = "Customer 4711 asks about the overdraft on account NW-99"
MESSAGES = [Message(role="user", content=SECRET_PROMPT)]
SMALL_ROUTE = RouteDecision("small", SMALL, "default")
URL = "/v1/chat/completions"
ROOT = Path(__file__).resolve().parents[1]


# ---- setting ----

def test_default_timeout_is_20_s():
    assert upstream_timeout_s() == 20


def test_timeout_from_env(monkeypatch):
    monkeypatch.setenv("GW_UPSTREAM_TIMEOUT_S", "7")
    assert upstream_timeout_s() == 7
    assert GeminiProvider().timeout_s == 7


@pytest.mark.parametrize("raw", ["0", "-5", "soon"])
def test_bad_timeout_names_the_variable(monkeypatch, raw):
    monkeypatch.setenv("GW_UPSTREAM_TIMEOUT_S", raw)
    with pytest.raises(ValueError, match="GW_UPSTREAM_TIMEOUT_S") as info:
        upstream_timeout_s()
    assert raw not in str(info.value)  # names the variable, never echoes the value


# ---- provider: timeout on every request, in milliseconds ----

def test_timeout_in_ms_on_every_request(monkeypatch):
    monkeypatch.setenv("GW_UPSTREAM_TIMEOUT_S", "12")
    client = FakeGenaiClient(gemini_response())
    provider = GeminiProvider(client=client)
    for _ in range(2):
        provider.complete("gemini-x", MESSAGES, {})
    for request in client.requests:
        options = request["config"].http_options
        assert options.timeout == 12_000  # HttpOptions.timeout is in milliseconds
        assert options.retry_options.attempts == 3


def test_installed_google_genai_converts_ms_to_seconds():
    assert _api_client.get_timeout_in_seconds(20_000) == 20.0


@pytest.mark.parametrize("error", [httpx.ReadTimeout("t"), httpx.ConnectTimeout("t")])
def test_installed_google_genai_retries_timeouts(error):
    # Our retry options list only 429 and 503, yet google-genai retries timeouts too.
    retry = _api_client.retry_args(retry_options())["retry"]
    assert retry.predicate(error)


# ---- worst case ----

def test_worst_case_wait():
    # wait before attempt n+1: 1 * 2**(n-1) + up to 1 s jitter -> at most 2 s + 3 s = 5 s
    assert max_backoff_s(retry_options()) == 5.0
    # 2 models x (3 attempts x 20 s + 5 s)
    assert worst_case_wait_s(20) == 130.0


# ---- fallback ----

def call(provider, settings):
    return call_with_fallback(provider, SMALL_ROUTE, settings, MESSAGES, {})


def test_timeout_is_transient():
    assert is_transient(upstream_timeout())
    assert is_transient(TimeoutError())


def test_httpx2_timeout_is_transient():
    httpx2 = pytest.importorskip("httpx2")
    assert is_transient(httpx2.ReadTimeout("t"))


def test_timeout_falls_back_to_other_model(settings):
    provider = FakeProvider({SMALL: upstream_timeout()})
    result = call(provider, settings)
    assert (result.model, result.fallback_used) == (LARGE, True)
    assert provider.models_called == [SMALL, LARGE]


def test_both_time_out_is_friendly_503(settings):
    provider = FakeProvider({SMALL: upstream_timeout(), LARGE: upstream_timeout()})
    with pytest.raises(GatewayError) as info:
        call(provider, settings)
    err = info.value
    assert (err.status, err.code, err.headers["retry-after"]) == (503, "model_unavailable", "60")


def test_timeout_is_logged_as_error_timeout_without_prompt_text(settings, caplog):
    caplog.set_level(logging.INFO)
    with pytest.raises(GatewayError):
        call(FakeProvider({SMALL: upstream_timeout(), LARGE: upstream_timeout()}), settings)
    lines = [r.getMessage() for r in caplog.records if r.name == "northwind_gateway.upstream"]
    assert len(lines) == 2 and all("error=timeout" in line for line in lines)
    assert SECRET_PROMPT not in caplog.text and "4711" not in caplog.text


# ---- through the HTTP API ----

def test_api_timeout_then_fallback_answer():
    provider = FakeProvider({SMALL: upstream_timeout(), LARGE: completion("late but fine")})
    client = TestClient(create_app(provider), raise_server_exceptions=False)
    response = client.post(URL, json={"model": "auto", "messages": [{"role": "user", "content": SECRET_PROMPT}]})
    assert response.status_code == 200
    assert response.headers["x-gateway-fallback"] == "true"
    assert response.headers["x-gateway-model"] == LARGE


def test_api_both_time_out_is_friendly_503():
    provider = FakeProvider({SMALL: upstream_timeout(), LARGE: upstream_timeout()})
    client = TestClient(create_app(provider), raise_server_exceptions=False)
    response = client.post(URL, json={"model": "auto", "messages": [{"role": "user", "content": SECRET_PROMPT}]})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
    assert response.headers["retry-after"] == "60"


# ---- smoke script ----

def _load_smoke():
    spec = importlib.util.spec_from_file_location("smoke", ROOT / "scripts" / "smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _smoke_with_transport(monkeypatch, handler):
    smoke = _load_smoke()
    real = smoke.OpenAI
    seen = {}

    def make(**kwargs):
        seen.update(kwargs)
        return real(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(smoke, "OpenAI", make)
    return smoke, seen


def test_smoke_client_timeout_is_above_gateway_worst_case(monkeypatch):
    smoke = _load_smoke()
    assert smoke.client_timeout_s() > worst_case_wait_s(20)
    monkeypatch.setenv("GW_UPSTREAM_TIMEOUT_S", "40")
    assert smoke.client_timeout_s() > worst_case_wait_s(40)


def test_smoke_reports_client_timeout_not_no_gateway(monkeypatch, capsys):
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)
    smoke, seen = _smoke_with_transport(monkeypatch, handler)
    assert issubclass(openai.APITimeoutError, openai.APIConnectionError)  # why the order matters
    assert smoke.main() == 1
    out = capsys.readouterr().out
    assert "Client timeout: no answer after" in out and " s " in out
    assert "No gateway" not in out
    assert seen["timeout"] == smoke.client_timeout_s()


def test_smoke_still_reports_no_gateway_on_connection_error(monkeypatch, capsys):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)
    smoke, _ = _smoke_with_transport(monkeypatch, handler)
    assert smoke.main() == 2
    assert "No gateway at" in capsys.readouterr().out
