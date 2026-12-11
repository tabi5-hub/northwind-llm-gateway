"""The HTTP API through FastAPI's TestClient and the openai SDK, with a fake provider."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import OpenAI
from opentelemetry import metrics, trace

from northwind_gateway.app import TELEMETRY_OFF, create_app

from conftest import LARGE, SMALL
from fakes import FakeProvider, api_error, completion

URL = "/v1/chat/completions"
SECRET_PROMPT = "Customer 4711 asks about the overdraft on account NW-99"


def client_for(provider=None, **kwargs):
    return TestClient(create_app(provider or FakeProvider()), raise_server_exceptions=False, **kwargs)


def body(content=SECRET_PROMPT, **extra):
    return {"model": "auto", "messages": [{"role": "user", "content": content}], **extra}


def assert_openai_error(response, status, code):
    assert response.status_code == status
    error = response.json()["error"]
    assert set(error) == {"message", "type", "param", "code"}
    assert error["code"] == code
    return error


# ---- success ----

def test_response_has_openai_shape_and_route_headers():
    provider = FakeProvider({SMALL: completion("Your overdraft limit is 500 EUR.", 12, 7)})
    response = client_for(provider).post(URL, json=body(temperature=0))
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion" and data["id"].startswith("chatcmpl-")
    assert data["model"] == SMALL
    assert data["choices"] == [{"index": 0, "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "Your overdraft limit is 500 EUR."}}]
    assert data["usage"] == {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}
    assert response.headers["x-gateway-model"] == SMALL
    assert response.headers["x-gateway-route-reason"] == "default"
    assert response.headers["x-gateway-fallback"] == "false"


def test_route_header_is_used():
    response = client_for().post(URL, json=body(), headers={"x-route": "large"})
    assert response.headers["x-gateway-model"] == LARGE
    assert response.headers["x-gateway-route-reason"] == "header"


def test_fallback_is_visible_in_headers_and_body():
    response = client_for(FakeProvider({SMALL: api_error(503)})).post(URL, json=body())
    assert response.status_code == 200
    assert response.json()["model"] == LARGE
    assert response.headers["x-gateway-fallback"] == "true"


def test_params_reach_the_provider():
    provider = FakeProvider()
    client_for(provider).post(URL, json=body(temperature=0, max_tokens=50, stop="END",
                                             logprobs=True))  # unknown field: ignored
    assert provider.calls[0][2] == {"temperature": 0, "max_tokens": 50, "stop": ["END"]}


def test_openai_sdk_works_by_changing_base_url():
    provider = FakeProvider({LARGE: completion("Comparison done.")})
    sdk = OpenAI(api_key="not-used", base_url="http://testserver/v1", max_retries=0,
                 http_client=client_for(provider))
    raw = sdk.chat.completions.with_raw_response.create(
        model="auto", temperature=0, messages=[{"role": "user", "content": "Compare these two loans"}])
    result = raw.parse()
    assert result.choices[0].message.content == "Comparison done."
    assert result.model == LARGE
    assert result.usage.total_tokens == 19
    assert raw.headers["x-gateway-route-reason"] == "keyword:compare"


def test_models_endpoint_lists_auto_and_both_models():
    data = client_for().get("/v1/models").json()
    assert [m["id"] for m in data["data"]] == ["auto", SMALL, LARGE]


def test_healthz():
    assert client_for().get("/healthz").json() == {"status": "ok"}


# ---- errors in the OpenAI format ----

def test_streaming_is_400():
    error = assert_openai_error(client_for().post(URL, json=body(stream=True)), 400, "stream_not_supported")
    assert error["param"] == "stream"


@pytest.mark.parametrize("payload", [
    {"messages": []},
    {"messages": [{"role": "system", "content": "only a system message"}]},
    {"messages": [{"role": "tool", "content": "x"}]},
    {"messages": [{"role": "user", "content": SECRET_PROMPT}], "temperature": 5},
    {"model": "auto"},
])
def test_invalid_body_is_400_without_echoing_it(payload):
    response = client_for().post(URL, json=payload)
    error = assert_openai_error(response, 400, "invalid_body")
    assert error["type"] == "invalid_request_error"
    assert SECRET_PROMPT not in response.text


def test_malformed_json_is_400():
    response = client_for().post(URL, content=b"{not json", headers={"content-type": "application/json"})
    assert_openai_error(response, 400, "invalid_body")


def test_unknown_model_is_400():
    error = assert_openai_error(client_for().post(URL, json=body(model="gpt-4o")), 400, "model_not_found")
    assert SMALL in error["message"] and LARGE in error["message"]


def test_bad_route_header_is_400():
    assert_openai_error(client_for().post(URL, json=body(), headers={"x-route": "huge"}),
                        400, "invalid_route_header")


def test_both_models_down_is_friendly_503():
    provider = FakeProvider({SMALL: api_error(429), LARGE: api_error(503)})
    response = client_for(provider).post(URL, json=body())
    error = assert_openai_error(response, 503, "model_unavailable")
    assert "try again" in error["message"]
    assert "UPSTREAM-RAW-TEXT" not in response.text
    assert response.headers["retry-after"] == "60"


def test_upstream_rejection_is_502_without_raw_text():
    response = client_for(FakeProvider({SMALL: api_error(400, "INVALID_ARGUMENT")})).post(URL, json=body())
    assert_openai_error(response, 502, "upstream_error")
    assert "UPSTREAM-RAW-TEXT" not in response.text


def test_missing_model_config_names_the_variable(monkeypatch):
    monkeypatch.delenv("GW_LARGE_MODEL")
    error = assert_openai_error(client_for().post(URL, json=body()), 500, "model_not_configured")
    assert "GW_LARGE_MODEL" in error["message"]


def test_unexpected_error_is_generic_500():
    app = create_app(FakeProvider())

    @app.get("/boom")
    def boom():
        raise RuntimeError(SECRET_PROMPT)

    response = TestClient(app, raise_server_exceptions=False).get("/boom")
    assert_openai_error(response, 500, "internal_error")
    assert SECRET_PROMPT not in response.text


# ---- privacy ----

def test_log_line_has_hash_and_length_not_prompt_text(caplog):
    caplog.set_level("INFO", logger="northwind_gateway")
    client_for().post(URL, json=body(), headers={"x-route": "small"})
    line = next(r.getMessage() for r in caplog.records if "route=" in r.getMessage())
    assert "reason=header" in line and f"model={SMALL}" in line and "prompt_sha=" in line
    assert SECRET_PROMPT not in caplog.text


def test_fastapi_telemetry_stays_off_even_with_a_tracer_provider():
    # FastAPI 0.167 turns its own spans on once a tracer provider exists (Langfuse sets one).
    # Explicit providers stand in for that here; no SDK or exporter needed.
    providers = {"tracer_provider": trace.NoOpTracerProvider(), "meter_provider": metrics.NoOpMeterProvider()}
    assert FastAPI(telemetry=providers)._native_telemetry.enabled() is True
    assert FastAPI(telemetry={**TELEMETRY_OFF, **providers})._native_telemetry.enabled() is False
    assert all(create_app(FakeProvider())._telemetry[k] is False for k in TELEMETRY_OFF)
