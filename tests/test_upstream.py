"""Fallback paths with a fake provider."""

import pytest

from northwind_gateway.errors import GatewayError
from northwind_gateway.router import RouteDecision
from northwind_gateway.schemas import Message
from northwind_gateway.upstream import call_with_fallback

from conftest import LARGE, SMALL
from fakes import FakeProvider, api_error

MESSAGES = [Message(role="user", content="Hello")]
SMALL_ROUTE = RouteDecision("small", SMALL, "default")
LARGE_ROUTE = RouteDecision("large", LARGE, "keyword:compare")


def call(provider, settings, decision=SMALL_ROUTE):
    return call_with_fallback(provider, decision, settings, MESSAGES, {"temperature": 0})


def test_chosen_model_answers(settings):
    provider = FakeProvider()
    result = call(provider, settings)
    assert (result.model, result.fallback_used) == (SMALL, False)
    assert provider.models_called == [SMALL]


@pytest.mark.parametrize("code", [429, 500, 502, 503, 504])
def test_transient_error_falls_back_to_other_model(settings, code):
    provider = FakeProvider({SMALL: api_error(code)})
    result = call(provider, settings)
    assert (result.model, result.fallback_used) == (LARGE, True)
    assert provider.models_called == [SMALL, LARGE]


def test_large_falls_back_to_small(settings):
    provider = FakeProvider({LARGE: api_error(503)})
    result = call(provider, settings, LARGE_ROUTE)
    assert (result.model, result.fallback_used) == (SMALL, True)


def test_params_and_messages_reach_both_models(settings):
    provider = FakeProvider({SMALL: api_error(429)})
    call(provider, settings)
    assert all(c[1] == MESSAGES and c[2] == {"temperature": 0} for c in provider.calls)


def test_both_fail_is_friendly_503(settings):
    provider = FakeProvider({SMALL: api_error(429), LARGE: api_error(503)})
    with pytest.raises(GatewayError) as info:
        call(provider, settings)
    err = info.value
    assert (err.status, err.code, err.type) == (503, "model_unavailable", "server_error")
    assert "UPSTREAM-RAW-TEXT" not in err.message


def test_fallback_non_transient_failure_is_also_503(settings):
    provider = FakeProvider({SMALL: api_error(503), LARGE: api_error(400, "INVALID_ARGUMENT")})
    with pytest.raises(GatewayError) as info:
        call(provider, settings)
    assert info.value.status == 503


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_non_transient_error_has_no_fallback(settings, code):
    provider = FakeProvider({SMALL: api_error(code, "INVALID_ARGUMENT")})
    with pytest.raises(GatewayError) as info:
        call(provider, settings)
    assert (info.value.status, info.value.code) == (502, "upstream_error")
    assert "UPSTREAM-RAW-TEXT" not in info.value.message
    assert provider.models_called == [SMALL]


def test_unexpected_exception_has_no_fallback(settings):
    provider = FakeProvider({SMALL: ValueError("boom")})
    with pytest.raises(GatewayError) as info:
        call(provider, settings)
    assert info.value.status == 502
    assert provider.models_called == [SMALL]


def test_logs_hold_error_code_not_upstream_text(settings, caplog):
    caplog.set_level("INFO")
    call(FakeProvider({SMALL: api_error(429)}), settings)
    assert "429" in caplog.text
    assert "UPSTREAM-RAW-TEXT" not in caplog.text
