"""Routing rules: deterministic, no model calls."""

import pytest

from northwind_gateway.errors import GatewayError
from northwind_gateway.router import route
from northwind_gateway.schemas import ChatRequest

from conftest import LARGE, SMALL


def req(user="What are your opening hours?", model="auto", system=None):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return ChatRequest(model=model, messages=messages)


def test_short_prompt_goes_small(settings):
    d = route(req(), settings)
    assert (d.tier, d.model, d.reason) == ("small", SMALL, "default")


def test_prompt_at_threshold_stays_small(settings):
    assert route(req("x" * 100), settings).tier == "small"


def test_prompt_over_threshold_goes_large(settings):
    d = route(req("x" * 101), settings)
    assert (d.tier, d.model, d.reason) == ("large", LARGE, "long_prompt")


@pytest.mark.parametrize("text,keyword", [
    ("Compare the two loan offers", "compare"),
    ("Please ANALYSE this transaction pattern", "analyse"),
    ("Explain step by step how interest accrues", "step by step"),
    ("Find the root cause of the failed batch", "root cause"),
    ("Analyzing the ledger, where does the gap come from?", "analyzing"),
    ("We need a reconciliation of both statements", "reconciliation"),
    ("Comparing both offers, which is cheaper?", "comparing"),
    ("List the trade-offs", "trade-offs"),
])
def test_keyword_goes_large(settings, text, keyword):
    d = route(req(text), settings)
    assert (d.tier, d.reason) == ("large", f"keyword:{keyword}")


@pytest.mark.parametrize("text", [
    "Is this offer incomparable?",      # stem must start a word
    "Please provide the form.",         # "prov" only as prove/proves/proved/proven/proving
    "Who will approve the loan?",
])
def test_keyword_stem_must_start_a_word(settings, text):
    assert route(req(text), settings).tier == "small"


def test_system_message_is_ignored_for_length_and_keywords(settings):
    d = route(req("Hi", system="Analyze everything carefully. " + "x" * 500), settings)
    assert (d.tier, d.reason) == ("small", "default")


def test_route_header_small_beats_keyword(settings):
    d = route(req("Compare these two offers"), settings, "small")
    assert (d.tier, d.reason) == ("small", "header")


@pytest.mark.parametrize("header", ["large", " LARGE "])
def test_route_header_large(settings, header):
    d = route(req(), settings, header)
    assert (d.tier, d.reason) == ("large", "header")


def test_bad_route_header_is_400(settings):
    with pytest.raises(GatewayError) as info:
        route(req(), settings, "medium")
    assert (info.value.status, info.value.code) == (400, "invalid_route_header")


@pytest.mark.parametrize("model,tier", [(SMALL, "small"), (LARGE, "large")])
def test_explicit_model(settings, model, tier):
    d = route(req(model=model), settings)
    assert (d.tier, d.model, d.reason) == (tier, model, "explicit_model")


def test_explicit_model_beats_header(settings):
    d = route(req(model=SMALL), settings, "large")
    assert (d.model, d.reason) == (SMALL, "explicit_model")


def test_auto_is_case_insensitive(settings):
    assert route(req(model="AUTO"), settings).reason == "default"


def test_unknown_model_is_400_and_lists_valid_names(settings):
    with pytest.raises(GatewayError) as info:
        route(req(model="gpt-4o"), settings)
    err = info.value
    assert (err.status, err.code, err.param) == (400, "model_not_found", "model")
    for name in ("auto", SMALL, LARGE):
        assert name in err.message
