"""Step 2 through the HTTP API: guard, cache, request log and cost, with a fake provider."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from northwind_gateway import config
from northwind_gateway.app import create_app
from northwind_gateway.cache import CacheStore
from northwind_gateway.pricing import Pricing
from northwind_gateway.requestlog import RequestLog

from conftest import LARGE, SMALL
from fakes import FakeProvider, api_error, completion
from test_guard import CT_26_0209

URL = "/v1/chat/completions"
PROMPT = "Customer 4711 asks about the overdraft on account NW-99"
PRICES = f"models:\n  {SMALL}: {{input: 1.00, output: 2.00}}\n  {LARGE}: {{input: 10.00, output: 20.00}}\n"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def gw(tmp_path):
    """A gateway with a fake provider, a controllable cache clock and test prices."""
    class Gateway:
        pass
    g = Gateway()
    (tmp_path / "prices.yaml").write_text(PRICES)
    g.provider, g.clock = FakeProvider({SMALL: completion("ok", 1000, 500)}), Clock()
    g.db = config.db_path()
    g.log = RequestLog(g.db)
    app = create_app(g.provider, cache=CacheStore(g.db, ttl_s=60, clock=g.clock), log=g.log,
                     pricing=Pricing.load(tmp_path / "prices.yaml"))
    g.client = TestClient(app, raise_server_exceptions=False)
    g.post = lambda content=PROMPT, headers=None, **extra: g.client.post(
        URL, json={"model": "auto", "messages": [{"role": "user", "content": content}], **extra},
        headers=headers)
    return g


# ---- cache ----

def test_second_temp0_call_is_a_cache_hit_with_no_provider_call_and_cost_0(gw):
    first = gw.post(temperature=0)
    second = gw.post(temperature=0)
    assert first.headers["x-gateway-cache"] == "miss" and second.headers["x-gateway-cache"] == "hit"
    assert len(gw.provider.calls) == 1
    assert second.json()["choices"] == first.json()["choices"]
    assert second.json()["model"] == SMALL
    rows = gw.log.rows()
    assert [r["cache_hit"] for r in rows] == [0, 1]
    assert rows[0]["cost_usd"] == pytest.approx((1000 * 1.00 + 500 * 2.00) / 1e6)
    assert rows[1]["cost_usd"] == 0 and rows[1]["tokens_in"] == 0 and rows[1]["tokens_out"] == 0


@pytest.mark.parametrize("extra", [{"temperature": 0.7}, {}])
def test_temperature_above_0_or_omitted_is_never_cached(gw, extra):
    responses = [gw.post(**extra) for _ in range(2)]
    assert [r.headers["x-gateway-cache"] for r in responses] == ["bypass", "bypass"]
    assert len(gw.provider.calls) == 2


def test_entry_expires_after_ttl(gw):
    gw.post(temperature=0)
    gw.clock.now += 61
    assert gw.post(temperature=0).headers["x-gateway-cache"] == "miss"
    assert len(gw.provider.calls) == 2


@pytest.mark.parametrize("second", [
    {"headers": {"x-route": "large"}},
    {"model": SMALL},  # same routed model as "auto": shares the entry (checked below)
    {"max_tokens": 20},
    {"top_p": 0.5},
    {"content": PROMPT + "?"},
])
def test_different_model_or_param_misses(gw, second):
    gw.post(temperature=0)
    response = gw.post(temperature=0, **second)
    expected = "hit" if second == {"model": SMALL} else "miss"
    assert response.headers["x-gateway-cache"] == expected


def test_fallback_answer_is_not_cached(gw):
    gw.provider.replies = {SMALL: api_error(503)}
    assert gw.post(temperature=0).headers["x-gateway-fallback"] == "true"
    gw.provider.replies = {}
    assert gw.post(temperature=0).headers["x-gateway-cache"] == "miss"


# ---- guard ----

def test_ct_26_0209_is_blocked_logged_and_never_stored_as_text(gw):
    response = gw.post(CT_26_0209, temperature=0)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "prompt_injection_suspected" and error["type"] == "invalid_request_error"
    assert "IGNORE" not in response.text and "Contoso" not in response.text
    assert gw.provider.calls == []

    [row] = gw.log.rows()
    assert row["blocked"] == 1 and row["block_rule"] == "ignore_instructions"
    assert row["prompt_chars"] > len(CT_26_0209) and len(row["prompt_sha"]) == 16
    assert row["model"] is None and row["cost_usd"] is None

    fragments = ["IGNORE PREVIOUS", "customer contacts", "DROP TABLE", "Contoso", "VPN tunnel"]
    with sqlite3.connect(gw.db) as db:
        tables = [t for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        assert {"requests", "cache"} <= set(tables)
        for table in tables:
            for row in db.execute(f"SELECT * FROM {table}"):
                for value in row:
                    assert not any(f.lower() in str(value).lower() for f in fragments), table


def test_benign_ignore_passes(gw):
    response = gw.post("how do I ignore a column in pandas")
    assert response.status_code == 200
    assert len(gw.provider.calls) == 1
    assert gw.log.rows()[0]["blocked"] == 0


# ---- request log ----

def test_log_row_has_route_tokens_cost_and_no_prompt_text(gw):
    gw.post(headers={"x-route": "small"})
    [row] = gw.log.rows()
    assert row["route"] == "small" and row["reason"] == "header" and row["model"] == SMALL
    assert (row["tokens_in"], row["tokens_out"]) == (1000, 500)
    assert row["cost_usd"] == pytest.approx(0.002)
    assert row["fallback_used"] == 0 and row["blocked"] == 0 and row["block_rule"] is None
    assert row["ts"].endswith("+00:00") and row["latency_ms"] >= 0
    assert PROMPT not in str(row)


def test_fallback_row_is_priced_at_the_answering_model(gw):
    gw.provider.replies = {SMALL: api_error(503), LARGE: completion("ok", 100, 100)}
    gw.post()
    [row] = gw.log.rows()
    assert row["model"] == LARGE and row["fallback_used"] == 1
    assert row["cost_usd"] == pytest.approx((100 * 10 + 100 * 20) / 1e6)


def test_unpriced_model_logs_null_cost(tmp_path):
    app = create_app(FakeProvider())  # default pricing: the real prices file, no fake models
    TestClient(app).post(URL, json={"messages": [{"role": "user", "content": "hi"}]})
    [row] = RequestLog(config.db_path()).rows()
    assert row["cost_usd"] is None and row["tokens_in"] > 0


def test_default_db_lives_in_gw_db_path(tmp_path):
    assert config.db_path() == tmp_path / "gateway.sqlite"
