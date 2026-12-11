"""The request log's new columns (error, cost_avoided) and GET /dashboard from a seeded log."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from northwind_gateway import config, dashboard
from northwind_gateway.app import create_app
from northwind_gateway.pricing import Pricing
from northwind_gateway.requestlog import COLUMNS, RequestLog, RequestRecord

from conftest import LARGE, SMALL
from fakes import FakeProvider, api_error, completion, upstream_timeout
from test_guard import CT_26_0209

URL = "/v1/chat/completions"
PROMPT = "Customer 4711 asks about the overdraft on account NW-99"
PRICES = (f"source: https://example.test/pricing\nchecked: \"2026-12-11\"\n"
          f"models:\n  {SMALL}: {{input: 1.00, output: 2.00}}\n  {LARGE}: {{input: 10.00, output: 20.00}}\n")


@pytest.fixture
def pricing(tmp_path):
    (tmp_path / "prices.yaml").write_text(PRICES)
    return Pricing.load(tmp_path / "prices.yaml")


@pytest.fixture
def log():
    return RequestLog(config.db_path())


def client_for(log, pricing, replies=None):
    app = create_app(FakeProvider(replies or {SMALL: completion("ok", 1000, 500)}), log=log, pricing=pricing)
    return TestClient(app, raise_server_exceptions=False)


def post(client, content=PROMPT, model="auto", **extra):
    return client.post(URL, json={"model": model, "messages": [{"role": "user", "content": content}],
                                  **extra})


# ---- request log: failures and cost_avoided ----

@pytest.mark.parametrize("replies, model, status, code", [
    ({SMALL: api_error(503), LARGE: api_error(429)}, "auto", 503, "model_unavailable"),
    ({SMALL: api_error(503), LARGE: upstream_timeout()}, "auto", 503, "upstream_timeout"),
    ({SMALL: api_error(400, "INVALID_ARGUMENT")}, "auto", 502, "upstream_error"),
    (None, "gpt-9", 400, "model_not_found"),
])
def test_failed_request_gets_a_row_with_the_error_code_only(log, pricing, replies, model, status, code):
    response = post(client_for(log, pricing, replies), model=model)
    assert response.status_code == status
    (row,) = log.rows()
    assert row["error"] == code
    assert row["model"] is None and row["cost_usd"] is None and not row["blocked"]
    values = " ".join(str(v) for v in row.values())
    assert PROMPT not in values and "UPSTREAM-RAW-TEXT" not in values
    assert response.json()["error"]["message"] not in values


def test_failure_after_routing_keeps_route_and_reason(log, pricing):
    post(client_for(log, pricing, {SMALL: api_error(503), LARGE: api_error(503)}))
    (row,) = log.rows()
    assert (row["route"], row["reason"], row["error"]) == ("small", "default", "model_unavailable")


def test_streaming_request_is_logged_as_an_error(log, pricing):
    assert post(client_for(log, pricing), stream=True).status_code == 400
    assert log.rows()[0]["error"] == "stream_not_supported"


def test_success_and_blocked_rows_have_no_error(log, pricing):
    client = client_for(log, pricing)
    post(client)
    post(client, CT_26_0209)
    assert [r["error"] for r in log.rows()] == [None, None]


def test_cache_hit_costs_0_and_records_cost_avoided(log, pricing):
    client = client_for(log, pricing)
    post(client, temperature=0)
    post(client, temperature=0)
    miss, hit = log.rows()
    assert miss["cost_usd"] == pytest.approx(0.002) and miss["cost_avoided"] is None
    assert hit["cost_usd"] == 0 and hit["cost_avoided"] == pytest.approx(0.002)


def test_old_database_gets_the_new_columns(tmp_path):
    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE requests (id INTEGER PRIMARY KEY, ts TEXT, prompt_chars INTEGER)")
    log = RequestLog(path)
    log.record(RequestRecord(prompt_chars=1, prompt_sha="x", latency_ms=1, error="upstream_error"))
    assert set(COLUMNS) <= set(log.rows()[0])


# ---- dashboard numbers from a seeded log ----

def seed(log):
    rec = lambda **kw: log.record(RequestRecord(prompt_chars=10, prompt_sha="abc", latency_ms=5, **kw))
    # Small model, billed: 1000 in / 500 out = 0.002; at large prices 0.02 -> routing saved 0.018.
    rec(route="small", reason="default", model=SMALL, tokens_in=1000, tokens_out=500, cost_usd=0.002)
    # Cache hit on the same answer: cost 0, avoided 0.002.
    rec(route="small", reason="default", model=SMALL, cache_hit=True, cost_usd=0.0, cost_avoided=0.002)
    # Large model: 100 in / 100 out = 0.003; routing saved 0.
    rec(route="large", reason="keyword:analyze", model=LARGE, tokens_in=100, tokens_out=100, cost_usd=0.003)
    # Fallback to large: 0.003.
    rec(route="small", reason="default", model=LARGE, fallback_used=True, tokens_in=100,
        tokens_out=100, cost_usd=0.003)
    rec(blocked=True, block_rule="ignore_instructions")
    rec(route="small", reason="default", error="model_unavailable")
    rec(error="model_not_found")
    rec(error="model_not_found")


def test_summary_numbers(log, pricing):
    seed(log)
    s = dashboard.summarize(log.rows(), pricing, LARGE)
    assert (s.total, s.answered, s.blocked, s.errors, s.fallbacks, s.cache_hits) == (8, 4, 1, 3, 1, 1)
    assert s.cache_hit_rate == pytest.approx(0.25)
    assert s.error_rate == pytest.approx(3 / 8)
    assert s.total_cost == pytest.approx(0.008)
    assert s.saved_by_cache == pytest.approx(0.002)
    assert s.saved_by_routing == pytest.approx(0.018)
    assert s.error_codes == {"model_not_found": 2, "model_unavailable": 1}
    small, large = s.per_model[SMALL], s.per_model[LARGE]
    assert (small.requests, small.tokens_in, small.tokens_out) == (2, 1000, 500)
    assert (large.requests, large.tokens_in, large.tokens_out) == (2, 200, 200)


def test_routing_savings_unknown_without_large_price(log, pricing):
    seed(log)
    assert dashboard.summarize(log.rows(), pricing, "unpriced-model").saved_by_routing is None
    assert dashboard.summarize(log.rows(), pricing, None).saved_by_routing is None


def test_unpriced_answers_are_counted_not_summed(log, pricing):
    log.record(RequestRecord(prompt_chars=1, prompt_sha="x", latency_ms=1, model="mystery",
                             tokens_in=5, tokens_out=5, cost_usd=None))
    s = dashboard.summarize(log.rows(), pricing, LARGE)
    assert (s.unpriced, s.total_cost, s.saved_by_routing) == (1, 0.0, 0.0)


def test_dashboard_page_shows_the_numbers(log, pricing):
    seed(log)
    response = client_for(log, pricing).get("/dashboard")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    for expected in (SMALL, LARGE, "25.0%", "37.5%", "$0.008000", "$0.018000", "$0.002000",
                     "2026-12-11", "model_not_found", "1,000"):
        assert expected in page, expected
    assert "<script" not in page.lower()


def test_dashboard_escapes_log_values(log, pricing):
    log.record(RequestRecord(prompt_chars=1, prompt_sha="x", latency_ms=1, model="<script>x</script>",
                             cost_usd=None))
    log.record(RequestRecord(prompt_chars=1, prompt_sha="x", latency_ms=1, error="<b>bad</b>"))
    page = client_for(log, pricing).get("/dashboard").text
    assert "<script>x" not in page and "&lt;script&gt;x&lt;/script&gt;" in page
    assert "<b>bad</b>" not in page


def test_empty_log_renders(log, pricing):
    page = client_for(log, pricing).get("/dashboard").text
    assert "No answered requests yet." in page and "n/a" in page


def test_dashboard_renders_without_model_settings(log, pricing, monkeypatch):
    monkeypatch.delenv("GW_LARGE_MODEL")
    seed(log)
    response = client_for(log, pricing).get("/dashboard")
    assert response.status_code == 200 and "large model or its price unknown" in response.text
