"""Cost math from a test prices file, and the real prices file."""

import logging

import pytest

from northwind_gateway import config
from northwind_gateway.pricing import Pricing

TEST_PRICES = """
source: https://example.test/prices
checked: "2026-01-01"
models:
  small-model: {input: 0.30, output: 2.50}
  large-model: {input: 1.00, output: 10.00}
"""


@pytest.fixture
def pricing(tmp_path):
    path = tmp_path / "prices.yaml"
    path.write_text(TEST_PRICES)
    return Pricing.load(path)


def test_cost_per_million_tokens(pricing):
    assert pricing.cost("small-model", 1_000_000, 0) == pytest.approx(0.30)
    assert pricing.cost("small-model", 0, 1_000_000) == pytest.approx(2.50)
    # 1200 * 1.00 / 1M + 800 * 10.00 / 1M = 0.0012 + 0.008
    assert pricing.cost("large-model", 1200, 800) == pytest.approx(0.0092)
    assert pricing.cost("large-model", 0, 0) == 0


def test_unknown_model_is_none_with_one_warning(pricing, caplog):
    caplog.set_level(logging.WARNING, logger="northwind_gateway.pricing")
    assert pricing.cost("mystery", 10, 10) is None
    assert pricing.cost("mystery", 10, 10) is None
    assert [r.getMessage() for r in caplog.records] == ["No price for model mystery; cost is left empty."]


def test_source_and_date_are_read(pricing):
    assert pricing.source == "https://example.test/prices" and pricing.checked == "2026-01-01"


def test_real_prices_file_has_source_date_and_both_models():
    pricing = Pricing.load(config.prices_path())
    assert pricing.source.startswith("https://") and pricing.checked
    assert set(pricing.prices) == {"gemini-3.5-flash-lite", "gemini-3.8-flash"}
    header = config.prices_path().read_text().split("\n\n")[0]
    assert "https://" in header and "2026-12-11" in header and "2027-01-01" in header
