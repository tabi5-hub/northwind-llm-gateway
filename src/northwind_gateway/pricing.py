"""Cost per request from config/prices.yaml (USD per 1M tokens, a dated snapshot).

Thinking tokens are part of tokens_out, so they are billed at the output price. A model
missing from the file gets cost None and one warning per model.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import config

logger = logging.getLogger(__name__)

PER = 1_000_000


@dataclass(frozen=True)
class Price:
    input: float
    output: float


@dataclass
class Pricing:
    prices: dict[str, Price]
    source: str | None = None
    checked: str | None = None
    _warned: set[str] = field(default_factory=set, repr=False)

    @classmethod
    def load(cls, path: str | Path) -> "Pricing":
        data = yaml.safe_load(Path(path).read_text()) or {}
        prices = {name: Price(float(p["input"]), float(p["output"]))
                  for name, p in (data.get("models") or {}).items()}
        return cls(prices, source=data.get("source"), checked=str(data.get("checked") or "") or None)

    def cost(self, model: str, tokens_in: int, tokens_out: int) -> float | None:
        price = self.prices.get(model)
        if price is None:
            if model not in self._warned:
                self._warned.add(model)
                logger.warning("No price for model %s; cost is left empty.", model)
            return None
        return round((tokens_in * price.input + tokens_out * price.output) / PER, 8)


_default: Pricing | None = None


def default_pricing() -> Pricing:
    global _default
    if _default is None:
        _default = Pricing.load(config.prices_path())
    return _default


def cost(model: str, tokens_in: int, tokens_out: int) -> float | None:
    return default_pricing().cost(model, tokens_in, tokens_out)
