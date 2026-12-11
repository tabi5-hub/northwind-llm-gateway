"""GET /dashboard: the request log as one server-rendered HTML page. No JavaScript.

Every value from the log is passed through html.escape. The log holds no prompt text, so
neither does the page.

Definitions:
- answered: rows with a model (not blocked, no error). Cache hit rate = cache hits / answered.
- error rate = rows with an error code / all rows (blocked requests are counted apart).
- saved by cache = sum of cost_avoided: what each cached answer cost when it was made.
- saved by routing = for each billed answer, the cost of the same tokens at large-model
  prices minus its actual cost. Answers from the large model add 0; rows without a price are
  left out (and counted).
"""

from collections import Counter
from dataclasses import dataclass, field
from html import escape

from .pricing import Pricing


@dataclass
class ModelStats:
    requests: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


@dataclass
class Summary:
    total: int = 0
    answered: int = 0
    cache_hits: int = 0
    blocked: int = 0
    fallbacks: int = 0
    errors: int = 0
    total_cost: float = 0.0
    saved_by_cache: float = 0.0
    saved_by_routing: float | None = None  # None: large model or its price unknown
    unpriced: int = 0  # answered rows with no cost (model missing from prices.yaml)
    per_model: dict[str, ModelStats] = field(default_factory=dict)
    error_codes: Counter = field(default_factory=Counter)

    @property
    def cache_hit_rate(self) -> float | None:
        return self.cache_hits / self.answered if self.answered else None

    @property
    def error_rate(self) -> float | None:
        return self.errors / self.total if self.total else None


def summarize(rows: list[dict], pricing: Pricing, large_model: str | None) -> Summary:
    s = Summary(total=len(rows))
    can_price_large = large_model is not None and large_model in pricing.prices
    if can_price_large:
        s.saved_by_routing = 0.0
    for row in rows:
        if row.get("blocked"):
            s.blocked += 1
            continue
        if row.get("error"):
            s.errors += 1
            s.error_codes[row["error"]] += 1
            continue
        model = row.get("model")
        if not model:
            continue
        s.answered += 1
        stats = s.per_model.setdefault(model, ModelStats())
        stats.requests += 1
        stats.tokens_in += row.get("tokens_in") or 0
        stats.tokens_out += row.get("tokens_out") or 0
        s.fallbacks += bool(row.get("fallback_used"))
        s.cache_hits += bool(row.get("cache_hit"))
        s.saved_by_cache += row.get("cost_avoided") or 0.0
        cost = row.get("cost_usd")
        if cost is None:
            s.unpriced += 1
            continue
        stats.cost_usd += cost
        s.total_cost += cost
        if can_price_large and not row.get("cache_hit"):
            at_large = pricing.cost(large_model, row.get("tokens_in") or 0, row.get("tokens_out") or 0)
            s.saved_by_routing += at_large - cost
    return s


def _usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"${value:,.6f}" if abs(value) < 1 else f"${value:,.4f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _tile(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="note">{escape(note)}</div>' if note else ""
    return (f'<div class="tile"><div class="label">{escape(label)}</div>'
            f'<div class="value">{escape(value)}</div>{note_html}</div>')


def render(rows: list[dict], pricing: Pricing, large_model: str | None) -> str:
    s = summarize(rows, pricing, large_model)
    routing_note = (f"vs. all tokens at {large_model} prices" if s.saved_by_routing is not None
                    else "large model or its price unknown")
    tiles = "".join([
        _tile("Requests", f"{s.total:,}", f"{s.answered:,} answered"),
        _tile("Cache hit rate", _pct(s.cache_hit_rate), f"{s.cache_hits:,} hits / answered"),
        _tile("Blocked", f"{s.blocked:,}", "prompt injection suspected"),
        _tile("Fallbacks", f"{s.fallbacks:,}", "answered by the other model"),
        _tile("Errors", f"{s.errors:,}", f"{_pct(s.error_rate)} of all requests"),
        _tile("Total cost", _usd(s.total_cost),
              f"{s.unpriced:,} answers without a price" if s.unpriced else "all answers priced"),
        _tile("Saved by cache", _usd(s.saved_by_cache), "original cost of cached answers"),
        _tile("Saved by routing", _usd(s.saved_by_routing), routing_note),
    ])
    model_rows = "".join(
        f"<tr><td>{escape(model)}</td><td>{m.requests:,}</td><td>{m.tokens_in:,}</td>"
        f"<td>{m.tokens_out:,}</td><td>{escape(_usd(m.cost_usd))}</td></tr>"
        for model, m in sorted(s.per_model.items()))
    if not model_rows:
        model_rows = '<tr><td colspan="5">No answered requests yet.</td></tr>'
    error_rows = "".join(f"<tr><td>{escape(code)}</td><td>{count:,}</td></tr>"
                         for code, count in s.error_codes.most_common())
    errors_html = (f"<h2>Errors by code</h2><table><tr><th>Code</th><th>Requests</th></tr>{error_rows}</table>"
                   if error_rows else "")
    checked = pricing.checked or "unknown"
    source = f' from <a href="{escape(pricing.source)}">{escape(pricing.source)}</a>' if pricing.source else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Northwind LLM Gateway</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 960px; padding: 0 1rem;
         color: #1f2328; }}
  h1 {{ font-size: 1.4rem; margin-bottom: .25rem; }}
  h2 {{ font-size: 1.05rem; margin-top: 2rem; }}
  .sub {{ color: #59636e; margin-top: 0; }}
  .tiles {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: .75rem; }}
  .tile {{ border: 1px solid #d1d9e0; border-radius: 6px; padding: .75rem; }}
  .label {{ color: #59636e; font-size: .85rem; }}
  .value {{ font-size: 1.4rem; font-variant-numeric: tabular-nums; margin: .2rem 0; }}
  .note {{ color: #59636e; font-size: .8rem; }}
  table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: left; padding: .4rem .6rem; border-bottom: 1px solid #d1d9e0; }}
  th {{ color: #59636e; font-weight: 600; font-size: .85rem; }}
</style>
</head>
<body>
<h1>Northwind LLM Gateway</h1>
<p class="sub">From the request log. Reload the page to update it.</p>
<div class="tiles">{tiles}</div>
<h2>Per model</h2>
<table>
<tr><th>Model</th><th>Requests</th><th>Tokens in</th><th>Tokens out</th><th>Cost</th></tr>
{model_rows}
</table>
<p class="note">Tokens and cost are billed amounts: a cache hit counts as a request with 0 tokens.</p>
{errors_html}
<p class="note">Prices: snapshot checked {escape(checked)}{source}. Costs are estimates from that snapshot.</p>
</body>
</html>
"""
