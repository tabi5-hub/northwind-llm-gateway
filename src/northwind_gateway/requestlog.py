"""Request log: one row per request in the SQLite table `requests`.

A row holds the prompt's length and a sha256 prefix, never its text. Blocked requests get a
row too (blocked=1, block_rule set, no route or model: the guard runs before routing).
"""

import sqlite3
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class RequestRecord:
    prompt_chars: int
    prompt_sha: str
    latency_ms: int
    route: str | None = None  # small | large
    reason: str | None = None
    model: str | None = None  # the model that answered
    fallback_used: bool = False
    cache_hit: bool = False
    blocked: bool = False
    block_rule: str | None = None
    tokens_in: int = 0  # tokens billed for this request: 0 on a cache hit
    tokens_out: int = 0
    cost_usd: float | None = None  # None: model has no price
    ts: str = ""


COLUMNS = ["ts"] + [f.name for f in fields(RequestRecord) if f.name != "ts"]
_TYPES = {"prompt_chars": "INTEGER", "latency_ms": "INTEGER", "fallback_used": "INTEGER",
          "cache_hit": "INTEGER", "blocked": "INTEGER", "tokens_in": "INTEGER",
          "tokens_out": "INTEGER", "cost_usd": "REAL"}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class RequestLog:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        cols = ", ".join(f"{c} {_TYPES.get(c, 'TEXT')}" for c in COLUMNS)
        with self._connect() as db:
            db.execute(f"CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, {cols})")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    def record(self, record: RequestRecord) -> None:
        row = asdict(record)
        row["ts"] = row["ts"] or _now()
        placeholders = ", ".join("?" for _ in COLUMNS)
        with self._connect() as db:
            db.execute(f"INSERT INTO requests ({', '.join(COLUMNS)}) VALUES ({placeholders})",
                       [row[c] for c in COLUMNS])

    def rows(self) -> list[dict]:
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute("SELECT * FROM requests ORDER BY id")]
