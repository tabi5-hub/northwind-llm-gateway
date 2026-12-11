"""Exact-match response cache on SQLite.

Only deterministic requests are cached: `temperature` set to 0 explicitly. An omitted
temperature means the provider default, which is not 0, so it is never cached.

Key: sha256 of canonical JSON of {model, messages, params}, where model is the routed model
(so "auto" and the explicit name of the same model share entries). The table stores the key,
the time and the answer; it never stores the prompt.
"""

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

from .schemas import Completion, Message

HIT, MISS, BYPASS = "hit", "miss", "bypass"


def is_cacheable(temperature: float | None) -> bool:
    return temperature is not None and temperature == 0


def cache_key(model: str, messages: list[Message], params: dict) -> str:
    canonical = json.dumps(
        {"model": model, "messages": [{"role": m.role, "content": m.content} for m in messages],
         "params": params},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


class CacheStore:
    def __init__(self, path: str | Path, ttl_s: float, clock: Callable[[], float] = time.time):
        self.path, self.ttl_s, self.clock = str(path), ttl_s, clock
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, created REAL NOT NULL, "
                       "text TEXT NOT NULL, finish_reason TEXT NOT NULL, "
                       "tokens_in INTEGER NOT NULL, tokens_out INTEGER NOT NULL)")

    def _connect(self) -> sqlite3.Connection:
        # One short connection per call: the endpoint runs in FastAPI's thread pool.
        return sqlite3.connect(self.path, timeout=5)

    def get(self, key: str) -> Completion | None:
        with self._connect() as db:
            row = db.execute("SELECT created, text, finish_reason, tokens_in, tokens_out "
                             "FROM cache WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            if self.clock() - row[0] >= self.ttl_s:
                db.execute("DELETE FROM cache WHERE key = ?", (key,))
                return None
        return Completion(text=row[1], finish_reason=row[2], tokens_in=row[3], tokens_out=row[4])

    def put(self, key: str, completion: Completion) -> None:
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?, ?, ?)",
                       (key, self.clock(), completion.text, completion.finish_reason,
                        completion.tokens_in, completion.tokens_out))
