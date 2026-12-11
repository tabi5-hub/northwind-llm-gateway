"""Settings from the environment.

Only main() loads .env; importing this module reads nothing. Error messages name a variable,
never its value.
"""

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PORT = 8001  # 8000 is used by adk web in projects 2-3
DEFAULT_LONG_PROMPT_CHARS = 4000
DEFAULT_CACHE_TTL_S = 3600
DEFAULT_UPSTREAM_TIMEOUT_S = 20
ROOT = Path(__file__).resolve().parents[2]  # the repo root (src layout, editable install)


class ModelNotConfigured(RuntimeError):
    """GW_SMALL_MODEL or GW_LARGE_MODEL is missing."""


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None


@dataclass(frozen=True)
class Settings:
    small_model: str
    large_model: str
    long_prompt_chars: int = DEFAULT_LONG_PROMPT_CHARS

    @classmethod
    def from_env(cls) -> "Settings":
        missing = [n for n in ("GW_SMALL_MODEL", "GW_LARGE_MODEL") if not os.environ.get(n)]
        if missing:
            raise ModelNotConfigured(f"{' and '.join(missing)} not set. Put it in .env (see the README).")
        return cls(
            small_model=os.environ["GW_SMALL_MODEL"],
            large_model=os.environ["GW_LARGE_MODEL"],
            long_prompt_chars=_int_env("GW_LONG_PROMPT_CHARS", DEFAULT_LONG_PROMPT_CHARS),
        )

    def model_for(self, tier: str) -> str:
        return self.small_model if tier == "small" else self.large_model

    def other_tier(self, tier: str) -> str:
        return "large" if tier == "small" else "small"


def port() -> int:
    return _int_env("GW_PORT", DEFAULT_PORT)


def db_path() -> Path:
    """One SQLite file for the cache and the request log (*.sqlite is git-ignored)."""
    return Path(os.environ.get("GW_DB_PATH") or ROOT / "data" / "gateway.sqlite")


def prices_path() -> Path:
    return Path(os.environ.get("GW_PRICES_PATH") or ROOT / "config" / "prices.yaml")


def cache_ttl_s() -> int:
    return _int_env("GW_CACHE_TTL_S", DEFAULT_CACHE_TTL_S)


def upstream_timeout_s() -> int:
    """Seconds one upstream attempt may take (GW_UPSTREAM_TIMEOUT_S, default 20)."""
    value = _int_env("GW_UPSTREAM_TIMEOUT_S", DEFAULT_UPSTREAM_TIMEOUT_S)
    if value <= 0:
        raise ValueError("GW_UPSTREAM_TIMEOUT_S must be a positive number of seconds")
    return value
