"""Test setup: offline, no keys, no real models.

Every test starts with the model, key, Langfuse and OpenTelemetry variables cleared, fake
model names set and the SQLite file in the test's tmp dir. Any attempt to open a network connection fails the test.
"""

import os
import socket

import pytest

from northwind_gateway.config import Settings

SMALL, LARGE = "fake-small", "fake-large"
CLEARED_PREFIXES = ("GW_", "LANGFUSE_", "OTEL_")
CLEARED_NAMES = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith(CLEARED_PREFIXES) or name in CLEARED_NAMES:
            monkeypatch.delenv(name)
    monkeypatch.setenv("GW_SMALL_MODEL", SMALL)
    monkeypatch.setenv("GW_LARGE_MODEL", LARGE)
    monkeypatch.setenv("GW_DB_PATH", str(tmp_path / "gateway.sqlite"))  # never the repo's data/


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("Tests must not open network connections")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def settings():
    return Settings(small_model=SMALL, large_model=LARGE, long_prompt_chars=100)
