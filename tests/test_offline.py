"""The test setup itself: no network, no keys."""

import os
import socket

import pytest


def test_network_is_blocked():
    with pytest.raises(RuntimeError, match="network"):
        socket.create_connection(("127.0.0.1", 9))


def test_keys_are_cleared():
    assert not any(os.environ.get(n) for n in ("GOOGLE_API_KEY", "GEMINI_API_KEY",
                                               "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"))
