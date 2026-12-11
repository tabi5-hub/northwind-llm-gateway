"""CacheStore and the cache key, without the HTTP layer."""

from northwind_gateway.cache import CacheStore, cache_key, is_cacheable
from northwind_gateway.schemas import Message

from fakes import completion

MESSAGES = [Message(role="user", content="What are the branch opening hours?")]


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def test_only_explicit_temperature_zero_is_cacheable():
    assert is_cacheable(0) and is_cacheable(0.0)
    assert not is_cacheable(None) and not is_cacheable(0.2)


def test_put_then_get(tmp_path):
    store = CacheStore(tmp_path / "c.sqlite", ttl_s=60)
    key = cache_key("m", MESSAGES, {"temperature": 0})
    assert store.get(key) is None
    store.put(key, completion("cached answer", 3, 4))
    assert store.get(key) == completion("cached answer", 3, 4)


def test_entry_expires_after_ttl(tmp_path):
    clock = Clock()
    store = CacheStore(tmp_path / "c.sqlite", ttl_s=60, clock=clock)
    key = cache_key("m", MESSAGES, {"temperature": 0})
    store.put(key, completion())
    clock.now += 59
    assert store.get(key) is not None
    clock.now += 1
    assert store.get(key) is None


def test_key_depends_on_model_messages_and_params():
    base = cache_key("m", MESSAGES, {"temperature": 0})
    assert base == cache_key("m", list(MESSAGES), {"temperature": 0})
    assert base != cache_key("other", MESSAGES, {"temperature": 0})
    assert base != cache_key("m", MESSAGES, {"temperature": 0, "max_tokens": 10})
    assert base != cache_key("m", [Message(role="user", content="Opening hours?")], {"temperature": 0})
    assert base != cache_key("m", [Message(role="system", content="What are the branch opening hours?")],
                             {"temperature": 0})
