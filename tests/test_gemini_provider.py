"""GeminiProvider with a fake google-genai client: request shape and response mapping."""

import pytest

from northwind_gateway.providers import GeminiProvider
from northwind_gateway.schemas import Message

from fakes import FakeGenaiClient, gemini_response

MESSAGES = [
    Message(role="system", content="You are Northwind's helpdesk."),
    Message(role="system", content="Answer in English."),
    Message(role="user", content="Hi"),
    Message(role="assistant", content="Hello, how can I help?"),
    Message(role="user", content="Opening hours?"),
]


def run(params=None, response=None, model="gemini-x"):
    client = FakeGenaiClient(response or gemini_response())
    completion = GeminiProvider(client=client).complete(model, MESSAGES, params or {})
    return client.requests[0], completion


def test_constructing_the_provider_needs_no_key():
    GeminiProvider()  # GOOGLE_API_KEY is cleared by conftest; nothing is built yet


def test_roles_and_system_instruction():
    request, _ = run()
    config = request["config"]
    assert config.system_instruction == "You are Northwind's helpdesk.\n\nAnswer in English."
    assert [c.role for c in request["contents"]] == ["user", "model", "user"]
    assert [c.parts[0].text for c in request["contents"]] == ["Hi", "Hello, how can I help?", "Opening hours?"]
    assert request["model"] == "gemini-x"


def test_retry_options_on_every_request():
    client = FakeGenaiClient(gemini_response())
    provider = GeminiProvider(client=client)
    for _ in range(2):
        provider.complete("gemini-x", MESSAGES, {})
    for request in client.requests:
        retry = request["config"].http_options.retry_options
        assert retry.attempts == 3
        assert retry.http_status_codes == [429, 503]


def test_params_are_passed():
    request, _ = run({"temperature": 0, "top_p": 0.5, "max_tokens": 64, "stop": ["END"], "seed": 7})
    c = request["config"]
    assert (c.temperature, c.top_p, c.max_output_tokens, c.stop_sequences, c.seed) == (0, 0.5, 64, ["END"], 7)


def test_unset_params_stay_unset():
    c = run()[0]["config"]
    assert (c.temperature, c.max_output_tokens) == (None, None)


def test_usage_counts_thought_tokens_as_output():
    _, completion = run(response=gemini_response(prompt=10, candidates=5, thoughts=20))
    assert (completion.tokens_in, completion.tokens_out) == (10, 25)


def test_missing_usage_is_zero():
    response = gemini_response()
    response.usage_metadata = None
    _, completion = run(response=response)
    assert (completion.tokens_in, completion.tokens_out) == (0, 0)


@pytest.mark.parametrize("finish,expected", [
    ("STOP", "stop"), ("MAX_TOKENS", "length"), ("SAFETY", "content_filter"),
    ("PROHIBITED_CONTENT", "content_filter"), (None, "stop"),
])
def test_finish_reason_mapping(finish, expected):
    _, completion = run(response=gemini_response(finish=finish))
    assert completion.finish_reason == expected


def test_empty_text_becomes_empty_string():
    _, completion = run(response=gemini_response(text=None, finish="SAFETY"))
    assert completion.text == ""
