"""Focused tests for the Groq provider's structured-output retry behavior.

These tests mock the OpenAI-compatible SDK client and assert on retry behavior
for Groq's intermittent json_validate_failed error. No live Groq API calls
are made, so these tests CANNOT verify real Groq server behavior.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from openai import AuthenticationError, BadRequestError
from pydantic import BaseModel

from app.ai.groq import (
    GROQ_JSON_MAX_RETRIES,
    GROQ_JSON_RETRY_BACKOFF_BASE,
    GroqProvider,
    _is_json_validate_failed,
)


class _Recipe(BaseModel):
    name: str
    ingredients: list[str]


def _make_response(status_code):
    resp = SimpleNamespace()
    resp.status_code = status_code
    resp.request = SimpleNamespace()
    resp.headers = {}
    return resp


def _make_provider(create_fn, max_retries=None, json_max_retries=None):
    provider = GroqProvider(
        api_key="test-key",
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-20b",
        max_retries=max_retries,
        json_max_retries=json_max_retries,
    )
    provider._client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create_fn)
        )
    )
    return provider


def _completion(raw):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]
    )


def _json_validate_failed_error():
    """Construct a BadRequestError carrying Groq's json_validate_failed code."""
    return BadRequestError(
        "Failed to validate JSON. Please adjust your prompt.",
        response=_make_response(400),
        body={
            "error": {
                "code": "json_validate_failed",
                "message": "Failed to validate JSON. Please adjust your prompt.",
                "failed_generation": "",
            }
        },
    )


# ---------------------------------------------------------------------------
# _is_json_validate_failed
# ---------------------------------------------------------------------------


def test_is_json_validate_failed_detects_nested_body_code():
    exc = _json_validate_failed_error()
    assert _is_json_validate_failed(exc) is True


def test_is_json_validate_failed_detects_top_level_body_code():
    exc = BadRequestError(
        "Failed to validate JSON",
        response=_make_response(400),
        body={"code": "json_validate_failed", "message": "..."},
    )
    assert _is_json_validate_failed(exc) is True


def test_is_json_validate_failed_detects_in_message():
    exc = BadRequestError(
        "json_validate_failed: something went wrong",
        response=_make_response(400),
        body={"other": "stuff"},
    )
    assert _is_json_validate_failed(exc) is True


def test_is_json_validate_failed_false_for_other_bad_request():
    exc = BadRequestError(
        "Invalid request",
        response=_make_response(400),
        body={"error": {"code": "bad_request", "message": "Invalid request"}},
    )
    assert _is_json_validate_failed(exc) is False


def test_is_json_validate_failed_false_for_auth_error():
    exc = AuthenticationError(
        "Invalid API key",
        response=_make_response(401),
        body={"error": {"code": "invalid_api_key", "message": "Invalid API key"}},
    )
    assert _is_json_validate_failed(exc) is False


def test_is_json_validate_failed_false_for_plain_exception():
    assert _is_json_validate_failed(RuntimeError("something broke")) is False


# ---------------------------------------------------------------------------
# generate_structured: success
# ---------------------------------------------------------------------------


def test_generate_structured_success_first_attempt():
    def create(**kwargs):
        assert kwargs["response_format"] == {"type": "json_object"}
        assert kwargs["model"] == "openai/gpt-oss-20b"
        return _completion('{"name":"Soup","ingredients":["carrot"]}')

    provider = _make_provider(create)
    out = provider.generate_structured(
        system_prompt="system",
        user_text="extract a recipe",
        response_model=_Recipe,
    )
    assert out == _Recipe(name="Soup", ingredients=["carrot"])


# ---------------------------------------------------------------------------
# generate_structured: retry on json_validate_failed
# ---------------------------------------------------------------------------


def test_generate_structured_retries_on_json_validate_failed_then_succeeds():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) < 2:
            raise _json_validate_failed_error()
        return _completion('{"name":"Soup","ingredients":[]}')

    provider = _make_provider(create, json_max_retries=3)
    out = provider.generate_structured("s", "u", _Recipe)
    assert out == _Recipe(name="Soup", ingredients=[])
    assert len(calls) == 2  # initial attempt + 1 retry


def test_generate_structured_retry_exhaustion():
    call_count = 0

    def create(**kwargs):
        nonlocal call_count
        call_count += 1
        raise _json_validate_failed_error()

    provider = _make_provider(create, json_max_retries=2)
    with pytest.raises(BadRequestError):
        provider.generate_structured("s", "u", _Recipe)
    assert call_count == 3  # initial + 2 retries


def test_generate_structured_backoff_timing():
    sleeps = []

    def create(**kwargs):
        raise _json_validate_failed_error()

    provider = _make_provider(create, json_max_retries=2)
    with patch(
        "app.ai.groq.time.sleep", side_effect=lambda s: sleeps.append(s)
    ), pytest.raises(BadRequestError):
        provider.generate_structured("s", "u", _Recipe)
    # Exponential backoff: base * 2^0, base * 2^1
    assert sleeps == [GROQ_JSON_RETRY_BACKOFF_BASE, GROQ_JSON_RETRY_BACKOFF_BASE * 2]


# ---------------------------------------------------------------------------
# generate_structured: non-retryable errors
# ---------------------------------------------------------------------------


def test_generate_structured_does_not_retry_auth_error():
    call_count = 0

    def create(**kwargs):
        nonlocal call_count
        call_count += 1
        raise AuthenticationError(
            "Invalid API key",
            response=_make_response(401),
            body={"error": {"code": "invalid_api_key", "message": "Invalid API key"}},
        )

    provider = _make_provider(create, json_max_retries=3)
    with pytest.raises(AuthenticationError):
        provider.generate_structured("s", "u", _Recipe)
    assert call_count == 1  # no retry


def test_generate_structured_does_not_retry_other_bad_request():
    call_count = 0

    def create(**kwargs):
        nonlocal call_count
        call_count += 1
        raise BadRequestError(
            "Invalid request",
            response=_make_response(400),
            body={"error": {"code": "bad_request", "message": "Invalid request"}},
        )

    provider = _make_provider(create, json_max_retries=3)
    with pytest.raises(BadRequestError):
        provider.generate_structured("s", "u", _Recipe)
    assert call_count == 1  # no retry


# ---------------------------------------------------------------------------
# generate_structured: Pydantic validation failure (deterministic, not retried)
# ---------------------------------------------------------------------------


def test_generate_structured_pydantic_failure_not_retried():
    call_count = 0

    def create(**kwargs):
        nonlocal call_count
        call_count += 1
        # Valid JSON that does not match the model (ingredients should be list)
        return _completion('{"name":"Soup","ingredients":"not-a-list"}')

    provider = _make_provider(create, json_max_retries=3)
    with pytest.raises(RuntimeError, match="Failed to validate Groq response as _Recipe"):
        provider.generate_structured("s", "u", _Recipe)
    assert call_count == 1  # no retry for pydantic validation failure


def test_generate_structured_empty_response_not_retried():
    call_count = 0

    def create(**kwargs):
        nonlocal call_count
        call_count += 1
        return _completion("")

    provider = _make_provider(create, json_max_retries=3)
    with pytest.raises(RuntimeError, match="Groq returned empty response"):
        provider.generate_structured("s", "u", _Recipe)
    assert call_count == 1  # no retry for empty response


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


def test_default_json_max_retries_is_two():
    provider = _make_provider(lambda **kwargs: _completion('{"name":"x","ingredients":[]}'))
    assert provider._json_max_retries == GROQ_JSON_MAX_RETRIES
