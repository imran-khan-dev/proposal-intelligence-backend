import json
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from app.ai.litellm import LiteLLMProvider


class SampleModel(BaseModel):
    answer: str
    value: int


def _make_response(content):
    message = type("Message", (), {"content": content})()
    choice = type("Choice", (), {"message": message})()
    return type("Response", (), {"choices": [choice]})()


def test_generate_structured_success():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    payload = {"answer": "ok", "value": 42}
    mock = MagicMock(return_value=_make_response(json.dumps(payload)))
    with patch("app.ai.litellm.litellm.completion", mock):
        result = provider.generate_structured("sys", "user", SampleModel)
    assert result.answer == "ok"
    assert result.value == 42


def test_generate_structured_invalid_json():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    mock = MagicMock(return_value=_make_response("{bad"))
    with patch("app.ai.litellm.litellm.completion", mock):
        with pytest.raises(RuntimeError, match="invalid JSON"):
            provider.generate_structured("sys", "user", SampleModel)


def test_generate_structured_validation_failure():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    mock = MagicMock(return_value=_make_response(json.dumps({"answer": "ok"})))
    with patch("app.ai.litellm.litellm.completion", mock):
        with pytest.raises(RuntimeError, match="Failed to validate"):
            provider.generate_structured("sys", "user", SampleModel)


def test_generate_structured_empty_content():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    mock = MagicMock(return_value=_make_response(""))
    with patch("app.ai.litellm.litellm.completion", mock):
        with pytest.raises(RuntimeError, match="empty response"):
            provider.generate_structured("sys", "user", SampleModel)


def test_generate_structured_request_failure():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    mock = MagicMock(side_effect=Exception("boom"))
    with patch("app.ai.litellm.litellm.completion", mock):
        with pytest.raises(RuntimeError, match="LiteLLM request failed"):
            provider.generate_structured("sys", "user", SampleModel)


def test_chat_with_tools_success():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    expected = _make_response("tool")
    mock = MagicMock(return_value=expected)
    with patch("app.ai.litellm.litellm.completion", mock):
        result = provider.chat_with_tools([{"role": "user", "content": "hi"}], [{"type": "function"}])
    assert result is expected
    mock.assert_called_once()


def test_chat_with_tools_failure():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    mock = MagicMock(side_effect=Exception("boom"))
    with patch("app.ai.litellm.litellm.completion", mock):
        with pytest.raises(RuntimeError, match="LiteLLM request failed"):
            provider.chat_with_tools([], [])


def test_request_kwargs_forwarding():
    provider = LiteLLMProvider(
        model="anthropic/claude-3-5-sonnet",
        api_key="secret",
        base_url="https://example.com",
        timeout=30.0,
        max_retries=2,
        max_tokens=100,
    )
    mock = MagicMock(return_value=_make_response('{"answer":"ok","value":1}'))
    with patch("app.ai.litellm.litellm.completion", mock):
        provider.generate_structured("sys", "user", SampleModel)
    kwargs = mock.call_args.kwargs
    assert kwargs["model"] == "anthropic/claude-3-5-sonnet"
    assert kwargs["api_key"] == "secret"
    assert kwargs["api_base"] == "https://example.com"
    assert kwargs["timeout"] == 30.0
    assert kwargs["num_retries"] == 2
    assert kwargs["max_tokens"] == 100
