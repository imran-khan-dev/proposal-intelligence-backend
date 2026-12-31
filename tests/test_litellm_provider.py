import json
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from app.ai.litellm import LiteLLMProvider
from app.modules.rfp.section_extraction import (
    SectionExtraction,
    _SYSTEM_PROMPT,
)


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

# --- Stage 3E.7.8 structured-output contract tests ---


def _make_response(content):
    message = type("Message", (), {"content": content})()
    choice = type("Choice", (), {"message": message})()
    return type("Response", (), {"choices": [choice]})()


def test_generate_structured_sends_json_schema_from_response_model():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    payload = {"answer": "ok", "value": 42}
    mock = MagicMock(return_value=_make_response(json.dumps(payload)))
    with patch("app.ai.litellm.litellm.completion", mock):
        result = provider.generate_structured("sys", "user", SampleModel)
    assert result.answer == "ok"
    assert result.value == 42
    kwargs = mock.call_args.kwargs
    rf = kwargs["response_format"]
    assert isinstance(rf, dict)
    assert rf["type"] == "json_schema"
    js = rf["json_schema"]
    assert js["name"] == "SampleModel"
    assert js["schema"] == SampleModel.model_json_schema()


def test_generate_structured_schema_contains_actionability_for_section_extraction():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    payload = {"items": []}
    mock = MagicMock(return_value=_make_response(json.dumps(payload)))
    with patch("app.ai.litellm.litellm.completion", mock):
        provider.generate_structured("sys", "user", SectionExtraction)
    kwargs = mock.call_args.kwargs
    rf = kwargs["response_format"]
    assert rf["type"] == "json_schema"
    schema = rf["json_schema"]["schema"]
    extracted_item = schema["$defs"]["ExtractedItem"]
    assert "actionability" in extracted_item["properties"]


def test_generate_structured_generic_response_model_works():
    class OtherModel(BaseModel):
        name: str
        score: float

    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    payload = {"name": "x", "score": 0.5}
    mock = MagicMock(return_value=_make_response(json.dumps(payload)))
    with patch("app.ai.litellm.litellm.completion", mock):
        result = provider.generate_structured("sys", "user", OtherModel)
    assert result.name == "x"
    assert result.score == 0.5
    kwargs = mock.call_args.kwargs
    rf = kwargs["response_format"]
    assert rf["json_schema"]["name"] == "OtherModel"
    assert rf["json_schema"]["schema"] == OtherModel.model_json_schema()


def test_generate_structured_validates_through_pydantic():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    # Missing required field 'value' for SampleModel
    mock = MagicMock(return_value=_make_response(json.dumps({"answer": "ok"})))
    with patch("app.ai.litellm.litellm.completion", mock):
        with pytest.raises(RuntimeError, match="Failed to validate"):
            provider.generate_structured("sys", "user", SampleModel)


def test_generate_structured_missing_required_fields_fail_closed():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    # Item missing required 'text' (and 'actionability' enforced by validator)
    payload = {
        "items": [
            {"item_type": "requirement", "modality": "mandatory", "confidence": 0.9}
        ]
    }
    mock = MagicMock(return_value=_make_response(json.dumps(payload)))
    with patch("app.ai.litellm.litellm.completion", mock):
        with pytest.raises(RuntimeError, match="Failed to validate"):
            provider.generate_structured("sys", "user", SectionExtraction)



def test_generate_structured_actionability_required_in_outgoing_schema():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    payload = {"items": []}
    mock = MagicMock(return_value=_make_response(json.dumps(payload)))
    with patch("app.ai.litellm.litellm.completion", mock):
        provider.generate_structured("sys", "user", SectionExtraction)
    kwargs = mock.call_args.kwargs
    rf = kwargs["response_format"]
    schema = rf["json_schema"]["schema"]
    extracted_item = schema["$defs"]["ExtractedItem"]
    assert "actionability" in extracted_item.get("required", [])
    assert "actionability" in extracted_item["properties"]


def test_generate_structured_every_extracted_item_must_include_actionability():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    # Even with text present, missing actionability fails Pydantic validation
    payload = {
        "items": [
            {
                "text": "Vendor shall provide X.",
                "item_type": "requirement",
                "modality": "mandatory",
                "confidence": 0.9,
            }
        ]
    }
    mock = MagicMock(return_value=_make_response(json.dumps(payload)))
    with patch("app.ai.litellm.litellm.completion", mock):
        with pytest.raises(RuntimeError, match="Failed to validate"):
            provider.generate_structured("sys", "user", SectionExtraction)


def test_generate_structured_invalid_response_structure_produces_error():
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    # response.choices[0].message.content is missing (no content attr)
    message = type("Message", (), {})()
    choice = type("Choice", (), {"message": message})()
    response = type("Response", (), {"choices": [choice]})()
    mock = MagicMock(return_value=response)
    with patch("app.ai.litellm.litellm.completion", mock):
        with pytest.raises(RuntimeError, match="no response content"):
            provider.generate_structured("sys", "user", SampleModel)


def test_extraction_prompt_explicitly_lists_actionability():
    assert "For each item provide:" in _SYSTEM_PROMPT
    assert "actionability" in _SYSTEM_PROMPT
    # Ensure actionability appears in the field-provide summary line
    for line in _SYSTEM_PROMPT.splitlines():
        if line.startswith("For each item provide:"):
            assert "actionability" in line
            break
    else:
        pytest.fail("field-provide summary line not found")


def test_validation_failure_log_omits_raw_response(caplog):
    provider = LiteLLMProvider(model="openai/gpt-4o-mini", api_key="test")
    raw_content = '{"answer": "ok", "secret_token": "sk-1234567890abcdef"}'
    mock = MagicMock(return_value=_make_response(raw_content))
    with patch("app.ai.litellm.litellm.completion", mock):
        with pytest.raises(RuntimeError, match="Failed to validate"):
            provider.generate_structured("sys", "user", SampleModel)
    records = [r for r in caplog.records if r.levelname == "WARNING"]
    assert records, "expected a warning record"
    for record in records:
        assert not hasattr(record, "response_excerpt"), "response_excerpt must not be logged"
        assert getattr(record, "raw_response_available") is True
        assert record.response_content_length == len(raw_content)
        assert raw_content not in record.getMessage()
