import os
from unittest.mock import patch

import pytest

from app.ai.factory import _create_ai_provider_from_env, get_rfp_provider
from app.ai import factory as factory_module
from app.ai.litellm import LiteLLMProvider


def test_litellm_provider_selection(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "litellm")
    monkeypatch.setenv("LITELLM_MODEL", "openai/gpt-4o-mini")
    monkeypatch.setenv("LITELLM_API_KEY", "secret")
    monkeypatch.setenv("LITELLM_BASE_URL", "https://example.com/v1")
    provider = _create_ai_provider_from_env("")
    assert isinstance(provider, LiteLLMProvider)
    assert provider._model == "openai/gpt-4o-mini"
    assert provider._api_key == "secret"
    assert provider._base_url == "https://example.com/v1"


def test_litellm_missing_model(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "litellm")
    monkeypatch.delenv("LITELLM_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="LITELLM_MODEL"):
        _create_ai_provider_from_env("")


def test_litellm_rfp_overrides(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "openai")
    monkeypatch.setenv("RFP_AI_PROVIDER", "litellm")
    monkeypatch.setenv("RFP_LITELLM_MODEL", "anthropic/claude-3-5-sonnet")
    monkeypatch.setenv("RFP_LITELLM_API_KEY", "rfp-key")
    monkeypatch.setenv("RFP_LITELLM_API_BASE", "https://rfp.example.com")
    monkeypatch.setattr(factory_module, "_rfp_ai_max_tokens", 123)
    provider = get_rfp_provider()
    assert isinstance(provider, LiteLLMProvider)
    assert provider._model == "anthropic/claude-3-5-sonnet"
    assert provider._api_key == "rfp-key"
    assert provider._base_url == "https://rfp.example.com"
    assert provider._max_tokens == 123


def test_existing_providers_resolve(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    from app.ai.openai import OpenAIProvider

    assert isinstance(_create_ai_provider_from_env(""), OpenAIProvider)


def test_embedding_factory_unaffected(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    from app.ai.embedding_factory import get_embedding_provider
    from app.ai.embeddings_local import LocalEmbeddingProvider

    assert isinstance(get_embedding_provider(), LocalEmbeddingProvider)
