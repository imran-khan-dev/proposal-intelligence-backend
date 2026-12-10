"""Singleton management for expensive resources.

Provides application-scoped instances for AI providers, embedding providers,
and vector stores. Instances are created once at startup and reused across
requests. Request-scoped mutable state (AgentService, conversation messages,
tool-call records) remains request-scoped.
"""

import os
import threading
from typing import Optional

from app.ai.provider import AIProvider
from app.ai.embeddings import EmbeddingProvider
from app.rag.store import VectorStore
from app.ai.embeddings_local import LocalEmbeddingProvider
from app.ai.embeddings_api import ApiEmbeddingProvider


_ai_provider: Optional[AIProvider] = None
_embedding_provider: Optional[EmbeddingProvider] = None
_vector_store: Optional[VectorStore] = None

_lock = threading.Lock()
_initialized = False


def _create_ai_provider() -> AIProvider:
    """Delegate to the shared factory implementation."""
    from app.ai.factory import _create_ai_provider_from_env
    return _create_ai_provider_from_env("")


def _create_embedding_provider() -> EmbeddingProvider:
    """Create a new embedding provider instance based on environment configuration."""
    provider_name = (
        os.environ.get("EMBEDDING_PROVIDER", "local")
        .strip()
        .strip('"')
        .strip("'")
        .lower()
    )

    if provider_name == "local":
        model = os.environ.get("EMBEDDING_MODEL")
        return LocalEmbeddingProvider(model_name=model)

    if provider_name == "api":
        return ApiEmbeddingProvider()

    raise RuntimeError(
        f"Invalid EMBEDDING_PROVIDER: '{provider_name}'. "
        "Must be 'local' or 'api'."
    )


def _create_vector_store() -> VectorStore:
    """Create the PostgreSQL vector store instance."""
    from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
    return PostgreSQLVectorStore()


def initialize_singletons() -> None:
    """Initialize all singleton resources.

    Called once at application startup via FastAPI lifespan.
    Thread-safe: can be called concurrently but only first call initializes.
    """
    global _ai_provider, _embedding_provider, _vector_store, _initialized

    with _lock:
        if _initialized:
            return

        _ai_provider = _create_ai_provider()
        _embedding_provider = _create_embedding_provider()
        _vector_store = _create_vector_store()
        _initialized = True


def shutdown_singletons() -> None:
    """Shutdown singleton resources.

    Called once at application shutdown via FastAPI lifespan.
    Currently a no-op for most resources since underlying clients
    (OpenAI sync client, sentence-transformers) don't expose explicit close.
    Provided for future extensibility (e.g., async clients, DB pools).
    """
    global _ai_provider, _embedding_provider, _vector_store, _initialized

    with _lock:
        # No explicit close() on current implementations.
        # OpenAI sync client relies on __del__; sentence-transformers
        # model is just a Python object. If we switch to AsyncOpenAI
        # or add DB pools, close them here.
        _ai_provider = None
        _embedding_provider = None
        _vector_store = None
        _initialized = False


def get_ai_provider() -> AIProvider:
    """Return the application-scoped AI provider singleton.

    Raises:
        RuntimeError: If called before initialize_singletons().
    """
    if _ai_provider is None:
        raise RuntimeError(
            "AI provider not initialized. Call initialize_singletons() at startup."
        )
    return _ai_provider


def get_embedding_provider() -> EmbeddingProvider:
    """Return the application-scoped embedding provider singleton.

    Raises:
        RuntimeError: If called before initialize_singletons().
    """
    if _embedding_provider is None:
        raise RuntimeError(
            "Embedding provider not initialized. Call initialize_singletons() at startup."
        )
    return _embedding_provider


def get_vector_store() -> VectorStore:
    """Return the application-scoped vector store singleton.

    Raises:
        RuntimeError: If called before initialize_singletons().
    """
    if _vector_store is None:
        raise RuntimeError(
            "Vector store not initialized. Call initialize_singletons() at startup."
        )
    return _vector_store





