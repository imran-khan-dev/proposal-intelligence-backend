import os
from typing import Optional

from app.ai.litellm import LiteLLMProvider
from app.ai.provider import AIProvider
from app.core.singletons import get_ai_provider as _get_ai_provider_singleton


# Read and validate AI_TIMEOUT
_ai_timeout_env = os.environ.get("AI_TIMEOUT")
if _ai_timeout_env is not None:
    try:
        _ai_timeout = float(_ai_timeout_env)
        if _ai_timeout <= 0:
            raise ValueError
    except ValueError:
        raise RuntimeError("AI_TIMEOUT must be a positive float")
else:
    _ai_timeout = None

# Read and validate AI_MAX_RETRIES
_ai_max_retries_env = os.environ.get("AI_MAX_RETRIES")
if _ai_max_retries_env is not None:
    try:
        _ai_max_retries = int(_ai_max_retries_env)
        if _ai_max_retries < 0:
            raise ValueError
    except ValueError:
        raise RuntimeError("AI_MAX_RETRIES must be a non-negative integer")
else:
    _ai_max_retries = None

# Read and validate RFP_AI_MAX_TOKENS
_rfp_ai_max_tokens_env = os.environ.get("RFP_AI_MAX_TOKENS")
if _rfp_ai_max_tokens_env is not None:
    try:
        _rfp_ai_max_tokens = int(_rfp_ai_max_tokens_env)
        if _rfp_ai_max_tokens <= 0:
            raise ValueError
    except ValueError:
        raise RuntimeError("RFP_AI_MAX_TOKENS must be a positive integer")
else:
    _rfp_ai_max_tokens = None


def _create_ai_provider_from_env(prefix: str = "", timeout: Optional[float] = None, max_retries: Optional[int] = None, max_tokens: Optional[int] = None) -> AIProvider:
    """Create a new AI provider instance from environment variables.
    
    Args:
        prefix: If non-empty, use env vars like PREFIX_PROVIDER, PREFIX_MODEL, etc.
                If empty, fall back to AI_PROVIDER, OPENAI_API_KEY, etc.
        timeout: Request timeout in seconds. If None, use provider's default.
        max_retries: Maximum retry attempts. If None, use provider's default.
        max_tokens: Maximum output tokens. If None, no limit.
    """
    if prefix:
        # Convert prefix to uppercase and underscore format for env vars
        env_prefix = prefix.upper()
        provider_name = (
            os.environ.get(f"{env_prefix}_AI_PROVIDER", "")
            .strip()
            .strip('"')
            .strip("'")
            .lower()
        )
        # Fall back to common AI_PROVIDER if task-specific one is not set
        if not provider_name:
            provider_name = (
                os.environ.get("AI_PROVIDER", "openai")
                .strip()
                .strip('"')
                .strip("'")
                .lower()
            )
    else:
        # No prefix, use common AI_PROVIDER
        provider_name = (
            os.environ.get("AI_PROVIDER", "openai")
            .strip()
            .strip('"')
            .strip("'")
            .lower()
        )

    # Determine effective timeout: if explicitly passed, use it; otherwise use provider's default when not configured via AI_TIMEOUT
    effective_timeout = timeout
    if effective_timeout is None and _ai_timeout is not None:
        effective_timeout = _ai_timeout
    
    # Determine effective max_retries: if explicitly passed, use it; otherwise use from AI_MAX_RETRIES if set
    effective_max_retries = max_retries
    if effective_max_retries is None and _ai_max_retries is not None:
        effective_max_retries = _ai_max_retries

    if provider_name != "litellm":
        raise RuntimeError(
            f"Invalid AI_PROVIDER: '{provider_name}'. "
            "Must be 'litellm'."
        )

    if prefix:
        model = os.environ.get(f"{env_prefix}_LITELLM_MODEL")
        if not model:
            model = os.environ.get("LITELLM_MODEL")
        api_key = os.environ.get(f"{env_prefix}_LITELLM_API_KEY")
        if not api_key:
            api_key = os.environ.get("LITELLM_API_KEY")
        base_url = os.environ.get(f"{env_prefix}_LITELLM_BASE_URL")
        if not base_url:
            base_url = os.environ.get(f"{env_prefix}_LITELLM_API_BASE")
        if not base_url:
            base_url = os.environ.get("LITELLM_BASE_URL")
        if not base_url:
            base_url = os.environ.get("LITELLM_API_BASE")
    else:
        model = os.environ.get("LITELLM_MODEL")
        api_key = os.environ.get("LITELLM_API_KEY")
        base_url = os.environ.get("LITELLM_BASE_URL")
        if not base_url:
            base_url = os.environ.get("LITELLM_API_BASE")

    if not model:
        raise RuntimeError("LITELLM_MODEL environment variable is not set")

    client_kwargs = {}
    if effective_timeout is not None:
        client_kwargs["timeout"] = effective_timeout
    if effective_max_retries is not None:
        client_kwargs["max_retries"] = effective_max_retries

    return LiteLLMProvider(
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout=client_kwargs.get("timeout"),
        max_retries=client_kwargs.get("max_retries"),
        max_tokens=max_tokens,
    )


def _create_ai_provider() -> AIProvider:
    """Create a new AI provider instance (not singleton)."""
    return _create_ai_provider_from_env("", timeout=_ai_timeout, max_retries=_ai_max_retries, max_tokens=None)


def get_provider() -> AIProvider:
    """Return the AI provider singleton if initialized, otherwise create a new one.

    In the FastAPI application, the singleton is initialized at startup via lifespan.
    In CLI or other contexts, a new instance is created each call (backward compatible).
    """
    try:
        return _get_ai_provider_singleton()
    except RuntimeError:
        # Singleton not initialized (e.g., CLI context), create new instance
        return _create_ai_provider()


def get_rfp_provider() -> AIProvider:
    """Get AI provider for RFP analysis, checking RFP_AI_PROVIDER first."""
    return _create_ai_provider_from_env("RFP", timeout=_ai_timeout, max_retries=_ai_max_retries, max_tokens=_rfp_ai_max_tokens)

