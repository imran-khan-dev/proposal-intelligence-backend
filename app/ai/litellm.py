import json
from typing import Any, Optional, Type, TypeVar

import litellm
from pydantic import BaseModel, ValidationError

from app.ai.provider import AIProvider

T = TypeVar("T", bound=BaseModel)


class LiteLLMProvider(AIProvider):
    """AI provider backed by the LiteLLM Python SDK."""

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ):
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._timeout = timeout
        self._max_retries = max_retries
        self._max_tokens = max_tokens

    def _request_kwargs(self, **extra: Any) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self._model, **extra}
        if self._api_key is not None:
            kwargs["api_key"] = self._api_key
        if self._base_url is not None:
            kwargs["api_base"] = self._base_url
        if self._timeout is not None:
            kwargs["timeout"] = self._timeout
        if self._max_retries is not None:
            kwargs["num_retries"] = self._max_retries
        if self._max_tokens is not None:
            kwargs["max_tokens"] = self._max_tokens
        return kwargs

    def generate_structured(
        self,
        system_prompt: str,
        user_text: str,
        response_model: Type[T],
    ) -> T:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        kwargs = self._request_kwargs(messages=messages, response_format={"type": "json_object"})
        try:
            response = litellm.completion(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"LiteLLM request failed: {exc}") from exc

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, KeyError) as exc:
            raise RuntimeError("LiteLLM returned no response content") from exc

        if not content:
            raise RuntimeError("LiteLLM returned empty response")

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"LiteLLM returned invalid JSON: {exc}") from exc

        try:
            return response_model.model_validate(parsed)
        except ValidationError as exc:
            raise RuntimeError(
                f"Failed to validate LiteLLM response as {response_model.__name__}: {exc}"
            ) from exc

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
    ) -> Any:
        kwargs = self._request_kwargs(messages=messages, tools=tools, tool_choice="auto")
        try:
            return litellm.completion(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"LiteLLM request failed: {exc}") from exc
