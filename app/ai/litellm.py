import json
import logging
from typing import Any, Optional, Type, TypeVar

import litellm
from pydantic import BaseModel, ValidationError

from app.ai.provider import AIProvider

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _log_diagnostic(response_model, validation_error, json_error, content):
    try:
        errors = []
        if validation_error is not None:
            for err in getattr(validation_error, "errors", lambda: [])():
                errors.append(
                    {
                        "loc": list(err.get("loc", ())),
                        "type": err.get("type"),
                        "msg": err.get("msg"),
                    }
                )
        logger.warning(
            "litellm_response_validation_failed",
            extra={
                "response_model": getattr(response_model, "__name__", str(response_model)),
                "validation_errors": errors,
                "json_error": str(json_error) if json_error is not None else None,
                "raw_response_available": content is not None,
                "response_content_length": len(content) if content is not None else 0,
            },
        )
    except Exception:
        logger.exception("litellm_diagnostic_capture_failed")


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
        json_schema = response_model.model_json_schema()
        # Schema-constrained generation is the primary enforcement mechanism.
        # Pydantic's JSON schema omits a field from `required` whenever it
        # carries a Python default (e.g. ExtractedItem.actionability). To
        # ensure the provider cannot omit the field, explicitly require
        # `actionability` in the transmitted schema wherever it appears as a
        # property. The Python model default and fail-closed Pydantic
        # validation (_require_actionability) are preserved unchanged.
        for definition in (json_schema.get("$defs") or {}).values():
            if (
                isinstance(definition, dict)
                and "properties" in definition
                and isinstance(definition["properties"], dict)
                and "actionability" in definition["properties"]
            ):
                required = definition.setdefault("required", [])
                if "actionability" not in required:
                    required.append("actionability")
        if (
            isinstance(json_schema, dict)
            and "properties" in json_schema
            and isinstance(json_schema["properties"], dict)
            and "actionability" in json_schema["properties"]
        ):
            required = json_schema.setdefault("required", [])
            if "actionability" not in required:
                required.append("actionability")
        kwargs = self._request_kwargs(
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "schema": json_schema,
                },
            },
        )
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
            _log_diagnostic(
                response_model=response_model,
                validation_error=None,
                json_error=exc,
                content=content,
            )
            raise RuntimeError(f"LiteLLM returned invalid JSON: {exc}") from exc

        try:
            return response_model.model_validate(parsed)
        except ValidationError as exc:
            _log_diagnostic(
                response_model=response_model,
                validation_error=exc,
                json_error=None,
                content=content,
            )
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
