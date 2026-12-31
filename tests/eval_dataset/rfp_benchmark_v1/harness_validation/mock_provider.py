"""Deterministic mock AI provider for isolated benchmark evaluation.

Requires no API credentials, makes no network requests, and returns
predefined valid extraction responses.  Can simulate successful extraction,
empty extraction, and section-level failures.  Repeatable across executions.
"""

from __future__ import annotations

from typing import Any, List, Optional, Type

from pydantic import BaseModel

from app.ai.provider import AIProvider
from app.modules.rfp.section_extraction import SectionExtraction


class MockProvider(AIProvider):
    """Deterministic mock provider that returns preset SectionExtraction
    responses, one per section index, cycling if sections outnumber responses.

    Responses are constructed programmatically (not from real LLM output), so
    results are fully reproducible across executions.
    """

    def __init__(
        self,
        responses: Optional[List[SectionExtraction]] = None,
        raises: Optional[Exception] = None,
        fail_sections: Optional[List[str]] = None,
        empty_sections: Optional[List[str]] = None,
    ):
        self._responses = list(responses or [])
        self._raises = raises
        self._fail_sections = set(fail_sections or [])
        self._empty_sections = set(empty_sections or [])
        self.calls: List[tuple[str, str, type[BaseModel]]] = []

    def generate_structured(
        self,
        system_prompt: str,
        user_text: str,
        response_model: Type[T],
    ) -> T:
        self.calls.append((system_prompt, user_text, response_model))
        if self._raises is not None:
            raise self._raises

        # Section title is the first line after "Section: "
        section_title = None
        for line in user_text.splitlines():
            if line.startswith("Section: "):
                section_title = line[len("Section: "):].strip()
                break

        if section_title and section_title in self._fail_sections:
            raise RuntimeError(f"mock failure for section {section_title}")

        if section_title and section_title in self._empty_sections:
            return SectionExtraction(items=[])

        if self._responses:
            idx = (len(self.calls) - 1) % len(self._responses)
            return self._responses[idx]
        return SectionExtraction(items=[])

    def chat_with_tools(self, messages: list[dict], tools: list[dict]) -> Any:
        raise NotImplementedError("Mock provider does not support tools")

    @property
    def call_count(self) -> int:
        return len(self.calls)
