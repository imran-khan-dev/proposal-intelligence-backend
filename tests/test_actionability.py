import json
from types import SimpleNamespace

import pytest
import litellm
from pydantic import ValidationError

from app.ai.litellm import LiteLLMProvider
from app.modules.rfp.section_extraction import (
    Actionability,
    ExtractedItem,
    ExtractionCategory,
    SectionExtraction,
    extract_from_sections,
)
from app.requirements.classification import RequirementCategory, RequirementModality


class _Provider:
    def __init__(self, items):
        self.items = items

    def generate_structured(self, system_prompt, user_text, response_model):
        return SectionExtraction(items=self.items)


def _pages(*chunks):
    pages = []
    offset = 0
    for i, chunk in enumerate(chunks, start=1):
        pages.append(
            {
                "page_number": i,
                "text": chunk,
                "character_start": offset,
                "character_end": offset + len(chunk),
            }
        )
        offset += len(chunk) + 2
    return pages


def _item(text, actionability, item_type=ExtractionCategory.REQUIREMENT):
    return ExtractedItem(
        text=text,
        item_type=item_type,
        actionability=actionability,
        category=RequirementCategory.FUNCTIONAL,
        modality=RequirementModality.MANDATORY,
        confidence=0.9,
        source_section="Scope",
        source_page=1,
    )


def _extract(items):
    pages = _pages("1. Scope\n" + "\n".join(i.text for i in items) + "\n")
    return extract_from_sections(pages, _Provider(items))


def test_missing_actionability_in_llm_response_is_rejected():
    with pytest.raises(ValueError):
        SectionExtraction.model_validate(
            {"items": [{"text": "Vendor shall provide X."}]}
        )


def test_invalid_actionability_is_rejected():
    with pytest.raises(ValueError):
        SectionExtraction.model_validate(
            {
                "items": [
                    {
                        "text": "Vendor shall provide X.",
                        "item_type": "requirement",
                        "actionability": "maybe",
                        "modality": "mandatory",
                        "confidence": 0.9,
                    }
                ]
            }
        )


def test_informational_negatives_are_excluded():
    items = [
        _item(
            "The City intends to replace fragmented permit-tracking processes with a secure, accessible service.",
            Actionability.INFORMATIONAL,
        ),
        _item(
            "The City of Riverton invites qualified vendors to propose a solution.",
            Actionability.INFORMATIONAL,
        ),
        _item(
            "The City seeks a browser-based platform centralizing workflow.",
            Actionability.INFORMATIONAL,
        ),
        _item(
            "Scope includes discovery, UX/app development, APIs/database, integration, migration and deployment.",
            Actionability.INFORMATIONAL,
        ),
    ]
    result = _extract(items)
    assert result.items == []


def test_actionable_positives_are_kept():
    items = [
        _item("The vendor shall implement role-based access control.", Actionability.ACTIONABLE),
        _item("Vendor must provide a delivery plan.", Actionability.ACTIONABLE, ExtractionCategory.DELIVERABLE),
        _item("Vendor must describe security practices.", Actionability.ACTIONABLE),
        _item("Role-based access control for all users is a mandatory requirement.", Actionability.ACTIONABLE),
    ]
    result = _extract(items)
    assert len(result.items) == 4
    assert all(i.actionability is Actionability.ACTIONABLE for i in result.items)


def test_compound_passage_keeps_only_obligation():
    items = [
        _item(
            "The City currently uses legacy software; the vendor shall migrate all historical records into the new system.",
            Actionability.ACTIONABLE,
        ),
    ]
    result = _extract(items)
    assert len(result.items) == 1
    assert "migrate" in result.items[0].text
    assert result.items[0].actionability is Actionability.ACTIONABLE


def test_informational_item_is_dropped_but_actionable_survives():
    items = [
        _item("The City seeks a browser-based platform.", Actionability.INFORMATIONAL),
        _item("The vendor shall implement SSO.", Actionability.ACTIONABLE),
    ]
    result = _extract(items)
    assert len(result.items) == 1
    assert result.items[0].text == "The vendor shall implement SSO."


class _JsonProvider:
    """Mimics LiteLLM.generate_structured: parse JSON, then validate."""

    def __init__(self, payload: str):
        self.payload = payload

    def generate_structured(self, system_prompt, user_text, response_model):
        try:
            return response_model.model_validate(json.loads(self.payload))
        except ValidationError as exc:
            raise RuntimeError(f"Failed to validate: {exc}") from exc


def _json_pages():
    return _pages("1. Scope\nVendor shall implement SSO.\nThe City seeks a browser-based platform.\n")


def test_litellm_missing_actionability_raises(monkeypatch):
    payload = json.dumps(
        {
            "items": [
                {
                    "text": "Vendor shall provide X.",
                    "item_type": "requirement",
                    "modality": "mandatory",
                    "confidence": 0.9,
                }
            ]
        }
    )

    class _CompletionResponse:
        choices = [SimpleNamespace(message=SimpleNamespace(content=payload))]

    monkeypatch.setattr(litellm, "completion", lambda **kwargs: _CompletionResponse())
    provider = LiteLLMProvider(model="test")
    with pytest.raises(RuntimeError):
        provider.generate_structured("system", "user", SectionExtraction)


def test_extract_section_fails_on_missing_actionability():
    payload = json.dumps(
        {
            "items": [
                {
                    "text": "Vendor shall provide X.",
                    "item_type": "requirement",
                    "modality": "mandatory",
                    "confidence": 0.9,
                }
            ]
        }
    )
    result = extract_from_sections(_json_pages(), _JsonProvider(payload))
    assert result.failed_sections == 1
    assert result.items == []


def test_extract_section_filters_structured_json():
    payload = json.dumps(
        {
            "items": [
                {
                    "text": "The City seeks a browser-based platform.",
                    "item_type": "requirement",
                    "actionability": "informational",
                    "modality": "mandatory",
                    "confidence": 0.9,
                },
                {
                    "text": "Vendor shall implement SSO.",
                    "item_type": "requirement",
                    "actionability": "actionable",
                    "modality": "mandatory",
                    "confidence": 0.9,
                },
            ]
        }
    )
    result = extract_from_sections(_json_pages(), _JsonProvider(payload))
    assert len(result.items) == 1
    assert result.items[0].text == "Vendor shall implement SSO."
    assert result.items[0].actionability is Actionability.ACTIONABLE