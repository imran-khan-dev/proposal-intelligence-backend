"""Unit tests for section-aware LLM-based RFP requirement extraction.

Covers section identification (headings, multi-page sections, headless
documents), section-aware LLM input/output, category and modality assignment,
exclusion of disclaimers/background, multi-sentence integrity, duplicate
consolidation, validation of malformed output, and LLM section-call failure
reporting.  The LLM provider is mocked; no external AI API is contacted.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asyncio
import json

from fixtures import rfp_fixtures as fx

from app.modules.rfp.section_extraction import (
    ExtractedItem,
    Actionability,
    ExtractionCategory,
    SectionExtraction,
    SectionExtractionOutcome,
    SourceRef,
    consolidate,
    extract_from_sections,
    extract_section,
    extract_sections,
    identify_sections,
)
from app.requirements.classification import RequirementCategory, RequirementModality
from app.requirements.extraction import ExtractedRequirement
from app.requirements.repository import InMemoryRequirementRepository
from app.requirements.schema import RequirementRecord

# ---------------------------------------------------------------------------
# Page fixtures
# ---------------------------------------------------------------------------

HEADINGS_PAGES = fx.make_pages([
    ("1. Scope of Work\n"
     "The contractor shall provide a cloud-based licensing portal.\n"
     "The system must support SAML 2.0 single sign-on.\n"
     "2. Functional Requirements\n"
     "The system should provide a reporting dashboard.\n"
     "2.1 Encryption\n"
     "The vendor shall encrypt data at rest and in transit.\n")
])

MULTI_PAGE_PAGES = fx.make_pages([
    ("3. Technical Requirements\n"
     "The platform must achieve 99.9% uptime.\n"
     "It must support horizontal scaling.\n"),
    ("It must also provide daily backups.\n"
     "4. Deliverables\n"
     "The vendor shall provide a user guide.\n"),
])

NO_HEADINGS_PAGES = fx.make_pages([
    ("This RFP is for a software project.\n"
     "The background is described here for context only.\n"
     "The contractor shall provide a portal.\n"),
])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _item(
    text: str,
    item_type: ExtractionCategory = ExtractionCategory.REQUIREMENT,
    category: RequirementCategory | None = None,
    modality: RequirementModality = RequirementModality.MANDATORY,
    actionability: Actionability = Actionability.ACTIONABLE,
    confidence: float = 0.9,
    source_section: str | None = None,
    source_page: int | None = None,
    source_references=None,
) -> ExtractedItem:
    refs = []
    for ref in (source_references or []):
        if isinstance(ref, str):
            refs.append(SourceRef(page_number=source_page, section_title=source_section, element_text=ref))
        else:
            refs.append(ref)
    return ExtractedItem(
        text=text,
        item_type=item_type,
        actionability=actionability,
        category=category,
        modality=modality,
        confidence=confidence,
        source_section=source_section,
        source_page=source_page,
        source_references=refs,
    )


def _outcome(
    title: str = "Scope of Work",
    path: str = "Scope of Work",
    pages: tuple[int, ...] = (1,),
    status: str = "completed",
    items=None,
    error: str | None = None,
) -> SectionExtractionOutcome:
    return SectionExtractionOutcome(
        section_title=title,
        section_path=path,
        pages=list(pages),
        status=status,
        items=list(items or []),
        error=error,
    )


class _FakeProvider:
    """Deterministic provider returning preset SectionExtraction responses."""

    def __init__(self, responses=None, raises: Exception | None = None):
        self._responses = list(responses or [])
        self._raises = raises
        self.calls = []

    def generate_structured(self, system_prompt, user_text, response_model):
        self.calls.append((system_prompt, user_text, response_model))
        if self._raises is not None:
            raise self._raises
        if self._responses:
            idx = (len(self.calls) - 1) % len(self._responses)
            return self._responses[idx]
        return SectionExtraction(items=[])

    def chat_with_tools(self, messages, tools):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Section identification
# ---------------------------------------------------------------------------

class TestSectionIdentification:
    def test_headings_produce_sections(self):
        sections = identify_sections(HEADINGS_PAGES)
        titles = [s.title for s in sections]
        assert "Scope of Work" in titles
        assert "Functional Requirements" in titles
        assert "Encryption" in titles

    def test_section_paths_are_dotted(self):
        sections = identify_sections(HEADINGS_PAGES)
        enc = next(s for s in sections if s.title == "Encryption")
        assert enc.path == "Functional Requirements.Encryption"
        assert enc.level == 2

    def test_page_numbers_preserved(self):
        sections = identify_sections(HEADINGS_PAGES)
        for s in sections:
            assert s.page_numbers == [1]
            assert s.start_page == 1
            assert s.end_page == 1

    def test_multi_page_section_spans_pages(self):
        sections = identify_sections(MULTI_PAGE_PAGES)
        tech = next(s for s in sections if s.title == "Technical Requirements")
        assert tech.page_numbers == [1, 2]
        assert tech.start_page == 1
        assert tech.end_page == 2
        assert "horizontal scaling" in tech.text
        assert "daily backups" in tech.text

    def test_no_headings_single_section(self):
        sections = identify_sections(NO_HEADINGS_PAGES)
        assert len(sections) == 1
        assert sections[0].title == "Front Matter"
        assert sections[0].level == 0
        assert sections[0].page_numbers == [1]
        assert "The contractor shall provide a portal" in sections[0].text

    def test_related_content_kept_together(self):
        sections = identify_sections(HEADINGS_PAGES)
        scope = next(s for s in sections if s.title == "Scope of Work")
        assert "cloud-based licensing portal" in scope.text
        assert "SAML 2.0 single sign-on" in scope.text
        assert scope.element_count >= 2

    def test_large_document_split_into_multiple_units(self):
        pages = fx.make_pages([
            "1. Section One\n" + "content one. " * 5,
            "2. Section Two\n" + "content two. " * 5,
            "3. Section Three\n" + "content three. " * 5,
        ])
        sections = identify_sections(pages)
        assert len(sections) == 3
        assert [s.title for s in sections] == ["Section One", "Section Two", "Section Three"]

    def test_empty_document_no_sections(self):
        assert identify_sections(fx.make_pages([""])) == []


# ---------------------------------------------------------------------------
# Section-aware LLM extraction
# ---------------------------------------------------------------------------

class TestSectionAwareLLMExtraction:
    def test_prompt_contains_section_context(self):
        provider = _FakeProvider(responses=[SectionExtraction(items=[])])
        sections = identify_sections(HEADINGS_PAGES)
        extract_section(sections[0], provider)
        assert len(provider.calls) == 1
        _, user_text, _ = provider.calls[0]
        assert "Scope of Work" in user_text
        assert "Pages: 1" in user_text
        assert "cloud-based licensing portal" in user_text
        assert "Section text:" in user_text

    def test_system_prompt_excludes_cover_background_disclaimers(self):
        provider = _FakeProvider(responses=[SectionExtraction(items=[])])
        sections = identify_sections(HEADINGS_PAGES)
        extract_section(sections[0], provider)
        system_prompt = provider.calls[0][0]
        assert "cover-page" in system_prompt
        assert "background" in system_prompt
        assert "disclaimers" in system_prompt
        assert "table-of-contents" in system_prompt
        assert "page numbers" in system_prompt

    def test_system_prompt_contains_buyer_history_exclusion_rules(self):
        """Verify production prompt includes buyer-history exclusion and compound-passage safeguard."""
        provider = _FakeProvider(responses=[SectionExtraction(items=[])])
        sections = identify_sections(HEADINGS_PAGES)
        extract_section(sections[0], provider)
        system_prompt = provider.calls[0][0]
        # Buyer-history exclusion rule
        assert "present-tense factual statements about the buyer's history" in system_prompt
        assert "current state, or existing systems" in system_prompt
        assert "background context, not vendor obligations or deliverables" in system_prompt
        # Compound-passage safeguard
        assert "Do not reject an entire passage merely because it mentions the buyer's history" in system_prompt
        assert "explicit vendor obligation" in system_prompt
        assert "extract the obligation while excluding the background information" in system_prompt
        # Existing general background exclusion rule preserved
        assert "background information or explanatory prose" in system_prompt
        assert "Do not treat background information or explanatory prose as items" in system_prompt

    def test_structured_output_parsed(self):
        provider = _FakeProvider(responses=[
            SectionExtraction(items=[
                _item("The contractor shall provide a portal.",
                      item_type=ExtractionCategory.REQUIREMENT,
                      modality=RequirementModality.MANDATORY),
            ])
        ])
        sections = identify_sections(NO_HEADINGS_PAGES)
        outcome = extract_section(sections[0], provider)
        assert outcome.status == "completed"
        assert len(outcome.items) == 1
        assert outcome.items[0].item_type is ExtractionCategory.REQUIREMENT

    def test_category_assignment(self):
        items = [
            _item("Submit by Friday.", item_type=ExtractionCategory.SUBMISSION_REQUIREMENT),
            _item("The system shall be fast.", item_type=ExtractionCategory.REQUIREMENT),
            _item("The vendor provides a user guide.", item_type=ExtractionCategory.DELIVERABLE),
            _item("Scored on cost and experience.", item_type=ExtractionCategory.EVALUATION_CRITERION),
        ]
        provider = _FakeProvider(responses=[SectionExtraction(items=items)])
        result = extract_from_sections(HEADINGS_PAGES, provider)
        cats = {i.item_type for i in result.items}
        assert ExtractionCategory.SUBMISSION_REQUIREMENT in cats
        assert ExtractionCategory.REQUIREMENT in cats
        assert ExtractionCategory.DELIVERABLE in cats
        assert ExtractionCategory.EVALUATION_CRITERION in cats

    def test_modality_assigned(self):
        provider = _FakeProvider(responses=[
            SectionExtraction(items=[
                _item("The system must support SAML.", modality=RequirementModality.MANDATORY),
                _item("The system may support mobile.", modality=RequirementModality.OPTIONAL),
            ])
        ])
        sections = identify_sections(HEADINGS_PAGES)
        outcome = extract_section(sections[0], provider)
        mods = {i.modality for i in outcome.items}
        assert RequirementModality.MANDATORY in mods
        assert RequirementModality.OPTIONAL in mods

    def test_multi_sentence_requirement_intact(self):
        provider = _FakeProvider(responses=[
            SectionExtraction(items=[
                _item("The system must support SAML 2.0 single sign-on and encrypt all data in transit.",
                      modality=RequirementModality.MANDATORY),
            ])
        ])
        sections = identify_sections(HEADINGS_PAGES)
        outcome = extract_section(sections[0], provider)
        assert len(outcome.items) == 1
        assert "SAML 2.0" in outcome.items[0].text
        assert "encrypt all data in transit" in outcome.items[0].text

    def test_source_section_attached_when_missing(self):
        provider = _FakeProvider(responses=[
            SectionExtraction(items=[
                _item("The system must support SAML.", source_section=None, source_page=None),
            ])
        ])
        sections = identify_sections(MULTI_PAGE_PAGES)
        tech = next(s for s in sections if s.title == "Technical Requirements")
        outcome = extract_section(tech, provider)
        # Source section is attached, but a missing page on a multi-page
        # section is never defaulted to the section's first page.
        assert outcome.items[0].source_section == "Technical Requirements"
        assert outcome.items[0].source_page is None
        assert any("no unique element match" in w for w in outcome.warnings)

    # ---------------------------------------------------------------------------
    # Buyer-history exclusion rule regression tests
    # ---------------------------------------------------------------------------

    def test_buyer_history_rejected(self):
        """Pure buyer history statement should not be extracted."""
        pages = fx.make_pages([
            "1. Background\n"
            "The department has used legacy software for over a decade.\n"
        ])
        provider = _FakeProvider(responses=[SectionExtraction(items=[])])
        result = extract_from_sections(pages, provider)
        assert len(result.items) == 0

    def test_existing_system_rejected(self):
        """Pure existing system statement should not be extracted."""
        pages = fx.make_pages([
            "1. Background\n"
            "The organization currently uses a legacy document management system.\n"
        ])
        provider = _FakeProvider(responses=[SectionExtraction(items=[])])
        result = extract_from_sections(pages, provider)
        assert len(result.items) == 0

    def test_agency_background_rejected(self):
        """Pure agency background statement should not be extracted."""
        pages = fx.make_pages([
            "1. Background\n"
            "The agency operates offices throughout the state.\n"
        ])
        provider = _FakeProvider(responses=[SectionExtraction(items=[])])
        result = extract_from_sections(pages, provider)
        assert len(result.items) == 0

    def test_compound_passage_preserves_obligation(self):
        """Compound passage with buyer history + vendor obligation extracts only obligation."""
        pages = fx.make_pages([
            "1. Background and Requirements\n"
            "The department has used legacy software for over a decade; "
            "the vendor shall migrate all historical records into the new system.\n"
        ])
        # Mock LLM returns ONLY the vendor obligation (buyer history excluded per prompt)
        provider = _FakeProvider(responses=[
            SectionExtraction(items=[
                _item(
                    "The vendor shall migrate all historical records into the new system.",
                    item_type=ExtractionCategory.REQUIREMENT,
                    modality=RequirementModality.MANDATORY,
                    source_section="Background and Requirements",
                    source_page=1,
                ),
            ])
        ])
        result = extract_from_sections(pages, provider)
        # Exactly one actionable item returned
        assert len(result.items) == 1
        obligation = result.items[0]
        # Extracted text contains the migration obligation
        assert "migrate" in obligation.text.lower()
        assert "historical records" in obligation.text.lower()
        # Extracted text does NOT contain buyer-history wording
        assert "department has used legacy software" not in obligation.text.lower()
        assert "used legacy software" not in obligation.text.lower()
        # Correct item type and modality
        assert obligation.item_type is ExtractionCategory.REQUIREMENT
        assert obligation.modality is RequirementModality.MANDATORY
        # Source attribution preserved
        assert obligation.source_section == "Background and Requirements"
        assert obligation.source_page == 1

    def test_present_tense_requirement_preserved(self):
        """Present-tense vendor obligation should not be rejected solely for present tense."""
        pages = fx.make_pages([
            "1. Requirements\n"
            "The system provides role-based access control and maintains an audit log.\n"
        ])
        provider = _FakeProvider(responses=[
            SectionExtraction(items=[
                _item(
                    "The system provides role-based access control and maintains an audit log.",
                    item_type=ExtractionCategory.REQUIREMENT,
                    modality=RequirementModality.MANDATORY,
                ),
            ])
        ])
        result = extract_from_sections(pages, provider)
        # The present-tense obligation should be extracted (evaluated under existing policy)
        assert len(result.items) == 1
        assert result.items[0].item_type is ExtractionCategory.REQUIREMENT
        assert result.items[0].modality is RequirementModality.MANDATORY
        assert "role-based access control" in result.items[0].text
        assert "audit log" in result.items[0].text


# ---------------------------------------------------------------------------
# Validation and consolidation
# ---------------------------------------------------------------------------

class TestValidationAndConsolidation:
    def test_exact_duplicate_removed(self):
        outcome = _outcome(items=[
            _item("The contractor shall provide a portal."),
            _item("The contractor shall provide a portal."),
        ])
        result = consolidate([outcome], page_count=1)
        assert len(result.items) == 1
        assert any("exact duplicate" in w for w in result.warnings)

    def test_duplicate_across_sections_removed(self):
        o1 = _outcome(title="S1", path="S1", pages=(1,), items=[_item("The contractor shall provide a portal.", source_section="S1")])
        o2 = _outcome(title="S2", path="S2", pages=(2,), items=[_item("The contractor shall provide a portal.", source_section="S2")])
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 1
        assert result.items[0].source_section == "S1"

    def test_empty_item_rejected(self):
        outcome = _outcome(items=[_item(""), _item("The contractor shall provide a portal.")])
        result = consolidate([outcome], page_count=1)
        assert len(result.items) == 1
        assert any("empty text" in w for w in result.warnings)

    def test_invalid_category_rejected(self):
        item = _item("The contractor shall provide a portal.")
        object.__setattr__(item, "category", "bogus")
        outcome = _outcome(items=[item])
        result = consolidate([outcome], page_count=1)
        assert result.items == []
        assert any("invalid category" in w for w in result.warnings)

    def test_invalid_item_type_rejected(self):
        item = _item("The contractor shall provide a portal.")
        object.__setattr__(item, "item_type", "bogus")
        outcome = _outcome(items=[item])
        result = consolidate([outcome], page_count=1)
        assert result.items == []
        assert any("invalid item_type" in w for w in result.warnings)

    def test_out_of_range_page_reference_cleared(self):
        item = _item("The contractor shall provide a portal.", source_page=99)
        outcome = _outcome(items=[item])
        result = consolidate([outcome], page_count=3)
        assert len(result.items) == 1
        assert result.items[0].source_page is None

    def test_whitespace_normalized(self):
        item = _item("  The   contractor   shall   provide   a   portal.  ")
        outcome = _outcome(items=[item])
        result = consolidate([outcome], page_count=1)
        assert len(result.items) == 1
        assert result.items[0].text == "The contractor shall provide a portal."

    def test_source_references_preserved(self):
        item = _item("The contractor shall provide a portal.", source_section="S1", source_page=2)
        outcome = _outcome(title="S1", path="S1", pages=(2,), items=[item])
        result = consolidate([outcome], page_count=3)
        assert result.items[0].source_section == "S1"
        assert result.items[0].source_page == 2

    def test_near_duplicate_items_retained_with_warning(self):
        o1 = _outcome(items=[_item("The contractor shall provide a portal.")])
        o2 = _outcome(items=[_item("The contractor shall provide a portal  .")])
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 2
        assert any("near-duplicate" in w for w in result.warnings)

    def test_distinct_obligations_not_merged(self):
        o1 = _outcome(items=[_item("The contractor shall provide a portal.", item_type=ExtractionCategory.REQUIREMENT)])
        o2 = _outcome(items=[_item("The contractor shall provide a user guide.", item_type=ExtractionCategory.REQUIREMENT)])
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 2

    def test_valid_items_pass_through(self):
        outcome = _outcome(items=[
            _item("The system must support SAML.", item_type=ExtractionCategory.REQUIREMENT),
            _item("Submit by Friday.", item_type=ExtractionCategory.SUBMISSION_REQUIREMENT),
        ])
        result = consolidate([outcome], page_count=1)
        assert len(result.items) == 2


# ---------------------------------------------------------------------------
# Subject-area category tests
# ---------------------------------------------------------------------------

class TestSubjectAreaCategory:
    def test_each_subject_category_accepted(self):
        categories = [
            RequirementCategory.FUNCTIONAL,
            RequirementCategory.TECHNICAL,
            RequirementCategory.SECURITY,
            RequirementCategory.COMPLIANCE,
            RequirementCategory.INTEGRATION,
            RequirementCategory.IMPLEMENTATION,
            RequirementCategory.SUPPORT_MAINTENANCE,
            RequirementCategory.VENDOR_QUALIFICATIONS,
            RequirementCategory.SUBMISSION,
            RequirementCategory.OTHER,
            RequirementCategory.UNCERTAIN,
        ]
        for cat in categories:
            item = _item("The contractor shall provide a portal.", category=cat)
            outcome = _outcome(items=[item])
            result = consolidate([outcome], page_count=1)
            assert len(result.items) == 1
            assert result.items[0].category is cat

    def test_missing_subject_category_defaults_none(self):
        item = _item("The contractor shall provide a portal.")
        outcome = _outcome(items=[item])
        result = consolidate([outcome], page_count=1)
        assert len(result.items) == 1
        assert result.items[0].category is None

    def test_invalid_subject_category_rejected(self):
        item = _item("The contractor shall provide a portal.")
        object.__setattr__(item, "category", "not_a_real_category")
        outcome = _outcome(items=[item])
        result = consolidate([outcome], page_count=1)
        assert result.items == []
        assert any("invalid category" in w for w in result.warnings)

    def test_item_type_and_category_are_independent(self):
        """Same item type can have different subject areas."""
        items = [
            _item("The system shall encrypt data at rest.",
                  item_type=ExtractionCategory.REQUIREMENT,
                  category=RequirementCategory.SECURITY),
            _item("The system shall support horizontal scaling.",
                  item_type=ExtractionCategory.REQUIREMENT,
                  category=RequirementCategory.TECHNICAL),
        ]
        outcome = _outcome(items=items)
        result = consolidate([outcome], page_count=1)
        assert len(result.items) == 2
        cats = {i.category for i in result.items}
        assert RequirementCategory.SECURITY in cats
        assert RequirementCategory.TECHNICAL in cats

    def test_same_subject_area_different_item_types(self):
        """Same subject area can have different item types."""
        items = [
            _item("The system shall support SAML 2.0.",
                  item_type=ExtractionCategory.REQUIREMENT,
                  category=RequirementCategory.SECURITY),
            _item("The vendor shall provide a security guide.",
                  item_type=ExtractionCategory.DELIVERABLE,
                  category=RequirementCategory.SECURITY),
        ]
        outcome = _outcome(items=items)
        result = consolidate([outcome], page_count=1)
        assert len(result.items) == 2
        types = {i.item_type for i in result.items}
        assert ExtractionCategory.REQUIREMENT in types
        assert ExtractionCategory.DELIVERABLE in types

    def test_duplicate_consolidation_preserves_both_dimensions(self):
        """Exact dup keeps first item's item_type and category."""
        items = [
            _item("The contractor shall provide a portal.",
                  item_type=ExtractionCategory.REQUIREMENT,
                  category=RequirementCategory.TECHNICAL),
            _item("The contractor shall provide a portal.",
                  item_type=ExtractionCategory.DELIVERABLE,
                  category=RequirementCategory.IMPLEMENTATION),
        ]
        o1 = _outcome(items=[items[0]])
        o2 = _outcome(items=[items[1]])
        result = consolidate([o1, o2], page_count=1)
        assert len(result.items) == 1
        kept = result.items[0]
        assert kept.item_type is ExtractionCategory.REQUIREMENT
        assert kept.category is RequirementCategory.TECHNICAL
        assert len(kept.source_references) == 0  # no refs set on either


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------

class TestFailureHandling:
    def test_llm_section_failure_marked_failed(self):
        provider = _FakeProvider(raises=RuntimeError("provider down"))
        sections = identify_sections(HEADINGS_PAGES)
        outcome = extract_section(sections[0], provider)
        assert outcome.status == "failed"
        assert "provider down" in outcome.error
        assert outcome.items == []

    def test_incomplete_extraction_reported(self):
        provider = _FakeProvider(raises=RuntimeError("boom"))
        sections = identify_sections(HEADINGS_PAGES)
        outcomes = extract_sections(sections, provider)
        result = consolidate(outcomes, page_count=1)
        assert result.failed_sections == 3
        assert result.completed_sections == 0
        assert result.incomplete is True
        assert result.items == []

    def test_one_section_fails_others_still_processed(self):
        class _Mixed:
            def __init__(self):
                self.calls = 0

            def generate_structured(self, system_prompt, user_text, response_model):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("section 1 down")
                if "Section: Functional Requirements" in user_text:
                    return SectionExtraction(items=[_item("The system shall provide a reporting dashboard.")])
                return SectionExtraction(items=[_item("The vendor shall encrypt data at rest and in transit.")])

            def chat_with_tools(self, messages, tools):
                raise NotImplementedError

        sections = identify_sections(HEADINGS_PAGES)
        outcomes = extract_sections(sections, _Mixed())
        result = consolidate(outcomes, page_count=1)
        assert result.failed_sections == 1
        assert result.completed_sections == 2
        assert result.incomplete is True
        assert len(result.items) == 2
        assert any("section 1 down" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

class TestPipeline:
    def test_full_pipeline_large_doc_multiple_units(self):
        pages = fx.make_pages([
            "1. Scope\nThe contractor shall provide a portal.\n",
            "2. Deliverables\nThe vendor shall provide a user guide.\n",
            "3. Evaluation\nScored on cost and experience.\n",
        ])
        provider = _FakeProvider(responses=[
            SectionExtraction(items=[_item("The contractor shall provide a portal.", item_type=ExtractionCategory.REQUIREMENT)]),
            SectionExtraction(items=[_item("The vendor shall provide a user guide.", item_type=ExtractionCategory.DELIVERABLE)]),
            SectionExtraction(items=[_item("Scored on cost and experience.", item_type=ExtractionCategory.EVALUATION_CRITERION)]),
        ])
        result = extract_from_sections(pages, provider)
        assert result.total_sections == 3
        assert result.completed_sections == 3
        assert result.failed_sections == 0
        assert result.incomplete is False
        assert len(result.items) == 3
        assert provider.calls


# ---------------------------------------------------------------------------
# Section splitting
# ---------------------------------------------------------------------------

class TestSectionSplitting:
    def test_large_section_becomes_multiple_units(self):
        items = "\n".join(
            f"- Requirement number {i} shall do something important here."
            for i in range(400)
        )
        text = "1. Big Section\n" + items
        pages = [
            {
                "page_number": 1,
                "text": text,
                "character_start": 0,
                "character_end": len(text),
            }
        ]
        sections = identify_sections(pages, max_chars=7000)
        assert len(sections) > 1, "oversized section should split into units"
        # Every unit inherits the parent title and path.
        for s in sections:
            assert s.title == "Big Section"
            assert s.path == "Big Section"
        # Reading order preserved: units concatenate to the original text.
        combined = "\n".join(s.text for s in sections)
        assert "Requirement number 0" in combined
        assert "Requirement number 399" in combined

    def test_no_element_is_split(self):
        items = "\n".join(
            f"This is requirement number {i} with significant detail and description text."
            for i in range(300)
        )
        text = "1. Big Section\n" + items
        pages = [
            {
                "page_number": 1,
                "text": text,
                "character_start": 0,
                "character_end": len(text),
            }
        ]
        sections = identify_sections(pages, max_chars=7000)
        assert len(sections) > 1, "oversized section should split into units"
        # No element is split: every element's full text appears in its unit.
        for s in sections:
            assert s.element_count == len(s.elements)
            for el in s.elements:
                assert el.text in s.text

    def test_heading_and_path_preserved_across_units(self):
        items = "\n".join(
            f"This is functional requirement number {i} with significant detail text."
            for i in range(300)
        )
        text = "2. Functional Requirements\n" + items
        pages = [
            {
                "page_number": 1,
                "text": text,
                "character_start": 0,
                "character_end": len(text),
            }
        ]
        sections = identify_sections(pages, max_chars=7000)
        assert len(sections) > 1, "oversized section should split into units"
        for s in sections:
            assert s.title == "Functional Requirements"
            assert s.path == "Functional Requirements"
            assert s.level == 1

    def test_units_preserve_page_numbers(self):
        page1 = "1. Big Section\n" + "- page one item.\n" * 60
        page2 = "- page two item.\n" * 60
        pages = [
            {"page_number": 1, "text": page1, "character_start": 0, "character_end": len(page1)},
            {"page_number": 2, "text": page2, "character_start": len(page1) + 2, "character_end": len(page1) + 2 + len(page2)},
        ]
        sections = identify_sections(pages, max_chars=7000)
        big = [s for s in sections if s.title == "Big Section"]
        assert big, "Big Section should produce at least one unit"
        # Page-2 items carried into Big Section (carry-forward across pages).
        assert any(2 in s.page_numbers for s in big)

    def test_oversized_individual_element_becomes_own_unit(self):
        long_para = "x" * 8000  # single paragraph element exceeding the limit
        text = "1. Big Section\n" + long_para
        pages = [
            {
                "page_number": 1,
                "text": text,
                "character_start": 0,
                "character_end": len(text),
            }
        ]
        sections = identify_sections(pages, max_chars=7000)
        oversized = [s for s in sections if len(s.text) > 7000]
        assert oversized, "oversized element should become its own unit"
        assert long_para in oversized[0].text  # not truncated or discarded


# ---------------------------------------------------------------------------
# Safe deduplication
# ---------------------------------------------------------------------------

class TestSafeDedup:
    def test_exact_duplicate_merges_source_references(self):
        o1 = _outcome(
            title="S1",
            path="S1",
            pages=(1,),
            items=[_item("The contractor shall provide a portal.", source_section="S1", source_page=1,
                         source_references=["S1 (page 1)"])],
        )
        o2 = _outcome(
            title="S2",
            path="S2",
            pages=(2,),
            items=[_item("The contractor shall provide a portal.", source_section="S2", source_page=2,
                         source_references=["S2 (page 2)"])],
        )
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 1
        assert result.items[0].source_section == "S1"
        assert SourceRef(page_number=1, section_title="S1", element_text="S1 (page 1)") in result.items[0].source_references
        assert SourceRef(page_number=2, section_title="S2", element_text="S2 (page 2)") in result.items[0].source_references
        assert any("exact duplicate" in w for w in result.warnings)

    def test_near_duplicate_items_retained_with_warning(self):
        o1 = _outcome(items=[_item("The contractor shall provide a portal within 30 days.")])
        o2 = _outcome(items=[_item("The contractor shall provide a portal within 90 days.")])
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 2
        assert any("near-duplicate" in w for w in result.warnings)

    def test_different_deadlines_not_discarded(self):
        o1 = _outcome(items=[_item("The proposal must be submitted by January 1.")])
        o2 = _outcome(items=[_item("The proposal must be submitted by February 1.")])
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 2

    def test_different_quantities_not_discarded(self):
        o1 = _outcome(items=[_item("The system shall support 100 users.")])
        o2 = _outcome(items=[_item("The system shall support 1,000 users.")])
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 2

    def test_different_response_times_not_discarded(self):
        o1 = _outcome(items=[_item("The system shall respond within 2 seconds.")])
        o2 = _outcome(items=[_item("The system shall respond within 5 seconds.")])
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 2

    def test_different_certifications_not_discarded(self):
        o1 = _outcome(items=[_item("The system shall be ISO 27001 certified.")])
        o2 = _outcome(items=[_item("The system shall be SOC 2 certified.")])
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 2


# ---------------------------------------------------------------------------
# Source-page attribution
# ---------------------------------------------------------------------------

class TestPageAttribution:
    def _three_page_section(self):
        pages = [
            {
                "page_number": 1,
                "text": "1. Section\n- alpha requirement.\n",
                "character_start": 0,
                "character_end": 27,
            },
            {
                "page_number": 2,
                "text": "- beta requirement.\n",
                "character_start": 29,
                "character_end": 47,
            },
            {
                "page_number": 3,
                "text": "- gamma requirement on page three.\n",
                "character_start": 49,
                "character_end": 88,
            },
        ]
        return identify_sections(pages)

    def test_item_from_page_3_attributed_to_page_3(self):
        sections = self._three_page_section()
        sec = sections[0]
        assert sec.page_numbers == [1, 2, 3]
        gamma = sec.elements[3]
        assert gamma.page_number == 3
        provider = _FakeProvider(
            responses=[SectionExtraction(items=[_item(gamma.text, source_section=None, source_page=None)])]
        )
        outcome = extract_section(sec, provider)
        assert outcome.items[0].source_page == 3

    def test_missing_page_unique_match_gets_correct_page(self):
        sections = self._three_page_section()
        sec = sections[0]
        beta = sec.elements[2]
        assert beta.page_number == 2
        provider = _FakeProvider(
            responses=[SectionExtraction(items=[_item(beta.text, source_section=None, source_page=None)])]
        )
        outcome = extract_section(sec, provider)
        assert outcome.items[0].source_page == 2

    def test_ambiguous_or_missing_match_produces_none_and_warning(self):
        sections = self._three_page_section()
        sec = sections[0]
        # Text that matches no element.
        provider = _FakeProvider(
            responses=[
                SectionExtraction(items=[_item("something that appears nowhere", source_section=None, source_page=None)])
            ]
        )
        outcome = extract_section(sec, provider)
        assert outcome.items[0].source_page is None
        assert any("no unique element match" in w for w in outcome.warnings)

    def test_invalid_llm_page_reference_handled_safely(self):
        sections = self._three_page_section()
        sec = sections[0]
        provider = _FakeProvider(
            responses=[
                SectionExtraction(items=[_item("alpha requirement.", source_section=None, source_page=99)])
            ]
        )
        outcome = extract_section(sec, provider)
        assert outcome.items[0].source_page is None
        assert any("not in section" in w for w in outcome.warnings)

    def test_valid_llm_page_preserved(self):
        sections = self._three_page_section()
        sec = sections[0]
        provider = _FakeProvider(
            responses=[
                SectionExtraction(items=[_item("alpha requirement.", source_section=None, source_page=1)])
            ]
        )
        outcome = extract_section(sec, provider)
        assert outcome.items[0].source_page == 1


# ---------------------------------------------------------------------------
# Full pipeline with splitting + attribution
# ---------------------------------------------------------------------------

class TestPipelineWithSplitting:
    def test_large_doc_each_unit_independently_extracted(self):
        items = "\n".join(f"- requirement {i} shall be met.\n" for i in range(400))
        text = "1. Big Section\n" + items
        pages = [
            {
                "page_number": 1,
                "text": text,
                "character_start": 0,
                "character_end": len(text),
            }
        ]
        call_texts = []

        class _TrackingProvider:
            def generate_structured(self, system_prompt, user_text, response_model):
                call_texts.append(user_text)
                return SectionExtraction(
                    items=[_item("requirement 0 shall be met.", source_section="Big Section", source_page=1)]
                )

            def chat_with_tools(self, messages, tools):
                raise NotImplementedError

        result = extract_from_sections(pages, _TrackingProvider(), max_chars=7000)
        # Multiple units → multiple independent LLM calls.
        assert len(call_texts) == len(result.sections)
        assert result.completed_sections == len(result.sections)
        assert result.incomplete is False


# ---------------------------------------------------------------------------
# Persistence contract tests
# ---------------------------------------------------------------------------

class TestPersistenceContract:
    def test_extracted_item_character_offsets(self):
        item = ExtractedItem(
            text="The system shall support SAML.",
            item_type=ExtractionCategory.REQUIREMENT,
            modality=RequirementModality.MANDATORY,
            confidence=0.9,
            source_section="Technical Requirements",
            source_page=3,
            character_start=1234,
            character_end=1345,
        )
        assert item.character_start == 1234
        assert item.character_end == 1345

    def test_extracted_item_defaults_character_offsets_none(self):
        item = ExtractedItem(
            text="The system shall support SAML.",
            item_type=ExtractionCategory.REQUIREMENT,
            modality=RequirementModality.MANDATORY,
            confidence=0.9,
        )
        assert item.character_start is None
        assert item.character_end is None

    def test_source_ref_model(self):
        from app.requirements.schema import SourceRef as SchemaSourceRef
        ref = SchemaSourceRef(
            page_number=3,
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            character_start=1234,
            character_end=1345,
            element_text="The system shall support SAML.",
        )
        assert ref.page_number == 3
        assert ref.section_title == "Technical Requirements"
        assert ref.section_path == "Technical Requirements"
        assert ref.character_start == 1234
        assert ref.character_end == 1345
        assert ref.element_text == "The system shall support SAML."

    def test_source_ref_defaults_all_none(self):
        from app.requirements.schema import SourceRef as SchemaSourceRef
        ref = SchemaSourceRef()
        assert ref.page_number is None
        assert ref.section_title is None
        assert ref.section_path is None
        assert ref.character_start is None
        assert ref.character_end is None
        assert ref.element_text is None

    def test_requirement_record_item_type_and_source_references(self):
        from app.requirements.schema import (
            RequirementCategory,
            RequirementModality,
            RequirementRecord,
        )
        from app.requirements.schema import SourceRef as SchemaSourceRef
        record = RequirementRecord(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            page_number=3,
            character_start=1234,
            character_end=1345,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            item_type="requirement",
            cross_references=[],
            source_references=[
                SchemaSourceRef(
                    page_number=3,
                    section_title="Technical Requirements",
                    section_path="Technical Requirements",
                    character_start=1234,
                    character_end=1345,
                    element_text="The system shall support SAML.",
                )
            ],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        assert record.item_type == "requirement"
        assert len(record.source_references) == 1
        assert record.source_references[0].page_number == 3
        assert record.source_references[0].section_title == "Technical Requirements"

    def test_requirement_record_defaults_item_type_none(self):
        from app.requirements.schema import (
            RequirementCategory,
            RequirementModality,
            RequirementRecord,
        )
        record = RequirementRecord(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            page_number=3,
            character_start=1234,
            character_end=1345,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        assert record.item_type is None
        assert record.source_references == []

    def test_req_to_record_maps_item_type_and_source_references(self):
        from app.models.requirement import Requirement
        from app.requirements.classification import (
            RequirementCategory,
            RequirementModality,
        )
        from app.requirements.repository import _req_to_record

        req = Requirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            page_number=3,
            character_start=1234,
            character_end=1345,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            item_type="requirement",
            cross_references=[],
            source_references=[
                {
                    "page_number": 3,
                    "section_title": "Technical Requirements",
                    "section_path": "Technical Requirements",
                    "character_start": 1234,
                    "character_end": 1345,
                    "element_text": "The system shall support SAML.",
                }
            ],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        record = _req_to_record(req)
        assert record.item_type == "requirement"
        assert len(record.source_references) == 1
        assert record.source_references[0].page_number == 3
        assert record.source_references[0].section_title == "Technical Requirements"

    def test_req_to_record_defaults_item_type_none(self):
        from app.models.requirement import Requirement
        from app.requirements.classification import (
            RequirementCategory,
            RequirementModality,
        )
        from app.requirements.repository import _req_to_record

        req = Requirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            page_number=3,
            character_start=1234,
            character_end=1345,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        record = _req_to_record(req)
        assert record.item_type is None
        assert record.source_references == []


# ---------------------------------------------------------------------------
# Stage 2: shared SourceRef and ExtractedRequirement persistence contract
# ---------------------------------------------------------------------------

class TestSharedSourceRef:
    def test_section_extraction_and_schema_use_same_source_ref(self):
        from app.requirements.schema import SourceRef as SchemaSourceRef
        assert SourceRef is SchemaSourceRef

    def test_source_ref_field_defaults(self):
        ref = SourceRef()
        assert ref.page_number is None
        assert ref.section_title is None
        assert ref.section_path is None
        assert ref.character_start is None
        assert ref.character_end is None
        assert ref.element_text is None

    def test_source_ref_required_fields(self):
        ref = SourceRef(page_number=3, section_title="Scope of Work")
        assert ref.page_number == 3
        assert ref.section_title == "Scope of Work"
        assert ref.section_path is None
        assert ref.character_start is None
        assert ref.character_end is None
        assert ref.element_text is None


class TestExtractedRequirementNewFields:
    def test_new_fields_have_safe_defaults(self):
        req = ExtractedRequirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Scope of Work",
            section_path="Scope of Work",
            page_number=1,
            character_start=0,
            character_end=25,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        assert req.item_type is None
        assert req.source_references == []

    def test_existing_construction_without_new_fields_works(self):
        req = ExtractedRequirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Scope of Work",
            section_path="Scope of Work",
            page_number=1,
            character_start=0,
            character_end=25,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        assert req.item_type is None
        assert req.source_references == []

    def test_supplied_values_are_preserved(self):
        refs = [
            SourceRef(page_number=3, section_title="Technical Requirements"),
            SourceRef(page_number=5, section_title="Deliverables"),
        ]
        req = ExtractedRequirement(
            requirement_key="REQ-002",
            doc_id="doc-1",
            text="The vendor shall provide a user guide.",
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            page_number=3,
            character_start=100,
            character_end=120,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.85,
            uncertainty_notes=[],
            extraction_method="llm",
            item_type="deliverable",
            source_references=refs,
        )
        assert req.item_type == "deliverable"
        assert len(req.source_references) == 2
        assert req.source_references[0].page_number == 3
        assert req.source_references[1].page_number == 5


class TestSerialization:
    def test_source_ref_model_dump_is_json_compatible(self):
        ref = SourceRef(
            page_number=3,
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            character_start=100,
            character_end=120,
            element_text="The system shall support SAML.",
        )
        dumped = ref.model_dump()
        assert dumped == {
            "page_number": 3,
            "section_title": "Technical Requirements",
            "section_path": "Technical Requirements",
            "character_start": 100,
            "character_end": 120,
            "element_text": "The system shall support SAML.",
        }
        # Standard JSON serializer must handle it.
        serialized = json.dumps(dumped)
        assert isinstance(serialized, str)
        parsed = json.loads(serialized)
        assert parsed["page_number"] == 3
        assert parsed["section_title"] == "Technical Requirements"

    def test_source_ref_with_none_fields_is_json_compatible(self):
        ref = SourceRef()
        dumped = ref.model_dump()
        serialized = json.dumps(dumped)
        assert isinstance(serialized, str)
        parsed = json.loads(serialized)
        assert all(v is None for v in parsed.values())

    def test_req_to_record_reconstructs_source_references(self):
        from app.models.requirement import Requirement
        from app.requirements.repository import _req_to_record

        req = Requirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            page_number=3,
            character_start=100,
            character_end=120,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            item_type="requirement",
            cross_references=[],
            source_references=[
                {
                    "page_number": 3,
                    "section_title": "Technical Requirements",
                    "section_path": "Technical Requirements",
                    "character_start": 100,
                    "character_end": 120,
                    "element_text": "The system shall support SAML.",
                }
            ],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        record = _req_to_record(req)
        assert record.item_type == "requirement"
        assert len(record.source_references) == 1
        assert isinstance(record.source_references[0], SourceRef)
        assert record.source_references[0].page_number == 3
        assert record.source_references[0].section_title == "Technical Requirements"

    def test_req_to_record_handles_empty_source_references(self):
        from app.models.requirement import Requirement
        from app.requirements.repository import _req_to_record

        req = Requirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            page_number=3,
            character_start=100,
            character_end=120,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            source_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        record = _req_to_record(req)
        assert record.source_references == []


class TestInMemoryRepositoryNewFields:
    def test_in_memory_save_preserves_item_type_and_source_references(self):
        repo = InMemoryRequirementRepository()

        # Create ExtractedRequirement with new fields
        refs = [
            SourceRef(page_number=3, section_title="Technical Requirements"),
        ]
        req = ExtractedRequirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            page_number=3,
            character_start=100,
            character_end=120,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
            item_type="deliverable",
            source_references=refs,
        )
        asyncio.run(repo.create_run("doc-1", run_id="run-1"))
        asyncio.run(repo.save_requirements("run-1", "doc-1", [req]))

        records = asyncio.run(repo.list_requirements("doc-1"))
        assert len(records) == 1
        assert records[0].item_type == "deliverable"
        assert len(records[0].source_references) == 1
        assert records[0].source_references[0].page_number == 3
        assert records[0].source_references[0].section_title == "Technical Requirements"

    def test_in_memory_save_without_new_fields_still_works(self):
        repo = InMemoryRequirementRepository()

        req = ExtractedRequirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Technical Requirements",
            section_path="Technical Requirements",
            page_number=3,
            character_start=100,
            character_end=120,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        asyncio.run(repo.create_run("doc-1", run_id="run-1"))
        asyncio.run(repo.save_requirements("run-1", "doc-1", [req]))

        records = asyncio.run(repo.list_requirements("doc-1"))
        assert len(records) == 1
        assert records[0].item_type is None
        assert records[0].source_references == []


class TestDeduplication:
    def test_identical_source_references_are_deduplicated(self):
        o1 = _outcome(items=[_item("The contractor shall provide a portal.",
                                    source_section="S1", source_page=1,
                                    source_references=[
                                        SourceRef(page_number=1, section_title="S1", element_text="portal")
                                    ])])
        o2 = _outcome(items=[_item("The contractor shall provide a portal.",
                                    source_section="S2", source_page=2,
                                    source_references=[
                                        SourceRef(page_number=2, section_title="S2", element_text="portal")
                                    ])])
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 1
        # Source references from both duplicates should be merged.
        ref_texts = [(r.page_number, r.section_title) for r in result.items[0].source_references]
        assert (1, "S1") in ref_texts
        assert (2, "S2") in ref_texts

    def test_distinct_source_references_are_preserved(self):
        o1 = _outcome(items=[_item("The contractor shall provide a portal.",
                                    source_section="S1", source_page=1,
                                    source_references=[
                                        SourceRef(page_number=1, section_title="S1")
                                    ])])
        o2 = _outcome(items=[_item("The vendor shall provide a user guide.",
                                    source_section="S2", source_page=2,
                                    source_references=[
                                        SourceRef(page_number=2, section_title="S2")
                                    ])])
        result = consolidate([o1, o2], page_count=2)
        assert len(result.items) == 2
        refs_0 = [(r.page_number, r.section_title) for r in result.items[0].source_references]
        refs_1 = [(r.page_number, r.section_title) for r in result.items[1].source_references]
        assert (1, "S1") in refs_0
        assert (2, "S2") in refs_1


# ---------------------------------------------------------------------------
# Nullable page number tests
# ---------------------------------------------------------------------------

class TestNullablePageNumber:
    def test_extracted_requirement_page_number_none(self):
        req = ExtractedRequirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title=None,
            section_path=None,
            page_number=None,
            character_start=None,
            character_end=None,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        assert req.page_number is None
        assert req.character_start is None
        assert req.character_end is None

    def test_extracted_requirement_page_number_default_none(self):
        req = ExtractedRequirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title=None,
            section_path=None,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        assert req.page_number is None
        assert req.character_start is None
        assert req.character_end is None

    def test_extracted_requirement_page_number_int_still_works(self):
        req = ExtractedRequirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Scope of Work",
            section_path="Scope of Work",
            page_number=3,
            character_start=100,
            character_end=120,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        assert req.page_number == 3
        assert req.character_start == 100
        assert req.character_end == 120

    def test_requirement_record_page_number_none(self):
        record = RequirementRecord(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title=None,
            section_path=None,
            page_number=None,
            character_start=None,
            character_end=None,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            item_type=None,
            cross_references=[],
            source_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        assert record.page_number is None
        assert record.character_start is None
        assert record.character_end is None

    def test_requirement_record_page_number_int_still_works(self):
        record = RequirementRecord(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Scope of Work",
            section_path="Scope of Work",
            page_number=3,
            character_start=100,
            character_end=120,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            item_type="requirement",
            cross_references=[],
            source_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        assert record.page_number == 3
        assert record.character_start == 100
        assert record.character_end == 120

    def test_in_memory_repo_save_read_null_page_number(self):
        repo = InMemoryRequirementRepository()
        req = ExtractedRequirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title=None,
            section_path=None,
            page_number=None,
            character_start=None,
            character_end=None,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        asyncio.run(repo.create_run("doc-1", run_id="run-1"))
        asyncio.run(repo.save_requirements("run-1", "doc-1", [req]))

        records = asyncio.run(repo.list_requirements("doc-1"))
        assert len(records) == 1
        assert records[0].page_number is None
        assert records[0].character_start is None
        assert records[0].character_end is None

    def test_in_memory_repo_save_read_int_page_number_unchanged(self):
        repo = InMemoryRequirementRepository()
        req = ExtractedRequirement(
            requirement_key="REQ-001",
            doc_id="doc-1",
            text="The system shall support SAML.",
            section_title="Scope of Work",
            section_path="Scope of Work",
            page_number=3,
            character_start=100,
            character_end=120,
            modality=RequirementModality.MANDATORY,
            category=RequirementCategory.TECHNICAL,
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        asyncio.run(repo.create_run("doc-1", run_id="run-1"))
        asyncio.run(repo.save_requirements("run-1", "doc-1", [req]))

        records = asyncio.run(repo.list_requirements("doc-1"))
        assert len(records) == 1
        assert records[0].page_number == 3
        assert records[0].character_start == 100
        assert records[0].character_end == 120


class TestRequirementModelNullable:
    def test_page_number_column_nullable(self):
        from app.models.requirement import Requirement
        col = Requirement.__table__.c.page_number
        assert col.nullable is True

    def test_character_start_column_nullable(self):
        from app.models.requirement import Requirement
        col = Requirement.__table__.c.character_start
        assert col.nullable is True

    def test_character_end_column_nullable(self):
        from app.models.requirement import Requirement
        col = Requirement.__table__.c.character_end
        assert col.nullable is True


class TestMigration020:
    def test_migration_revision_chain(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "migration_020",
            "alembic/versions/020_make_requirement_page_nullable.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.revision == "020"
        assert mod.down_revision == "019"

    def test_migration_has_upgrade_and_downgrade(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "migration_020",
            "alembic/versions/020_make_requirement_page_nullable.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert callable(mod.upgrade)
        assert callable(mod.downgrade)

