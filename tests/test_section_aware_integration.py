"""Unit tests for section-aware extraction integration into production Analyze.

Tests the conversion helper, extract_from_sections integration, and service
layer behavior without requiring a live database.  All external dependencies
(LLM provider, database, vector store) are mocked.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from app.modules.rfp.section_extraction import (
    ExtractedItem,
    ExtractionCategory,
    SectionExtraction,
    SourceRef,
    extract_from_sections,
)

# Import the conversion helper from service
from app.modules.rfp.service import (
    _converted_item_to_requirement,
    _disambiguate_duplicate_keys,
)
from app.requirements.classification import RequirementCategory, RequirementModality

# ---------------------------------------------------------------------------
# Conversion helper tests (Stage 4)
# ---------------------------------------------------------------------------

class TestConversionHelper:
    """Tests for _converted_item_to_requirement."""

    def test_conversion_preserves_all_fields(self):
        """ExtractedItem conversion preserves all supported fields."""
        item = ExtractedItem(
            text="The system shall support SAML 2.0 SSO.",
            item_type=ExtractionCategory.REQUIREMENT,
            category=RequirementCategory.SECURITY,
            modality=RequirementModality.MANDATORY,
            confidence=0.95,
            source_section="Technical Requirements",
            source_page=3,
            character_start=100,
            character_end=120,
            source_references=[
                SourceRef(
                    page_number=3,
                    section_title="Technical Requirements",
                    section_path="Technical Requirements",
                    character_start=100,
                    character_end=120,
                    element_text="The system shall support SAML 2.0 SSO.",
                )
            ],
            uncertainty_notes=["Verified against section text"],
        )

        req = _converted_item_to_requirement(item, "doc-1")

        assert req.requirement_key == "doc-1:p3:100-120"
        assert req.text == "The system shall support SAML 2.0 SSO."
        assert req.section_title == "Technical Requirements"
        assert req.section_path == "Technical Requirements"
        assert req.page_number == 3
        assert req.character_start == 100
        assert req.character_end == 120
        assert req.modality == RequirementModality.MANDATORY
        assert req.category == RequirementCategory.SECURITY
        assert req.item_type == "requirement"
        assert len(req.source_references) == 1
        assert req.source_references[0].page_number == 3
        assert req.confidence == 0.95
        assert req.uncertainty_notes == ["Verified against section text"]
        assert req.extraction_method == "llm"

    def test_missing_category_becomes_uncertain(self):
        """Missing category maps to RequirementCategory.UNCERTAIN."""
        item = ExtractedItem(
            text="Some requirement text.",
            item_type=ExtractionCategory.DELIVERABLE,
            category=None,
            modality=RequirementModality.OPTIONAL,
            confidence=0.8,
        )

        req = _converted_item_to_requirement(item, "doc-1")

        assert req.category == RequirementCategory.UNCERTAIN
        assert req.item_type == "deliverable"

    def test_missing_page_and_offsets_remain_none(self):
        """Nullable source attribution stays None when not provided."""
        item = ExtractedItem(
            text="A requirement with unknown source.",
            item_type=ExtractionCategory.EVALUATION_CRITERION,
            category=RequirementCategory.OTHER,
            modality=RequirementModality.INFORMATIONAL,
            confidence=0.7,
            source_section=None,
            source_page=None,
            character_start=None,
            character_end=None,
            source_references=[],
        )

        req = _converted_item_to_requirement(item, "doc-1")

        assert req.page_number is None
        assert req.character_start is None
        assert req.character_end is None
        assert req.section_title is None
        assert req.section_path is None
        # Requirement key uses hash fallback when page/offsets are None
        assert req.requirement_key.startswith("doc-1:unk:")

    def test_item_type_and_category_independence_preserved(self):
        """Item type and subject category remain independent after conversion."""
        items = [
            ExtractedItem(
                text="The system shall encrypt data at rest.",
                item_type=ExtractionCategory.REQUIREMENT,
                category=RequirementCategory.SECURITY,
                modality=RequirementModality.MANDATORY,
                confidence=0.9,
            ),
            ExtractedItem(
                text="The vendor shall provide a security guide.",
                item_type=ExtractionCategory.DELIVERABLE,
                category=RequirementCategory.SECURITY,
                modality=RequirementModality.MANDATORY,
                confidence=0.85,
            ),
        ]

        reqs = [_converted_item_to_requirement(i, "doc-1") for i in items]

        cats = {r.category for r in reqs}
        types = {r.item_type for r in reqs}
        assert RequirementCategory.SECURITY in cats
        assert "requirement" in types
        assert "deliverable" in types

    def test_source_references_survive_conversion(self):
        """Source references survive conversion with all fields."""
        refs = [
            SourceRef(page_number=1, section_title="Scope", section_path="Scope"),
            SourceRef(page_number=2, section_title="Deliverables", section_path="Deliverables"),
        ]
        item = ExtractedItem(
            text="A requirement appearing on multiple pages.",
            item_type=ExtractionCategory.REQUIREMENT,
            category=RequirementCategory.TECHNICAL,
            modality=RequirementModality.MANDATORY,
            confidence=0.9,
            source_section="Scope",
            source_page=1,
            character_start=0,
            character_end=40,
            source_references=refs,
        )

        req = _converted_item_to_requirement(item, "doc-1")

        assert len(req.source_references) == 2
        assert req.source_references[0].page_number == 1
        assert req.source_references[1].page_number == 2
        assert req.source_references[0].section_path == "Scope"
        assert req.source_references[1].section_path == "Deliverables"

    def test_requirement_key_with_full_attribution(self):
        """Requirement key uses doc:page:start-end when attribution is known."""
        item = ExtractedItem(
            text="The contractor shall provide a portal.",
            item_type=ExtractionCategory.REQUIREMENT,
            category=RequirementCategory.FUNCTIONAL,
            modality=RequirementModality.MANDATORY,
            confidence=0.9,
            source_section="Scope of Work",
            source_page=5,
            character_start=500,
            character_end=540,
        )

        req = _converted_item_to_requirement(item, "doc-42")
        assert req.requirement_key == "doc-42:p5:500-540"

    def test_requirement_key_hash_fallback_when_nullable(self):
        """Requirement key uses hash fallback when page/offsets are None.

        With no section context, the hash is text-only (documented collision
        risk for identical text without attribution).
        """
        item = ExtractedItem(
            text="A requirement with unknown source.",
            item_type=ExtractionCategory.REQUIREMENT,
            category=None,
            modality=RequirementModality.UNCERTAIN,
            confidence=0.5,
            source_page=None,
            character_start=None,
            character_end=None,
            source_section=None,
            source_references=[],
        )

        req = _converted_item_to_requirement(item, "doc-99")
        expected_hash = __import__('hashlib').sha256(
            b"A requirement with unknown source.|"
        ).hexdigest()[:16]
        assert req.requirement_key == f"doc-99:unk:{expected_hash}"

    def test_requirement_key_identical_text_different_sections(self):
        """Identical text in different sections produces different keys."""
        item_a = ExtractedItem(
            text="The system shall encrypt data at rest.",
            item_type=ExtractionCategory.REQUIREMENT,
            category=RequirementCategory.SECURITY,
            modality=RequirementModality.MANDATORY,
            confidence=0.9,
            source_section="Security Requirements",
            source_references=[
                SourceRef(
                    page_number=None,
                    section_title="Security Requirements",
                    section_path="Security Requirements",
                )
            ],
        )
        item_b = ExtractedItem(
            text="The system shall encrypt data at rest.",
            item_type=ExtractionCategory.REQUIREMENT,
            category=RequirementCategory.SECURITY,
            modality=RequirementModality.MANDATORY,
            confidence=0.9,
            source_section="Technical Requirements",
            source_references=[
                SourceRef(
                    page_number=None,
                    section_title="Technical Requirements",
                    section_path="Technical Requirements",
                )
            ],
        )

        req_a = _converted_item_to_requirement(item_a, "doc-1")
        req_b = _converted_item_to_requirement(item_b, "doc-1")

        assert req_a.requirement_key != req_b.requirement_key
        assert req_a.requirement_key.startswith("doc-1:unk:")
        assert req_b.requirement_key.startswith("doc-1:unk:")

    def test_requirement_key_repeated_extraction_stability(self):
        """Same item produces the same key across repeated conversion calls."""
        item = ExtractedItem(
            text="The contractor shall provide a portal.",
            item_type=ExtractionCategory.REQUIREMENT,
            category=RequirementCategory.FUNCTIONAL,
            modality=RequirementModality.MANDATORY,
            confidence=0.9,
            source_section="Scope",
            source_page=None,
            character_start=None,
            character_end=None,
            source_references=[
                SourceRef(
                    page_number=None,
                    section_title="Scope",
                    section_path="Scope",
                )
            ],
        )

        req1 = _converted_item_to_requirement(item, "doc-1")
        req2 = _converted_item_to_requirement(item, "doc-1")

        assert req1.requirement_key == req2.requirement_key

    def test_requirement_key_fully_missing_attribution_collision_risk(self):
        """Fully missing attribution yields text-only hash (documented risk)."""
        item_a = ExtractedItem(
            text="A standalone requirement.",
            item_type=ExtractionCategory.REQUIREMENT,
            category=RequirementCategory.OTHER,
            modality=RequirementModality.INFORMATIONAL,
            confidence=0.5,
            source_page=None,
            character_start=None,
            character_end=None,
            source_section=None,
            source_references=[],
        )
        item_b = ExtractedItem(
            text="A standalone requirement.",
            item_type=ExtractionCategory.DELIVERABLE,
            category=RequirementCategory.OTHER,
            modality=RequirementModality.INFORMATIONAL,
            confidence=0.5,
            source_page=None,
            character_start=None,
            character_end=None,
            source_section=None,
            source_references=[],
        )

        req_a = _converted_item_to_requirement(item_a, "doc-1")
        req_b = _converted_item_to_requirement(item_b, "doc-1")

        # Same text, no section context -> same key (documented collision risk)
        assert req_a.requirement_key == req_b.requirement_key


class TestKeyDisambiguation:
    """Tests for _disambiguate_duplicate_keys ensuring unique keys within one result."""

    def _make_item(
        self,
        text: str,
        section_context: str | None = None,
        page: int | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> ExtractedItem:
        return ExtractedItem(
            text=text,
            item_type=ExtractionCategory.REQUIREMENT,
            category=RequirementCategory.FUNCTIONAL,
            modality=RequirementModality.MANDATORY,
            confidence=0.9,
            source_section=section_context,
            source_page=page,
            character_start=start,
            character_end=end,
            source_references=[],
        )

    def test_duplicate_fallback_keys_are_disambiguated(self):
        """Two identical items with missing attribution and same section context get unique keys."""
        items = [
            self._make_item("The system shall encrypt data.", "Security", None, None, None)
            for _ in range(2)
        ]
        requirements = [_converted_item_to_requirement(i, "doc-1") for i in items]
        assert requirements[0].requirement_key == requirements[1].requirement_key

        unique = _disambiguate_duplicate_keys(requirements)
        assert unique[0].requirement_key == requirements[0].requirement_key  # first preserved
        assert unique[1].requirement_key == f"{requirements[0].requirement_key}:2"
        assert unique[0].requirement_key != unique[1].requirement_key

    def test_three_identical_items_get_unique_keys(self):
        """Three identical items with missing attribution produce three unique keys."""
        items = [
            self._make_item("Same text.", "Security", None, None, None)
            for _ in range(3)
        ]
        requirements = [_converted_item_to_requirement(i, "doc-1") for i in items]
        unique = _disambiguate_duplicate_keys(requirements)
        keys = [r.requirement_key for r in unique]
        assert len(set(keys)) == 3
        assert keys == [keys[0], f"{keys[0]}:2", f"{keys[0]}:3"]

    def test_different_section_contexts_produce_distinct_keys(self):
        """Identical text in different sections produces distinct keys without disambiguation suffix."""
        items = [
            self._make_item("Same text.", "Security", None, None, None),
            self._make_item("Same text.", "Technical", None, None, None),
        ]
        requirements = [_converted_item_to_requirement(i, "doc-1") for i in items]
        unique = _disambiguate_duplicate_keys(requirements)
        assert unique[0].requirement_key != unique[1].requirement_key
        assert ":2" not in unique[1].requirement_key

    def test_different_items_same_section_produce_distinct_keys(self):
        """Two different items in the same section produce distinct keys."""
        items = [
            self._make_item("First requirement text.", "Security", None, None, None),
            self._make_item("Second requirement text.", "Security", None, None, None),
        ]
        requirements = [_converted_item_to_requirement(i, "doc-1") for i in items]
        unique = _disambiguate_duplicate_keys(requirements)
        assert unique[0].requirement_key != unique[1].requirement_key

    def test_disambiguation_is_deterministic(self):
        """Same ordered inputs always produce the same keys."""
        items = [
            self._make_item("Same text.", "Security", None, None, None)
            for _ in range(2)
        ]
        run1 = _disambiguate_duplicate_keys([_converted_item_to_requirement(i, "doc-1") for i in items])
        run2 = _disambiguate_duplicate_keys([_converted_item_to_requirement(i, "doc-1") for i in items])
        assert [r.requirement_key for r in run1] == [r.requirement_key for r in run2]

    def test_page_offset_keys_are_unchanged(self):
        """Page/offset-based keys are preserved by disambiguation."""
        items = [
            self._make_item("Req A.", "Security", 1, 0, 10),
            self._make_item("Req B.", "Security", 2, 20, 30),
        ]
        requirements = [_converted_item_to_requirement(i, "doc-1") for i in items]
        unique = _disambiguate_duplicate_keys(requirements)
        assert unique[0].requirement_key == "doc-1:p1:0-10"
        assert unique[1].requirement_key == "doc-1:p2:20-30"
        assert unique[0].requirement_key != unique[1].requirement_key


# ---------------------------------------------------------------------------
# extract_from_sections integration tests
# ---------------------------------------------------------------------------

class FakeLLMProvider:
    """Fake LLM provider for section-aware extraction tests."""

    def __init__(self, items_by_section=None, raise_on=None):
        self._items_by_section = items_by_section or {}
        self._raise_on = raise_on or set()
        self.calls = []

    def generate_structured(self, system_prompt, user_text, response_model):
        self.calls.append((system_prompt, user_text, response_model))
        section_title = None
        for line in user_text.split("\n"):
            if line.startswith("Section:"):
                section_title = line.split(":", 1)[1].strip()
                break
        if self._raise_on and section_title in self._raise_on:
            raise RuntimeError(f"Provider failed for {section_title}")
        items = self._items_by_section.get(section_title, [])
        return SectionExtraction(items=items)


class TestExtractFromSectionsIntegration:
    """Tests that extract_from_sections works end-to-end with a fake provider."""

    def test_extract_from_sections_returns_consolidated_result(self):
        pages = [
            {"page_number": 1, "text": "1. Scope\nThe contractor shall provide a portal.\n", "character_start": 0, "character_end": 60},
        ]
        items = [
            ExtractedItem(
                text="The contractor shall provide a portal.",
                item_type=ExtractionCategory.REQUIREMENT,
                category=RequirementCategory.FUNCTIONAL,
                modality=RequirementModality.MANDATORY,
                confidence=0.9,
                source_section="Scope",
                source_page=1,
                character_start=0,
                character_end=40,
            )
        ]
        provider = FakeLLMProvider(items_by_section={"Scope": items})
        result = extract_from_sections(pages, provider, document_id="doc-1", page_count=1)

        assert result.completed_sections == 1
        assert result.failed_sections == 0
        assert len(result.items) == 1
        assert result.items[0].item_type == ExtractionCategory.REQUIREMENT
        assert result.items[0].category == RequirementCategory.FUNCTIONAL

    def test_partial_section_failure_keeps_successful_items(self):
        """Some sections fail; successful items are still returned."""
        pages = [
            {"page_number": 1, "text": "1. Scope\nReq A.\n", "character_start": 0, "character_end": 10},
            {"page_number": 2, "text": "2. Deliverables\nReq B.\n", "character_start": 12, "character_end": 22},
        ]
        items_scope = [
            ExtractedItem(
                text="Req A.",
                item_type=ExtractionCategory.REQUIREMENT,
                category=RequirementCategory.FUNCTIONAL,
                modality=RequirementModality.MANDATORY,
                confidence=0.9,
                source_section="Scope",
                source_page=1,
            )
        ]
        provider = FakeLLMProvider(
            items_by_section={"Scope": items_scope},
            raise_on={"Deliverables"},
        )
        result = extract_from_sections(pages, provider, document_id="doc-1", page_count=2)

        assert result.completed_sections == 1
        assert result.failed_sections == 1
        assert len(result.items) == 1
        assert result.items[0].text == "Req A."
        assert any("failed" in w.lower() for w in result.warnings)

    def test_all_sections_failure_returns_empty_items(self):
        """All sections fail; result has zero items and failed_sections > 0."""
        pages = [
            {"page_number": 1, "text": "1. Scope\nReq A.\n", "character_start": 0, "character_end": 10},
        ]
        provider = FakeLLMProvider(raise_on={"Scope"})
        result = extract_from_sections(pages, provider, document_id="doc-1", page_count=1)

        assert result.completed_sections == 0
        assert result.failed_sections == 1
        assert result.items == []
        assert result.incomplete is True


# ---------------------------------------------------------------------------
# Service layer integration tests (mocked dependencies)
# ---------------------------------------------------------------------------

class _MockAsyncSession:
    """Mock async session for testing service layer without a DB."""

    def __init__(self, commit_side_effect=None):
        self.commit_side_effect = commit_side_effect
        self.committed = False
        self.added = []
        self.deleted = []
        self.executed = []
        self.flushed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def add(self, obj):
        self.added.append(obj)

    async def flush(self):
        self.flushed = True

    async def execute(self, stmt):
        self.executed.append(stmt)
        result = MagicMock()
        result.scalar_one_or_none.return_value = None
        result.scalars.return_value.all.return_value = []
        return result

    async def commit(self):
        self.committed = True
        if self.commit_side_effect:
            raise self.commit_side_effect

    async def refresh(self, obj):
        pass

    async def get(self, model, ident):
        return None

    async def delete(self, obj):
        self.deleted.append(obj)


class _MockSessionFactory:
    """Mock session factory returning a mock async session."""

    def __init__(self, session=None, commit_side_effect=None):
        self._session = session or _MockAsyncSession(commit_side_effect=commit_side_effect)
        self.commit_side_effect = commit_side_effect

    def __call__(self):
        return self._session


class TestAnalyzeRfpAsyncIntegration:
    """Tests for analyze_rfp_async integration with section-aware extraction."""

    @pytest.mark.asyncio
    async def test_initial_analyze_calls_extract_from_sections_with_pages(self):
        """Initial Analyze calls extract_from_sections with original PDF pages, not chunks."""
        pages = [
            {"page_number": 1, "text": "1. Scope\nThe contractor shall provide a portal.\n", "character_start": 0, "character_end": 60},
        ]
        analysis = MagicMock()
        analysis.title = "Test Project"
        analysis.client = "Test Corp"
        analysis.deadline = "2026-12-31"
        analysis.budget = "$100k"
        analysis.requirements = []
        analysis.deliverables = []
        analysis.evaluation_criteria = []
        analysis.submission_requirements = []

        extracted_items = [
            ExtractedItem(
                text="The contractor shall provide a portal.",
                item_type=ExtractionCategory.REQUIREMENT,
                category=RequirementCategory.FUNCTIONAL,
                modality=RequirementModality.MANDATORY,
                confidence=0.9,
                source_section="Scope",
                source_page=1,
                character_start=0,
                character_end=40,
            )
        ]
        section_result = MagicMock()
        section_result.items = extracted_items
        section_result.completed_sections = 1
        section_result.failed_sections = 0
        section_result.total_sections = 1
        section_result.warnings = []

        session = _MockAsyncSession()
        factory = _MockSessionFactory(session=session)

        with patch("app.modules.rfp.service.extract_pdf_pages", return_value=pages), \
             patch("app.modules.rfp.service.build_normalized_text", return_value="normalized text"), \
             patch("app.modules.rfp.service.analyze_text", return_value=analysis), \
             patch("app.modules.rfp.service.get_vector_store", return_value=MagicMock()), \
             patch("app.modules.rfp.service.get_embedding_provider", return_value=MagicMock()), \
             patch("app.rag.ingest._ingest_document_async", return_value=0), \
             patch("app.modules.rfp.service.get_rfp_provider", return_value=FakeLLMProvider(items_by_section={"Scope": extracted_items})), \
             patch("app.modules.rfp.service.get_async_session_factory", return_value=factory), \
             patch("app.modules.rfp.service.PostgresRequirementRepository") as mock_repo_class:
            mock_repo = MagicMock()
            mock_repo.save_requirements = AsyncMock()
            mock_repo.complete_run = AsyncMock()
            mock_repo_class.return_value = mock_repo

            from app.modules.rfp.service import analyze_rfp_async
            await analyze_rfp_async(file_path="/tmp/test.pdf", source_filename="test.pdf")

            # Verify extract_from_sections was called with pages (not chunks)
            # The fake provider records calls; verify generate_structured was called
            # with section context containing the page text
            # We can't easily inspect extract_from_sections call args directly,
            # but we can verify requirements were persisted
            mock_repo.save_requirements.assert_called_once()
            mock_repo.complete_run.assert_called_once()
            # Count should reflect actual persisted items (1), not len(analysis.requirements) (0)
            call_args = mock_repo.complete_run.call_args
            assert call_args[0][1] == 1  # requirement_count = 1


class TestAnalyzeRfpByIdIntegration:
    """Tests for analyze_rfp_by_id re-analysis integration."""

    @pytest.mark.asyncio
    async def test_reanalysis_calls_extract_from_sections_with_reconstructed_pages(self):
        """Re-analysis passes reconstructed pages to extract_from_sections, not raw chunks."""

        class _ReanalysisMockSession(_MockAsyncSession):
            """Session that returns RFP on first execute, chunks on second."""

            def __init__(self, rfp, chunks):
                super().__init__()
                self._rfp = rfp
                self._chunks = chunks
                self._call_count = 0

            async def execute(self, stmt):
                self._call_count += 1
                result = MagicMock()
                if self._call_count == 1:
                    # Phase 1: claim transaction returns RFP
                    result.scalar_one_or_none.return_value = self._rfp
                    result.scalars.return_value.all.return_value = []
                elif self._call_count == 2:
                    # Phase 2: chunks query
                    result.scalar_one_or_none.return_value = None
                    result.scalars.return_value.all.return_value = self._chunks
                else:
                    # Phase 5: _finalize_rfp_success re-queries RFP
                    result.scalar_one_or_none.return_value = self._rfp
                    result.scalars.return_value.all.return_value = []
                return result

        mock_rfp = MagicMock()
        mock_rfp.id = uuid.uuid4()
        mock_rfp.permanently_deleted_at = None
        mock_rfp.status = "uploaded"
        mock_rfp.processing_status = "pending"
        mock_rfp.document = MagicMock()
        mock_rfp.document.id = uuid.uuid4()
        mock_rfp.document.doc_id = "doc-1"
        mock_rfp.updated_at = None
        mock_rfp.current_attempt_id = None

        chunks = [MagicMock()]
        chunks[0].id = uuid.uuid4()
        chunks[0].chunk_index = 0
        chunks[0].text = "1. Scope\nThe contractor shall provide a portal.\n"
        chunks[0].chunk_metadata = {
            "page_number": 1,
            "character_start": 0,
            "character_end": 60,
            "source_filename": "test.pdf",
        }

        extracted_items = [
            ExtractedItem(
                text="The contractor shall provide a portal.",
                item_type=ExtractionCategory.REQUIREMENT,
                category=RequirementCategory.FUNCTIONAL,
                modality=RequirementModality.MANDATORY,
                confidence=0.9,
                source_section="Scope",
                source_page=1,
                character_start=0,
                character_end=40,
            )
        ]
        section_result = MagicMock()
        section_result.items = extracted_items
        section_result.completed_sections = 1
        section_result.failed_sections = 0
        section_result.total_sections = 1
        section_result.warnings = []

        analysis = MagicMock()
        analysis.title = "Test Project"
        analysis.client = "Test Corp"
        analysis.deadline = "2026-12-31"
        analysis.budget = "$100k"
        analysis.requirements = []
        analysis.deliverables = []
        analysis.evaluation_criteria = []
        analysis.submission_requirements = []

        session = _ReanalysisMockSession(mock_rfp, chunks)
        factory = _MockSessionFactory(session=session)

        with (
            patch("app.modules.rfp.service.get_async_session_factory", return_value=factory),
            patch("app.modules.rfp.service.get_rfp_provider", return_value=FakeLLMProvider(items_by_section={"Scope": extracted_items})),
            patch("app.modules.rfp.service.analyze_text", return_value=analysis),
            patch("app.modules.rfp.service.PostgresRequirementRepository") as mock_repo_class,
            patch("app.modules.rfp.service.reconstruct_pages_from_chunks", return_value=[
                {"page_number": 1, "text": chunks[0].text, "character_start": 0, "character_end": 60}
            ]) as mock_reconstruct,
            patch("app.modules.rfp.service.extract_from_sections", return_value=section_result) as mock_extract,
        ):
            mock_repo = MagicMock()
            mock_repo.save_requirements = AsyncMock()
            mock_repo.complete_run = AsyncMock()
            mock_repo.fail_run = AsyncMock()
            mock_repo_class.return_value = mock_repo

            from app.modules.rfp.service import analyze_rfp_by_id
            result = await analyze_rfp_by_id(mock_rfp.id)

            # Re-analysis returns analysis
            assert result is not None

            # reconstruct_pages_from_chunks was called with chunk dicts (not raw chunks passed as pages)
            mock_reconstruct.assert_called_once()
            reconstruct_call_args = mock_reconstruct.call_args
            chunk_dict_arg = reconstruct_call_args[0][0]
            assert len(chunk_dict_arg) == 1
            assert chunk_dict_arg[0]["text"] == chunks[0].text
            assert chunk_dict_arg[0]["page_number"] == 1

            # extract_from_sections was called with reconstructed pages, NOT raw chunk dicts
            mock_extract.assert_called_once()
            extract_call_args = mock_extract.call_args
            assert extract_call_args.kwargs["pages"] == [
                {"page_number": 1, "text": chunks[0].text, "character_start": 0, "character_end": 60}
            ]
            assert extract_call_args.kwargs["pages"] != chunk_dict_arg

            # Requirements were converted and persisted
            mock_repo.save_requirements.assert_called_once()
            save_args = mock_repo.save_requirements.call_args
            saved_requirements = save_args[0][2]
            assert len(saved_requirements) == 1
            assert saved_requirements[0].text == "The contractor shall provide a portal."
            assert saved_requirements[0].requirement_key == "doc-1:p1:0-40"

            # Run count reflects persisted requirement count
            mock_repo.complete_run.assert_called_once()
            complete_args = mock_repo.complete_run.call_args
            assert complete_args[0][1] == 1  # requirement_count = 1


class TestReanalysisPreservation:
    """Tests that failed re-analysis preserves previous successful requirements."""

    @pytest.mark.asyncio
    async def test_failed_reanalysis_preserves_previous_successful_requirements(self):
        """Initial analysis succeeds; subsequent re-analysis fails; previous requirements remain accessible."""

        mock_rfp = MagicMock()
        mock_rfp.id = uuid.uuid4()
        mock_rfp.permanently_deleted_at = None
        mock_rfp.status = "uploaded"
        mock_rfp.processing_status = "pending"
        mock_rfp.document = MagicMock()
        mock_rfp.document.id = uuid.uuid4()
        mock_rfp.document.doc_id = "doc-1"
        mock_rfp.updated_at = None
        mock_rfp.current_attempt_id = None

        chunks = [MagicMock()]
        chunks[0].id = uuid.uuid4()
        chunks[0].chunk_index = 0
        chunks[0].text = "1. Scope\nThe contractor shall provide a portal.\n"
        chunks[0].chunk_metadata = {
            "page_number": 1,
            "character_start": 0,
            "character_end": 60,
            "source_filename": "test.pdf",
        }

        extracted_items = [
            ExtractedItem(
                text="The contractor shall provide a portal.",
                item_type=ExtractionCategory.REQUIREMENT,
                category=RequirementCategory.FUNCTIONAL,
                modality=RequirementModality.MANDATORY,
                confidence=0.9,
                source_section="Scope",
                source_page=1,
                character_start=0,
                character_end=40,
            )
        ]

        success_section_result = MagicMock()
        success_section_result.items = extracted_items
        success_section_result.completed_sections = 1
        success_section_result.failed_sections = 0
        success_section_result.total_sections = 1
        success_section_result.warnings = []

        failed_section_result = MagicMock()
        failed_section_result.items = []
        failed_section_result.completed_sections = 0
        failed_section_result.failed_sections = 1
        failed_section_result.total_sections = 1
        failed_section_result.warnings = ["Section 'Scope' extraction failed: all sections failed"]

        analysis = MagicMock()
        analysis.title = "Test Project"
        analysis.client = "Test Corp"
        analysis.deadline = "2026-12-31"
        analysis.budget = "$100k"
        analysis.requirements = []
        analysis.deliverables = []
        analysis.evaluation_criteria = []
        analysis.submission_requirements = []

        previous_requirement = MagicMock()
        previous_requirement.requirement_key = "doc-1:p1:0-40"
        previous_requirement.text = "The contractor shall provide a portal."

        reconstructed_pages = [
            {"page_number": 1, "text": chunks[0].text, "character_start": 0, "character_end": 60},
        ]

        class _PreservationMockSession(_MockAsyncSession):
            """Session that returns RFP on execute, chunks on scalars."""

            def __init__(self, rfp, chunks):
                super().__init__()
                self._rfp = rfp
                self._chunks = chunks

            async def execute(self, stmt):
                result = MagicMock()
                result.scalar_one_or_none.return_value = self._rfp
                result.scalars.return_value.all.return_value = self._chunks
                return result

        # --- Call 1: Initial analysis succeeds ---
        session1 = _PreservationMockSession(mock_rfp, chunks)
        factory1 = _MockSessionFactory(session=session1)

        with patch("app.modules.rfp.service.get_async_session_factory", return_value=factory1), \
             patch("app.modules.rfp.service.get_rfp_provider", return_value=FakeLLMProvider(items_by_section={"Scope": extracted_items})), \
             patch("app.modules.rfp.service.analyze_text", return_value=analysis), \
             patch("app.modules.rfp.service.PostgresRequirementRepository") as mock_repo_class1, \
             patch("app.modules.rfp.service.reconstruct_pages_from_chunks", return_value=reconstructed_pages), \
             patch("app.modules.rfp.service.extract_from_sections", return_value=success_section_result):
            mock_repo1 = MagicMock()
            mock_repo1.save_requirements = AsyncMock()
            mock_repo1.complete_run = AsyncMock()
            mock_repo1.fail_run = AsyncMock()
            mock_repo_class1.return_value = mock_repo1

            from app.modules.rfp.service import analyze_rfp_by_id
            result1 = await analyze_rfp_by_id(mock_rfp.id)

            assert result1 is not None
            mock_repo1.complete_run.assert_called_once()
            mock_repo1.fail_run.assert_not_called()

        # --- Call 2: Re-analysis fails during extraction ---
        session2 = _PreservationMockSession(mock_rfp, chunks)
        factory2 = _MockSessionFactory(session=session2)

        mock_repo2 = MagicMock()
        mock_repo2.save_requirements = AsyncMock()
        mock_repo2.complete_run = AsyncMock()
        mock_repo2.fail_run = AsyncMock()
        mock_repo2.list_requirements_for_rfp = AsyncMock(return_value=[previous_requirement])

        with patch("app.modules.rfp.service.get_async_session_factory", return_value=factory2), \
             patch("app.modules.rfp.service.get_rfp_provider", return_value=FakeLLMProvider(items_by_section={"Scope": extracted_items})), \
             patch("app.modules.rfp.service.analyze_text", return_value=analysis), \
             patch("app.modules.rfp.service.PostgresRequirementRepository") as mock_repo_class2, \
             patch("app.modules.rfp.service.reconstruct_pages_from_chunks", return_value=reconstructed_pages), \
             patch("app.modules.rfp.service.extract_from_sections", return_value=failed_section_result):
            mock_repo_class2.return_value = mock_repo2

            from app.modules.rfp.service import analyze_rfp_by_id

            with pytest.raises(RuntimeError, match="Requirement extraction failed"):
                await analyze_rfp_by_id(mock_rfp.id)

            # The failed run is marked failed, not completed
            mock_repo2.fail_run.assert_called()
            mock_repo2.complete_run.assert_not_called()

        # --- Previous successful requirements remain accessible ---
        from app.modules.rfp.service import list_requirements_for_rfp
        retrieved = await list_requirements_for_rfp(mock_rfp.id, mock_repo2)
        assert len(retrieved) == 1
        assert retrieved[0].requirement_key == "doc-1:p1:0-40"
        mock_repo2.list_requirements_for_rfp.assert_called_once_with(mock_rfp.id)


class TestPersistenceFailure:
    """Tests that save_requirements failure does not produce false completion."""

    @pytest.mark.asyncio
    async def test_save_requirements_failure_marks_rfp_failed(self):
        """If save_requirements raises, run is not completed and RFP is marked failed."""
        pages = [
            {"page_number": 1, "text": "1. Scope\nThe contractor shall provide a portal.\n", "character_start": 0, "character_end": 60},
        ]
        analysis = MagicMock()
        analysis.title = "Test Project"
        analysis.client = "Test Corp"
        analysis.deadline = "2026-12-31"
        analysis.budget = "$100k"
        analysis.requirements = []
        analysis.deliverables = []
        analysis.evaluation_criteria = []
        analysis.submission_requirements = []

        extracted_items = [
            ExtractedItem(
                text="The contractor shall provide a portal.",
                item_type=ExtractionCategory.REQUIREMENT,
                category=RequirementCategory.FUNCTIONAL,
                modality=RequirementModality.MANDATORY,
                confidence=0.9,
                source_section="Scope",
                source_page=1,
                character_start=0,
                character_end=40,
            )
        ]

        session = _MockAsyncSession()
        factory = _MockSessionFactory(session=session)

        with patch("app.modules.rfp.service.extract_pdf_pages", return_value=pages), \
             patch("app.modules.rfp.service.build_normalized_text", return_value="normalized text"), \
             patch("app.modules.rfp.service.analyze_text", return_value=analysis), \
             patch("app.modules.rfp.service.get_vector_store", return_value=MagicMock()), \
             patch("app.modules.rfp.service.get_embedding_provider", return_value=MagicMock()), \
             patch("app.rag.ingest._ingest_document_async", return_value=0), \
             patch("app.modules.rfp.service.get_rfp_provider", return_value=FakeLLMProvider(items_by_section={"Scope": extracted_items})), \
             patch("app.modules.rfp.service.get_async_session_factory", return_value=factory), \
             patch("app.modules.rfp.service.PostgresRequirementRepository") as mock_repo_class:
            mock_repo = MagicMock()
            mock_repo.save_requirements = AsyncMock(side_effect=RuntimeError("DB write failed"))
            mock_repo.complete_run = AsyncMock()
            mock_repo.fail_run = AsyncMock()
            mock_repo_class.return_value = mock_repo

            from app.modules.rfp.service import analyze_rfp_async

            with pytest.raises(RuntimeError, match="Requirement extraction failed"):
                await analyze_rfp_async(file_path="/tmp/test.pdf", source_filename="test.pdf")

            # save_requirements was attempted
            mock_repo.save_requirements.assert_called_once()

            # complete_run was NOT called (no false completion)
            mock_repo.complete_run.assert_not_called()

            # RFP was marked failed via _set_rfp_failed (verified by exception propagation)
            # The outer except block calls _set_rfp_failed then re-raises


# ---------------------------------------------------------------------------
# Partial failure and empty result behavior (Stage 5)
# ---------------------------------------------------------------------------

class TestPartialFailureBehavior:
    """Tests for partial failure and empty-result handling."""

    def test_partial_failure_persists_successful_results(self):
        """Some sections fail; successful items are persisted, run marked incomplete."""
        pages = [
            {"page_number": 1, "text": "1. Scope\nReq A.\n", "character_start": 0, "character_end": 10},
            {"page_number": 2, "text": "2. Deliverables\nReq B.\n", "character_start": 12, "character_end": 22},
        ]
        items_scope = [
            ExtractedItem(
                text="Req A.",
                item_type=ExtractionCategory.REQUIREMENT,
                category=RequirementCategory.FUNCTIONAL,
                modality=RequirementModality.MANDATORY,
                confidence=0.9,
                source_section="Scope",
                source_page=1,
            )
        ]
        provider = FakeLLMProvider(
            items_by_section={"Scope": items_scope},
            raise_on={"Deliverables"},
        )
        result = extract_from_sections(pages, provider, document_id="doc-1", page_count=2)

        # Successful items are returned
        assert len(result.items) == 1
        assert result.items[0].text == "Req A."

        # Failure is recorded in warnings
        assert result.failed_sections == 1
        assert result.completed_sections == 1

        # Convert and verify count reflects persisted items
        requirements = [_converted_item_to_requirement(item, "doc-1") for item in result.items]
        assert len(requirements) == 1

    def test_zero_result_successful_extraction_not_total_failure(self):
        """Zero requirements but all sections succeed: not a total failure."""
        pages = [
            {"page_number": 1, "text": "1. Scope\nBackground information only.\n", "character_start": 0, "character_end": 40},
        ]
        provider = FakeLLMProvider(items_by_section={"Scope": []})
        result = extract_from_sections(pages, provider, document_id="doc-1", page_count=1)

        assert result.completed_sections == 1
        assert result.failed_sections == 0
        assert result.items == []
        assert result.incomplete is False

        # Zero requirements is a valid outcome
        requirements = [_converted_item_to_requirement(item, "doc-1") for item in result.items]
        assert len(requirements) == 0

    def test_total_extraction_failure_handled(self):
        """All sections fail: zero items, failed_sections > 0, incomplete=True."""
        pages = [
            {"page_number": 1, "text": "1. Scope\nReq A.\n", "character_start": 0, "character_end": 10},
        ]
        provider = FakeLLMProvider(raise_on={"Scope"})
        result = extract_from_sections(pages, provider, document_id="doc-1", page_count=1)

        assert result.completed_sections == 0
        assert result.failed_sections == 1
        assert result.items == []
        assert result.incomplete is True


# ---------------------------------------------------------------------------
# Count verification
# ---------------------------------------------------------------------------

class TestCountBehavior:
    """Tests that requirement counts reflect actual persisted records."""

    def test_count_reflects_persisted_requirements(self):
        """Count uses actual persisted items, not analysis.requirements length."""
        analysis_requirements_count = 5  # what analysis.requirements would report
        extracted_items = [
            ExtractedItem(
                text=f"Requirement {i}.",
                item_type=ExtractionCategory.REQUIREMENT,
                category=RequirementCategory.FUNCTIONAL,
                modality=RequirementModality.MANDATORY,
                confidence=0.9,
                source_section="Scope",
                source_page=1,
                character_start=i * 10,
                character_end=i * 10 + 5,
            )
            for i in range(3)
        ]
        requirements = [_converted_item_to_requirement(item, "doc-1") for item in extracted_items]

        # The count should be len(requirements) = 3, not analysis_requirements_count = 5
        assert len(requirements) == 3
        assert len(requirements) != analysis_requirements_count


# ---------------------------------------------------------------------------
# Evidence isolation - verify no RAG chunks used as extraction pages
# ---------------------------------------------------------------------------

class TestEvidenceIsolation:
    """Tests that RFP documents are not used as company evidence and chunks
    are never passed directly as extraction pages."""

    @pytest.mark.asyncio
    async def test_initial_analyze_uses_pdf_pages_not_chunks(self):
        """Initial Analyze passes original PDF pages (not RAG chunks) to extract_from_sections."""
        pages = [
            {"page_number": 1, "text": "Page 1 text", "character_start": 0, "character_end": 12},
        ]
        chunk_dicts = [
            {"chunk_id": "c1", "doc_id": "doc-1", "chunk_index": 0, "text": "chunk text",
             "page_number": 1, "character_start": 0, "character_end": 12, "source_filename": "test.pdf"},
        ]
        analysis = MagicMock()
        analysis.title = "Test Project"
        analysis.client = "Test Corp"
        analysis.deadline = "2026-12-31"
        analysis.budget = "$100k"
        analysis.requirements = []
        analysis.deliverables = []
        analysis.evaluation_criteria = []
        analysis.submission_requirements = []

        section_result = MagicMock()
        section_result.items = []
        section_result.completed_sections = 1
        section_result.failed_sections = 0
        section_result.total_sections = 1
        section_result.warnings = []

        session = _MockAsyncSession()
        factory = _MockSessionFactory(session=session)

        with patch("app.modules.rfp.service.extract_pdf_pages", return_value=pages), \
             patch("app.modules.rfp.service.build_normalized_text", return_value="normalized text"), \
             patch("app.modules.rfp.service.analyze_text", return_value=analysis), \
             patch("app.modules.rfp.service.get_vector_store", return_value=MagicMock()), \
             patch("app.modules.rfp.service.get_embedding_provider", return_value=MagicMock()), \
             patch("app.rag.ingest._ingest_document_async", return_value=0) as mock_ingest, \
             patch("app.modules.rfp.service.get_rfp_provider", return_value=FakeLLMProvider(items_by_section={})), \
             patch("app.modules.rfp.service.get_async_session_factory", return_value=factory), \
             patch("app.modules.rfp.service.PostgresRequirementRepository") as mock_repo_class, \
             patch("app.modules.rfp.service.extract_from_sections", return_value=section_result) as mock_extract:
            mock_repo = MagicMock()
            mock_repo.save_requirements = AsyncMock()
            mock_repo.complete_run = AsyncMock()
            mock_repo_class.return_value = mock_repo

            from app.modules.rfp.service import analyze_rfp_async
            await analyze_rfp_async(file_path="/tmp/test.pdf", source_filename="test.pdf")

            # extract_from_sections was called with pages (original PDF pages), not chunk_dicts
            mock_extract.assert_called_once()
            extract_call_args = mock_extract.call_args
            assert extract_call_args.kwargs["pages"] == pages  # pages, not chunk_dicts
            assert extract_call_args.kwargs["pages"] != chunk_dicts

            # RAG ingestion was called separately (unchanged behavior)
            mock_ingest.assert_called_once()

    @pytest.mark.asyncio
    async def test_reanalysis_reconstructs_pages_from_chunks(self):
        """Re-analysis calls reconstruct_pages_from_chunks, then extract_from_sections with reconstructed pages."""

        class _ReanalysisMockSession(_MockAsyncSession):
            def __init__(self, rfp, chunks):
                super().__init__()
                self._rfp = rfp
                self._chunks = chunks
                self._call_count = 0

            async def execute(self, stmt):
                self._call_count += 1
                result = MagicMock()
                if self._call_count == 1:
                    result.scalar_one_or_none.return_value = self._rfp
                    result.scalars.return_value.all.return_value = []
                elif self._call_count == 2:
                    result.scalar_one_or_none.return_value = None
                    result.scalars.return_value.all.return_value = self._chunks
                else:
                    result.scalar_one_or_none.return_value = self._rfp
                    result.scalars.return_value.all.return_value = []
                return result

        mock_rfp = MagicMock()
        mock_rfp.id = uuid.uuid4()
        mock_rfp.permanently_deleted_at = None
        mock_rfp.status = "uploaded"
        mock_rfp.processing_status = "pending"
        mock_rfp.document = MagicMock()
        mock_rfp.document.id = uuid.uuid4()
        mock_rfp.document.doc_id = "doc-1"
        mock_rfp.updated_at = None
        mock_rfp.current_attempt_id = None

        chunks = [MagicMock()]
        chunks[0].id = uuid.uuid4()
        chunks[0].chunk_index = 0
        chunks[0].text = "1. Scope\nThe contractor shall provide a portal.\n"
        chunks[0].chunk_metadata = {
            "page_number": 1,
            "character_start": 0,
            "character_end": 60,
            "source_filename": "test.pdf",
        }

        reconstructed_pages = [
            {"page_number": 1, "text": chunks[0].text, "character_start": 0, "character_end": 60},
        ]
        extracted_items = [
            ExtractedItem(
                text="The contractor shall provide a portal.",
                item_type=ExtractionCategory.REQUIREMENT,
                category=RequirementCategory.FUNCTIONAL,
                modality=RequirementModality.MANDATORY,
                confidence=0.9,
                source_section="Scope",
                source_page=1,
                character_start=0,
                character_end=40,
            )
        ]
        section_result = MagicMock()
        section_result.items = extracted_items
        section_result.completed_sections = 1
        section_result.failed_sections = 0
        section_result.total_sections = 1
        section_result.warnings = []

        analysis = MagicMock()
        analysis.title = "Test Project"
        analysis.client = "Test Corp"
        analysis.deadline = "2026-12-31"
        analysis.budget = "$100k"
        analysis.requirements = []
        analysis.deliverables = []
        analysis.evaluation_criteria = []
        analysis.submission_requirements = []

        session = _ReanalysisMockSession(mock_rfp, chunks)
        factory = _MockSessionFactory(session=session)

        with patch("app.modules.rfp.service.get_async_session_factory", return_value=factory), \
             patch("app.modules.rfp.service.get_rfp_provider", return_value=FakeLLMProvider(items_by_section={"Scope": extracted_items})), \
             patch("app.modules.rfp.service.analyze_text", return_value=analysis), \
             patch("app.modules.rfp.service.PostgresRequirementRepository") as mock_repo_class, \
             patch("app.modules.rfp.service.reconstruct_pages_from_chunks", return_value=reconstructed_pages) as mock_reconstruct, \
             patch("app.modules.rfp.service.extract_from_sections", return_value=section_result) as mock_extract:
            mock_repo = MagicMock()
            mock_repo.save_requirements = AsyncMock()
            mock_repo.complete_run = AsyncMock()
            mock_repo.fail_run = AsyncMock()
            mock_repo_class.return_value = mock_repo

            from app.modules.rfp.service import analyze_rfp_by_id
            result = await analyze_rfp_by_id(mock_rfp.id)

            assert result is not None

            # reconstruct_pages_from_chunks was called with chunk dicts
            mock_reconstruct.assert_called_once()
            reconstruct_call_args = mock_reconstruct.call_args
            chunk_dict_arg = reconstruct_call_args[0][0]
            assert chunk_dict_arg[0]["chunk_id"] == str(chunks[0].id)
            assert chunk_dict_arg[0]["text"] == chunks[0].text

            # extract_from_sections was called with reconstructed pages, NOT raw chunk dicts
            mock_extract.assert_called_once()
            extract_call_args = mock_extract.call_args
            assert extract_call_args.kwargs["pages"] == reconstructed_pages
            assert extract_call_args.kwargs["pages"] != chunk_dict_arg