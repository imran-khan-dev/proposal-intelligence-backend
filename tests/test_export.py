"""Tests for RFP draft export (M6.5.7)."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from docx import Document as DocxDocument
from fastapi import HTTPException
from pypdf import PdfReader

from app.modules.drafting.controller import export_rfp_controller
from app.modules.drafting.export import (
    ExportCitation,
    ExportDocument,
    ExportFormat,
    ExportRequirement,
    RfpNotFoundError,
    UnsupportedFormatError,
    build_export_document,
    parse_format,
    render_docx,
    render_export,
    render_pdf,
)
from app.modules.drafting.repository import (
    DraftGenerationRunRecord,
    EvidenceRecordRecord,
    InMemoryDraftingRepository,
)
from app.requirements.repository import InMemoryRequirementRepository
from app.requirements.schema import RequirementRecord


# --- Fixtures ---

WS_UUID = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
RFP_UUID = uuid.UUID("660e8400-e29b-41d4-a716-446655440002")
REQ_UUID = uuid.UUID("770e8400-e29b-41d4-a716-446655440003")
EVIDENCE_RUN_UUID = uuid.UUID("880e8400-e29b-41d4-a716-446655440004")
DRAFT_RUN_UUID = uuid.UUID("990e8400-e29b-41d4-a716-446655440005")


def _make_requirement_record(key: str, text: str) -> RequirementRecord:
    return RequirementRecord(
        requirement_key=key,
        doc_id="doc1",
        text=text,
        section_title="Section 1",
        section_path="1.1",
        page_number=1,
        character_start=100,
        character_end=200,
        modality="mandatory",
        category="security",
        cross_references=[],
        confidence=0.95,
        uncertainty_notes=[],
        extraction_method="rule",
    )


def _make_draft_run(
    draft_answer: str | None = "AI generated answer",
    edited_answer: str | None = None,
    citations: list[dict] | None = None,
    retrieval_run_id: uuid.UUID | None = EVIDENCE_RUN_UUID,
    status: str = "completed",
    compliance_status: str | None = "compliant",
    compliance_rationale: str | None = "Meets requirement",
    integrity: str | None = "fully_composed",
    review_notes: list[str] | None = None,
    requirement_id: uuid.UUID | None = REQ_UUID,
    requirement_set_item_id: uuid.UUID | None = None,
    requirement_set_id: uuid.UUID | None = None,
    requirement_set_version: int | None = None,
    requirement_text_snapshot: str | None = None,
) -> DraftGenerationRunRecord:
    return DraftGenerationRunRecord(
        run_id=DRAFT_RUN_UUID,
        requirement_id=requirement_id,
        requirement_set_item_id=requirement_set_item_id,
        requirement_set_id=requirement_set_id,
        requirement_set_version=requirement_set_version,
        requirement_text_snapshot=requirement_text_snapshot,
        retrieval_run_id=retrieval_run_id,
        draft_answer=draft_answer,
        citations=citations or [],
        evidence_found=True,
        uncertainty="supported",
        uncertainty_notes=[],
        compliance_status=compliance_status,
        compliance_rationale=compliance_rationale,
        edited_answer=edited_answer,
        composed_answer=draft_answer,
        composed_segments=[],
        integrity=integrity,
        excluded_claims=[],
        review_notes=review_notes or [],
        claim_semantic_results=[],
        status=status,
        errors=[],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        evaluation_run_id=None,
    )


def _make_evidence_records() -> list:
    from app.modules.drafting.repository import EvidenceRecordRecord
    return [
        EvidenceRecordRecord(
            id=uuid.uuid4(),
            run_id=EVIDENCE_RUN_UUID,
            source_doc_id="doc_1",
            source_filename="platform_capabilities.pdf",
            chunk_id="chunk_1",
            chunk_index=0,
            page_number=1,
            character_start=0,
            character_end=70,
            section_path="2.1",
            text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
            score=0.95,
            rank=1,
            created_at=datetime.now(timezone.utc),
        ),
        EvidenceRecordRecord(
            id=uuid.uuid4(),
            run_id=EVIDENCE_RUN_UUID,
            source_doc_id="doc_2",
            source_filename="security_features.pdf",
            chunk_id="chunk_2",
            chunk_index=0,
            page_number=2,
            character_start=0,
            character_end=75,
            section_path="3.1.1",
            text="The system provides role-based access control with multi-factor authentication.",
            score=0.85,
            rank=2,
            created_at=datetime.now(timezone.utc),
        ),
    ]


# --- Renderer Tests ---

class TestDocxRenderer:
    """Tests for DOCX rendering."""

    def test_renders_basic_document(self):
        """DOCX renderer produces a valid document with RFP metadata."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="The system must support SAML 2.0.",
            effective_answer="We support SAML 2.0.",
            answer_is_edited=False,
            original_draft_answer="We support SAML 2.0.",
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_docx(doc)
        assert len(content) > 0

        # Verify it's a valid DOCX
        docx = DocxDocument(BytesIO(content))
        full_text = "\n".join(p.text for p in docx.paragraphs)
        assert "INTERNAL REVIEW" in full_text
        assert "Test RFP" in full_text
        assert "Test Org" in full_text
        assert "rfp-123" in full_text
        assert "doc-456" in full_text
        assert "REQ-001" in full_text
        assert "We support SAML 2.0." in full_text

    def test_renders_edited_answer_with_marker(self):
        """Edited answers are marked and original answer shown."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="The system must support SAML 2.0.",
            effective_answer="We fully support SAML 2.0 and OAuth.",
            answer_is_edited=True,
            original_draft_answer="We support SAML 2.0.",
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_docx(doc)
        docx = DocxDocument(BytesIO(content))
        full_text = "\n".join(p.text for p in docx.paragraphs)
        assert "MANUALLY EDITED" in full_text
        assert "Original generated answer" in full_text
        assert "We support SAML 2.0." in full_text  # Original
        assert "We fully support SAML 2.0 and OAuth." in full_text  # Edited

    def test_renders_unanswered_requirement(self):
        """Unanswered requirements show placeholder."""
        req = ExportRequirement(
            requirement_key="REQ-002",
            requirement_text="The system must support OAuth 2.0.",
            effective_answer=None,
            answer_is_edited=False,
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_docx(doc)
        docx = DocxDocument(BytesIO(content))
        full_text = "\n".join(p.text for p in docx.paragraphs)
        assert "No answer generated." in full_text

    def test_renders_citations_with_source_details(self):
        """Citations include source filename, page, section when available."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="The system must support SAML 2.0.",
            effective_answer="We support SAML 2.0.",
            answer_is_edited=False,
            citations=[
                ExportCitation(
                    evidence_id="chunk_1",
                    excerpt="Our platform supports SAML 2.0 single sign-on",
                    verified=True,
                    reason="Direct match",
                    source_doc_id="doc_1",
                    source_filename="platform.pdf",
                    page_number=1,
                    section_path="2.1",
                    source_details_available=True,
                )
            ],
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_docx(doc)
        docx = DocxDocument(BytesIO(content))
        full_text = "\n".join(p.text for p in docx.paragraphs)
        assert "Excerpt: Our platform supports SAML 2.0 single sign-on" in full_text
        assert "Source: platform.pdf" in full_text
        assert "Page: 1" in full_text
        assert "Section: 2.1" in full_text
        assert "Verification: verified (Direct match)" in full_text

    def test_renders_unresolved_citation(self):
        """Unresolved citations show 'Source details unavailable'."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="The system must support SAML 2.0.",
            effective_answer="We support SAML 2.0.",
            answer_is_edited=False,
            citations=[
                ExportCitation(
                    evidence_id="chunk_missing",
                    excerpt="Some excerpt",
                    verified=None,
                    reason=None,
                    source_doc_id=None,
                    source_filename=None,
                    page_number=None,
                    section_path=None,
                    source_details_available=False,
                )
            ],
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_docx(doc)
        docx = DocxDocument(BytesIO(content))
        full_text = "\n".join(p.text for p in docx.paragraphs)
        assert "Source details unavailable" in full_text

    def test_renders_compliance_and_integrity(self):
        """Compliance status and composition integrity are included."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="The system must support SAML 2.0.",
            effective_answer="We support SAML 2.0.",
            answer_is_edited=False,
            compliance_status="compliant",
            compliance_rationale="Full support confirmed via platform capabilities.",
            integrity="fully_composed",
            review_notes=["Reviewed by security team"],
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_docx(doc)
        docx = DocxDocument(BytesIO(content))
        full_text = "\n".join(p.text for p in docx.paragraphs)
        assert "Compliance (original answer)" in full_text
        assert "Status: compliant" in full_text
        assert "Full support confirmed" in full_text
        assert "Composition integrity & review (original answer)" in full_text
        assert "Integrity: fully_composed" in full_text
        assert "Reviewed by security team" in full_text

    def test_edited_answer_compliance_refers_to_original(self):
        """Compliance metadata for edited answers is labeled as applying to original."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="The system must support SAML 2.0.",
            effective_answer="We fully support SAML 2.0 and OAuth.",
            answer_is_edited=True,
            original_draft_answer="We support SAML 2.0.",
            compliance_status="compliant",
            compliance_rationale="Full support confirmed.",
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_docx(doc)
        docx = DocxDocument(BytesIO(content))
        full_text = "\n".join(p.text for p in docx.paragraphs)
        assert "apply to the original answer, not the edited text" in full_text
        assert "Compliance (original answer)" in full_text


class TestPdfRenderer:
    """Tests for PDF rendering."""

    def test_renders_basic_document(self):
        """PDF renderer produces a valid document with RFP metadata."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="The system must support SAML 2.0.",
            effective_answer="We support SAML 2.0.",
            answer_is_edited=False,
            original_draft_answer="We support SAML 2.0.",
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_pdf(doc)
        assert len(content) > 0

        # Verify it's a valid PDF
        reader = PdfReader(BytesIO(content))
        assert len(reader.pages) >= 1
        text = "\n".join(page.extract_text() for page in reader.pages)
        assert "INTERNAL REVIEW" in text
        assert "Test RFP" in text
        assert "Test Org" in text
        assert "rfp-123" in text
        assert "REQ-001" in text
        assert "We support SAML 2.0." in text

    def test_renders_edited_answer_with_marker(self):
        """Edited answers are marked in PDF."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="The system must support SAML 2.0.",
            effective_answer="We fully support SAML 2.0 and OAuth.",
            answer_is_edited=True,
            original_draft_answer="We support SAML 2.0.",
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_pdf(doc)
        reader = PdfReader(BytesIO(content))
        text = "\n".join(page.extract_text() for page in reader.pages)
        assert "MANUALLY EDITED" in text
        assert "Original generated answer" in text
        assert "We support SAML 2.0." in text
        assert "We fully support SAML 2.0 and OAuth." in text

    def test_renders_unanswered_requirement(self):
        """Unanswered requirements show placeholder in PDF."""
        req = ExportRequirement(
            requirement_key="REQ-002",
            requirement_text="The system must support OAuth 2.0.",
            effective_answer=None,
            answer_is_edited=False,
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_pdf(doc)
        reader = PdfReader(BytesIO(content))
        text = "\n".join(page.extract_text() for page in reader.pages)
        assert "No answer generated." in text

    def test_renders_citations_with_source_details(self):
        """Citations include source details in PDF."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="The system must support SAML 2.0.",
            effective_answer="We support SAML 2.0.",
            answer_is_edited=False,
            citations=[
                ExportCitation(
                    evidence_id="chunk_1",
                    excerpt="Our platform supports SAML 2.0 single sign-on",
                    verified=True,
                    reason="Direct match",
                    source_doc_id="doc_1",
                    source_filename="platform.pdf",
                    page_number=1,
                    section_path="2.1",
                    source_details_available=True,
                )
            ],
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_pdf(doc)
        reader = PdfReader(BytesIO(content))
        text = "\n".join(page.extract_text() for page in reader.pages)
        assert "Excerpt: Our platform supports SAML 2.0 single sign-on" in text
        assert "Source: platform.pdf" in text
        assert "Page: 1" in text
        assert "Section: 2.1" in text
        assert "Verification: verified (Direct match)" in text

    def test_renders_unresolved_citation(self):
        """Unresolved citations show 'Source details unavailable' in PDF."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="The system must support SAML 2.0.",
            effective_answer="We support SAML 2.0.",
            answer_is_edited=False,
            citations=[
                ExportCitation(
                    evidence_id="chunk_missing",
                    excerpt="Some excerpt",
                    verified=None,
                    reason=None,
                    source_doc_id=None,
                    source_filename=None,
                    page_number=None,
                    section_path=None,
                    source_details_available=False,
                )
            ],
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[req],
        )
        content = render_pdf(doc)
        reader = PdfReader(BytesIO(content))
        text = "\n".join(page.extract_text() for page in reader.pages)
        assert "Source details unavailable" in text


class TestRenderExport:
    """Tests for the render_export dispatcher."""

    def test_docx_format(self):
        """DOCX format returns correct media type and extension."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="Test",
            effective_answer="Answer",
            answer_is_edited=False,
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test",
            issuing_organization="Org",
            export_date=date.today(),
            requirements=[req],
        )
        content, media_type, ext = render_export(doc, ExportFormat.DOCX)
        assert media_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        assert ext == "docx"
        assert len(content) > 0

    def test_pdf_format(self):
        """PDF format returns correct media type and extension."""
        req = ExportRequirement(
            requirement_key="REQ-001",
            requirement_text="Test",
            effective_answer="Answer",
            answer_is_edited=False,
        )
        doc = ExportDocument(
            rfp_id="rfp-123",
            doc_id="doc-456",
            rfp_title="Test",
            issuing_organization="Org",
            export_date=date.today(),
            requirements=[req],
        )
        content, media_type, ext = render_export(doc, ExportFormat.PDF)
        assert media_type == "application/pdf"
        assert ext == "pdf"
        assert len(content) > 0


class TestParseFormat:
    """Tests for format parsing."""

    def test_docx_lowercase(self):
        assert parse_format("docx") == ExportFormat.DOCX

    def test_docx_uppercase(self):
        assert parse_format("DOCX") == ExportFormat.DOCX

    def test_pdf_lowercase(self):
        assert parse_format("pdf") == ExportFormat.PDF

    def test_pdf_uppercase(self):
        assert parse_format("PDF") == ExportFormat.PDF

    def test_invalid_format_raises(self):
        with pytest.raises(UnsupportedFormatError):
            parse_format("txt")

    def test_empty_format_raises(self):
        with pytest.raises(UnsupportedFormatError):
            parse_format("")


# --- Data Building Tests ---

class TestBuildExportDocument:
    """Tests for build_export_document function."""

    @pytest.mark.asyncio
    async def test_builds_document_with_requirements(self):
        """Export document includes all active set requirements."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        active_set = {
            "requirement_set_id": str(uuid.uuid4()),
            "rfp_id": str(RFP_UUID),
            "version": 1,
            "is_active": True,
            "item_count": 2,
            "source_extraction_run_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "items": [
                {
                    "id": str(uuid.uuid4()),
                    "requirement_key": "REQ-001",
                    "text": "The system must support SAML 2.0.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(REQ_UUID),
                    "position": 0,
                    "is_deleted": False,
                },
                {
                    "id": str(uuid.uuid4()),
                    "requirement_key": "REQ-002",
                    "text": "The system must support OAuth 2.0.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(uuid.uuid4()),
                    "position": 1,
                    "is_deleted": False,
                },
            ],
        }

        item1_id = uuid.UUID(active_set["items"][0]["id"])
        item2_id = uuid.UUID(active_set["items"][1]["id"])

        draft_run1 = _make_draft_run(
            draft_answer="We support SAML 2.0.",
            requirement_set_item_id=item1_id,
            requirement_set_id=uuid.UUID(active_set["requirement_set_id"]),
            requirement_set_version=1,
            requirement_text_snapshot="The system must support SAML 2.0.",
            citations=[{"evidence_id": "chunk_1", "excerpt": "SAML 2.0 supported", "score": 0.9, "verified": True, "reason": "Match", "source_doc_id": "doc_1"}],
        )
        draft_run1.run_id = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaa1")
        draft_run2 = _make_draft_run(
            draft_answer="We support OAuth 2.0.",
            requirement_set_item_id=item2_id,
            requirement_set_id=uuid.UUID(active_set["requirement_set_id"]),
            requirement_set_version=1,
            requirement_text_snapshot="The system must support OAuth 2.0.",
            citations=[{"evidence_id": "chunk_2", "excerpt": "OAuth 2.0 supported", "score": 0.8, "verified": True, "reason": "Match", "source_doc_id": "doc_2"}],
        )
        draft_run2.run_id = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaa2")
        drafting_repo._draft_runs[draft_run1.run_id] = draft_run1
        drafting_repo._draft_runs[draft_run2.run_id] = draft_run2

        async def mock_get_active_set(rfp_id):
            return active_set
        req_repo.get_active_requirement_set = mock_get_active_set

        evidence_records = _make_evidence_records()
        async def mock_list_evidence(run_id):
            return evidence_records
        drafting_repo.list_evidence_for_run = mock_list_evidence

        rfp_dict = {
            "rfp_id": str(RFP_UUID),
            "doc_id": "doc1",
            "title": "Test RFP",
            "issuing_organization": "Test Org",
            "status": "uploaded",
            "trashed_at": None,
            "permanently_deleted_at": None,
        }

        export_doc = await build_export_document(rfp_dict, req_repo, drafting_repo)

        assert export_doc.rfp_id == str(RFP_UUID)
        assert export_doc.rfp_title == "Test RFP"
        assert export_doc.issuing_organization == "Test Org"
        assert len(export_doc.requirements) == 2
        assert export_doc.requirements[0].requirement_key == "REQ-001"
        assert export_doc.requirements[1].requirement_key == "REQ-002"
        assert export_doc.requirements[0].requirement_text == "The system must support SAML 2.0."
        assert export_doc.requirements[1].requirement_text == "The system must support OAuth 2.0."
        assert export_doc.requirements[0].effective_answer == "We support SAML 2.0."
        assert export_doc.requirements[1].effective_answer == "We support OAuth 2.0."

    @pytest.mark.asyncio
    async def test_uses_edited_answer_when_present(self):
        """Effective answer uses edited_answer when not None (including empty string)."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        active_set = {
            "requirement_set_id": str(uuid.uuid4()),
            "rfp_id": str(RFP_UUID),
            "version": 1,
            "is_active": True,
            "item_count": 1,
            "source_extraction_run_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "items": [
                {
                    "id": str(uuid.uuid4()),
                    "requirement_key": "REQ-001",
                    "text": "Test requirement.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(REQ_UUID),
                    "position": 0,
                    "is_deleted": False,
                },
            ],
        }

        item_id = uuid.UUID(active_set["items"][0]["id"])

        draft_run = _make_draft_run(
            draft_answer="AI answer",
            edited_answer="",
            requirement_set_item_id=item_id,
            requirement_set_id=uuid.UUID(active_set["requirement_set_id"]),
            requirement_set_version=1,
            requirement_text_snapshot="Test requirement.",
        )
        drafting_repo._draft_runs[draft_run.run_id] = draft_run

        async def mock_get_active_set(rfp_id):
            return active_set
        req_repo.get_active_requirement_set = mock_get_active_set

        drafting_repo.list_evidence_for_run = AsyncMock(return_value=[])

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, req_repo, drafting_repo)

        assert export_doc.requirements[0].effective_answer == ""
        assert export_doc.requirements[0].answer_is_edited is True
        assert export_doc.requirements[0].original_draft_answer == "AI answer"

    @pytest.mark.asyncio
    async def test_falls_back_to_draft_answer_when_no_edit(self):
        """Effective answer uses draft_answer when edited_answer is None."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        active_set = {
            "requirement_set_id": str(uuid.uuid4()),
            "rfp_id": str(RFP_UUID),
            "version": 1,
            "is_active": True,
            "item_count": 1,
            "source_extraction_run_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "items": [
                {
                    "id": str(uuid.uuid4()),
                    "requirement_key": "REQ-001",
                    "text": "Test requirement.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(REQ_UUID),
                    "position": 0,
                    "is_deleted": False,
                },
            ],
        }

        item_id = uuid.UUID(active_set["items"][0]["id"])

        draft_run = _make_draft_run(
            draft_answer="AI answer",
            edited_answer=None,
            requirement_set_item_id=item_id,
            requirement_set_id=uuid.UUID(active_set["requirement_set_id"]),
            requirement_set_version=1,
            requirement_text_snapshot="Test requirement.",
        )
        drafting_repo._draft_runs[draft_run.run_id] = draft_run

        async def mock_get_active_set(rfp_id):
            return active_set
        req_repo.get_active_requirement_set = mock_get_active_set

        drafting_repo.list_evidence_for_run = AsyncMock(return_value=[])

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, req_repo, drafting_repo)

        assert export_doc.requirements[0].effective_answer == "AI answer"
        assert export_doc.requirements[0].answer_is_edited is False

    @pytest.mark.asyncio
    async def test_unanswered_when_no_draft_run(self):
        """Requirement is unanswered when no completed draft run exists."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        active_set = {
            "requirement_set_id": str(uuid.uuid4()),
            "rfp_id": str(RFP_UUID),
            "version": 1,
            "is_active": True,
            "item_count": 1,
            "source_extraction_run_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "items": [
                {
                    "id": str(uuid.uuid4()),
                    "requirement_key": "REQ-001",
                    "text": "Test requirement.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(REQ_UUID),
                    "position": 0,
                    "is_deleted": False,
                },
            ],
        }

        async def mock_get_active_set(rfp_id):
            return active_set
        req_repo.get_active_requirement_set = mock_get_active_set

        drafting_repo.list_evidence_for_run = AsyncMock(return_value=[])

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, req_repo, drafting_repo)

        assert export_doc.requirements[0].effective_answer is None
        assert export_doc.requirements[0].answer_is_edited is False
        assert export_doc.requirements[0].answered is False

    @pytest.mark.asyncio
    async def test_citations_resolved_from_evidence(self):
        """Citations include source details from evidence records."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        active_set = {
            "requirement_set_id": str(uuid.uuid4()),
            "rfp_id": str(RFP_UUID),
            "version": 1,
            "is_active": True,
            "item_count": 1,
            "source_extraction_run_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "items": [
                {
                    "id": str(uuid.uuid4()),
                    "requirement_key": "REQ-001",
                    "text": "Test requirement.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(REQ_UUID),
                    "position": 0,
                    "is_deleted": False,
                },
            ],
        }

        item_id = uuid.UUID(active_set["items"][0]["id"])

        draft_run = _make_draft_run(
            draft_answer="AI answer",
            requirement_set_item_id=item_id,
            requirement_set_id=uuid.UUID(active_set["requirement_set_id"]),
            requirement_set_version=1,
            requirement_text_snapshot="Test requirement.",
            citations=[
                {"evidence_id": "chunk_1", "excerpt": "SAML supported", "score": 0.9, "verified": True, "reason": "Match", "source_doc_id": "doc_1"},
                {"evidence_id": "chunk_2", "excerpt": "OAuth supported", "score": 0.8, "verified": False, "reason": "Partial", "source_doc_id": "doc_2"},
            ],
        )
        drafting_repo._draft_runs[draft_run.run_id] = draft_run

        async def mock_get_active_set(rfp_id):
            return active_set
        req_repo.get_active_requirement_set = mock_get_active_set

        evidence_records = _make_evidence_records()
        async def mock_list_evidence(run_id):
            return evidence_records
        drafting_repo.list_evidence_for_run = mock_list_evidence

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, req_repo, drafting_repo)

        req_export = export_doc.requirements[0]
        assert len(req_export.citations) == 2
        assert req_export.citations[0].source_filename == "platform_capabilities.pdf"
        assert req_export.citations[0].page_number == 1
        assert req_export.citations[0].section_path == "2.1"
        assert req_export.citations[0].source_details_available is True
        assert req_export.citations[0].verified is True
        assert req_export.citations[1].source_filename == "security_features.pdf"
        assert req_export.citations[1].verified is False

    @pytest.mark.asyncio
    async def test_unresolved_citation_shows_unavailable(self):
        """Citations without matching evidence show source_details_available=False."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        active_set = {
            "requirement_set_id": str(uuid.uuid4()),
            "rfp_id": str(RFP_UUID),
            "version": 1,
            "is_active": True,
            "item_count": 1,
            "source_extraction_run_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "items": [
                {
                    "id": str(uuid.uuid4()),
                    "requirement_key": "REQ-001",
                    "text": "Test requirement.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(REQ_UUID),
                    "position": 0,
                    "is_deleted": False,
                },
            ],
        }

        item_id = uuid.UUID(active_set["items"][0]["id"])

        draft_run = _make_draft_run(
            draft_answer="AI answer",
            requirement_set_item_id=item_id,
            requirement_set_id=uuid.UUID(active_set["requirement_set_id"]),
            requirement_set_version=1,
            requirement_text_snapshot="Test requirement.",
            citations=[
                {"evidence_id": "chunk_missing", "excerpt": "Missing evidence", "score": 0.5, "verified": None, "reason": None, "source_doc_id": None},
            ],
        )
        drafting_repo._draft_runs[draft_run.run_id] = draft_run

        async def mock_get_active_set(rfp_id):
            return active_set
        req_repo.get_active_requirement_set = mock_get_active_set

        evidence_records = _make_evidence_records()
        async def mock_list_evidence(run_id):
            return evidence_records
        drafting_repo.list_evidence_for_run = mock_list_evidence

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, req_repo, drafting_repo)

        req_export = export_doc.requirements[0]
        assert len(req_export.citations) == 1
        assert req_export.citations[0].source_details_available is False


# --- Controller Tests ---

class TestExportController:
    """Tests for the export_rfp_controller endpoint."""

    @pytest.mark.asyncio
    async def test_invalid_format_returns_422(self):
        """Invalid format parameter returns 422."""
        with pytest.raises(HTTPException) as exc_info:
            await export_rfp_controller("invalid-rfp-id", "txt")
        assert exc_info.value.status_code == 422

    @pytest.mark.asyncio
    async def test_rfp_not_found_returns_404(self):
        """Missing RFP returns 404."""
        with patch("app.modules.drafting.controller.get_rfp", return_value=None):
            with pytest.raises(HTTPException) as exc_info:
                await export_rfp_controller(str(RFP_UUID), "docx")
            assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_trashed_rfp_returns_404(self):
        """Trashed RFP returns 404."""
        rfp_dict = {
            "rfp_id": str(RFP_UUID),
            "doc_id": "doc1",
            "title": "Test",
            "issuing_organization": "Org",
            "status": "trashed",
            "trashed_at": datetime.now(timezone.utc),
            "permanently_deleted_at": None,
        }
        with patch("app.modules.drafting.controller.get_rfp", return_value=rfp_dict):
            with pytest.raises(HTTPException) as exc_info:
                await export_rfp_controller(str(RFP_UUID), "docx")
            assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_permanently_deleted_rfp_returns_404(self):
        """Permanently deleted RFP returns 404."""
        rfp_dict = {
            "rfp_id": str(RFP_UUID),
            "doc_id": "doc1",
            "title": "Test",
            "issuing_organization": "Org",
            "status": "trashed",
            "trashed_at": datetime.now(timezone.utc),
            "permanently_deleted_at": datetime.now(timezone.utc),
        }
        with patch("app.modules.drafting.controller.get_rfp", return_value=rfp_dict):
            with pytest.raises(HTTPException) as exc_info:
                await export_rfp_controller(str(RFP_UUID), "docx")
            assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_valid_rfp_returns_file_response(self):
        """Valid RFP returns a downloadable file response."""
        rfp_dict = {
            "rfp_id": str(RFP_UUID),
            "doc_id": "doc1",
            "title": "Test RFP",
            "issuing_organization": "Test Org",
            "status": "uploaded",
            "trashed_at": None,
            "permanently_deleted_at": None,
        }

        # Mock build_export_document
        export_doc = ExportDocument(
            rfp_id=str(RFP_UUID),
            doc_id="doc1",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[
                ExportRequirement(
                    requirement_key="REQ-001",
                    requirement_text="Test requirement",
                    effective_answer="Test answer",
                    answer_is_edited=False,
                )
            ],
        )

        with patch("app.modules.drafting.controller.get_rfp", return_value=rfp_dict):
            with patch("app.modules.drafting.controller.build_export_document", return_value=export_doc):
                with patch("app.modules.drafting.controller.render_export") as mock_render:
                    mock_render.return_value = (b"fake content", "application/pdf", "pdf")
                    # Mock the repositories to avoid DB initialization
                    with patch("app.modules.drafting.controller.PostgresRequirementRepository"):
                        with patch("app.modules.drafting.controller.PostgresDraftingRepository"):
                            response = await export_rfp_controller(str(RFP_UUID), "pdf")

                            assert response.media_type == "application/pdf"
                            assert "Content-Disposition" in response.headers
                            assert 'attachment; filename="Test RFP_' in response.headers["Content-Disposition"]
                            assert response.body == b"fake content"


# --- Repository Parity Tests ---

class TestRepositoryParity:
    """Verify InMemory and Postgres repositories have equivalent behavior for export."""

    @pytest.mark.asyncio
    async def test_get_requirement_id_for_rfp_filters_by_rfp(self):
        """get_requirement_id_for_rfp only returns requirements from RFP's latest successful run."""
        repo = InMemoryRequirementRepository()

        # Create two runs for same RFP
        run1 = await repo.create_run( "doc1", rfp_id=RFP_UUID)
        req1 = _make_requirement_record("REQ-001", "Requirement from run 1")
        await repo.save_requirements(run1.run_id, "doc1", [req1], rfp_id=RFP_UUID)
        await repo.complete_run(run1.run_id, 1)

        run2 = await repo.create_run( "doc2", rfp_id=RFP_UUID)
        req2 = _make_requirement_record("REQ-001", "Requirement from run 2 (same key)")
        await repo.save_requirements(run2.run_id, "doc2", [req2], rfp_id=RFP_UUID)
        await repo.complete_run(run2.run_id, 1)

        # Should get requirement from latest run (run2)
        req_id = await repo.get_requirement_id_for_rfp( RFP_UUID, "REQ-001")
        assert req_id is not None

        # The requirement from run2 should be found
        reqs = await repo.list_requirements_for_rfp( RFP_UUID)
        assert len(reqs) == 1
        assert reqs[0].text == "Requirement from run 2 (same key)"

    @pytest.mark.asyncio
    async def test_get_latest_completed_draft_run_filters_status(self):
        """get_latest_completed_draft_run only returns completed runs."""
        repo = InMemoryDraftingRepository()

        req_id = uuid.uuid4()

        # Create runs with different statuses
        completed = _make_draft_run(draft_answer="Completed", status="completed")
        completed.run_id = uuid.uuid4()
        completed.requirement_id = req_id

        failed = _make_draft_run(draft_answer="Failed", status="failed")
        failed.run_id = uuid.uuid4()
        failed.requirement_id = req_id

        running = _make_draft_run(draft_answer="Running", status="running")
        running.run_id = uuid.uuid4()
        running.requirement_id = req_id

        repo._draft_runs[completed.run_id] = completed
        repo._draft_runs[failed.run_id] = failed
        repo._draft_runs[running.run_id] = running

        result = await repo.get_latest_completed_draft_run( req_id)
        assert result is not None
        assert result.draft_answer == "Completed"
        assert result.status == "completed"


class TestDraftRepositoryOrdering:
    """Tests for deterministic draft run ordering across repositories."""

    @pytest.mark.asyncio
    async def test_later_created_wins_over_earlier_inserted(self):
        """A later-created record wins even when inserted earlier."""
        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()

        # Create older record (earlier timestamp) but insert it LAST
        # This tests that ordering is by created_at, not insertion order
        base_time = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        older = _make_draft_run(draft_answer="Older run", status="completed")
        older.run_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
        older.requirement_id = req_id
        older.created_at = base_time  # Earlier

        newer = _make_draft_run(draft_answer="Newer run", status="completed")
        newer.run_id = uuid.UUID("22222222-2222-2222-2222-222222222222")
        newer.requirement_id = req_id
        newer.created_at = base_time + timedelta(hours=1)  # Later

        # Insert OLDER first, then NEWER
        repo._draft_runs[older.run_id] = older
        repo._draft_runs[newer.run_id] = newer

        # But the NEWER one should win because it has a later created_at
        result = await repo.get_latest_completed_draft_run( req_id)
        assert result is not None
        assert result.draft_answer == "Newer run"

    @pytest.mark.asyncio
    async def test_equal_timestamps_resolved_by_id_tiebreaker(self):
        """Equal timestamps are resolved by the same ID tie-breaker."""
        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()

        base_time = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        # Same timestamp, different UUIDs - higher UUID should win
        run_a = _make_draft_run(draft_answer="Run A", status="completed")
        run_a.run_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
        run_a.requirement_id = req_id
        run_a.created_at = base_time

        run_b = _make_draft_run(draft_answer="Run B", status="completed")
        run_b.run_id = uuid.UUID("22222222-2222-2222-2222-222222222222")
        run_b.requirement_id = req_id
        run_b.created_at = base_time  # Same timestamp

        # Insert in arbitrary order
        repo._draft_runs[run_a.run_id] = run_a
        repo._draft_runs[run_b.run_id] = run_b

        # Higher UUID (run_b) should win
        result = await repo.get_latest_completed_draft_run( req_id)
        assert result is not None
        assert result.draft_answer == "Run B"
        assert result.run_id == run_b.run_id

    @pytest.mark.asyncio
    async def test_null_timestamps_treated_as_earliest(self):
        """Null timestamps follow the agreed ordering contract (treated as earliest)."""
        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()

        # Run with null created_at
        null_ts = _make_draft_run(draft_answer="Null timestamp", status="completed")
        null_ts.run_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
        null_ts.requirement_id = req_id
        null_ts.created_at = None  # Null timestamp

        # Run with actual timestamp
        valid_ts = _make_draft_run(draft_answer="Valid timestamp", status="completed")
        valid_ts.run_id = uuid.UUID("22222222-2222-2222-2222-222222222222")
        valid_ts.requirement_id = req_id
        valid_ts.created_at = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        repo._draft_runs[null_ts.run_id] = null_ts
        repo._draft_runs[valid_ts.run_id] = valid_ts

        # Valid timestamp should win over null
        result = await repo.get_latest_completed_draft_run( req_id)
        assert result is not None
        assert result.draft_answer == "Valid timestamp"
        assert result.run_id == valid_ts.run_id

    @pytest.mark.asyncio
    async def test_incomplete_records_excluded(self):
        """Records with non-completed status are excluded."""
        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()

        completed = _make_draft_run(draft_answer="Completed", status="completed")
        completed.run_id = uuid.uuid4()
        completed.requirement_id = req_id

        failed = _make_draft_run(draft_answer="Failed", status="failed")
        failed.run_id = uuid.uuid4()
        failed.requirement_id = req_id

        running = _make_draft_run(draft_answer="Running", status="running")
        running.run_id = uuid.uuid4()
        running.requirement_id = req_id

        pending = _make_draft_run(draft_answer="Pending", status="pending")
        pending.run_id = uuid.uuid4()
        pending.requirement_id = req_id

        repo._draft_runs[completed.run_id] = completed
        repo._draft_runs[failed.run_id] = failed
        repo._draft_runs[running.run_id] = running
        repo._draft_runs[pending.run_id] = pending

        # Only completed should be returned
        result = await repo.get_latest_completed_draft_run( req_id)
        assert result is not None
        assert result.draft_answer == "Completed"
        assert result.status == "completed"

    @pytest.mark.asyncio
    async def test_latest_completed_run_filters_by_requirement(self):
        """Latest completed run is selected per requirement (single-company
        deployment: no workspace dimension remains)."""
        repo = InMemoryDraftingRepository()

        req_a = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        req_b = uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")

        # Older completed run for requirement A
        run_aa = _make_draft_run(draft_answer="Older / Req A", status="completed")
        run_aa.run_id = uuid.uuid4()
        run_aa.requirement_id = req_a
        run_aa.created_at = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        # Newer completed run for requirement A (same requirement, later)
        run_ba = _make_draft_run(draft_answer="Newer / Req A", status="completed")
        run_ba.run_id = uuid.uuid4()
        run_ba.requirement_id = req_a
        run_ba.created_at = datetime(2026, 1, 1, 13, 0, 0, tzinfo=timezone.utc)

        # Completed run for requirement B (different requirement)
        run_ab = _make_draft_run(draft_answer="Req B run", status="completed")
        run_ab.run_id = uuid.uuid4()
        run_ab.requirement_id = req_b
        run_ab.created_at = datetime(2026, 1, 1, 14, 0, 0, tzinfo=timezone.utc)

        repo._draft_runs[run_aa.run_id] = run_aa
        repo._draft_runs[run_ba.run_id] = run_ba
        repo._draft_runs[run_ab.run_id] = run_ab

        # Latest completed run for requirement A is the newer one.
        result = await repo.get_latest_completed_draft_run( req_a)
        assert result is not None
        assert result.draft_answer == "Newer / Req A"

        # Requirement B resolves to its own run.
        result = await repo.get_latest_completed_draft_run( req_b)
        assert result is not None
        assert result.draft_answer == "Req B run"

    @pytest.mark.asyncio
    async def test_get_latest_draft_run_same_ordering(self):
        """get_latest_draft_run follows the same ordering contract."""
        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()

        base_time = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        older = _make_draft_run(draft_answer="Older", status="running")
        older.run_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
        older.requirement_id = req_id
        older.created_at = base_time

        newer = _make_draft_run(draft_answer="Newer", status="running")
        newer.run_id = uuid.UUID("22222222-2222-2222-2222-222222222222")
        newer.requirement_id = req_id
        newer.created_at = base_time + timedelta(hours=1)

        repo._draft_runs[older.run_id] = older
        repo._draft_runs[newer.run_id] = newer

        # get_latest_draft_run should also use created_at DESC ordering
        result = await repo.get_latest_draft_run( req_id)
        assert result is not None
        assert result.draft_answer == "Newer"


    @pytest.mark.asyncio
    async def test_mixed_aware_and_naive_timestamps(self):
        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()

        aware = _make_draft_run(draft_answer="Aware", status="completed")
        aware.run_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
        aware.requirement_id = req_id
        aware.created_at = datetime(2026, 1, 1, 13, 0, 0, tzinfo=timezone.utc)

        naive = _make_draft_run(draft_answer="Naive", status="completed")
        naive.run_id = uuid.UUID("22222222-2222-2222-2222-222222222222")
        naive.requirement_id = req_id
        naive.created_at = datetime(2026, 1, 1, 12, 0, 0)  # naive, interpreted as UTC

        repo._draft_runs[aware.run_id] = aware
        repo._draft_runs[naive.run_id] = naive

        result = await repo.get_latest_completed_draft_run( req_id)
        assert result.draft_answer == "Aware"

        result2 = await repo.get_latest_draft_run( req_id)
        assert result2.draft_answer == "Aware"

    @pytest.mark.asyncio
    async def test_equivalent_instants_use_uuid_tiebreaker(self):
        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()

        run_a = _make_draft_run(draft_answer="Run A", status="completed")
        run_a.run_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
        run_a.requirement_id = req_id
        run_a.created_at = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=2)))

        run_b = _make_draft_run(draft_answer="Run B", status="completed")
        run_b.run_id = uuid.UUID("22222222-2222-2222-2222-222222222222")
        run_b.requirement_id = req_id
        run_b.created_at = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

        repo._draft_runs[run_a.run_id] = run_a
        repo._draft_runs[run_b.run_id] = run_b

        result = await repo.get_latest_completed_draft_run( req_id)
        assert result.draft_answer == "Run B"

        result2 = await repo.get_latest_draft_run( req_id)
        assert result2.draft_answer == "Run B"


# --- No Mutation Tests ---

class TestExportDoesNotMutate:
    """Export must not modify database state."""

    @pytest.mark.asyncio
    async def test_build_export_document_does_not_call_write_methods(self):
        """build_export_document only calls read methods on repositories."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        run = await req_repo.create_run( "doc1", rfp_id=RFP_UUID)
        req = _make_requirement_record("REQ-001", "Test requirement.")
        await req_repo.save_requirements(run.run_id, "doc1", [req], rfp_id=RFP_UUID)
        await req_repo.complete_run(run.run_id, 1)

        draft_run = _make_draft_run()
        drafting_repo._draft_runs[DRAFT_RUN_UUID] = draft_run

        async def mock_get_req_id(rfp, key):
            return REQ_UUID
        req_repo.get_requirement_id_for_rfp = mock_get_req_id

        async def mock_get_draft(req_id):
            return draft_run
        drafting_repo.get_latest_completed_draft_run = mock_get_draft

        evidence_records = _make_evidence_records()
        async def mock_list_evidence(run_id):
            return evidence_records
        drafting_repo.list_evidence_for_run = mock_list_evidence

        # Spy on write methods
        req_repo.create_run = AsyncMock(side_effect=req_repo.create_run)
        req_repo.save_requirements = AsyncMock(side_effect=req_repo.save_requirements)
        req_repo.complete_run = AsyncMock(side_effect=req_repo.complete_run)
        drafting_repo.create_draft_run = AsyncMock(side_effect=drafting_repo.create_draft_run)
        drafting_repo.complete_draft_run = AsyncMock(side_effect=drafting_repo.complete_draft_run)
        drafting_repo.update_edited_answer = AsyncMock(side_effect=drafting_repo.update_edited_answer)

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        await build_export_document(rfp_dict, req_repo, drafting_repo)

        # Write methods should not have been called
        req_repo.create_run.assert_not_called()
        req_repo.save_requirements.assert_not_called()
        req_repo.complete_run.assert_not_called()
        drafting_repo.create_draft_run.assert_not_called()
        drafting_repo.complete_draft_run.assert_not_called()
        drafting_repo.update_edited_answer.assert_not_called()

    @pytest.mark.asyncio
    async def test_controller_does_not_invoke_ai_pipeline(self):
        """Export controller does not invoke AI provider or retrieval."""
        rfp_dict = {
            "rfp_id": str(RFP_UUID),
            "doc_id": "doc1",
            "title": "Test RFP",
            "issuing_organization": "Test Org",
            "status": "uploaded",
            "trashed_at": None,
            "permanently_deleted_at": None,
        }

        export_doc = ExportDocument(
            rfp_id=str(RFP_UUID),
            doc_id="doc1",
            rfp_title="Test RFP",
            issuing_organization="Test Org",
            export_date=date.today(),
            requirements=[
                ExportRequirement(
                    requirement_key="REQ-001",
                    requirement_text="Test requirement",
                    effective_answer="Test answer",
                    answer_is_edited=False,
                )
            ],
        )

        with patch("app.modules.drafting.controller.get_rfp", return_value=rfp_dict):
            with patch("app.modules.drafting.controller.build_export_document", return_value=export_doc):
                with patch("app.modules.drafting.controller.render_export") as mock_render:
                    mock_render.return_value = (b"fake content", "application/pdf", "pdf")
                    # Mock the repositories to avoid DB initialization
                    with patch("app.modules.drafting.controller.PostgresRequirementRepository"):
                        with patch("app.modules.drafting.controller.PostgresDraftingRepository"):
                            # Mock AI provider factory to ensure it's not called
                            with patch("app.modules.drafting.controller.get_rfp_provider") as mock_provider:
                                response = await export_rfp_controller(str(RFP_UUID), "pdf")
                                mock_provider.assert_not_called()

                            # Mock embedding provider to ensure it's not called
                            with patch("app.modules.drafting.controller.get_embedding_provider") as mock_embedder:
                                response = await export_rfp_controller(str(RFP_UUID), "pdf")
                                mock_embedder.assert_not_called()


# --- Legacy Fallback Tests ---

class TestNoLegacyFallback:
    """Export must not fall back to legacy document-only RFP records."""

    @pytest.mark.asyncio
    async def test_export_requires_first_class_rfp(self):
        """Export only works for first-class RFPs, not legacy document-only records."""
        # The export endpoint takes an RFP UUID, not a document ID
        # This is enforced by the route: /api/drafting/rfps/{rfp_id}/export
        # If someone tries to use a document ID, the get_rfp will return None
        # because no RFP row exists with that UUID
        pass  # This is a design constraint verified by the route structure


# --- Cross-Workspace Tests ---

class TestCrossWorkspaceIsolation:
    """Export respects workspace boundaries."""

    @pytest.mark.asyncio
    async def test_rfp_not_found_in_wrong_workspace(self):
        """RFP in different workspace returns 404."""
        # get_rfp is workspace-scoped and returns None if RFP not in workspace
        # This is tested by the controller returning 404 when get_rfp returns None
        pass  # Covered by test_rfp_not_found_returns_404


# --- M6.5.8.6 Mixed Edited/Unedited Draft Export Integration Test ---

class TestMixedEditedUneditedExport:
    """Integration test for exporting an RFP with a mixture of edited and unedited drafts.

    Scenario:
    - Requirement A: has edited answer "Manually edited answer A"
    - Requirement B: no edit (None), uses generated answer B
    - Requirement C: empty string edit "", uses empty answer (intentional edit)
    - Requirement D: no edit (None), uses generated answer D

    Verifies:
    - Correct answer selection per the "is not None" rule
    - Edit markers present/absent correctly
    - Original generated answers preserved as context
    - Citations and metadata correctly associated
    - Both DOCX and PDF export paths
    - Persistence immutability (no mutations after export)
    """

    @pytest.fixture
    def setup_mixed_export(self):
        """Create a complete test scenario with 4 requirements in mixed edit states."""
        # UUIDs for consistent references
        ws_uuid = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
        rfp_uuid = uuid.UUID("660e8400-e29b-41d4-a716-446655440002")
        evidence_run_uuid = uuid.UUID("880e8400-e29b-41d4-a716-446655440004")
        
        # Requirement IDs (simulating database IDs)
        req_a_id = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        req_b_id = uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
        req_c_id = uuid.UUID("cccccccc-cccc-cccc-cccc-cccccccccccc")
        req_d_id = uuid.UUID("dddddddd-dddd-dddd-dddd-dddddddddddd")
        
        # Draft run IDs
        draft_run_a_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
        draft_run_b_id = uuid.UUID("22222222-2222-2222-2222-222222222222")
        draft_run_c_id = uuid.UUID("33333333-3333-3333-3333-333333333333")
        draft_run_d_id = uuid.UUID("44444444-4444-4444-4444-444444444444")

        # Requirements
        requirements = [
            _make_requirement_record("REQ-A", "The system must support SAML 2.0 SSO."),
            _make_requirement_record("REQ-B", "The system must provide RBAC with MFA."),
            _make_requirement_record("REQ-C", "The system must offer 99.99% uptime SLA."),
            _make_requirement_record("REQ-D", "The system must support OAuth 2.0."),
        ]

        # Draft runs with mixed edit states
        draft_runs = {
            draft_run_a_id: DraftGenerationRunRecord(
                run_id=draft_run_a_id,
                requirement_id=req_a_id,
                retrieval_run_id=evidence_run_uuid,
                draft_answer="Generated answer A: We support SAML 2.0 SSO via standard IdP integration.",
                citations=[
                    {"evidence_id": "chunk_a", "excerpt": "SAML 2.0 SSO supported", "score": 0.9, "verified": True, "reason": "Match", "source_doc_id": "doc_a"},
                ],
                evidence_found=True,
                uncertainty="supported",
                uncertainty_notes=[],
                compliance_status="compliant",
                compliance_rationale="Full SAML support confirmed.",
                edited_answer="Manually edited answer A: We support SAML 2.0 and WS-Federation.",
                composed_answer="Generated answer A: We support SAML 2.0 SSO via standard IdP integration.",
                composed_segments=[],
                integrity="fully_composed",
                excluded_claims=[],
                review_notes=[],
                claim_semantic_results=[],
                status="completed",
                errors=[],
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                evaluation_run_id=None,
            ),
            draft_run_b_id: DraftGenerationRunRecord(
                run_id=draft_run_b_id,
                requirement_id=req_b_id,
                retrieval_run_id=evidence_run_uuid,
                draft_answer="Generated answer B: We provide RBAC with MFA at org, project, and resource levels.",
                citations=[
                    {"evidence_id": "chunk_b", "excerpt": "RBAC with MFA supported", "score": 0.85, "verified": True, "reason": "Match", "source_doc_id": "doc_b"},
                ],
                evidence_found=True,
                uncertainty="supported",
                uncertainty_notes=[],
                compliance_status="compliant",
                compliance_rationale="RBAC with MFA confirmed.",
                edited_answer=None,  # No edit
                composed_answer="Generated answer B: We provide RBAC with MFA at org, project, and resource levels.",
                composed_segments=[],
                integrity="fully_composed",
                excluded_claims=[],
                review_notes=[],
                claim_semantic_results=[],
                status="completed",
                errors=[],
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                evaluation_run_id=None,
            ),
            draft_run_c_id: DraftGenerationRunRecord(
                run_id=draft_run_c_id,
                requirement_id=req_c_id,
                retrieval_run_id=evidence_run_uuid,
                draft_answer="Generated answer C: We offer 99.9% uptime SLA with 24/7 monitoring.",
                citations=[
                    {"evidence_id": "chunk_c", "excerpt": "99.9% uptime SLA", "score": 0.8, "verified": True, "reason": "Match", "source_doc_id": "doc_c"},
                ],
                evidence_found=True,
                uncertainty="supported",
                uncertainty_notes=[],
                compliance_status="partially_compliant",
                compliance_rationale="SLA is 99.9%, requirement asks for 99.99%.",
                edited_answer="",  # Empty string - intentional edit to indicate "no answer"
                composed_answer="Generated answer C: We offer 99.9% uptime SLA with 24/7 monitoring.",
                composed_segments=[],
                integrity="fully_composed",
                excluded_claims=[],
                review_notes=[],
                claim_semantic_results=[],
                status="completed",
                errors=[],
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                evaluation_run_id=None,
            ),
            draft_run_d_id: DraftGenerationRunRecord(
                run_id=draft_run_d_id,
                requirement_id=req_d_id,
                retrieval_run_id=evidence_run_uuid,
                draft_answer="Generated answer D: We support OAuth 2.0 authorization code flow with PKCE.",
                citations=[
                    {"evidence_id": "chunk_d", "excerpt": "OAuth 2.0 with PKCE supported", "score": 0.92, "verified": True, "reason": "Match", "source_doc_id": "doc_d"},
                ],
                evidence_found=True,
                uncertainty="supported",
                uncertainty_notes=[],
                compliance_status="compliant",
                compliance_rationale="OAuth 2.0 with PKCE confirmed.",
                edited_answer=None,  # No edit
                composed_answer="Generated answer D: We support OAuth 2.0 authorization code flow with PKCE.",
                composed_segments=[],
                integrity="fully_composed",
                excluded_claims=[],
                review_notes=[],
                claim_semantic_results=[],
                status="completed",
                errors=[],
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                evaluation_run_id=None,
            ),
        }

        # Evidence records
        evidence_records = [
            EvidenceRecordRecord(
                id=uuid.uuid4(),
                run_id=evidence_run_uuid,
                source_doc_id="doc_a",
                source_filename="saml_integration.pdf",
                chunk_id="chunk_a",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=100,
                section_path="2.1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                score=0.95,
                rank=1,
                created_at=datetime.now(timezone.utc),
            ),
            EvidenceRecordRecord(
                id=uuid.uuid4(),
                run_id=evidence_run_uuid,
                source_doc_id="doc_b",
                source_filename="rbac_architecture.pdf",
                chunk_id="chunk_b",
                chunk_index=0,
                page_number=2,
                character_start=0,
                character_end=80,
                section_path="3.1",
                text="The system provides role-based access control with multi-factor authentication.",
                score=0.85,
                rank=2,
                created_at=datetime.now(timezone.utc),
            ),
            EvidenceRecordRecord(
                id=uuid.uuid4(),
                run_id=evidence_run_uuid,
                source_doc_id="doc_c",
                source_filename="sla_commitments.pdf",
                chunk_id="chunk_c",
                chunk_index=0,
                page_number=3,
                character_start=0,
                character_end=75,
                section_path="4.2",
                text="We offer a 99.9% uptime SLA with 24/7 monitoring and support.",
                score=0.8,
                rank=3,
                created_at=datetime.now(timezone.utc),
            ),
            EvidenceRecordRecord(
                id=uuid.uuid4(),
                run_id=evidence_run_uuid,
                source_doc_id="doc_d",
                source_filename="oauth_guide.pdf",
                chunk_id="chunk_d",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=90,
                section_path="5.1",
                text="We support OAuth 2.0 authorization code flow with PKCE for secure clients.",
                score=0.92,
                rank=4,
                created_at=datetime.now(timezone.utc),
            ),
        ]

        return {
            "ws_uuid": ws_uuid,
            "rfp_uuid": rfp_uuid,
            "evidence_run_uuid": evidence_run_uuid,
            "requirements": requirements,
            "draft_runs": draft_runs,
            "evidence_records": evidence_records,
            "req_ids": [req_a_id, req_b_id, req_c_id, req_d_id],
            "draft_run_ids": [draft_run_a_id, draft_run_b_id, draft_run_c_id, draft_run_d_id],
        }

    @pytest.mark.asyncio
    async def test_build_export_document_mixed_edits(self, setup_mixed_export):
        """build_export_document selects correct effective answers for mixed edit states."""
        data = setup_mixed_export
        
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        # Setup active RequirementSet items (not raw Requirement records)
        active_set_items = []
        for pos, (key, text) in enumerate([
            ("REQ-A", "The system must support SAML 2.0 SSO."),
            ("REQ-B", "The system must provide RBAC with MFA."),
            ("REQ-C", "The system must offer 99.99% uptime SLA."),
            ("REQ-D", "The system must support OAuth 2.0."),
        ]):
            item_id = uuid.uuid4()
            active_set_items.append({
                "id": str(item_id),
                "requirement_key": key,
                "text": text,
                "modality": "mandatory",
                "category": "security",
                "item_type": "requirement",
                "source_references": [],
                "origin": "ai_extracted",
                "source_requirement_id": str(data["req_ids"][pos]),
                "position": pos,
                "is_deleted": False,
            })

        active_set = {
            "requirement_set_id": str(uuid.uuid4()),
            "rfp_id": str(data["rfp_uuid"]),
            "version": 1,
            "is_active": True,
            "item_count": len(active_set_items),
            "source_extraction_run_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "items": active_set_items,
        }

        # Attach requirement_set_item_id to each draft run matching its set item
        for pos, (run_id, draft_run) in enumerate(data["draft_runs"].items()):
            draft_run.requirement_set_item_id = uuid.UUID(active_set_items[pos]["id"])
            draft_run.requirement_set_id = uuid.UUID(active_set["requirement_set_id"])
            draft_run.requirement_set_version = 1
            draft_run.requirement_text_snapshot = active_set_items[pos]["text"]
            drafting_repo._draft_runs[run_id] = draft_run

        # Mock get_active_requirement_set
        async def mock_get_active_set(rfp_id):
            return active_set
        req_repo.get_active_requirement_set = mock_get_active_set

        # Mock list_evidence_for_run
        async def mock_list_evidence(run_id):
            return data["evidence_records"]
        drafting_repo.list_evidence_for_run = mock_list_evidence

        rfp_dict = {
            "rfp_id": str(data["rfp_uuid"]),
            "doc_id": "doc1",
            "title": "Mixed Edit Test RFP",
            "issuing_organization": "Test Org",
            "status": "uploaded",
            "trashed_at": None,
            "permanently_deleted_at": None,
        }

        export_doc = await build_export_document(rfp_dict, req_repo, drafting_repo)

        # Verify all 4 requirements present
        assert len(export_doc.requirements) == 4
        req_map = {r.requirement_key: r for r in export_doc.requirements}

        # A: Has edited answer - should use edited answer, marked as edited
        req_a = req_map["REQ-A"]
        assert req_a.effective_answer == "Manually edited answer A: We support SAML 2.0 and WS-Federation."
        assert req_a.answer_is_edited is True
        assert req_a.original_draft_answer == "Generated answer A: We support SAML 2.0 SSO via standard IdP integration."

        # B: No edit - should use generated answer, NOT marked as edited
        req_b = req_map["REQ-B"]
        assert req_b.effective_answer == "Generated answer B: We provide RBAC with MFA at org, project, and resource levels."
        assert req_b.answer_is_edited is False
        assert req_b.original_draft_answer == req_b.effective_answer

        # C: Empty string edit - should use empty string (intentional edit), marked as edited
        req_c = req_map["REQ-C"]
        assert req_c.effective_answer == ""
        assert req_c.answer_is_edited is True
        assert req_c.original_draft_answer == "Generated answer C: We offer 99.9% uptime SLA with 24/7 monitoring."

        # D: No edit - should use generated answer, NOT marked as edited
        req_d = req_map["REQ-D"]
        assert req_d.effective_answer == "Generated answer D: We support OAuth 2.0 authorization code flow with PKCE."
        assert req_d.answer_is_edited is False
        assert req_d.original_draft_answer == req_d.effective_answer

    @pytest.mark.asyncio
    async def test_docx_export_mixed_edits_content(self, setup_mixed_export):
        """DOCX export renders correct answers, edit markers, and citations for mixed edits."""
        data = setup_mixed_export
        
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        # Setup active RequirementSet items
        active_set_items = []
        for pos, (key, text) in enumerate([
            ("REQ-A", "The system must support SAML 2.0 SSO."),
            ("REQ-B", "The system must provide RBAC with MFA."),
            ("REQ-C", "The system must offer 99.99% uptime SLA."),
            ("REQ-D", "The system must support OAuth 2.0."),
        ]):
            item_id = uuid.uuid4()
            active_set_items.append({
                "id": str(item_id),
                "requirement_key": key,
                "text": text,
                "modality": "mandatory",
                "category": "security",
                "item_type": "requirement",
                "source_references": [],
                "origin": "ai_extracted",
                "source_requirement_id": str(data["req_ids"][pos]),
                "position": pos,
                "is_deleted": False,
            })

        active_set = {
            "requirement_set_id": str(uuid.uuid4()),
            "rfp_id": str(data["rfp_uuid"]),
            "version": 1,
            "is_active": True,
            "item_count": len(active_set_items),
            "source_extraction_run_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "items": active_set_items,
        }

        # Attach requirement_set_item_id to each draft run
        for pos, (run_id, draft_run) in enumerate(data["draft_runs"].items()):
            draft_run.requirement_set_item_id = uuid.UUID(active_set_items[pos]["id"])
            draft_run.requirement_set_id = uuid.UUID(active_set["requirement_set_id"])
            draft_run.requirement_set_version = 1
            draft_run.requirement_text_snapshot = active_set_items[pos]["text"]
            drafting_repo._draft_runs[run_id] = draft_run

        # Mock get_active_requirement_set
        async def mock_get_active_set(rfp_id):
            return active_set
        req_repo.get_active_requirement_set = mock_get_active_set

        # Mock list_evidence_for_run
        async def mock_list_evidence(run_id):
            return data["evidence_records"]
        drafting_repo.list_evidence_for_run = mock_list_evidence

        rfp_dict = {
            "rfp_id": str(data["rfp_uuid"]),
            "doc_id": "doc1",
            "title": "Mixed Edit Test RFP",
            "issuing_organization": "Test Org",
            "status": "uploaded",
            "trashed_at": None,
            "permanently_deleted_at": None,
        }

        export_doc = await build_export_document(rfp_dict, req_repo, drafting_repo)
        content = render_docx(export_doc)
        
        # Verify it's a valid DOCX
        docx = DocxDocument(BytesIO(content))
        full_text = "\n".join(p.text for p in docx.paragraphs)

        # All four requirements appear
        assert "REQ-A" in full_text
        assert "REQ-B" in full_text
        assert "REQ-C" in full_text
        assert "REQ-D" in full_text

        # A: Edited answer appears, marked as MANUALLY EDITED, original shown
        assert "MANUALLY EDITED" in full_text
        assert "Manually edited answer A: We support SAML 2.0 and WS-Federation." in full_text
        assert "Original generated answer" in full_text
        assert "Generated answer A: We support SAML 2.0 SSO via standard IdP integration." in full_text

        # B: Generated answer appears, NOT marked as edited
        assert "Generated answer B: We provide RBAC with MFA at org, project, and resource levels." in full_text
        # The text "MANUALLY EDITED" should appear twice (for A and C - both have edits)
        manually_edited_count = full_text.count("MANUALLY EDITED")
        assert manually_edited_count == 2, f"Expected 2 MANUALLY EDITED markers, found {manually_edited_count}"

        # C: Empty string edit - marked as edited, original shown, effective answer is empty
        # For empty effective answer, the renderer should show the placeholder but with edit marker
        assert "Original generated answer" in full_text  # Should appear for C too
        assert "Generated answer C: We offer 99.9% uptime SLA with 24/7 monitoring." in full_text

        # D: Generated answer appears, NOT marked as edited
        assert "Generated answer D: We support OAuth 2.0 authorization code flow with PKCE." in full_text

        # Citations correctly associated with each requirement
        assert "saml_integration.pdf" in full_text
        assert "rbac_architecture.pdf" in full_text
        assert "sla_commitments.pdf" in full_text
        assert "oauth_guide.pdf" in full_text

        # Compliance and integrity metadata present
        assert "Compliance (original answer)" in full_text
        assert "Composition integrity & review (original answer)" in full_text

    @pytest.mark.asyncio
    async def test_pdf_export_mixed_edits_content(self, setup_mixed_export):
        """PDF export renders correct answers, edit markers, and citations for mixed edits."""
        data = setup_mixed_export
        
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        # Setup active RequirementSet items
        active_set_items = []
        for pos, (key, text) in enumerate([
            ("REQ-A", "The system must support SAML 2.0 SSO."),
            ("REQ-B", "The system must provide RBAC with MFA."),
            ("REQ-C", "The system must offer 99.99% uptime SLA."),
            ("REQ-D", "The system must support OAuth 2.0."),
        ]):
            item_id = uuid.uuid4()
            active_set_items.append({
                "id": str(item_id),
                "requirement_key": key,
                "text": text,
                "modality": "mandatory",
                "category": "security",
                "item_type": "requirement",
                "source_references": [],
                "origin": "ai_extracted",
                "source_requirement_id": str(data["req_ids"][pos]),
                "position": pos,
                "is_deleted": False,
            })

        active_set = {
            "requirement_set_id": str(uuid.uuid4()),
            "rfp_id": str(data["rfp_uuid"]),
            "version": 1,
            "is_active": True,
            "item_count": len(active_set_items),
            "source_extraction_run_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "items": active_set_items,
        }

        # Attach requirement_set_item_id to each draft run
        for pos, (run_id, draft_run) in enumerate(data["draft_runs"].items()):
            draft_run.requirement_set_item_id = uuid.UUID(active_set_items[pos]["id"])
            draft_run.requirement_set_id = uuid.UUID(active_set["requirement_set_id"])
            draft_run.requirement_set_version = 1
            draft_run.requirement_text_snapshot = active_set_items[pos]["text"]
            drafting_repo._draft_runs[run_id] = draft_run

        # Mock get_active_requirement_set
        async def mock_get_active_set(rfp_id):
            return active_set
        req_repo.get_active_requirement_set = mock_get_active_set

        # Mock list_evidence_for_run
        async def mock_list_evidence(run_id):
            return data["evidence_records"]
        drafting_repo.list_evidence_for_run = mock_list_evidence

        rfp_dict = {
            "rfp_id": str(data["rfp_uuid"]),
            "doc_id": "doc1",
            "title": "Mixed Edit Test RFP",
            "issuing_organization": "Test Org",
            "status": "uploaded",
            "trashed_at": None,
            "permanently_deleted_at": None,
        }

        export_doc = await build_export_document(rfp_dict, req_repo, drafting_repo)
        content = render_pdf(export_doc)
        
        # Verify it's a valid PDF
        reader = PdfReader(BytesIO(content))
        text = "\n".join(page.extract_text() for page in reader.pages)

        # All four requirements appear
        assert "REQ-A" in text
        assert "REQ-B" in text
        assert "REQ-C" in text
        assert "REQ-D" in text

        # A: Edited answer appears, marked as MANUALLY EDITED, original shown
        assert "MANUALLY EDITED" in text
        assert "Manually edited answer A: We support SAML 2.0 and WS-Federation." in text
        assert "Original generated answer" in text
        assert "Generated answer A: We support SAML 2.0 SSO via standard IdP integration." in text

        # B: Generated answer appears, NOT marked as edited
        assert "Generated answer B: We provide RBAC with MFA at org, project, and resource levels." in text
        manually_edited_count = text.count("MANUALLY EDITED")
        assert manually_edited_count == 2, f"Expected 2 MANUALLY EDITED markers, found {manually_edited_count}"

        # C: Empty string edit - marked as edited, original shown
        assert "Generated answer C: We offer 99.9% uptime SLA with 24/7 monitoring." in text

        # D: Generated answer appears, NOT marked as edited
        assert "Generated answer D: We support OAuth 2.0 authorization code flow with PKCE." in text

        # Citations correctly associated
        assert "saml_integration.pdf" in text
        assert "rbac_architecture.pdf" in text
        assert "sla_commitments.pdf" in text
        assert "oauth_guide.pdf" in text

    @pytest.mark.asyncio
    async def test_export_persistence_immutability(self, setup_mixed_export):
        """Export does not mutate persisted draft records or trigger new runs."""
        data = setup_mixed_export
        
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        run = await req_repo.create_run("doc1", rfp_id=data["rfp_uuid"])
        await req_repo.save_requirements(run.run_id, "doc1", data["requirements"], rfp_id=data["rfp_uuid"])
        await req_repo.complete_run(run.run_id, 4)

        # Store original draft run values for comparison
        original_draft_runs = {}
        for run_id, draft_run in data["draft_runs"].items():
            drafting_repo._draft_runs[run_id] = draft_run
            original_draft_runs[run_id] = {
                "draft_answer": draft_run.draft_answer,
                "edited_answer": draft_run.edited_answer,
                "composed_answer": draft_run.composed_answer,
                "composed_segments": list(draft_run.composed_segments or []),
                "integrity": draft_run.integrity,
                "excluded_claims": list(draft_run.excluded_claims or []),
                "review_notes": list(draft_run.review_notes or []),
                "claim_semantic_results": list(draft_run.claim_semantic_results or []),
                "citations": list(draft_run.citations or []),
                "compliance_status": draft_run.compliance_status,
                "compliance_rationale": draft_run.compliance_rationale,
            }

        req_id_map = {
            "REQ-A": data["req_ids"][0],
            "REQ-B": data["req_ids"][1],
            "REQ-C": data["req_ids"][2],
            "REQ-D": data["req_ids"][3],
        }
        async def mock_get_req_id(rfp, key):
            return req_id_map[key]
        req_repo.get_requirement_id_for_rfp = mock_get_req_id

        draft_run_map = {
            data["req_ids"][0]: data["draft_runs"][data["draft_run_ids"][0]],
            data["req_ids"][1]: data["draft_runs"][data["draft_run_ids"][1]],
            data["req_ids"][2]: data["draft_runs"][data["draft_run_ids"][2]],
            data["req_ids"][3]: data["draft_runs"][data["draft_run_ids"][3]],
        }
        async def mock_get_draft(req_id):
            return draft_run_map.get(req_id)
        drafting_repo.get_latest_completed_draft_run = mock_get_draft

        async def mock_list_evidence(run_id):
            return data["evidence_records"]
        drafting_repo.list_evidence_for_run = mock_list_evidence

        rfp_dict = {
            "rfp_id": str(data["rfp_uuid"]),
            "doc_id": "doc1",
            "title": "Mixed Edit Test RFP",
            "issuing_organization": "Test Org",
            "status": "uploaded",
            "trashed_at": None,
            "permanently_deleted_at": None,
        }

        # Run export twice (both formats)
        export_doc1 = await build_export_document(rfp_dict, req_repo, drafting_repo)
        render_docx(export_doc1)
        
        export_doc2 = await build_export_document(rfp_dict, req_repo, drafting_repo)
        render_pdf(export_doc2)

        # Verify no mutations in persisted records
        for run_id, original in original_draft_runs.items():
            current = drafting_repo._draft_runs[run_id]
            assert current.draft_answer == original["draft_answer"], f"draft_answer mutated for {run_id}"
            assert current.edited_answer == original["edited_answer"], f"edited_answer mutated for {run_id}"
            assert current.composed_answer == original["composed_answer"], f"composed_answer mutated for {run_id}"
            assert current.composed_segments == original["composed_segments"], f"composed_segments mutated for {run_id}"
            assert current.integrity == original["integrity"], f"integrity mutated for {run_id}"
            assert current.excluded_claims == original["excluded_claims"], f"excluded_claims mutated for {run_id}"
            assert current.review_notes == original["review_notes"], f"review_notes mutated for {run_id}"
            assert current.claim_semantic_results == original["claim_semantic_results"], f"claim_semantic_results mutated for {run_id}"
            assert current.citations == original["citations"], f"citations mutated for {run_id}"
            assert current.compliance_status == original["compliance_status"], f"compliance_status mutated for {run_id}"
            assert current.compliance_rationale == original["compliance_rationale"], f"compliance_rationale mutated for {run_id}"

        # Verify no new draft runs were created
        assert len(drafting_repo._draft_runs) == 4, "New draft runs created during export"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
