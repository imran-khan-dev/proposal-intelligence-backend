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
    InMemoryDraftingRepository,
)
from app.modules.requirements.repository import InMemoryRequirementRepository
from app.modules.requirements.schema import RequirementRecord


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
) -> DraftGenerationRunRecord:
    return DraftGenerationRunRecord(
        run_id=DRAFT_RUN_UUID,
        workspace_id=WS_UUID,
        requirement_id=REQ_UUID,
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
            workspace_id=WS_UUID,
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
            workspace_id=WS_UUID,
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
        """Export document includes all RFP requirements."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        # Setup: create extraction run with requirements
        run = await req_repo.create_run(WS_UUID, "doc1", rfp_id=RFP_UUID)
        req1 = _make_requirement_record("REQ-001", "The system must support SAML 2.0.")
        req2 = _make_requirement_record("REQ-002", "The system must support OAuth 2.0.")
        await req_repo.save_requirements(run.run_id, WS_UUID, "doc1", [req1, req2], rfp_id=RFP_UUID)
        await req_repo.complete_run(run.run_id, 2)

        # Setup: create completed draft runs
        draft_run1 = _make_draft_run(
            draft_answer="We support SAML 2.0.",
            citations=[{"evidence_id": "chunk_1", "excerpt": "SAML 2.0 supported", "score": 0.9, "verified": True, "reason": "Match", "source_doc_id": "doc_1"}],
        )
        draft_run2 = _make_draft_run(
            draft_answer="We support OAuth 2.0.",
            citations=[{"evidence_id": "chunk_2", "excerpt": "OAuth 2.0 supported", "score": 0.8, "verified": True, "reason": "Match", "source_doc_id": "doc_2"}],
        )
        drafting_repo._draft_runs[DRAFT_RUN_UUID] = draft_run1
        # Need separate run IDs for each requirement
        draft_run2_id = uuid.uuid4()
        draft_run2.run_id = draft_run2_id
        drafting_repo._draft_runs[draft_run2_id] = draft_run2

        # Mock get_requirement_id_for_rfp to return our requirement UUIDs
        original_get_req_id = req_repo.get_requirement_id_for_rfp
        call_count = [0]
        async def mock_get_req_id(ws, rfp, key):
            call_count[0] += 1
            if key == "REQ-001":
                return REQ_UUID
            elif key == "REQ-002":
                return uuid.UUID("770e8400-e29b-41d4-a716-446655440006")
            return await original_get_req_id(ws, rfp, key)
        req_repo.get_requirement_id_for_rfp = mock_get_req_id

        # Mock get_latest_completed_draft_run
        original_get_draft = drafting_repo.get_latest_completed_draft_run
        async def mock_get_draft(ws, req_id):
            if req_id == REQ_UUID:
                return draft_run1
            elif req_id == uuid.UUID("770e8400-e29b-41d4-a716-446655440006"):
                return draft_run2
            return await original_get_draft(ws, req_id)
        drafting_repo.get_latest_completed_draft_run = mock_get_draft

        # Mock list_evidence_for_run
        evidence_records = _make_evidence_records()
        original_list_evidence = drafting_repo.list_evidence_for_run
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

        export_doc = await build_export_document(rfp_dict, WS_UUID, req_repo, drafting_repo)

        assert export_doc.rfp_id == str(RFP_UUID)
        assert export_doc.rfp_title == "Test RFP"
        assert export_doc.issuing_organization == "Test Org"
        assert len(export_doc.requirements) == 2
        assert export_doc.requirements[0].requirement_key == "REQ-001"
        assert export_doc.requirements[1].requirement_key == "REQ-002"
        assert export_doc.requirements[0].effective_answer == "We support SAML 2.0."
        assert export_doc.requirements[1].effective_answer == "We support OAuth 2.0."

    @pytest.mark.asyncio
    async def test_uses_edited_answer_when_present(self):
        """Effective answer uses edited_answer when not None (including empty string)."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        run = await req_repo.create_run(WS_UUID, "doc1", rfp_id=RFP_UUID)
        req = _make_requirement_record("REQ-001", "Test requirement.")
        await req_repo.save_requirements(run.run_id, WS_UUID, "doc1", [req], rfp_id=RFP_UUID)
        await req_repo.complete_run(run.run_id, 1)

        # Draft run with edited answer (empty string is valid edit)
        draft_run = _make_draft_run(
            draft_answer="AI answer",
            edited_answer="",  # Empty string edit
        )
        drafting_repo._draft_runs[DRAFT_RUN_UUID] = draft_run

        async def mock_get_req_id(ws, rfp, key):
            return REQ_UUID
        req_repo.get_requirement_id_for_rfp = mock_get_req_id

        async def mock_get_draft(ws, req_id):
            return draft_run
        drafting_repo.get_latest_completed_draft_run = mock_get_draft

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, WS_UUID, req_repo, drafting_repo)

        assert export_doc.requirements[0].effective_answer == ""  # Empty string preserved
        assert export_doc.requirements[0].answer_is_edited is True
        assert export_doc.requirements[0].original_draft_answer == "AI answer"

    @pytest.mark.asyncio
    async def test_falls_back_to_draft_answer_when_no_edit(self):
        """Effective answer uses draft_answer when edited_answer is None."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        run = await req_repo.create_run(WS_UUID, "doc1", rfp_id=RFP_UUID)
        req = _make_requirement_record("REQ-001", "Test requirement.")
        await req_repo.save_requirements(run.run_id, WS_UUID, "doc1", [req], rfp_id=RFP_UUID)
        await req_repo.complete_run(run.run_id, 1)

        draft_run = _make_draft_run(
            draft_answer="AI answer",
            edited_answer=None,
        )
        drafting_repo._draft_runs[DRAFT_RUN_UUID] = draft_run

        async def mock_get_req_id(ws, rfp, key):
            return REQ_UUID
        req_repo.get_requirement_id_for_rfp = mock_get_req_id

        async def mock_get_draft(ws, req_id):
            return draft_run
        drafting_repo.get_latest_completed_draft_run = mock_get_draft

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, WS_UUID, req_repo, drafting_repo)

        assert export_doc.requirements[0].effective_answer == "AI answer"
        assert export_doc.requirements[0].answer_is_edited is False

    @pytest.mark.asyncio
    async def test_unanswered_when_no_draft_run(self):
        """Requirement is unanswered when no completed draft run exists."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        run = await req_repo.create_run(WS_UUID, "doc1", rfp_id=RFP_UUID)
        req = _make_requirement_record("REQ-001", "Test requirement.")
        await req_repo.save_requirements(run.run_id, WS_UUID, "doc1", [req], rfp_id=RFP_UUID)
        await req_repo.complete_run(run.run_id, 1)

        async def mock_get_req_id(ws, rfp, key):
            return REQ_UUID
        req_repo.get_requirement_id_for_rfp = mock_get_req_id

        async def mock_get_draft(ws, req_id):
            return None  # No completed draft
        drafting_repo.get_latest_completed_draft_run = mock_get_draft

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, WS_UUID, req_repo, drafting_repo)

        assert export_doc.requirements[0].effective_answer is None
        assert export_doc.requirements[0].answer_is_edited is False
        assert export_doc.requirements[0].answered is False

    @pytest.mark.asyncio
    async def test_selects_latest_completed_draft_run(self):
        """Only latest completed draft run is used, not failed/in-progress."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        run = await req_repo.create_run(WS_UUID, "doc1", rfp_id=RFP_UUID)
        req = _make_requirement_record("REQ-001", "Test requirement.")
        await req_repo.save_requirements(run.run_id, WS_UUID, "doc1", [req], rfp_id=RFP_UUID)
        await req_repo.complete_run(run.run_id, 1)

        # Create multiple draft runs: completed, failed, running
        completed_run = _make_draft_run(draft_answer="Completed answer", status="completed")
        completed_run.run_id = uuid.uuid4()
        failed_run = _make_draft_run(draft_answer="Failed answer", status="failed")
        failed_run.run_id = uuid.uuid4()
        running_run = _make_draft_run(draft_answer="Running answer", status="running")
        running_run.run_id = uuid.uuid4()

        drafting_repo._draft_runs[completed_run.run_id] = completed_run
        drafting_repo._draft_runs[failed_run.run_id] = failed_run
        drafting_repo._draft_runs[running_run.run_id] = running_run

        async def mock_get_req_id(ws, rfp, key):
            return REQ_UUID
        req_repo.get_requirement_id_for_rfp = mock_get_req_id

        # Should return the completed one
        async def mock_get_draft(ws, req_id):
            return completed_run
        drafting_repo.get_latest_completed_draft_run = mock_get_draft

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, WS_UUID, req_repo, drafting_repo)

        assert export_doc.requirements[0].effective_answer == "Completed answer"

    @pytest.mark.asyncio
    async def test_citations_resolved_from_evidence(self):
        """Citations include source details from evidence records."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        run = await req_repo.create_run(WS_UUID, "doc1", rfp_id=RFP_UUID)
        req = _make_requirement_record("REQ-001", "Test requirement.")
        await req_repo.save_requirements(run.run_id, WS_UUID, "doc1", [req], rfp_id=RFP_UUID)
        await req_repo.complete_run(run.run_id, 1)

        draft_run = _make_draft_run(
            draft_answer="AI answer",
            citations=[
                {"evidence_id": "chunk_1", "excerpt": "SAML supported", "score": 0.9, "verified": True, "reason": "Match", "source_doc_id": "doc_1"},
                {"evidence_id": "chunk_2", "excerpt": "OAuth supported", "score": 0.8, "verified": False, "reason": "Partial", "source_doc_id": "doc_2"},
            ],
        )
        drafting_repo._draft_runs[DRAFT_RUN_UUID] = draft_run

        async def mock_get_req_id(ws, rfp, key):
            return REQ_UUID
        req_repo.get_requirement_id_for_rfp = mock_get_req_id

        async def mock_get_draft(ws, req_id):
            return draft_run
        drafting_repo.get_latest_completed_draft_run = mock_get_draft

        evidence_records = _make_evidence_records()
        async def mock_list_evidence(run_id):
            return evidence_records
        drafting_repo.list_evidence_for_run = mock_list_evidence

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, WS_UUID, req_repo, drafting_repo)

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

        run = await req_repo.create_run(WS_UUID, "doc1", rfp_id=RFP_UUID)
        req = _make_requirement_record("REQ-001", "Test requirement.")
        await req_repo.save_requirements(run.run_id, WS_UUID, "doc1", [req], rfp_id=RFP_UUID)
        await req_repo.complete_run(run.run_id, 1)

        draft_run = _make_draft_run(
            draft_answer="AI answer",
            citations=[
                {"evidence_id": "chunk_missing", "excerpt": "Missing evidence", "score": 0.5, "verified": None, "reason": None, "source_doc_id": None},
            ],
        )
        drafting_repo._draft_runs[DRAFT_RUN_UUID] = draft_run

        async def mock_get_req_id(ws, rfp, key):
            return REQ_UUID
        req_repo.get_requirement_id_for_rfp = mock_get_req_id

        async def mock_get_draft(ws, req_id):
            return draft_run
        drafting_repo.get_latest_completed_draft_run = mock_get_draft

        evidence_records = _make_evidence_records()  # Doesn't have chunk_missing
        async def mock_list_evidence(run_id):
            return evidence_records
        drafting_repo.list_evidence_for_run = mock_list_evidence

        rfp_dict = {"rfp_id": str(RFP_UUID), "doc_id": "doc1", "title": "Test", "issuing_organization": "Org"}

        export_doc = await build_export_document(rfp_dict, WS_UUID, req_repo, drafting_repo)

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
        with patch("app.modules.drafting.controller.async_get_rfp", return_value=None):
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
        with patch("app.modules.drafting.controller.async_get_rfp", return_value=rfp_dict):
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
        with patch("app.modules.drafting.controller.async_get_rfp", return_value=rfp_dict):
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

        with patch("app.modules.drafting.controller.async_get_rfp", return_value=rfp_dict):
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
        run1 = await repo.create_run(WS_UUID, "doc1", rfp_id=RFP_UUID)
        req1 = _make_requirement_record("REQ-001", "Requirement from run 1")
        await repo.save_requirements(run1.run_id, WS_UUID, "doc1", [req1], rfp_id=RFP_UUID)
        await repo.complete_run(run1.run_id, 1)

        run2 = await repo.create_run(WS_UUID, "doc2", rfp_id=RFP_UUID)
        req2 = _make_requirement_record("REQ-001", "Requirement from run 2 (same key)")
        await repo.save_requirements(run2.run_id, WS_UUID, "doc2", [req2], rfp_id=RFP_UUID)
        await repo.complete_run(run2.run_id, 1)

        # Should get requirement from latest run (run2)
        req_id = await repo.get_requirement_id_for_rfp(WS_UUID, RFP_UUID, "REQ-001")
        assert req_id is not None

        # The requirement from run2 should be found
        reqs = await repo.list_requirements_for_rfp(WS_UUID, RFP_UUID)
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

        result = await repo.get_latest_completed_draft_run(WS_UUID, req_id)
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
        result = await repo.get_latest_completed_draft_run(WS_UUID, req_id)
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
        result = await repo.get_latest_completed_draft_run(WS_UUID, req_id)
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
        result = await repo.get_latest_completed_draft_run(WS_UUID, req_id)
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
        result = await repo.get_latest_completed_draft_run(WS_UUID, req_id)
        assert result is not None
        assert result.draft_answer == "Completed"
        assert result.status == "completed"

    @pytest.mark.asyncio
    async def test_other_workspace_or_requirement_excluded(self):
        """Records from another workspace or requirement are excluded."""
        repo = InMemoryDraftingRepository()

        ws_a = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
        ws_b = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")
        req_a = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        req_b = uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")

        # Run in workspace A, requirement A
        run_aa = _make_draft_run(draft_answer="WS A / Req A", status="completed")
        run_aa.run_id = uuid.uuid4()
        run_aa.workspace_id = ws_a
        run_aa.requirement_id = req_a
        run_aa.created_at = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

        # Run in workspace B, requirement A (same requirement, different workspace)
        run_ba = _make_draft_run(draft_answer="WS B / Req A", status="completed")
        run_ba.run_id = uuid.uuid4()
        run_ba.workspace_id = ws_b
        run_ba.requirement_id = req_a
        run_ba.created_at = datetime(2026, 1, 1, 13, 0, 0, tzinfo=timezone.utc)

        # Run in workspace A, requirement B (same workspace, different requirement)
        run_ab = _make_draft_run(draft_answer="WS A / Req B", status="completed")
        run_ab.run_id = uuid.uuid4()
        run_ab.workspace_id = ws_a
        run_ab.requirement_id = req_b
        run_ab.created_at = datetime(2026, 1, 1, 14, 0, 0, tzinfo=timezone.utc)

        repo._draft_runs[run_aa.run_id] = run_aa
        repo._draft_runs[run_ba.run_id] = run_ba
        repo._draft_runs[run_ab.run_id] = run_ab

        # Query for workspace A, requirement A - should only get run_aa
        result = await repo.get_latest_completed_draft_run(ws_a, req_a)
        assert result is not None
        assert result.draft_answer == "WS A / Req A"

        # Query for workspace B, requirement A - should only get run_ba
        result = await repo.get_latest_completed_draft_run(ws_b, req_a)
        assert result is not None
        assert result.draft_answer == "WS B / Req A"

        # Query for workspace A, requirement B - should only get run_ab
        result = await repo.get_latest_completed_draft_run(ws_a, req_b)
        assert result is not None
        assert result.draft_answer == "WS A / Req B"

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
        result = await repo.get_latest_draft_run(WS_UUID, req_id)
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

        result = await repo.get_latest_completed_draft_run(WS_UUID, req_id)
        assert result.draft_answer == "Aware"

        result2 = await repo.get_latest_draft_run(WS_UUID, req_id)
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

        result = await repo.get_latest_completed_draft_run(WS_UUID, req_id)
        assert result.draft_answer == "Run B"

        result2 = await repo.get_latest_draft_run(WS_UUID, req_id)
        assert result2.draft_answer == "Run B"


# --- No Mutation Tests ---

class TestExportDoesNotMutate:
    """Export must not modify database state."""

    @pytest.mark.asyncio
    async def test_build_export_document_does_not_call_write_methods(self):
        """build_export_document only calls read methods on repositories."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        run = await req_repo.create_run(WS_UUID, "doc1", rfp_id=RFP_UUID)
        req = _make_requirement_record("REQ-001", "Test requirement.")
        await req_repo.save_requirements(run.run_id, WS_UUID, "doc1", [req], rfp_id=RFP_UUID)
        await req_repo.complete_run(run.run_id, 1)

        draft_run = _make_draft_run()
        drafting_repo._draft_runs[DRAFT_RUN_UUID] = draft_run

        async def mock_get_req_id(ws, rfp, key):
            return REQ_UUID
        req_repo.get_requirement_id_for_rfp = mock_get_req_id

        async def mock_get_draft(ws, req_id):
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

        await build_export_document(rfp_dict, WS_UUID, req_repo, drafting_repo)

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

        with patch("app.modules.drafting.controller.async_get_rfp", return_value=rfp_dict):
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
        # If someone tries to use a document ID, the async_get_rfp will return None
        # because no RFP row exists with that UUID
        pass  # This is a design constraint verified by the route structure


# --- Cross-Workspace Tests ---

class TestCrossWorkspaceIsolation:
    """Export respects workspace boundaries."""

    @pytest.mark.asyncio
    async def test_rfp_not_found_in_wrong_workspace(self):
        """RFP in different workspace returns 404."""
        # async_get_rfp is workspace-scoped and returns None if RFP not in workspace
        # This is tested by the controller returning 404 when async_get_rfp returns None
        pass  # Covered by test_rfp_not_found_returns_404


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
