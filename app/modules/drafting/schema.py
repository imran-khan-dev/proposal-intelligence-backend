"""Pydantic schemas for the drafting module (API + persistence records)."""

from typing import List, Optional
from uuid import UUID
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


# API-level integrity representation for legacy drafts.
LEGACY_UNVERIFIED = "legacy_unverified"


class SourceDocumentStatus(str, Enum):
    """Current availability status of a source document.

    This is resolved at response time by looking up the stable
    ``Document.doc_id`` (not the Document UUID).

    Known limitation: if a document is permanently deleted and another document
    is later ingested with the same ``doc_id``, historical
    citations may resolve to the replacement document's current status.
    This does not mean the original source has been restored.
    """

    ACTIVE = "active"
    TRASHED = "trashed"
    PERMANENTLY_DELETED = "permanently_deleted"
    UNKNOWN = "unknown"


class EvidencePassageResponse(BaseModel):
    """A retrieved evidence passage with score and source references."""

    text: str = Field(..., description="The evidence passage text")
    score: float = Field(..., description="Similarity score (0.0 to 1.0)")
    rank: int = Field(..., description="Rank in retrieval results (1-based)")
    source_doc_id: str = Field(..., description="Source document ID in company knowledge base")
    source_filename: Optional[str] = Field(None, description="Original filename")
    chunk_id: Optional[str] = Field(None, description="Chunk ID in vector store")
    chunk_index: Optional[int] = Field(None, description="Chunk index within document")
    page_number: Optional[int] = Field(None, description="Page number (1-based)")
    character_start: Optional[int] = Field(None, description="Absolute character start offset")
    character_end: Optional[int] = Field(None, description="Absolute character end offset")
    section_path: Optional[str] = Field(None, description="Section path (e.g., '3.2.1')")


class EvidenceCitationResponse(BaseModel):
    """A citation linking draft text to an evidence passage."""

    evidence_id: str = Field(..., description="Evidence passage ID (chunk_id)")
    excerpt: str = Field(..., description="Exact excerpt from evidence used")
    score: float = Field(..., description="Similarity score of the evidence")


class CitationVerificationResponse(BaseModel):
    """Independent per-citation verification outcome (M3.3)."""

    evidence_id: str = Field(..., description="Citation evidence ID (chunk_id)")
    excerpt: str = Field(..., description="Cited excerpt")
    verified: bool = Field(..., description="Whether all verification checks passed")
    reason: str = Field(..., description="Concise verification reason")
    source_doc_id: Optional[str] = Field(None, description="Matched source document ID")
    source_document_status: Optional[SourceDocumentStatus] = Field(
        None,
        description=(
            "Current availability of the source document. "
            "Resolved via stable Document.doc_id. "
            "Known limitation: if a document is permanently deleted and another "
            "is later ingested with the same doc_id, historical "
            "citations may resolve to the replacement document's status. "
            "This does not mean the original source has been restored."
        ),
    )


class RequirementDraftResponse(BaseModel):
    """A draft response for a single requirement with evidence citations.

    ``draft_answer`` is the original AI-generated answer. ``edited_answer`` is
    the user's manually edited answer, when present.

    ``integrity``, ``composed_answer``, ``composed_segments``,
    ``excluded_claims``, ``review_notes``, ``claim_semantic_results``,
    ``citations``, ``citation_verifications``, and the compliance metadata all
    describe the original generated answer and its generation-time verification.
    Manual editing does not re-verify or re-assess the edited text.

    ``answer_is_edited`` indicates whether the user has provided a manual edit.
    """

    requirement_id: Optional[UUID] = Field(
        None, description="Database UUID of the requirement (null for user-added items)"
    )
    requirement_key: str = Field(..., description="Stable requirement identifier")
    requirement_text: str = Field(..., description="Original requirement text")
    draft_answer: Optional[str] = Field(None, description="Original AI-generated draft answer (null if no evidence)")
    # Composed answer metadata (M6.5.3.2) - always equals draft_answer for new drafts.
    composed_answer: Optional[str] = Field(None, description="Deterministically composed answer (equals draft_answer)")
    composed_segments: List[dict] = Field(
        default_factory=list,
        description="Composed segments with claim text and evidence IDs",
    )
    integrity: Optional[str] = Field(
        None,
        description=(
            "Composition integrity: fully_composed|partially_composed|no_supported_content|"
            "verification_incomplete|legacy_unverified. Null for pre-M6.5.3.2 drafts."
        ),
    )
    excluded_claims: List[dict] = Field(
        default_factory=list, description="Claims excluded from composition with reasons"
    )
    review_notes: List[str] = Field(
        default_factory=list, description="Review notes from composition"
    )
    claim_semantic_results: List[dict] = Field(
        default_factory=list, description="Semantic verification results for each claim"
    )
    edited_answer: Optional[str] = Field(
        None, description="User's manually edited answer (separate from AI draft)"
    )
    answer_is_edited: bool = Field(
        False, description="True if user has provided a manual edit (edited_answer is not None)"
    )
    citations: List[EvidenceCitationResponse] = Field(default_factory=list, description="Evidence citations")
    evidence_found: bool = Field(..., description="Whether supporting evidence was found")
    uncertainty: str = Field(..., description="Uncertainty level: supported|weak|none|conflicting")
    uncertainty_notes: List[str] = Field(default_factory=list, description="Notes about gaps or conflicts")
    citation_verifications: List[CitationVerificationResponse] = Field(
        default_factory=list,
        description="Independent per-citation verification results (M3.3)",
    )
    compliance_status: Optional[str] = Field(
        None,
        description="AI-assessed requirement compliance: compliant|partially_compliant|non_compliant|needs_review",
    )
    compliance_rationale: Optional[str] = Field(
        None, description="Concise rationale for the AI compliance status"
    )


class DraftGenerationRunRecord(BaseModel):
    """Record of a draft generation run."""

    run_id: UUID = Field(..., description="Draft generation run ID")
    requirement_id: Optional[UUID] = Field(
        None, description="Requirement UUID (nullable for user-added items)"
    )
    requirement_set_item_id: Optional[UUID] = Field(
        None, description="RequirementSetItem UUID (new drafts from active set)"
    )
    requirement_text_snapshot: Optional[str] = Field(
        None, description="Exact requirement text used at generation time"
    )
    requirement_set_id: Optional[UUID] = Field(
        None, description="RequirementSet UUID this draft belongs to"
    )
    requirement_set_version: Optional[int] = Field(
        None, description="RequirementSet version this draft belongs to"
    )
    retrieval_run_id: Optional[UUID] = Field(None, description="Linked evidence retrieval run ID")
    draft_answer: Optional[str] = Field(None, description="Generated draft answer")
    # Composed answer metadata (M6.5.3.2) - equals draft_answer for new drafts.
    composed_answer: Optional[str] = Field(None, description="Deterministically composed answer (equals draft_answer)")
    citations: List[dict] = Field(default_factory=list, description="Evidence citations")
    evidence_found: bool = Field(..., description="Whether evidence was found")
    uncertainty: str = Field(..., description="Uncertainty level")
    uncertainty_notes: List[str] = Field(default_factory=list, description="Uncertainty notes")
    compliance_status: Optional[str] = Field(
        None, description="compliant|partially_compliant|non_compliant|needs_review"
    )
    compliance_rationale: Optional[str] = Field(None, description="Assessment rationale")
    # User's manually edited answer (separate from AI-generated draft_answer).
    edited_answer: Optional[str] = Field(None, description="User's manually edited answer")
    # Composed answer metadata (M6.5.3.2)
    composed_segments: List[dict] = Field(default_factory=list, description="Composed segments")
    integrity: Optional[str] = Field(None, description="Composition integrity")
    excluded_claims: List[dict] = Field(default_factory=list, description="Excluded claims")
    review_notes: List[str] = Field(default_factory=list, description="Review notes")
    claim_semantic_results: List[dict] = Field(default_factory=list, description="Semantic results")
    status: str = Field(..., description="pending|running|completed|failed")
    errors: List[str] = Field(default_factory=list, description="Errors from the run")
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: datetime = Field(..., description="Last update timestamp")
    evaluation_run_id: Optional[UUID] = Field(None, description="Parent evaluation run ID")


class EvidenceRetrievalRunRecord(BaseModel):
    """Record of an evidence retrieval run."""

    run_id: UUID = Field(..., description="Evidence retrieval run ID")
    requirement_id: Optional[UUID] = Field(
        None, description="Requirement UUID (nullable for user-added items)"
    )
    requirement_set_item_id: Optional[UUID] = Field(
        None, description="RequirementSetItem UUID (new runs from active set)"
    )
    requirement_text_snapshot: Optional[str] = Field(
        None, description="Exact requirement text used at retrieval time"
    )
    requirement_set_id: Optional[UUID] = Field(
        None, description="RequirementSet UUID this run belongs to"
    )
    requirement_set_version: Optional[int] = Field(
        None, description="RequirementSet version this run belongs to"
    )
    query_text: str = Field(..., description="The search query used")
    status: str = Field(..., description="pending|running|completed|failed")
    evidence_count: int = Field(..., description="Number of evidence passages retrieved")
    errors: List[str] = Field(default_factory=list, description="Errors from the run")
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: datetime = Field(..., description="Last update timestamp")
    evaluation_run_id: Optional[UUID] = Field(None, description="Parent evaluation run ID")


def apply_legacy_integrity_fallback(record: DraftGenerationRunRecord) -> DraftGenerationRunRecord:
    """Return a copy of the record with LEGACY_UNVERIFIED fallback for None integrity.

    Preserves all non-null integrity values exactly. Legacy draft records with
    NULL integrity in the database are represented as legacy_unverified in the
    API response, both at the requirement level and in the nested draft_run.
    """
    if record.integrity is None:
        return record.model_copy(update={"integrity": LEGACY_UNVERIFIED})
    return record


class EvidenceRecordResponse(BaseModel):
    """A persisted evidence record."""

    id: UUID = Field(..., description="Evidence record ID")
    run_id: UUID = Field(..., description="Retrieval run ID")
    source_doc_id: str = Field(..., description="Source document ID")
    source_filename: Optional[str] = Field(None, description="Original filename")
    chunk_id: Optional[str] = Field(None, description="Chunk ID")
    chunk_index: Optional[int] = Field(None, description="Chunk index")
    page_number: Optional[int] = Field(None, description="Page number")
    character_start: Optional[int] = Field(None, description="Character start offset")
    character_end: Optional[int] = Field(None, description="Character end offset")
    section_path: Optional[str] = Field(None, description="Section path")
    text: str = Field(..., description="Evidence passage text")
    score: float = Field(..., description="Similarity score")
    rank: int = Field(..., description="Rank in retrieval results")
    created_at: datetime = Field(..., description="Creation timestamp")


# Request/Response models for API endpoints

class StartDraftingRequest(BaseModel):
    """Request to start drafting for an extracted RFP's requirements."""

    doc_id: str = Field(..., min_length=1, description="Document ID that was extracted")
    top_k: int = Field(5, ge=1, le=20, description="Max evidence passages per requirement")


class StartDraftingResponse(BaseModel):
    """Response after starting drafting for all requirements of a document."""

    doc_id: str = Field(..., description="Document ID")
    requirements_processed: int = Field(..., description="Number of requirements drafted")
    evidence_runs_created: int = Field(..., description="Number of evidence retrieval runs created")
    draft_runs_created: int = Field(..., description="Number of draft generation runs created")
    status: str = Field(..., description="Overall status: completed|partial_failure")
    errors: List[str] = Field(default_factory=list, description="Any errors encountered")
    evaluation_run_id: Optional[UUID] = Field(None, description="Parent evaluation run ID for first-class RFP drafting")


class DraftListResponse(BaseModel):
    """List of drafts for a document's requirements."""

    doc_id: str = Field(..., description="Document ID")
    drafts: List[RequirementDraftResponse] = Field(default_factory=list, description="Draft responses")


class SingleDraftResponse(BaseModel):
    """Single requirement draft with full details."""

    requirement: RequirementDraftResponse = Field(...)
    retrieval_query: str = Field(..., description="The query used for evidence retrieval")
    evidence_passages: List[EvidencePassageResponse] = Field(default_factory=list, description="Retrieved evidence")
    retrieval_run: Optional[EvidenceRetrievalRunRecord] = Field(None, description="Retrieval run record")
    draft_run: Optional[DraftGenerationRunRecord] = Field(None, description="Draft generation run record")


class DraftingStatusResponse(BaseModel):
    """Processing status for a document's drafting."""

    doc_id: str = Field(..., description="Document ID")
    requirements_total: int = Field(..., description="Total requirements for this document")
    evidence_runs_completed: int = Field(..., description="Completed evidence retrieval runs")
    draft_runs_completed: int = Field(..., description="Completed draft generation runs")
    evidence_runs_failed: int = Field(..., description="Failed evidence retrieval runs")
    draft_runs_failed: int = Field(..., description="Failed draft generation runs")
    overall_status: str = Field(..., description="pending|running|completed|failed|partial")


class EditAnswerRequest(BaseModel):
    """Request to manually edit an AI-generated answer."""

    edited_answer: str = Field(..., min_length=1, description="User's edited answer")


class EditAnswerResponse(BaseModel):
    """Response after saving a manually edited answer.

    Returns the original composition and verification metadata unchanged.
    Manual editing does not re-verify or re-assess the edited text.

    ``answer_is_edited`` indicates whether the user has provided a manual edit.
    """

    requirement_id: UUID = Field(..., description="Database UUID of the requirement")
    requirement_key: str = Field(..., description="Stable requirement identifier")
    edited_answer: Optional[str] = Field(None, description="Saved edited answer")
    updated_at: datetime = Field(..., description="Last update timestamp")
    draft_answer: Optional[str] = Field(None, description="Original AI-generated draft answer")
    composed_answer: Optional[str] = Field(None, description="Deterministically composed answer")
    composed_segments: List[dict] = Field(default_factory=list, description="Composed segments")
    integrity: Optional[str] = Field(None, description="Composition integrity")
    excluded_claims: List[dict] = Field(default_factory=list, description="Excluded claims")
    review_notes: List[str] = Field(default_factory=list, description="Review notes")
    claim_semantic_results: List[dict] = Field(default_factory=list, description="Semantic results")
    answer_is_edited: bool = Field(
        False, description="True if user has provided a manual edit (edited_answer is not None)"
    )
