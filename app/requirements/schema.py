"""Pydantic schemas for the requirements module (API + persistence records)."""

from typing import List, Optional, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.requirements.classification import (
    RequirementCategory,
    RequirementModality,
)


class SourceRef(BaseModel):
    """A structured source reference for an extracted item.

    Captures where an item was found in the source document, derived from
    original document elements (never LLM-generated offsets).
    """

    page_number: Optional[int] = Field(
        None, description="1-based page number where the item was found"
    )
    section_title: Optional[str] = Field(
        None, description="Section title where the item was found"
    )
    section_path: Optional[str] = Field(
        None, description="Dotted section path where the item was found"
    )
    character_start: Optional[int] = Field(
        None, description="Absolute character start offset"
    )
    character_end: Optional[int] = Field(
        None, description="Absolute character end offset"
    )
    element_text: Optional[str] = Field(
        None, description="Original element text where the item was found"
    )


class ExtractRequest(BaseModel):
    """Request body for POST /api/requirements/extract."""

    doc_id: str = Field(
        ..., min_length=1, description="Ingested document ID to extract from"
    )


class RequirementRecord(BaseModel):
    """A persisted requirement with its source reference."""

    requirement_key: str = Field(..., description="Stable requirement identifier")
    doc_id: str = Field(..., description="Source document ID")
    text: str = Field(..., description="Original requirement text")
    section_title: Optional[str] = Field(None, description="Section title")
    section_path: Optional[str] = Field(None, description="Dotted section path")
    page_number: Optional[int] = Field(
        None, description="1-based page number"
    )
    character_start: Optional[int] = Field(
        None, description="Absolute start offset"
    )
    character_end: Optional[int] = Field(
        None, description="Absolute end offset"
    )
    modality: RequirementModality = Field(..., description="Bindingness")
    category: RequirementCategory = Field(..., description="Category")
    item_type: Optional[str] = Field(
        None, description="Type of extracted item: requirement | deliverable | submission_requirement | evaluation_criterion"
    )
    cross_references: List[str] = Field(
        default_factory=list, description="Referenced sections/ids"
    )
    source_references: List[SourceRef] = Field(
        default_factory=list,
        description="All source locations where this item appeared",
    )
    confidence: float = Field(..., description="Confidence in [0, 1]")
    uncertainty_notes: List[str] = Field(
        default_factory=list, description="Uncertainty notes"
    )
    extraction_method: str = Field(..., description="rule | llm | hybrid")


class SourceReference(BaseModel):
    """Where a requirement lives in the source document."""

    doc_id: str = Field(..., description="Source document ID")
    source_filename: Optional[str] = Field(
        None, description="Original filename of the source document"
    )
    page_number: Optional[int] = Field(
        None, description="1-based page number"
    )
    character_start: Optional[int] = Field(
        None, description="Absolute start offset"
    )
    character_end: Optional[int] = Field(
        None, description="Absolute end offset"
    )


class RequirementDetailResponse(BaseModel):
    """A requirement together with its source reference."""

    requirement: RequirementRecord = Field(...)
    source: SourceReference = Field(...)


class RequirementListResponse(BaseModel):
    """Response body for GET /api/requirements/{doc_id}."""

    doc_id: str = Field(..., description="Document ID")
    requirements: List[RequirementRecord] = Field(
        default_factory=list, description="Extracted requirements"
    )


class RfpRequirementsListResponse(BaseModel):
    """Response body for GET /api/rfps/{rfp_id}/requirements.

    Returns items from the active RequirementSet version, including set
    metadata (requirement_set_id, version) needed for optimistic locking
    on subsequent save requests.  Item fields (origin, id, position,
    source_requirement_id, is_deleted) enable round-trip editing and saving.
    """

    rfp_id: str = Field(..., description="RFP identifier")
    requirement_set_id: Optional[UUID] = Field(
        None, description="Active RequirementSet identifier (null if no active set)"
    )
    version: int = Field(..., description="Active RequirementSet version")
    requirements: List[RequirementSetItemResponse] = Field(
        default_factory=list,
        description="Active RequirementSet items (non-deleted)",
    )


class ExtractionStatusResponse(BaseModel):
    """Response body for GET /api/requirements/{doc_id}/status."""

    doc_id: str = Field(..., description="Document ID")
    run_id: Optional[str] = Field(
        None, description="Most recent extraction run identifier"
    )
    status: str = Field(..., description="pending | running | completed | failed")
    requirement_count: int = Field(
        ..., description="Number of requirements in the run"
    )
    errors: List[str] = Field(
        default_factory=list, description="Errors / warnings from the run"
    )


class ExtractResponse(BaseModel):
    """Response body for POST /api/requirements/extract."""

    doc_id: str = Field(..., description="Document ID")
    run_id: str = Field(..., description="Extraction run identifier")
    status: str = Field(..., description="Run status")
    requirement_count: int = Field(
        ..., description="Number of requirements extracted"
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Parser / extraction warnings (e.g. empty pages)",
    )


class ExtractionRunRecord(BaseModel):
    """Internal record of an extraction run."""

    run_id: str
    doc_id: str
    rfp_id: Optional[str] = None
    status: str
    requirement_count: int
    errors: List[str] = Field(default_factory=list)


class RequirementSetItemInput(BaseModel):
    """Input for one item in a bulk save request."""

    requirement_key: str = Field(
        ...,
        min_length=1,
        description="Stable requirement identifier (req-... for AI, usr-... for user-added)",
    )
    text: str = Field(
        ..., min_length=1, description="Requirement text"
    )
    modality: RequirementModality = Field(..., description="Bindingness")
    category: RequirementCategory = Field(..., description="Category")
    item_type: Optional[str] = Field(
        None, description="Type of extracted item"
    )
    source_references: List[SourceRef] = Field(
        default_factory=list,
        description="Source locations where this item appeared",
    )
    origin: Literal["ai_extracted", "user_added"] = Field(
        ...,
        description="Provenance: ai_extracted or user_added",
    )
    source_requirement_id: Optional[UUID] = Field(
        None,
        description="Original Requirement row ID (only for ai_extracted items)",
    )
    position: int = Field(
        0, description="Display order position within the set"
    )
    is_deleted: bool = Field(
        False, description="Soft-delete flag (retained in version history)"
    )


class RequirementSetItemResponse(BaseModel):
    """Response representation of one requirement set item."""

    id: UUID
    requirement_key: str
    text: str
    modality: RequirementModality
    category: RequirementCategory
    item_type: Optional[str]
    source_references: List[SourceRef]
    origin: str
    source_requirement_id: Optional[UUID]
    position: int
    is_deleted: bool
    created_at: str


class RequirementSetResponse(BaseModel):
    """Response representation of a requirement set version."""

    requirement_set_id: UUID
    rfp_id: UUID
    version: int
    is_active: bool
    item_count: int
    source_extraction_run_id: Optional[UUID]
    created_at: str
    items: List[RequirementSetItemResponse] = Field(default_factory=list)


class BulkSaveRequest(BaseModel):
    """Request body for POST /api/rfp/{rfp_id}/requirements:save."""

    expected_version: int = Field(
        ...,
        description="Current active set version for optimistic locking",
    )
    items: List[RequirementSetItemInput] = Field(
        ...,
        min_length=1,
        description="Complete desired state of the requirement set",
    )


class BulkSaveResponse(BaseModel):
    """Response body for POST /api/rfp/{rfp_id}/requirements:save."""

    requirement_set_id: UUID
    rfp_id: UUID
    version: int
    is_active: bool
    item_count: int
    created_at: str
    items: List[RequirementSetItemResponse] = Field(default_factory=list)


class NoOpSaveResponse(BaseModel):
    """Response when an identical save creates no new version."""

    requirement_set_id: UUID
    rfp_id: UUID
    version: int
    is_active: bool
    item_count: int
    created_at: str
    no_op: bool = True
    items: List[RequirementSetItemResponse] = Field(default_factory=list)


class ConflictResponse(BaseModel):
    """Response when expected_version is stale."""

    detail: str
    current_version: int
    current_version_id: UUID
