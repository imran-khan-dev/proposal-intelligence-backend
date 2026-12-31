from datetime import datetime
from typing import Any, List, Optional

from pydantic import BaseModel, Field, field_validator


def _is_blank(value: str) -> bool:
    return not value or not value.strip()


def _normalize_criterion(item: Any) -> str:
    """Normalize a single evaluation-criteria entry to a string.

    Accepts plain strings unchanged. Accepts dictionaries that contain a
    valid string ``criterion`` key (or, as a compatibility fallback, a
    valid string ``name`` key) and extracts that string. ``criterion``
    takes precedence when both are present. Rejects any other shape with a
    clear error so malformed provider responses are not silently discarded.
    Blank strings (empty or whitespace-only) are rejected because they
    carry no usable criterion information.
    """
    if isinstance(item, str):
        if _is_blank(item):
            raise ValueError(
                "evaluation_criteria entries must be non-blank strings"
            )
        return item
    if isinstance(item, dict):
        criterion = item.get("criterion")
        if criterion is None:
            criterion = item.get("name")
        if not isinstance(criterion, str) or _is_blank(criterion):
            raise ValueError(
                "evaluation_criteria dictionary entries must contain a "
                "non-blank string 'criterion' key (or 'name' key)"
            )
        return criterion
    raise ValueError(
        f"evaluation_criteria entries must be strings or criterion objects, "
        f"got {type(item).__name__}"
    )


class RFPAnalysis(BaseModel):
    title: Optional[str] = None
    client: Optional[str] = None
    deadline: Optional[str] = None
    budget: Optional[str] = None
    requirements: list[str] = []
    deliverables: list[str] = []
    evaluation_criteria: list[str] = []
    submission_requirements: list[str] = []

    @field_validator("evaluation_criteria", mode="before")
    @classmethod
    def _normalize_evaluation_criteria(cls, value: Any) -> Any:
        if not isinstance(value, list):
            raise ValueError("evaluation_criteria must be a list")
        return [_normalize_criterion(item) for item in value]


class RfpAnalyzeResponse(BaseModel):
    """Response body for POST /api/rfp/analyze."""

    rfp_id: str = Field(..., description="RFP identifier")
    doc_id: str = Field(..., description="Backing document ID")
    analysis: RFPAnalysis = Field(..., description="Structured RFP analysis")
    status: str = Field(..., description="RFP lifecycle status")
    processing_status: str = Field(..., description="Analysis pipeline status")


class RfpResponse(BaseModel):
    """Response body for RFP detail retrieval."""

    rfp_id: str = Field(..., description="RFP identifier")
    doc_id: str = Field(..., description="Backing document ID")
    title: Optional[str] = Field(None, description="RFP title")
    issuing_organization: Optional[str] = Field(
        None, description="Issuing organization"
    )
    status: str = Field(..., description="RFP lifecycle status")
    processing_status: str = Field(
        ..., description="Analysis pipeline status"
    )
    trashed_at: Optional[datetime] = Field(
        None, description="UTC timestamp when the RFP was trashed"
    )
    retention_expires_at: Optional[datetime] = Field(
        None, description="UTC timestamp when trash retention expires"
    )
    permanently_deleted_at: Optional[datetime] = Field(
        None, description="UTC timestamp when the RFP was permanently deleted"
    )


class RfpListResponse(BaseModel):
    """Response body for GET /api/rfp."""

    rfps: List[RfpResponse] = Field(
        default_factory=list, description="RFPs"
    )


class RfpUploadResponse(BaseModel):
    """Response body for POST /api/rfp."""

    rfp_id: str = Field(..., description="RFP identifier")
    doc_id: str = Field(..., description="Backing document ID")
    status: str = Field(..., description="RFP lifecycle status")
    processing_status: str = Field(
        ..., description="Analysis pipeline status"
    )
    chunk_count: int = Field(
        ..., description="Number of chunks ingested into the vector store"
    )


class RfpTrashResponse(BaseModel):
    """Response body for DELETE /api/rfp/{rfp_id}."""

    rfp_id: str = Field(..., description="RFP identifier")
    doc_id: str = Field(..., description="Backing document ID")
    trashed: bool = Field(
        ..., description="True when the RFP was newly trashed; False when already trashed"
    )
    status: str = Field(..., description="RFP lifecycle status after the operation")
    processing_status: str = Field(
        ..., description="Analysis pipeline status (preserved)"
    )
    trashed_at: Optional[datetime] = Field(
        None, description="UTC timestamp when the RFP was trashed"
    )
    retention_expires_at: Optional[datetime] = Field(
        None, description="UTC timestamp when trash retention expires"
    )


class RfpRestoreResponse(BaseModel):
    """Response body for POST /api/rfp/{rfp_id}/restore."""

    rfp_id: str = Field(..., description="RFP identifier")
    doc_id: str = Field(..., description="Backing document ID")
    restored: bool = Field(
        ..., description="True when the RFP was newly restored; False when already active"
    )
    status: str = Field(..., description="RFP lifecycle status after the operation")
    processing_status: str = Field(
        ..., description="Analysis pipeline status (preserved)"
    )
    trashed_at: Optional[datetime] = Field(
        None, description="UTC timestamp when the RFP was trashed (cleared on restore)"
    )
    retention_expires_at: Optional[datetime] = Field(
        None, description="UTC timestamp when trash retention expires (cleared on restore)"
    )
    permanently_deleted_at: Optional[datetime] = Field(
        None, description="UTC timestamp when the RFP was permanently deleted"
    )


class RfpPermanentDeleteResponse(BaseModel):
    """Response body for DELETE /api/rfp/{rfp_id}/permanent."""

    rfp_id: str = Field(..., description="RFP identifier")
    doc_id: str = Field(..., description="Backing document ID")
    deleted: bool = Field(
        ..., description="True when the RFP was permanently deleted"
    )
