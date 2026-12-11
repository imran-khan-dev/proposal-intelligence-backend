from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class RFPAnalysis(BaseModel):
    title: Optional[str] = None
    client: Optional[str] = None
    deadline: Optional[str] = None
    budget: Optional[str] = None
    requirements: list[str] = []
    deliverables: list[str] = []
    evaluation_criteria: list[str] = []
    submission_requirements: list[str] = []


class RfpAnalyzeResponse(BaseModel):
    """Response body for POST /api/rfp/analyze."""

    rfp_id: str = Field(..., description="RFP identifier")
    doc_id: str = Field(..., description="Backing document ID")
    analysis: RFPAnalysis = Field(..., description="Structured RFP analysis")
    status: str = Field(..., description="RFP lifecycle status")
    processing_status: str = Field(..., description="Analysis pipeline status")
    workspace_id: Optional[str] = Field(
        None, description="Workspace the RFP belongs to"
    )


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
    workspace_id: Optional[str] = Field(
        None, description="Workspace the RFP belongs to"
    )


class RfpListResponse(BaseModel):
    """Response body for GET /api/rfp."""

    rfps: List[RfpResponse] = Field(
        default_factory=list, description="RFPs in the requested workspace"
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
    workspace_id: Optional[str] = Field(
        None, description="Workspace the RFP belongs to"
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
    workspace_id: Optional[str] = Field(
        None, description="Workspace the RFP belongs to"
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
    workspace_id: Optional[str] = Field(
        None, description="Workspace the RFP belongs to"
    )


class RfpPermanentDeleteResponse(BaseModel):
    """Response body for DELETE /api/rfp/{rfp_id}/permanent."""

    rfp_id: str = Field(..., description="RFP identifier")
    doc_id: str = Field(..., description="Backing document ID")
    deleted: bool = Field(
        ..., description="True when the RFP was permanently deleted"
    )
    workspace_id: Optional[str] = Field(
        None, description="Workspace the RFP belonged to"
    )
