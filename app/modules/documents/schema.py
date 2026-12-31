"""Pydantic schemas for the documents module."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class DocumentIngestResponse(BaseModel):
    """Response body for POST /api/documents/ingest."""

    doc_id: str = Field(
        ..., description="Document ID used for ingestion"
    )
    chunk_count: int = Field(
        ..., description="Number of chunks created and stored"
    )
    message: str = Field(
        ..., description="Human-readable status message"
    )


class DocumentIngestResult(BaseModel):
    """Per-file result for bulk document ingestion."""

    filename: str = Field(..., description="Original uploaded filename")
    doc_id: Optional[str] = Field(
        None, description="Document ID (null if ingestion failed before ID creation)"
    )
    chunk_count: int = Field(0, description="Number of chunks created and stored")
    status: str = Field(..., description="Processing status: completed or failed")
    error: Optional[str] = Field(None, description="Error message when status is failed")


class DocumentBulkIngestResponse(BaseModel):
    """Response body for bulk document ingestion."""

    results: List[DocumentIngestResult] = Field(
        default_factory=list, description="Per-file ingestion results in upload order"
    )
class DocumentChunkResponse(BaseModel):
    """A stored chunk together with its source reference."""

    chunk_id: str = Field(..., description="Stored chunk identifier")
    document_id: str = Field(..., description="Parent document ID")
    doc_id: str = Field(..., description="Document ID used at ingestion")
    chunk_index: int = Field(..., description="Index of the chunk within the document")
    text: str = Field(..., description="Chunk text")
    page_number: Optional[int] = Field(
        None, description="1-based page number the chunk originates from"
    )
    character_start: Optional[int] = Field(
        None, description="Absolute character offset (inclusive) in the source document"
    )
    character_end: Optional[int] = Field(
        None, description="Absolute character offset (exclusive) in the source document"
    )
    section_path: Optional[str] = Field(
        None, description="Dotted section path, when available"
    )
    source_filename: Optional[str] = Field(
        None, description="Original filename of the source document"
    )


class DocumentResponse(BaseModel):
    """Metadata for an ingested document."""

    doc_id: str = Field(..., description="Document ID used at ingestion")
    source_filename: Optional[str] = Field(
        None, description="Original filename of the source document"
    )
    source_type: Optional[str] = Field(
        None,
        description="Document source type (e.g. 'rfp' or 'company_knowledge')",
    )
    title: Optional[str] = Field(None, description="Document title")
    chunk_count: int = Field(..., description="Number of chunks stored")
    pages: List[int] = Field(
        default_factory=list,
        description="1-based page numbers present in the document",
    )


class DocumentListResponse(BaseModel):
    """Response body for GET /api/documents."""

    documents: List[DocumentResponse] = Field(
        default_factory=list, description="Ingested documents in scope"
    )


class ChunkListResponse(BaseModel):
    """Response body for GET /api/documents/{doc_id}/chunks."""

    doc_id: str = Field(..., description="Document ID")
    chunks: List[DocumentChunkResponse] = Field(
        default_factory=list, description="Stored chunks with source references"
    )


class DocumentTrashResponse(BaseModel):
    """Response body for DELETE /api/documents/{doc_id}."""

    doc_id: str = Field(..., description="Document ID")
    trashed: bool = Field(
        ...,
        description="True when the document was newly trashed; False when it was already trashed",
    )
    lifecycle_status: str = Field(
        ..., description="Document lifecycle status after the operation"
    )
    trashed_at: Optional[datetime] = Field(
        None, description="UTC timestamp when the document was trashed"
    )
    retention_expires_at: Optional[datetime] = Field(
        None, description="UTC timestamp when the trash retention expires"
    )


class DocumentRestoreResponse(BaseModel):
    """Response body for POST /api/documents/{doc_id}/restore."""

    doc_id: str = Field(..., description="Document ID")
    restored: bool = Field(
        ...,
        description="True when the document was newly restored; False when it was already active",
    )
    lifecycle_status: str = Field(
        ..., description="Document lifecycle status after the operation"
    )
    trashed_at: Optional[datetime] = Field(
        None, description="UTC timestamp when the document was trashed"
    )
    retention_expires_at: Optional[datetime] = Field(
        None, description="UTC timestamp when the trash retention expires"
    )
    permanently_deleted_at: Optional[datetime] = Field(
        None, description="UTC timestamp when the document was permanently deleted"
    )


class DocumentPermanentDeleteResponse(BaseModel):
    """Response body for DELETE /api/documents/{doc_id}/permanent."""

    doc_id: str = Field(..., description="Document ID")
    deleted: bool = Field(
        ...,
        description="True when the document was permanently deleted",
    )
