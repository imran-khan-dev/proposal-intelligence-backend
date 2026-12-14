"""HTTP routes for document ingestion and queries."""

from typing import List, Optional, Union

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.modules.documents.controller import (
    get_document_chunks_controller,
    get_document_controller,
    ingest_document_controller,
    ingest_documents_controller,
    list_documents_controller,
    permanently_delete_document_controller,
    restore_document_controller,
    trash_document_controller,
)
from app.modules.documents.schema import (
    ChunkListResponse,
    DocumentBulkIngestResponse,
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentPermanentDeleteResponse,
    DocumentRestoreResponse,
    DocumentTrashResponse,
)

router = APIRouter(tags=["documents"])


@router.post("/ingest", response_model=Union[DocumentIngestResponse, DocumentBulkIngestResponse])
async def ingest_document_route(
    file: Optional[UploadFile] = File(None),
    files: Optional[List[UploadFile]] = File(None),
):
    """Upload and ingest one or more documents."""
    if file is None and (files is None or len(files) == 0):
        raise HTTPException(status_code=400, detail="Either 'file' or 'files' must be provided")
    if file is not None and files is not None:
        raise HTTPException(status_code=400, detail="Provide either 'file' or 'files', not both")
    if files is not None and len(files) == 0:
        raise HTTPException(status_code=400, detail="'files' must not be empty")

    if file is not None:
        return await ingest_document_controller(file)
    return await ingest_documents_controller(files)


@router.get("", response_model=DocumentListResponse)
async def list_documents_route() -> DocumentListResponse:
    """List ingested documents."""
    return await list_documents_controller()


@router.get("/{doc_id}", response_model=dict)
async def get_document_route(doc_id: str):
    """Get metadata for a single ingested document."""
    return await get_document_controller(doc_id)


@router.get("/{doc_id}/chunks", response_model=ChunkListResponse)
async def get_document_chunks_route(doc_id: str) -> ChunkListResponse:
    """Get all chunks for a document with their source references."""
    return await get_document_chunks_controller(
        doc_id)


@router.delete("/{doc_id}", response_model=DocumentTrashResponse)
async def trash_document_route(doc_id: str) -> DocumentTrashResponse:
    """Trash an active company document.

    Delegates to the service layer; the document record, chunks, and stored
    file are preserved. Returns 404 if the document is missing or ineligible
    (RFP-backed, or not company_knowledge).
    """
    return await trash_document_controller(doc_id)


@router.post("/{doc_id}/restore", response_model=DocumentRestoreResponse)
async def restore_document_route(doc_id: str) -> DocumentRestoreResponse:
    """Restore a trashed company document.

    Delegates to the service layer; the document record, chunks, and stored
    file are preserved. Returns 404 if the document is missing or ineligible
    (RFP-backed, permanently deleted, or not company_knowledge).
    """
    return await restore_document_controller(doc_id)


@router.delete("/{doc_id}/permanent", response_model=DocumentPermanentDeleteResponse)
async def permanently_delete_document_route(doc_id: str) -> DocumentPermanentDeleteResponse:
    """Permanently delete a trashed company document.

    Delegates to the service layer; the document record and its chunks are
    removed from the database. Returns 404 if the document is missing or
    ineligible (not trashed, not company_knowledge, or
    RFP-backed).
    """
    return await permanently_delete_document_controller(doc_id)