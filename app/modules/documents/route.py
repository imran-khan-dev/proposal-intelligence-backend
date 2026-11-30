"""HTTP routes for document ingestion and queries."""

from typing import Optional

from fastapi import APIRouter, File, UploadFile

from app.core.workspace import resolve_workspace_id
from app.modules.documents.controller import (
    get_document_chunks_controller,
    get_document_controller,
    ingest_document_controller,
    list_documents_controller,
    permanently_delete_document_controller,
    restore_document_controller,
    trash_document_controller,
)
from app.modules.documents.schema import (
    ChunkListResponse,
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentPermanentDeleteResponse,
    DocumentRestoreResponse,
    DocumentTrashResponse,
)

router = APIRouter(tags=["documents"])


@router.post("/ingest", response_model=DocumentIngestResponse)
async def ingest_document_route(
    file: UploadFile = File(...),
) -> DocumentIngestResponse:
    """Upload and ingest a document (.pdf, .txt, or .md) into the vector store.

    The workspace is resolved server-side; clients cannot select a workspace.
    """
    workspace_id = resolve_workspace_id()
    return await ingest_document_controller(file, workspace_id=workspace_id)


@router.get("", response_model=DocumentListResponse)
async def list_documents_route() -> DocumentListResponse:
    """List ingested documents in the server-resolved workspace."""
    workspace_id = resolve_workspace_id()
    return await list_documents_controller(workspace_id=workspace_id)


@router.get("/{doc_id}", response_model=dict)
async def get_document_route(doc_id: str):
    """Get metadata for a single ingested document in the resolved workspace."""
    workspace_id = resolve_workspace_id()
    return await get_document_controller(doc_id, workspace_id=workspace_id)


@router.get("/{doc_id}/chunks", response_model=ChunkListResponse)
async def get_document_chunks_route(doc_id: str) -> ChunkListResponse:
    """Get all chunks for a document with their source references."""
    workspace_id = resolve_workspace_id()
    return await get_document_chunks_controller(
        doc_id, workspace_id=workspace_id
    )


@router.delete("/{doc_id}", response_model=DocumentTrashResponse)
async def trash_document_route(doc_id: str) -> DocumentTrashResponse:
    """Trash an active company document in the resolved workspace.

    Delegates to the service layer; the document record, chunks, and stored
    file are preserved. Returns 404 if the document is missing or ineligible
    (wrong workspace, RFP-backed, or not company_knowledge).
    """
    workspace_id = resolve_workspace_id()
    return await trash_document_controller(doc_id, workspace_id=workspace_id)


@router.post("/{doc_id}/restore", response_model=DocumentRestoreResponse)
async def restore_document_route(doc_id: str) -> DocumentRestoreResponse:
    """Restore a trashed company document in the resolved workspace.

    Delegates to the service layer; the document record, chunks, and stored
    file are preserved. Returns 404 if the document is missing or ineligible
    (wrong workspace, RFP-backed, permanently deleted, or not company_knowledge).
    """
    workspace_id = resolve_workspace_id()
    return await restore_document_controller(doc_id, workspace_id=workspace_id)


@router.delete("/{doc_id}/permanent", response_model=DocumentPermanentDeleteResponse)
async def permanently_delete_document_route(doc_id: str) -> DocumentPermanentDeleteResponse:
    """Permanently delete a trashed company document in the resolved workspace.

    Delegates to the service layer; the document record and its chunks are
    removed from the database. Returns 404 if the document is missing or
    ineligible (wrong workspace, not trashed, not company_knowledge, or
    RFP-backed).
    """
    workspace_id = resolve_workspace_id()
    return await permanently_delete_document_controller(doc_id, workspace_id=workspace_id)
