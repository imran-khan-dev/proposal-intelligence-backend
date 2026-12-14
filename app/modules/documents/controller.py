"""HTTP controller for document ingestion and queries."""

import logging
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import HTTPException, UploadFile

from app.ai.embedding_factory import get_embedding_provider
from app.modules.documents.schema import (
    ChunkListResponse,
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentPermanentDeleteResponse,
    DocumentRestoreResponse,
    DocumentTrashResponse,
)
from app.modules.documents.service import (
    SUPPORTED_EXTENSIONS,
    get_document,
    get_document_chunks,
    ingest_document_from_text,
    list_documents,
    permanently_delete_document,
    restore_document,
    trash_document,
    derive_doc_id,
    read_text_content,
)
from app.rag.store_factory import get_vector_store
from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore

logger = logging.getLogger(__name__)



def _resolve_store_and_embedder():
    """Resolve the embedding provider and a vector store.

    When the configured store is PostgreSQL, a new store instance is
    created.  Otherwise the application-wide singleton store is used
    (chunk-metadata filtering is then applied for in-memory / persistent
    stores).
    """
    embedder = get_embedding_provider()
    store = get_vector_store()
    if isinstance(store, PostgreSQLVectorStore):
        store = PostgreSQLVectorStore()
    return store, embedder


async def _ingest_one_document(
    file: UploadFile,
    store,
    embedder,
) -> dict:
    """Ingest a single uploaded document and return a result dict.

    Never raises for per-document failures; instead returns ``status="failed"``
    with an ``error`` message and an appropriate ``status_code``. The
    uploaded file is always closed before returning.
    """
    result = {
        "filename": file.filename or "",
        "doc_id": None,
        "chunk_count": 0,
        "status": "failed",
        "error": None,
        "status_code": 400,
    }

    # --- Validate file type ---
    suffix = Path(file.filename).suffix.lower() if file.filename else ""
    if suffix not in SUPPORTED_EXTENSIONS:
        await file.close()
        suffix_display = suffix or "(no extension)"
        result["error"] = (
            f"Unsupported file type '{suffix_display}'. "
            f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
        result["status_code"] = 415
        return result

    # --- Read file content ---
    try:
        content = await file.read()
    except Exception as exc:
        await file.close()
        result["error"] = f"Failed to read uploaded file: {exc}"
        result["status_code"] = 400
        return result
    finally:
        await file.close()

    # --- Validate content ---
    if not content or not content.strip():
        result["error"] = "File is empty or contains no text content"
        result["status_code"] = 400
        return result

    doc_id = derive_doc_id(file.filename)
    source_filename = file.filename or ""
    result["doc_id"] = doc_id

    pages = None
    text = ""

    if suffix == ".pdf":
        from app.modules.documents.service import (
            _extract_pdf_pages_from_bytes,
        )
        from app.rag.ingest import build_normalized_text

        try:
            pages = _extract_pdf_pages_from_bytes(content, source_filename)
        except ValueError as exc:
            result["error"] = str(exc)
            result["status_code"] = 422
            return result

        text = build_normalized_text(pages)
        if not text.strip():
            result["error"] = "No extractable text found in PDF"
            result["status_code"] = 422
            return result
    else:
        text = read_text_content(content)

    if not text or not text.strip():
        result["error"] = "File is empty or contains no text content"
        result["status_code"] = 400
        return result

    metadata = {"source_filename": source_filename}

    # --- Ingest (async) ---
    try:
        chunk_count = await ingest_document_from_text(
            text=text,
            doc_id=doc_id,
            store=store,
            embedder=embedder,
            metadata=metadata,
            pages=pages,
            source_filename=source_filename,
            source_type="company_knowledge",
        )
    except ValueError as exc:
        logger.warning("Document ingestion validation failed: %s", exc)
        result["error"] = str(exc)
        result["status_code"] = 422
        return result
    except RuntimeError as exc:
        logger.warning("Embedding or provider error during ingestion: %s", exc)
        result["error"] = str(exc)
        result["status_code"] = 502
        return result
    except Exception as exc:
        logger.exception("Unexpected error during document ingestion")
        result["error"] = f"Ingestion failed: {exc}"
        result["status_code"] = 500
        return result

    result["status"] = "completed"
    result["chunk_count"] = chunk_count
    result["error"] = None
    result["status_code"] = None
    return result


async def ingest_document_controller(
    file: UploadFile) -> DocumentIngestResponse:
    """Validate and ingest a single document (legacy single-file mode)."""
    store, embedder = _resolve_store_and_embedder()
    outcome = await _ingest_one_document(file, store, embedder)
    if outcome["status"] != "completed":
        raise HTTPException(
            status_code=outcome["status_code"],
            detail=outcome["error"],
        )
    return DocumentIngestResponse(
        doc_id=outcome["doc_id"],
        chunk_count=outcome["chunk_count"],
        message=f"Successfully ingested '{outcome['doc_id']}' ({outcome['chunk_count']} chunks)",
    )


async def ingest_documents_controller(
    files: List[UploadFile],
) -> "DocumentBulkIngestResponse":
    """Ingest multiple documents, returning per-file results."""
    from app.modules.documents.schema import DocumentBulkIngestResponse, DocumentIngestResult

    store, embedder = _resolve_store_and_embedder()
    results = []
    for f in files:
        outcome = await _ingest_one_document(f, store, embedder)
        results.append(
            DocumentIngestResult(
                filename=outcome["filename"],
                doc_id=outcome["doc_id"],
                chunk_count=outcome["chunk_count"],
                status=outcome["status"],
                error=outcome["error"],
            )
        )
    return DocumentBulkIngestResponse(results=results)


async def list_documents_controller(
) -> DocumentListResponse:
    """List ingested documents."""
    store = get_vector_store()

    try:
        documents = await list_documents(store)
    except NotImplementedError as exc:
        logger.warning("Store does not support document listing: %s", exc)
        raise HTTPException(
            status_code=501,
            detail="Document listing is not supported by the configured store.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error listing documents")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list documents: {exc}",
        ) from exc

    return DocumentListResponse(documents=documents)


async def get_document_controller(
    doc_id: str):
    """Get metadata for a single ingested document."""
    store = get_vector_store()
    try:
        document = await get_document(
            store, doc_id)
    except NotImplementedError as exc:
        logger.warning("Store does not support document lookup: %s", exc)
        raise HTTPException(
            status_code=501,
            detail="Document lookup is not supported by the configured store.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error getting document")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get document: {exc}",
        ) from exc

    if document is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found",
        )
    return document


async def get_document_chunks_controller(
    doc_id: str) -> ChunkListResponse:
    """Get all chunks for a document with their source references."""
    store = get_vector_store()
    try:
        chunks = await get_document_chunks(
            store, doc_id)
    except NotImplementedError as exc:
        logger.warning("Store does not support chunk lookup: %s", exc)
        raise HTTPException(
            status_code=501,
            detail="Chunk lookup is not supported by the configured store.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error getting document chunks")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get document chunks: {exc}",
        ) from exc

    return ChunkListResponse(doc_id=doc_id, chunks=chunks)


async def trash_document_controller(
    doc_id: str) -> DocumentTrashResponse:
    """Trash an active company document."""

    try:
        result = await trash_document(doc_id)
    except Exception as exc:
        logger.exception("Unexpected error trashing document")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to trash document: {exc}",
        ) from exc

    if result is None:
        # Document not found or ineligible (RFP-backed,
        # or not company_knowledge). Return 404 without leaking which
        # condition applied.
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found",
        )

    return DocumentTrashResponse(
        doc_id=result["doc_id"],
        trashed=result["trashed"],
        lifecycle_status=result["lifecycle_status"],
        trashed_at=result["trashed_at"],
        retention_expires_at=result["retention_expires_at"],
        )


async def restore_document_controller(
    doc_id: str) -> DocumentRestoreResponse:
    """Restore a trashed company document."""

    try:
        result = await restore_document(doc_id)
    except Exception as exc:
        logger.exception("Unexpected error restoring document")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to restore document: {exc}",
        ) from exc

    if result is None:
        # Document not found or ineligible (RFP-backed,
        # permanently deleted, or not company_knowledge). Return 404 without
        # leaking which condition applied.
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found",
        )

    return DocumentRestoreResponse(
        doc_id=result["doc_id"],
        restored=result["restored"],
        lifecycle_status=result["lifecycle_status"],
        trashed_at=result["trashed_at"],
        retention_expires_at=result["retention_expires_at"],
        permanently_deleted_at=result["permanently_deleted_at"],
        )


async def permanently_delete_document_controller(
    doc_id: str) -> DocumentPermanentDeleteResponse:
    """Permanently delete a trashed company document."""

    try:
        result = await permanently_delete_document(doc_id)
    except Exception as exc:
        logger.exception("Unexpected error permanently deleting document")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to permanently delete document: {exc}",
        ) from exc

    if result is None:
        # Document not found or ineligible (not trashed,
        # not company_knowledge, or RFP-backed). Return 404 without leaking
        # which condition applied.
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found",
        )

    return DocumentPermanentDeleteResponse(
        doc_id=result["doc_id"],
        deleted=result["deleted"],
        )
