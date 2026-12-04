"""Document ingestion service.

Reuses the existing chunking and embedding pipeline from ``app.rag.ingest``.
No chunking or embedding logic is duplicated here.

Supported extensions: ``.pdf``, ``.txt``, ``.md``.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

from sqlalchemy import select, text

from app.ai.embeddings import EmbeddingProvider
from app.core.database import get_async_session_factory
from app.models.document import Document
from app.models.rfp import Rfp
from app.rag.ingest import (
    TextChunk,
    async_ingest_document,
    build_normalized_text,
    chunk_pages,
    extract_pdf_pages,
    ingest_document,
)
from app.rag.hybrid_retrieval import invalidate_hybrid_cache
from app.rag.store import VectorStore


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def derive_doc_id(filename: str | None) -> str:
    """Derive a stable document ID from a filename.

    Uses the filename stem (without extension). Falls back to ``"document"``
    when the filename is missing, empty, or has no meaningful stem
    (e.g. a bare extension like ``.txt``).
    """
    if not filename:
        return "document"
    p = Path(filename)
    stem = p.stem
    if not stem or (stem == p.name and p.name.startswith(".")):
        return "document"
    return stem


def read_text_content(content: bytes) -> str:
    """Decode raw bytes to text, handling encoding issues.

    Attempts UTF-8 first, falling back to latin-1 (which can decode any
    byte sequence) for files saved in legacy encodings.
    """
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("latin-1")


def _extract_pdf_pages_from_bytes(content: bytes, filename: str) -> List[dict]:
    """Extract pages from an in-memory PDF byte buffer.

    Writes the bytes to a temporary file and delegates to
    :func:`app.rag.ingest.extract_pdf_pages`.

    Returns:
        A list of page dicts (see :func:`extract_pdf_pages`).
    """
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_path = temp_file.name
        temp_file.write(content)

    try:
        return extract_pdf_pages(temp_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def ingest_document_from_text(
    text: str,
    doc_id: str,
    store: VectorStore,
    embedder: EmbeddingProvider,
    chunk_size: int = 800,
    overlap: int = 100,
    metadata: Optional[dict] = None,
    pages: Optional[List[dict]] = None,
    source_filename: Optional[str] = None,
    workspace_id: Optional[str] = None,
    source_type: str = "rfp",
) -> int:
    """Validate and ingest document text into a vector store (sync version).

    Delegates to :func:`app.rag.ingest.ingest_document` without duplicating
    any chunking or embedding logic. When ``pages`` are provided (e.g. from a
    PDF), chunks are produced per-page with absolute character offsets and
    page numbers so every stored chunk carries a traceable source reference.

    Args:
        text: Document text to ingest.
        doc_id: Unique identifier for the document.
        store: Vector store to write to.
        embedder: Embedding provider to generate vectors.
        chunk_size: Maximum chunk size in characters (default: 800).
        overlap: Overlap between chunks in characters (default: 100).
        metadata: Optional metadata to include with each chunk.
        pages: Optional list of page segment dicts (see
            :func:`app.rag.ingest.chunk_pages`).
        source_filename: Original filename of the source document.
        workspace_id: Workspace identifier for isolation, stored in chunk
            metadata.
        source_type: Document category (e.g. ``"rfp"`` or
            ``"company_knowledge"``). Defaults to ``"rfp"``.

    Returns:
        Number of chunks ingested.

    Raises:
        ValueError: If the text is empty or embedding dimensions mismatch.
        RuntimeError: If embedding fails.
    """
    return ingest_document(
        text=text,
        doc_id=doc_id,
        store=store,
        embedder=embedder,
        chunk_size=chunk_size,
        overlap=overlap,
        metadata=metadata,
        pages=pages,
        source_filename=source_filename,
        workspace_id=workspace_id,
        source_type=source_type,
    )


async def async_ingest_document_from_text(
    text: str,
    doc_id: str,
    store: VectorStore,
    embedder: EmbeddingProvider,
    chunk_size: int = 800,
    overlap: int = 100,
    metadata: Optional[dict] = None,
    pages: Optional[List[dict]] = None,
    source_filename: Optional[str] = None,
    workspace_id: Optional[str] = None,
    source_type: str = "rfp",
) -> int:
    """Validate and ingest document text into a vector store (async version).

    Delegates to :func:`app.rag.ingest.async_ingest_document` without
    duplicating any chunking or embedding logic.

    Args:
        text: Document text to ingest.
        doc_id: Unique identifier for the document.
        store: Vector store to write to.
        embedder: Embedding provider to generate vectors.
        chunk_size: Maximum chunk size in characters (default: 800).
        overlap: Overlap between chunks in characters (default: 100).
        metadata: Optional metadata to include with each chunk.
        pages: Optional list of page segment dicts (see
            :func:`app.rag.ingest.chunk_pages`).
        source_filename: Original filename of the source document.
        workspace_id: Workspace identifier for isolation, stored in chunk
            metadata.
        source_type: Document category (e.g. ``"rfp"`` or
            ``"company_knowledge"``). Defaults to ``"rfp"``.

    Returns:
        Number of chunks ingested.

    Raises:
        ValueError: If the text is empty or embedding dimensions mismatch.
        RuntimeError: If embedding fails.
    """
    return await async_ingest_document(
        text=text,
        doc_id=doc_id,
        store=store,
        embedder=embedder,
        chunk_size=chunk_size,
        overlap=overlap,
        metadata=metadata,
        pages=pages,
        source_filename=source_filename,
        workspace_id=workspace_id,
        source_type=source_type,
    )


# ---------------------------------------------------------------------------
# Document query operations (list / get / get-chunks)
# ---------------------------------------------------------------------------

def list_documents(
    store: VectorStore, workspace_id: Optional[str] = None
) -> List[dict]:
    """List ingested documents, optionally scoped to a workspace.

    Args:
        store: Vector store to query.
        workspace_id: If set, only documents in this workspace are returned.

    Returns:
        A list of document summary dicts:
        ``doc_id``, ``source_filename``, ``title``, ``chunk_count``,
        ``workspace_id``.
    """
    if hasattr(store, "list_documents"):
        return store.list_documents(workspace_id=workspace_id)  # type: ignore[attr-defined]
    if hasattr(store, "async_list_documents"):
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                store.async_list_documents(workspace_id=workspace_id)  # type: ignore[attr-defined]
            )
        raise RuntimeError("Use async_list_documents() from an async context.")
    raise NotImplementedError(
        f"Store {type(store).__name__} does not support list_documents()."
    )


async def async_list_documents(
    store: VectorStore, workspace_id: Optional[str] = None
) -> List[dict]:
    """Async variant of :func:`list_documents`."""
    if hasattr(store, "async_list_documents"):
        return await store.async_list_documents(workspace_id=workspace_id)  # type: ignore[attr-defined]
    if hasattr(store, "list_documents"):
        return store.list_documents(workspace_id=workspace_id)  # type: ignore[attr-defined]
    raise NotImplementedError(
        f"Store {type(store).__name__} does not support async_list_documents()."
    )


def get_document(
    store: VectorStore, doc_id: str, workspace_id: Optional[str] = None
) -> Optional[dict]:
    """Get metadata for a single document, optionally scoped to a workspace."""
    if hasattr(store, "get_document"):
        return store.get_document(doc_id, workspace_id=workspace_id)  # type: ignore[attr-defined]
    if hasattr(store, "async_get_document"):
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                store.async_get_document(doc_id, workspace_id=workspace_id)  # type: ignore[attr-defined]
            )
        raise RuntimeError("Use async_get_document() from an async context.")
    raise NotImplementedError(
        f"Store {type(store).__name__} does not support get_document()."
    )


async def async_get_document(
    store: VectorStore, doc_id: str, workspace_id: Optional[str] = None
) -> Optional[dict]:
    """Async variant of :func:`get_document`."""
    if hasattr(store, "async_get_document"):
        return await store.async_get_document(doc_id, workspace_id=workspace_id)  # type: ignore[attr-defined]
    if hasattr(store, "get_document"):
        return store.get_document(doc_id, workspace_id=workspace_id)  # type: ignore[attr-defined]
    raise NotImplementedError(
        f"Store {type(store).__name__} does not support async_get_document()."
    )


def get_document_chunks(
    store: VectorStore, doc_id: str, workspace_id: Optional[str] = None
) -> List[dict]:
    """Get all chunks for a document with their source references."""
    if hasattr(store, "get_document_chunks"):
        return store.get_document_chunks(doc_id, workspace_id=workspace_id)  # type: ignore[attr-defined]
    if hasattr(store, "async_get_document_chunks"):
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                store.async_get_document_chunks(doc_id, workspace_id=workspace_id)  # type: ignore[attr-defined]
            )
        raise RuntimeError("Use async_get_document_chunks() from an async context.")
    raise NotImplementedError(
        f"Store {type(store).__name__} does not support get_document_chunks()."
    )


async def async_get_document_chunks(
    store: VectorStore, doc_id: str, workspace_id: Optional[str] = None
) -> List[dict]:
    """Async variant of :func:`get_document_chunks`."""
    if hasattr(store, "async_get_document_chunks"):
        return await store.async_get_document_chunks(doc_id, workspace_id=workspace_id)  # type: ignore[attr-defined]
    if hasattr(store, "get_document_chunks"):
        return store.get_document_chunks(doc_id, workspace_id=workspace_id)  # type: ignore[attr-defined]
    raise NotImplementedError(
        f"Store {type(store).__name__} does not support async_get_document_chunks()."
    )


# ---------------------------------------------------------------------------
# Document lifecycle operations
# ---------------------------------------------------------------------------


async def async_trash_document(
    doc_id: str,
    workspace_id: uuid.UUID,
) -> Optional[dict]:
    """Trash an active company document.

    Sets ``lifecycle_status`` to ``"trashed"``, records ``trashed_at`` as the
    current UTC time, and sets ``retention_expires_at`` to 30 days after
    ``trashed_at``.  The document record and its chunks are preserved.

    Only active ``company_knowledge`` documents can be trashed through this
    operation.  RFP-backed documents, documents belonging to another
    workspace, and already-trashed documents are not modified.

    Args:
        doc_id: Document ID to trash.
        workspace_id: Workspace UUID the document belongs to.

    Returns:
        A dict with document lifecycle info when the document exists, or
        ``None`` when no document matches ``doc_id`` in ``workspace_id``.
        The dict includes a ``trashed`` key: ``True`` when the document was
        newly trashed, ``False`` when it was already trashed (retention
        period is not reset).
    """
    factory = get_async_session_factory()
    async with factory() as session:
        stmt = select(Document).where(
            Document.workspace_id == workspace_id,
            Document.doc_id == doc_id,
        )
        result = await session.execute(stmt)
        document = result.scalar_one_or_none()

        if document is None:
            return None

        # Only company_knowledge documents can be trashed via this operation.
        if document.source_type != "company_knowledge":
            return None

        # Reject documents associated with an Rfp, regardless of source_type.
        rfp_stmt = select(Rfp.document_id).where(
            Rfp.document_id == document.id,
            Rfp.document_id.is_not(None),
        )
        rfp_result = await session.execute(rfp_stmt)
        if rfp_result.scalar_one_or_none() is not None:
            return None

        now = datetime.now(timezone.utc)

        if document.lifecycle_status == "trashed":
            # Already trashed: do not reset the retention period.
            await session.refresh(document)
            return {
                "doc_id": document.doc_id,
                "trashed": False,
                "lifecycle_status": document.lifecycle_status,
                "trashed_at": document.trashed_at,
                "retention_expires_at": document.retention_expires_at,
                "workspace_id": str(document.workspace_id),
            }

        document.lifecycle_status = "trashed"
        document.trashed_at = now
        document.retention_expires_at = now + timedelta(days=30)

        await session.commit()
        await session.refresh(document)

        # Invalidate BM25 cache for this workspace/source_type
        invalidate_hybrid_cache(workspace_id=str(workspace_id), source_type="company_knowledge")

        return {
            "doc_id": document.doc_id,
            "trashed": True,
            "lifecycle_status": document.lifecycle_status,
            "trashed_at": document.trashed_at,
            "retention_expires_at": document.retention_expires_at,
            "workspace_id": str(document.workspace_id),
        }


async def async_restore_document(
    doc_id: str,
    workspace_id: uuid.UUID,
) -> Optional[dict]:
    """Restore a trashed company document to active.

    Sets ``lifecycle_status`` to ``"active"`` and clears ``trashed_at`` and
    ``retention_expires_at``.  ``permanently_deleted_at`` is preserved as-is;
    a permanently deleted document cannot be restored.  The document record,
    its chunks, and its stored file are preserved.

    Only trashed ``company_knowledge`` documents that are not associated with
    an ``Rfp`` and belong to the requested workspace can be restored.

    Args:
        doc_id: Document ID to restore.
        workspace_id: Workspace UUID the document belongs to.

    Returns:
        A dict with document lifecycle info when the document exists, or
        ``None`` when no document matches ``doc_id`` in ``workspace_id``.
        The dict includes a ``restored`` key: ``True`` when the document was
        newly restored, ``False`` when it was already active (no unrelated
        fields changed).
    """
    factory = get_async_session_factory()
    async with factory() as session:
        stmt = select(Document).where(
            Document.workspace_id == workspace_id,
            Document.doc_id == doc_id,
        )
        result = await session.execute(stmt)
        document = result.scalar_one_or_none()

        if document is None:
            return None

        # Only company_knowledge documents can be restored via this operation.
        if document.source_type != "company_knowledge":
            return None

        # Reject documents associated with an Rfp, regardless of source_type.
        rfp_stmt = select(Rfp.document_id).where(
            Rfp.document_id == document.id,
            Rfp.document_id.is_not(None),
        )
        rfp_result = await session.execute(rfp_stmt)
        if rfp_result.scalar_one_or_none() is not None:
            return None

        # Permanently deleted documents cannot be restored.
        if document.permanently_deleted_at is not None:
            return None

        if document.lifecycle_status == "active":
            # Already active: idempotent, no unrelated fields changed.
            await session.refresh(document)
            return {
                "doc_id": document.doc_id,
                "restored": False,
                "lifecycle_status": document.lifecycle_status,
                "trashed_at": document.trashed_at,
                "retention_expires_at": document.retention_expires_at,
                "permanently_deleted_at": document.permanently_deleted_at,
                "workspace_id": str(document.workspace_id),
            }

        document.lifecycle_status = "active"
        document.trashed_at = None
        document.retention_expires_at = None

        await session.commit()
        await session.refresh(document)

        # Invalidate BM25 cache for this workspace/source_type
        invalidate_hybrid_cache(workspace_id=str(workspace_id), source_type="company_knowledge")

        return {
            "doc_id": document.doc_id,
            "restored": True,
            "lifecycle_status": document.lifecycle_status,
            "trashed_at": document.trashed_at,
            "retention_expires_at": document.retention_expires_at,
            "permanently_deleted_at": document.permanently_deleted_at,
            "workspace_id": str(document.workspace_id),
        }


async def async_permanently_delete_document(
    doc_id: str,
    workspace_id: uuid.UUID,
) -> Optional[dict]:
    """Permanently delete a trashed company document.

    Removes the document record and its associated chunks.  The document must
    be in ``trashed`` lifecycle status and must not be associated with an
    ``Rfp``.  The document's workspace must match ``workspace_id``.

    There is no persistent file-storage abstraction in this codebase: uploaded
    files are read into memory, processed into chunks and embeddings, and
    stored in the vector store; original file bytes are not persisted to disk.
    Temp files created during PDF extraction are cleaned up during ingestion.
    Consequently, no physical file deletion is part of this operation.

    Database deletion is performed within a single async session.  Before
    deleting the Document, this function nullifies ``Requirement.document_id``
    and ``ExtractionRun.document_id`` for all rows referencing the document.
    This preserves historical requirements, extraction runs, and all dependent
    drafting records (``DraftGenerationRun``, ``EvidenceRetrievalRun``,
    ``EvidenceRecord``), including draft answers, citations with verification
    outcomes, evidence records, and compliance assessments.  Chunks are removed
    via the ORM cascade (``cascade="all, delete-orphan"``) and the
    database-level ``ondelete="CASCADE"`` foreign key on
    ``document_chunks.document_id``.  If the commit fails, the session is
    rolled back, preventing partial deletion.

    Args:
        doc_id: Document ID to permanently delete.
        workspace_id: Workspace UUID the document belongs to.

    Returns:
        A dict with ``doc_id`` and ``deleted=True`` when the document was
        successfully deleted, or ``None`` when the document is missing or
        ineligible (wrong workspace, not trashed, not company_knowledge, or
        RFP-backed).
    """
    factory = get_async_session_factory()
    async with factory() as session:
        stmt = select(Document).where(
            Document.workspace_id == workspace_id,
            Document.doc_id == doc_id,
        )
        result = await session.execute(stmt)
        document = result.scalar_one_or_none()

        if document is None:
            return None

        # Only trashed company_knowledge documents can be permanently deleted.
        if document.lifecycle_status != "trashed":
            return None

        if document.source_type != "company_knowledge":
            return None

        # Reject documents associated with an Rfp, regardless of source_type.
        rfp_stmt = select(Rfp.document_id).where(
            Rfp.document_id == document.id,
            Rfp.document_id.is_not(None),
        )
        rfp_result = await session.execute(rfp_stmt)
        if rfp_result.scalar_one_or_none() is not None:
            return None

        doc_db_id = document.id
        conn = await session.connection()

        # 1. Nullify Requirement.document_id so requirements survive
        # Document deletion (which would otherwise cascade-delete via
        # Requirement.document_id ON DELETE CASCADE).
        await conn.execute(
            text(
                "UPDATE requirements SET document_id = NULL "
                "WHERE document_id = :doc_id"
            ),
            {"doc_id": doc_db_id},
        )

        # 2. Nullify ExtractionRun.document_id so extraction runs survive
        # Document deletion (which would otherwise cascade-delete via
        # ExtractionRun.document_id ON DELETE CASCADE, which would then
        # cascade-delete their Requirements via Requirement.run_id ON DELETE CASCADE).
        await conn.execute(
            text(
                "UPDATE extraction_runs SET document_id = NULL "
                "WHERE document_id = :doc_id"
            ),
            {"doc_id": doc_db_id},
        )

        # 3. Delete the Document row; chunks are removed via the
        # established ORM cascade (all, delete-orphan) and DB-level
        # ON DELETE CASCADE on document_chunks.document_id.
        await conn.execute(
            Document.__table__.delete().where(Document.id == doc_db_id)
        )

        await session.commit()

        # Invalidate BM25 cache for this workspace/source_type
        invalidate_hybrid_cache(workspace_id=str(workspace_id), source_type="company_knowledge")

        return {
            "doc_id": doc_id,
            "deleted": True,
            "workspace_id": str(workspace_id),
        }
