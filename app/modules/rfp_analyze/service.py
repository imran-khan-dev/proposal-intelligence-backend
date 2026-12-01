import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from pypdf import PdfReader
from sqlalchemy import select, text

from app.ai.factory import get_rfp_provider
from app.ai.embeddings import EmbeddingProvider
from app.core.database import get_async_session_factory
from app.core.workspace import workspace_id_str
from app.models.document import Document
from app.models.evaluation_run import EvaluationRun
from app.models.requirement import Requirement
from app.models.rfp import Rfp
from app.modules.documents.service import (
    async_get_document_chunks,
    async_ingest_document_from_text,
    derive_doc_id,
)
from app.rag.hybrid_retrieval import invalidate_hybrid_cache
from app.rag.store import VectorRecord, VectorStore
from app.rag.store_factory import get_vector_store
from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
from app.modules.rfp_analyze.schema import RFPAnalysis
from app.rag.ingest import build_normalized_text
from app.modules.requirements.parsing import reconstruct_pages_from_chunks

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert analyst specializing in Request for Proposal (RFP) documents.

Your task is to extract structured information from the provided RFP document.

Rules:
- Extract information ONLY from the provided RFP document. Do not invent or assume anything that is not explicitly stated.
- For scalar fields (title, client, deadline, budget), use null if the information is not present in the document.
- For list fields, use an empty array if no items are found.
- Preserve the original wording of items. Do not paraphrase or summarize individual requirements, deliverables, etc.
- Distinguish between the following categories:
  - requirements: Functional or technical needs that the responder must satisfy.
  - deliverables: Tangible outputs, documents, or work products the responder must produce.
  - evaluation_criteria: Specific scoring factors, rubrics, or criteria the evaluator will use to grade submissions.
  - submission_requirements: Procedural requirements for submitting the proposal (format, file types, contact information, submission portal, etc.).
- Return only a single json object matching the requested schema. No additional commentary or explanation."""


def extract_pdf_text(file_path: str) -> str:
    """Extract text from a PDF file, preserving page boundaries."""
    reader = PdfReader(file_path)

    if len(reader.pages) == 0:
        raise ValueError("PDF contains no pages")

    pages_text = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages_text.append(f"--- Page {page_number} ---\n{text}")

    full_text = "\n\n".join(pages_text)

    if not full_text.strip():
        raise ValueError("No extractable text found in PDF")

    return full_text


def analyze_text(rfp_text: str) -> RFPAnalysis:
    """Send RFP text to the configured AI provider and return a structured RFPAnalysis."""
    provider = get_rfp_provider()

    user_content = f"Analyze the following RFP document:\n\n{rfp_text}"
    
    return provider.generate_structured(
        system_prompt=SYSTEM_PROMPT,
        user_text=user_content,
        response_model=RFPAnalysis,
    )

def analyze_rfp(file_path: str) -> RFPAnalysis:
    """Extract text from a PDF and analyze it with the configured AI provider."""
    pdf_text = extract_pdf_text(file_path)

    return analyze_text(pdf_text)


# ---------------------------------------------------------------------------
# RFP resource management (upload / list / get)
# ---------------------------------------------------------------------------

async def async_upload_rfp(
    file_content: bytes,
    filename: str,
    workspace_id: uuid.UUID,
) -> dict:
    """Upload an RFP, creating a backing Document + Rfp row and ingesting chunks.

    The Document is created with ``source_type="rfp"`` so RFP content is never
    treated as company evidence.  The Rfp row is the first-class lifecycle
    owner; the Document is subordinate.

    The Document and Rfp rows are created in a single database transaction.
    Chunks are ingested into the vector store after the rows are flushed.
    If ingestion fails, the database transaction is rolled back and any
    partially written vector-store chunks are cleaned up, avoiding orphaned
    records.

    Args:
        file_content: Raw PDF file bytes.
        filename: Original filename, used to derive the document ID.
        workspace_id: Workspace UUID the RFP belongs to.

    Returns:
        A dict with rfp_id, doc_id, status, processing_status, chunk_count,
        and workspace_id.

    Raises:
        ValueError: If the PDF has no pages or no extractable text.
        RuntimeError: If embedding or vector-store ingestion fails.
    """
    doc_id = derive_doc_id(filename)
    ws_str = workspace_id_str(workspace_id)

    # --- Extract pages from PDF ---
    import tempfile

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_path = tmp_file.name
        tmp_file.write(file_content)

    try:
        from app.rag.ingest import build_normalized_text, extract_pdf_pages

        pages = extract_pdf_pages(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    text = build_normalized_text(pages)
    if not text or not text.strip():
        raise ValueError("No extractable text found in PDF")

    factory = get_async_session_factory()
    async with factory() as session:
        # --- Create Document row (subordinate, source_type="rfp") ---
        document = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="rfp",
        )
        session.add(document)
        await session.flush()
        await session.refresh(document)

        # --- Create Rfp row (lifecycle owner) ---
        rfp = Rfp(
            workspace_id=workspace_id,
            document_id=document.id,
            title=None,
            issuing_organization=None,
            status="uploaded",
            processing_status="pending",
            analysis_metadata={},
        )
        session.add(rfp)
        await session.flush()
        await session.refresh(rfp)

        # --- Ingest chunks into the vector store ---
        store = get_vector_store()
        if isinstance(store, PostgreSQLVectorStore):
            store = PostgreSQLVectorStore(workspace_id=workspace_id)

        from app.ai.embedding_factory import get_embedding_provider

        embedder = get_embedding_provider()

        try:
            chunk_count = await async_ingest_document_from_text(
                text=text,
                doc_id=doc_id,
                store=store,
                embedder=embedder,
                pages=pages,
                source_filename=filename,
                workspace_id=ws_str,
                source_type="rfp",
            )
        except Exception:
            # Ingestion failed: rollback DB to avoid orphaned Document/Rfp,
            # and clean up any vector-store chunks that may have been added.
            await session.rollback()
            try:
                await store.async_delete_by_metadata(
                    {"doc_id": doc_id, "workspace_id": ws_str}
                )
            except Exception:
                pass
            raise

        try:
            await session.commit()
        except Exception as commit_exc:
            # Vector-store chunks were written but the database transaction
            # failed to commit. Roll back the (already-failed) transaction and
            # attempt best-effort cleanup of the vector-store chunks so they
            # don't become orphans without a backing Document/Rfp row.
            await session.rollback()
            try:
                await store.async_delete_by_metadata(
                    {"doc_id": doc_id, "workspace_id": ws_str}
                )
            except Exception:
                logger.exception(
                    "Failed to clean up vector-store chunks for doc_id=%s workspace_id=%s "
                    "after database commit failure",
                    doc_id,
                    ws_str,
                )
            raise

    return {
        "rfp_id": str(rfp.id),
        "doc_id": doc_id,
        "status": rfp.status,
        "processing_status": rfp.processing_status,
        "chunk_count": chunk_count,
        "workspace_id": ws_str,
    }


async def async_list_rfps(workspace_id: uuid.UUID) -> List[dict]:
    """List non-trashed, non-permanently-deleted RFPs for a workspace.

    Only RFPs with ``status != "trashed"`` and ``permanently_deleted_at IS NULL``
    are returned, so trashed RFPs are invisible to the listing.
    """
    from sqlalchemy.orm import selectinload

    factory = get_async_session_factory()
    async with factory() as session:
        stmt = (
            select(Rfp)
            .options(selectinload(Rfp.document))
            .where(
                Rfp.workspace_id == workspace_id,
                Rfp.status != "trashed",
                Rfp.permanently_deleted_at.is_(None),
            )
            .order_by(Rfp.created_at.desc())
        )
        result = await session.execute(stmt)
        rfps = result.scalars().all()

    return [
        {
            "rfp_id": str(rfp.id),
            "doc_id": rfp.document.doc_id if rfp.document else "",
            "title": rfp.title,
            "issuing_organization": rfp.issuing_organization,
            "status": rfp.status,
            "processing_status": rfp.processing_status,
            "trashed_at": rfp.trashed_at,
            "retention_expires_at": rfp.retention_expires_at,
            "permanently_deleted_at": rfp.permanently_deleted_at,
            "workspace_id": str(rfp.workspace_id),
        }
        for rfp in rfps
    ]


async def async_get_rfp(
    rfp_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> Optional[dict]:
    """Get RFP detail, workspace-scoped.

    Returns None when no RFP matches the given ID in the requested workspace,
    without revealing whether the RFP exists in another workspace.
    """
    from sqlalchemy.orm import selectinload

    factory = get_async_session_factory()
    async with factory() as session:
        stmt = (
            select(Rfp)
            .options(selectinload(Rfp.document))
            .where(
                Rfp.id == rfp_id,
                Rfp.workspace_id == workspace_id,
            )
        )
        result = await session.execute(stmt)
        rfp = result.scalar_one_or_none()

    if rfp is None:
        return None

    return {
        "rfp_id": str(rfp.id),
        "doc_id": rfp.document.doc_id if rfp.document else "",
        "title": rfp.title,
        "issuing_organization": rfp.issuing_organization,
        "status": rfp.status,
        "processing_status": rfp.processing_status,
        "trashed_at": rfp.trashed_at,
        "retention_expires_at": rfp.retention_expires_at,
        "permanently_deleted_at": rfp.permanently_deleted_at,
        "workspace_id": str(rfp.workspace_id),
    }


# ---------------------------------------------------------------------------
# RFP lifecycle operations (trash / restore)
# ---------------------------------------------------------------------------


async def async_trash_rfp(
    rfp_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> Optional[dict]:
    """Trash an RFP and synchronize its backing Document lifecycle.

    Only an RFP with ``status == "uploaded"`` is eligible for a new Trash
    transition.  Sets ``status = "trashed"``, ``trashed_at`` to the current
    UTC time, and ``retention_expires_at`` to 30 days after ``trashed_at``.
    The backing Document is synchronized as a subordinate record:
    ``lifecycle_status = "trashed"`` with matching timestamps.

    ``processing_status`` is preserved exactly as it was.  The backing
    Document, its chunks, and uploaded content are preserved.

    Both lifecycle updates occur within a single database transaction.

    Args:
        rfp_id: RFP UUID to trash.
        workspace_id: Workspace UUID the RFP belongs to.

    Returns:
        A dict with RFP lifecycle info when the RFP exists, or ``None`` when
        no RFP matches ``rfp_id`` in ``workspace_id``, the RFP is
        permanently deleted, or the RFP is not in ``uploaded`` status.
        The dict includes a ``trashed`` key: ``True`` when the RFP was
        newly trashed, ``False`` when it was already trashed (retention
        period is not reset).
    """
    from sqlalchemy.orm import selectinload

    factory = get_async_session_factory()
    async with factory() as session:
        stmt = (
            select(Rfp)
            .options(selectinload(Rfp.document))
            .where(
                Rfp.id == rfp_id,
                Rfp.workspace_id == workspace_id,
            )
        )
        result = await session.execute(stmt)
        rfp = result.scalar_one_or_none()

        if rfp is None:
            return None

        # Permanently deleted RFPs are not exposed.
        if rfp.permanently_deleted_at is not None:
            return None

        # Already trashed: idempotent, do not reset timestamps.
        if rfp.status == "trashed":
            await session.refresh(rfp)
            if rfp.document is not None:
                await session.refresh(rfp.document)
            return {
                "rfp_id": str(rfp.id),
                "doc_id": rfp.document.doc_id if rfp.document else "",
                "trashed": False,
                "status": rfp.status,
                "processing_status": rfp.processing_status,
                "trashed_at": rfp.trashed_at,
                "retention_expires_at": rfp.retention_expires_at,
                "workspace_id": str(rfp.workspace_id),
            }

        # Only uploaded RFPs can be trashed.
        if rfp.status != "uploaded":
            return None

        now = datetime.now(timezone.utc)
        rfp.status = "trashed"
        rfp.trashed_at = now
        rfp.retention_expires_at = now + timedelta(days=30)

        # Synchronize backing Document lifecycle (subordinate record).
        rfp.sync_document_lifecycle(
            status="trashed",
            trashed_at=now,
            retention_expires_at=now + timedelta(days=30),
        )

        await session.commit()
        await session.refresh(rfp)
        if rfp.document is not None:
            await session.refresh(rfp.document)

        return {
            "rfp_id": str(rfp.id),
            "doc_id": rfp.document.doc_id if rfp.document else "",
            "trashed": True,
            "status": rfp.status,
            "processing_status": rfp.processing_status,
            "trashed_at": rfp.trashed_at,
            "retention_expires_at": rfp.retention_expires_at,
            "workspace_id": str(rfp.workspace_id),
        }


async def async_restore_rfp(
    rfp_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> Optional[dict]:
    """Restore a trashed RFP and synchronize its backing Document lifecycle.

    Only an RFP with ``status == "trashed"`` and
    ``permanently_deleted_at IS NULL`` is eligible.  Sets ``status =
    "uploaded"`` and clears ``trashed_at`` and ``retention_expires_at``.
    The backing Document is synchronized as a subordinate record:
    ``lifecycle_status = "active"`` with cleared timestamps.

    ``processing_status`` is preserved exactly as it was.  All RFP
    requirements, evaluation records, Document data, and chunks are preserved.

    Both lifecycle updates occur within a single database transaction.

    Args:
        rfp_id: RFP UUID to restore.
        workspace_id: Workspace UUID the RFP belongs to.

    Returns:
        A dict with RFP lifecycle info when the RFP exists, or ``None`` when
        no RFP matches ``rfp_id`` in ``workspace_id``, the RFP is
        permanently deleted, or the RFP is not in ``trashed`` status.
        The dict includes a ``restored`` key: ``True`` when the RFP was
        newly restored, ``False`` when it was already active (no unrelated
        fields changed).
    """
    from sqlalchemy.orm import selectinload

    factory = get_async_session_factory()
    async with factory() as session:
        stmt = (
            select(Rfp)
            .options(selectinload(Rfp.document))
            .where(
                Rfp.id == rfp_id,
                Rfp.workspace_id == workspace_id,
            )
        )
        result = await session.execute(stmt)
        rfp = result.scalar_one_or_none()

        if rfp is None:
            return None

        # Permanently deleted RFPs cannot be restored.
        if rfp.permanently_deleted_at is not None:
            return None

        # Only trashed RFPs are eligible for restore.
        if rfp.status != "trashed":
            # Already active: idempotent, no unrelated fields changed.
            if rfp.status == "uploaded":
                await session.refresh(rfp)
                if rfp.document is not None:
                    await session.refresh(rfp.document)
                return {
                    "rfp_id": str(rfp.id),
                    "doc_id": rfp.document.doc_id if rfp.document else "",
                    "restored": False,
                    "status": rfp.status,
                    "processing_status": rfp.processing_status,
                    "trashed_at": rfp.trashed_at,
                    "retention_expires_at": rfp.retention_expires_at,
                    "permanently_deleted_at": rfp.permanently_deleted_at,
                    "workspace_id": str(rfp.workspace_id),
                }
            # Ineligible status (not trashed, not uploaded).
            return None

        # Transition trashed -> uploaded.
        rfp.status = "uploaded"
        rfp.trashed_at = None
        rfp.retention_expires_at = None

        # Synchronize backing Document lifecycle (subordinate record).
        rfp.sync_document_lifecycle(
            status="active",
            trashed_at=None,
            retention_expires_at=None,
        )

        await session.commit()
        await session.refresh(rfp)
        if rfp.document is not None:
            await session.refresh(rfp.document)

        return {
            "rfp_id": str(rfp.id),
            "doc_id": rfp.document.doc_id if rfp.document else "",
            "restored": True,
            "status": rfp.status,
            "processing_status": rfp.processing_status,
            "trashed_at": rfp.trashed_at,
            "retention_expires_at": rfp.retention_expires_at,
            "permanently_deleted_at": rfp.permanently_deleted_at,
            "workspace_id": str(rfp.workspace_id),
        }


# ---------------------------------------------------------------------------
# RFP permanent deletion
# ---------------------------------------------------------------------------


async def async_permanently_delete_rfp(
    rfp_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> Optional[dict]:
    """Permanently delete a trashed RFP and its backing Document.

    Only a trashed RFP that is not already permanently deleted is eligible.
    Deletion occurs in a single transaction:

    1. Delete the RFP's ``EvaluationRun`` records.
    2. Set ``Requirement.rfp_id`` to ``NULL`` (and ``Requirement.document_id``
       to ``NULL`` so requirements survive Document deletion) for all
       requirements linked to this RFP, preserving them and their
       ``workspace_id`` association.
    3. Delete the ``Rfp`` row.
    4. Delete the backing ``Document`` row; associated chunks are removed via
       the established ORM cascade and DB-level ``ON DELETE CASCADE``.

    The RFP's backing Document is subordinate and must not survive permanent
    deletion.  This method does not call the company-Document permanent-delete
    service, which has different eligibility rules.

    Args:
        rfp_id: RFP UUID to permanently delete.
        workspace_id: Workspace UUID the RFP belongs to.

    Returns:
        A dict with ``rfp_id``, ``doc_id``, ``deleted=True``, and
        ``workspace_id`` when the RFP was successfully deleted, or ``None``
        when no RFP matches ``rfp_id`` in ``workspace_id``, the RFP is not
        trashed, or the RFP is already permanently deleted.
    """
    from sqlalchemy.orm import selectinload

    factory = get_async_session_factory()
    async with factory() as session:
        stmt = (
            select(Rfp)
            .options(selectinload(Rfp.document))
            .where(
                Rfp.id == rfp_id,
                Rfp.workspace_id == workspace_id,
            )
        )
        result = await session.execute(stmt)
        rfp = result.scalar_one_or_none()

        if rfp is None:
            return None

        # Only trashed RFPs can be permanently deleted.
        if rfp.status != "trashed":
            return None

        # Permanently deleted RFPs cannot be deleted again.
        if rfp.permanently_deleted_at is not None:
            return None

        doc_id = rfp.document.doc_id if rfp.document else ""
        doc_db_id = rfp.document.id if rfp.document else None
        conn = await session.connection()

        # 1. Delete the RFP's EvaluationRun records.
        await conn.execute(
            EvaluationRun.__table__.delete().where(
                EvaluationRun.rfp_id == rfp_id
            )
        )

        # 2. Set Requirement.rfp_id to NULL (and document_id to NULL so
        # requirements survive backing Document deletion), preserving
        # requirements and their workspace_id association.  Execute via the
        # underlying DBAPI connection to guarantee immediate execution before
        # the Document is deleted (which would otherwise cascade-delete
        # requirements via Requirement.document_id ON DELETE CASCADE).
        await conn.execute(
            text(
                "UPDATE requirements SET rfp_id = NULL, document_id = NULL "
                "WHERE rfp_id = :rfp_id"
            ),
            {"rfp_id": rfp_id},
        )

        # 2b. Null out ExtractionRun.document_id so deleting the Document does
        # not cascade-delete ExtractionRuns (which would in turn cascade-delete
        # their Requirements via Requirement.run_id ON DELETE CASCADE).
        if doc_db_id is not None:
            await conn.execute(
                text(
                    "UPDATE extraction_runs SET document_id = NULL "
                    "WHERE document_id = :doc_id"
                ),
                {"doc_id": doc_db_id},
            )

        # 3. Delete the Rfp row.
        await conn.execute(
            Rfp.__table__.delete().where(Rfp.id == rfp_id)
        )

        # 4. Delete the backing Document row; chunks are removed via the
        # established ORM cascade (all, delete-orphan) and DB-level
        # ON DELETE CASCADE on document_chunks.document_id.
        if doc_db_id is not None:
            await conn.execute(
                Document.__table__.delete().where(Document.id == doc_db_id)
            )

        await session.commit()

        return {
            "rfp_id": str(rfp_id),
            "doc_id": doc_id,
            "deleted": True,
            "workspace_id": str(workspace_id),
        }


# ---------------------------------------------------------------------------
# RFP-scoped analysis
# ---------------------------------------------------------------------------


async def async_analyze_rfp_by_id(
    rfp_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> Optional[RFPAnalysis]:
    """Analyze an existing RFP by its ID using the backing Document content.

    Loads the Rfp and its backing Document, validates eligibility,
    updates processing_status through the analysis lifecycle, and returns
    the structured analysis result.

    Args:
        rfp_id: RFP UUID to analyze.
        workspace_id: Workspace UUID the RFP belongs to.

    Returns:
        RFPAnalysis if successful, None if RFP not found or ineligible.

    Raises:
        ValueError: If document has no extractable text.
        RuntimeError: If AI provider fails.
    """
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload
    from app.models.document_chunk import DocumentChunk
    from app.models.document import Document

    factory = get_async_session_factory()
    async with factory() as session:
        # Load RFP with backing Document
        stmt = (
            select(Rfp)
            .options(selectinload(Rfp.document))
            .where(
                Rfp.id == rfp_id,
                Rfp.workspace_id == workspace_id,
            )
        )
        result = await session.execute(stmt)
        rfp = result.scalar_one_or_none()

        if rfp is None:
            return None

        # Reject permanently deleted RFPs
        if rfp.permanently_deleted_at is not None:
            return None

        # Reject trashed RFPs
        if rfp.status == "trashed":
            return None

        # Only uploaded RFPs are eligible for analysis
        if rfp.status != "uploaded":
            return None

        if rfp.document is None:
            return None

        doc_id = rfp.document.doc_id
        doc_db_id = rfp.document.id
        ws_str = workspace_id_str(workspace_id)

        # Transition to analyzing
        rfp.processing_status = "analyzing"
        await session.commit()

    try:
        # Retrieve chunks directly from database for RFP document
        # (vector store's get_document_chunks filters for company_knowledge only)
        async with factory() as session:
            stmt = (
                select(DocumentChunk)
                .join(Document, DocumentChunk.document_id == Document.id)
                .where(
                    Document.workspace_id == workspace_id,
                    Document.doc_id == doc_id,
                    Document.id == doc_db_id,
                )
                .order_by(DocumentChunk.chunk_index)
            )
            result = await session.execute(stmt)
            chunks = result.scalars().all()

        if not chunks:
            raise ValueError(f"No chunks found for document '{doc_id}'")

        # Convert to format expected by reconstruct_pages_from_chunks
        chunk_dicts = [
            {
                "chunk_id": str(chunk.id),
                "doc_id": doc_id,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "page_number": chunk.chunk_metadata.get("page_number", 1),
                "character_start": chunk.chunk_metadata.get("character_start"),
                "character_end": chunk.chunk_metadata.get("character_end"),
                "source_filename": chunk.chunk_metadata.get("source_filename"),
            }
            for chunk in chunks
        ]

        # Reconstruct pages from chunks
        pages = reconstruct_pages_from_chunks(chunk_dicts)

        # Build normalized text
        text = build_normalized_text(pages)
        if not text or not text.strip():
            raise ValueError("No extractable text found in document")

        # Perform analysis
        analysis = analyze_text(text)

        # Update processing_status to completed
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp_id)
            result = await session.execute(stmt)
            rfp = result.scalar_one_or_none()
            if rfp is not None:
                rfp.processing_status = "completed"
                # Store analysis metadata
                rfp.analysis_metadata = {
                    "title": analysis.title,
                    "client": analysis.client,
                    "deadline": analysis.deadline,
                    "budget": analysis.budget,
                    "requirement_count": len(analysis.requirements),
                    "deliverable_count": len(analysis.deliverables),
                    "evaluation_criteria_count": len(analysis.evaluation_criteria),
                    "submission_requirement_count": len(analysis.submission_requirements),
                    "analyzed_at": datetime.now(timezone.utc).isoformat(),
                }
                await session.commit()

        return analysis

    except Exception as exc:
        # Update processing_status to failed
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp_id)
            result = await session.execute(stmt)
            rfp = result.scalar_one_or_none()
            if rfp is not None:
                rfp.processing_status = "failed"
                rfp.analysis_metadata = {
                    "error_code": "ANALYSIS_FAILED",
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                }
                await session.commit()
        # Re-raise for controller to handle
        raise
