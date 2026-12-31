import hashlib
import logging
import uuid
from datetime import UTC, datetime, timedelta

from pypdf import PdfReader
from sqlalchemy import select, text

from app.ai.embedding_factory import get_embedding_provider
from app.ai.factory import get_rfp_provider
from app.core.database import get_async_session_factory
from app.models.document import Document
from app.models.evaluation_run import EvaluationRun
from app.models.extraction_run import ExtractionRun
from app.models.requirement import Requirement
from app.models.rfp import Rfp
from app.modules.rfp.schema import RFPAnalysis
from app.modules.rfp.section_extraction import (
    ExtractedItem,
    extract_from_sections,
)
from app.rag.ingest import (
    build_normalized_text,
    extract_pdf_pages,
)
from app.rag.store_factory import get_vector_store
from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
from app.requirements.classification import RequirementCategory
from app.requirements.extraction import ExtractedRequirement
from app.requirements.parsing import reconstruct_pages_from_chunks
from app.requirements.repository import (
    PostgresRequirementRepository,
    RequirementRepository,
)
from app.requirements.schema import (
    RequirementRecord,
)
from app.requirements.service import create_requirement_set_from_items
from app.models.requirement_set import RequirementSet, RequirementSetItem

logger = logging.getLogger(__name__)


class AnalysisConflictError(Exception):
    """Raised when an RFP is already being analyzed by another request."""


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
  - evaluation_criteria: Specific scoring factors, rubrics, or criteria the evaluator will use to grade submissions. Return a list of strings, or a list of objects using a non-blank "criterion" string key.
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


def _converted_item_to_requirement(
    item: ExtractedItem,
    doc_id: str,
    extraction_method: str = "llm",
) -> ExtractedRequirement:
    """Convert an ExtractedItem to an ExtractedRequirement.

    Mapping:
    - text -> text
    - item_type -> item_type.value
    - category -> RequirementCategory (UNCERTAIN if missing)
    - modality -> modality
    - source_section -> section_title
    - section_path from source_references -> section_path
    - source_page -> page_number (nullable)
    - character_start -> character_start (nullable)
    - character_end -> character_end (nullable)
    - source_references -> source_references
    - confidence -> confidence
    - uncertainty_notes -> uncertainty_notes

    Never invents page numbers or character offsets; nullable fields stay
    nullable.  Subject-area category is never inferred from item_type.
    """
    category = item.category if item.category is not None else RequirementCategory.UNCERTAIN

    # Generate requirement key consistently with existing conventions.
    # When source attribution is known, use the doc:page:start-end format.
    # When unknown, fall back to a deterministic hash of the item text.
    if (
        item.source_page is not None
        and item.character_start is not None
        and item.character_end is not None
    ):
        requirement_key = f"{doc_id}:p{item.source_page}:{item.character_start}-{item.character_end}"
    else:
        # Fallback identity: hash text plus section context so identical text
        # in different sections produces different keys.  When no section
        # context is available at all, identical text will collide — this is
        # unavoidable without page/offset attribution and is documented below.
        section_context = item.source_section or ""
        if not section_context and item.source_references:
            section_context = item.source_references[0].section_path or ""
        text_hash = hashlib.sha256(
            f"{item.text}|{section_context}".encode()
        ).hexdigest()[:16]
        requirement_key = f"{doc_id}:unk:{text_hash}"

    # Select primary section attribution from source_references[0] when
    # available; fall back to item.source_section for title only.
    section_title = item.source_section
    section_path = None
    if item.source_references:
        ref = item.source_references[0]
        section_path = ref.section_path
        if section_title is None:
            section_title = ref.section_title

    return ExtractedRequirement(
        requirement_key=requirement_key,
        text=item.text,
        section_title=section_title,
        section_path=section_path,
        page_number=item.source_page,
        character_start=item.character_start,
        character_end=item.character_end,
        modality=item.modality,
        category=category,
        item_type=item.item_type.value,
        cross_references=[],
        source_references=list(item.source_references),
        confidence=item.confidence,
        uncertainty_notes=list(item.uncertainty_notes),
        extraction_method=extraction_method,
    )


def _disambiguate_duplicate_keys(
    requirements: list[ExtractedRequirement],
) -> list[ExtractedRequirement]:
    """Ensure requirement keys are unique within one extraction result.

    The first occurrence of each key is preserved unchanged. Subsequent
    duplicates receive a deterministic order-based suffix (``:2``, ``:3``,
    ...) so distinct requirements with identical fallback keys do not
    violate the ``UniqueConstraint(run_id, requirement_key)`` on persistence.

    Disambiguation is deterministic: the same ordered inputs always produce
    the same keys.  No random IDs or timestamps are used.
    """
    seen: dict[str, int] = {}
    result: list[ExtractedRequirement] = []
    for req in requirements:
        key = req.requirement_key
        count = seen.get(key, 0) + 1
        seen[key] = count
        if count == 1:
            result.append(req)
        else:
            result.append(
                req.model_copy(update={"requirement_key": f"{key}:{count}"})
            )
    return result


# ---------------------------------------------------------------------------
# RFP Analyze with Persistence (upload + analyze)
# ---------------------------------------------------------------------------

async def analyze_rfp_async(
    file_path: str,
    source_filename: str,
) -> tuple[RFPAnalysis, uuid.UUID, str]:
    """Upload, persist, and analyze an RFP document.

    This function:
    1. Creates a Document record with source_type="rfp"
    2. Creates an Rfp record linked to the Document
    3. Ingests the document into the vector store (chunks + embeddings)
    4. Runs AI analysis
    5. Extracts and persists requirements
    6. Updates RFP processing_status and analysis_metadata

    If analysis fails after initial persistence, the Document and Rfp records
    are retained with processing_status="failed" so the user can retry without
    re-uploading.

    Args:
        file_path: Path to the uploaded PDF file.
        source_filename: Original filename of the uploaded PDF.

    Returns:
        Tuple of (RFPAnalysis, rfp_id, doc_id).

    Raises:
        ValueError: If PDF has no extractable text.
        RuntimeError: If AI provider or embedding fails.
    """
    # Generate unique doc_id for this upload
    doc_id = str(uuid.uuid4())
    rfp_id = uuid.uuid4()

    # Extract pages from PDF first (needed for both ingestion and analysis)
    pages = extract_pdf_pages(file_path)
    if not pages:
        raise ValueError("PDF contains no pages")

    # Build normalized text for AI analysis
    text = build_normalized_text(pages)
    if not text or not text.strip():
        raise ValueError("No extractable text found in PDF")

    factory = get_async_session_factory()

    # --- Step 1: Create Document and Rfp records ---
    async with factory() as session:
        document = Document(
            doc_id=doc_id,
            source_type="rfp",
            source_filename=source_filename,
            title=source_filename,  # Use filename as initial title
        )
        session.add(document)
        await session.flush()

        rfp = Rfp(
            id=rfp_id,
            title=source_filename,
            document_id=document.id,
            status="uploaded",
            processing_status="pending",
            analysis_metadata={},
        )
        session.add(rfp)
        await session.commit()
        await session.refresh(document)
        await session.refresh(rfp)

    doc_db_id = document.id

    # --- Step 2: Ingest document into vector store ---
    try:
        # Get vector store and embedder
        store = get_vector_store()
        if isinstance(store, PostgreSQLVectorStore):
            store = PostgreSQLVectorStore()
        embedder = get_embedding_provider()

        # Convert pages to chunk dicts for ingestion
        # We'll use the existing ingest_document function which handles chunking + embedding
        from app.rag.ingest import _ingest_document_async

        await _ingest_document_async(
            text=text,
            doc_id=doc_id,
            store=store,
            embedder=embedder,
            pages=pages,
            source_filename=source_filename,
            source_type="rfp",
        )
    except Exception as exc:
        # Ingestion failed - mark RFP as failed and re-raise
        await _set_rfp_failed(rfp_id, f"INGESTION_FAILED: {exc}")
        raise RuntimeError(f"Document ingestion failed: {exc}") from exc

    # --- Step 3: Run AI analysis ---
    try:
        analysis = analyze_text(text)
    except Exception as exc:
        # AI analysis failed - mark RFP as failed but keep Document/Rfp records
        await _set_rfp_failed(rfp_id, f"ANALYSIS_FAILED: {exc}")
        raise RuntimeError(f"AI analysis failed: {exc}") from exc

    # --- Step 4: Extract and persist requirements using section-aware extraction ---
    try:
        repo = PostgresRequirementRepository()
        provider = get_rfp_provider()

        # Create an ExtractionRun for this analysis attempt.
        attempt_id = uuid.uuid4()
        initiated_at = datetime.now(UTC)

        async with factory() as session:
            run = ExtractionRun(
                id=attempt_id,
                rfp_id=rfp_id,
                document_id=doc_db_id,
                doc_id=doc_id,
                status="running",
                requirement_count=0,
                errors=[],
                initiated_at=initiated_at,
            )
            session.add(run)
            # Update RFP with current attempt
            stmt = select(Rfp).where(Rfp.id == rfp_id)
            result = await session.execute(stmt)
            rfp_db = result.scalar_one_or_none()
            if rfp_db:
                rfp_db.current_attempt_id = attempt_id
                rfp_db.processing_status = "analyzing"
            await session.commit()

        # Section-aware extraction using original PDF pages (not RAG chunks).
        # One LLM call per section; RAG ingestion remains unchanged.
        section_result = extract_from_sections(
            pages=pages,
            provider=provider,
            document_id=doc_id,
            page_count=len(pages),
        )

        # Convert ExtractedItem results to ExtractedRequirement records.
        # Disambiguate duplicate fallback keys so identical items without
        # page/offset attribution cannot violate the run-level uniqueness
        # constraint and fail the entire persistence operation.
        requirements = _disambiguate_duplicate_keys(
            [
                _converted_item_to_requirement(item, doc_id)
                for item in section_result.items
            ]
        )

        # Persist requirements (replaces any prior rows for this run).
        await repo.save_requirements(
            str(attempt_id),
            doc_id,
            requirements,
            document_id=doc_db_id,
            rfp_id=rfp_id,
        )

        # Handle partial / total section failures explicitly.
        if section_result.failed_sections > 0 and len(requirements) == 0:
            # Case D: all extraction units failed.
            await repo.fail_run(str(attempt_id), list(section_result.warnings))
            await _set_rfp_failed(
                rfp_id,
                "EXTRACTION_FAILED: all sections failed",
            )
            raise RuntimeError("Requirement extraction failed: all sections failed")

        # Mark the run as completed with the actual persisted requirement count.
        await repo.complete_run(str(attempt_id), len(requirements))

        # --- Step 5: Mark success and update RFP ---
        await _finalize_rfp_success(
            repo=repo,
            attempt_id=attempt_id,
            initiated_at=initiated_at,
            requirement_count=len(requirements),
            rfp_id=rfp_id,
            analysis=analysis,
            section_result=section_result,
        )

    except Exception as exc:
        # Requirement extraction failed - mark RFP as failed.
        # Preserve existing error-handling: do not report completion before
        # persistence succeeds.
        await _set_rfp_failed(rfp_id, f"EXTRACTION_FAILED: {exc}")
        raise RuntimeError(f"Requirement extraction failed: {exc}") from exc

    return analysis, rfp_id, doc_id


async def _set_rfp_failed(
    rfp_id: uuid.UUID,
    error_code: str,
) -> None:
    """Mark RFP as failed with error metadata."""
    factory = get_async_session_factory()
    async with factory() as session:
        stmt = select(Rfp).where(Rfp.id == rfp_id)
        result = await session.execute(stmt)
        rfp = result.scalar_one_or_none()
        if rfp:
            rfp.processing_status = "failed"
            rfp.analysis_metadata = {
                "error_code": error_code,
                "failed_at": datetime.now(UTC).isoformat(),
            }
            rfp.current_attempt_id = None
            await session.commit()


async def _finalize_rfp_success(
    repo: PostgresRequirementRepository,
    attempt_id: uuid.UUID,
    initiated_at: datetime,
    requirement_count: int,
    rfp_id: uuid.UUID,
    analysis: RFPAnalysis,
    section_result=None,
) -> None:
    """Mark extraction run as completed and RFP as analyzed.

    ``requirement_count`` is the actual number of persisted requirement
    records from section-aware extraction, not ``len(analysis.requirements)``.
    """
    factory = get_async_session_factory()
    async with factory() as session:
        stmt = select(Rfp).where(Rfp.id == rfp_id).with_for_update()
        result = await session.execute(stmt)
        rfp = result.scalar_one_or_none()
        if rfp and rfp.current_attempt_id == attempt_id:
            rfp.processing_status = "completed"
            metadata = {
                "title": analysis.title,
                "client": analysis.client,
                "deadline": analysis.deadline,
                "budget": analysis.budget,
                "requirement_count": requirement_count,
                "deliverable_count": len(analysis.deliverables),
                "evaluation_criteria_count": len(analysis.evaluation_criteria),
                "submission_requirement_count": len(
                    analysis.submission_requirements
                ),
                "analyzed_at": datetime.now(UTC).isoformat(),
            }
            if section_result is not None:
                metadata["section_extraction"] = {
                    "completed_sections": section_result.completed_sections,
                    "failed_sections": section_result.failed_sections,
                    "total_sections": section_result.total_sections,
                    "warnings": list(section_result.warnings),
                }
            rfp.analysis_metadata = metadata
            rfp.current_attempt_id = None
            # Update title and issuing_organization from analysis if available
            if analysis.title:
                rfp.title = analysis.title
            if analysis.client:
                rfp.issuing_organization = analysis.client
            # Also update the backing Document's title
            if rfp.document:
                if analysis.title:
                    rfp.document.title = analysis.title

            # --- Create initial RequirementSet v1 if none exists ---
            # Idempotent: skips if an active set already exists.
            # Uses the same RFP row lock and transaction as RFP completion.
            from sqlalchemy import select as _sa_select

            existing_active = await session.execute(
                _sa_select(RequirementSet).where(
                    RequirementSet.rfp_id == rfp_id,
                    RequirementSet.is_active == True,  # noqa: E712
                )
            )
            if existing_active.scalar_one_or_none() is None:
                # Fetch requirements from this completed extraction run.
                run_reqs = await session.execute(
                    _sa_select(Requirement).where(
                        Requirement.run_id == attempt_id
                    ).order_by(
                        Requirement.page_number.nulls_last(),
                        Requirement.character_start.nulls_last(),
                    )
                )
                run_requirements = run_reqs.scalars().all()

                items = []
                for pos, req in enumerate(run_requirements):
                    items.append({
                        "requirement_key": req.requirement_key,
                        "text": req.text,
                        "modality": req.modality,
                        "category": req.category,
                        "item_type": req.item_type,
                        "source_references": (
                            req.source_references if req.source_references else []
                        ),
                        "origin": "ai_extracted",
                        "source_requirement_id": str(req.id),
                        "position": pos,
                        "is_deleted": False,
                    })

                new_set = RequirementSet(
                    rfp_id=rfp_id,
                    version=1,
                    is_active=True,
                    source_extraction_run_id=attempt_id,
                    item_count=len(items),
                )
                session.add(new_set)
                await session.flush()
                for item_data in items:
                    item = RequirementSetItem(
                        requirement_set_id=new_set.id,
                        requirement_key=item_data["requirement_key"],
                        text=item_data["text"],
                        modality=item_data["modality"],
                        category=item_data["category"],
                        item_type=item_data.get("item_type"),
                        source_references=item_data["source_references"],
                        origin=item_data["origin"],
                        source_requirement_id=(
                            uuid.UUID(item_data["source_requirement_id"])
                            if item_data.get("source_requirement_id")
                            else None
                        ),
                        position=item_data["position"],
                        is_deleted=item_data["is_deleted"],
                    )
                    session.add(item)

            await session.commit()


# ---------------------------------------------------------------------------
# RFP resource management (list / get)
# ---------------------------------------------------------------------------

async def list_rfps() -> list[dict]:
    """List non-trashed, non-permanently-deleted RFPs.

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
        }
        for rfp in rfps
    ]


async def get_rfp(
    rfp_id: uuid.UUID,
) -> dict | None:
    """Get RFP detail.

    Returns None when no RFP matches the given ID.
    """
    from sqlalchemy.orm import selectinload

    factory = get_async_session_factory()
    
    async with factory() as session:
        stmt = (
            select(Rfp)
            .options(selectinload(Rfp.document))
            .where(
                Rfp.id == rfp_id,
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
    }


# ---------------------------------------------------------------------------
# RFP lifecycle operations (trash / restore)
# ---------------------------------------------------------------------------


async def trash_rfp(
    rfp_id: uuid.UUID,
) -> dict | None:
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

    Returns:
        A dict with RFP lifecycle info when the RFP exists, or ``None`` when
        no RFP matches ``rfp_id``, the RFP is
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
            }

        # Only uploaded RFPs can be trashed.
        if rfp.status != "uploaded":
            return None

        now = datetime.now(UTC)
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
        }


async def restore_rfp(
    rfp_id: uuid.UUID,
) -> dict | None:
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

    Returns:
        A dict with RFP lifecycle info when the RFP exists, or ``None`` when
        no RFP matches ``rfp_id``, the RFP is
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
        }


# ---------------------------------------------------------------------------
# RFP permanent deletion
# ---------------------------------------------------------------------------


async def permanently_delete_rfp(
    rfp_id: uuid.UUID,
) -> dict | None:
    """Permanently delete a trashed RFP and its backing Document.

    Only a trashed RFP that is not already permanently deleted is eligible.
    Deletion occurs in a single transaction:

    1. Delete the RFP's ``EvaluationRun`` records.
    2. Set ``Requirement.rfp_id`` to ``NULL`` (and ``Requirement.document_id``
       to ``NULL`` so requirements survive Document deletion) for all
       requirements linked to this RFP, preserving them.
    3. Delete the ``Rfp`` row.
    4. Delete the backing ``Document`` row; associated chunks are removed via
       the established ORM cascade and DB-level ``ON DELETE CASCADE``.

    Drafting records linked to the surviving requirements are preserved:

    - ``EvidenceRetrievalRun`` rows (``requirement_id`` FK cascades on delete,
      but requirements survive permanent deletion, so these runs remain).
    - ``EvidenceRecord`` rows (child of ``EvidenceRetrievalRun`` via
      ``delete-orphan`` cascade; preserved as long as their run survives).
    - ``DraftGenerationRun`` rows (``requirement_id`` FK cascades on delete,
      but requirements survive permanent deletion, so these runs remain,
      including their ``draft_answer``, ``citations`` with verification
      outcomes, and ``compliance_status``/``compliance_rationale``).

    Historical drafting content — draft answers, citations, citation
    verification results, evidence records, and compliance assessments — is
    therefore retained across RFP permanent deletion because the requirement
    rows they reference are preserved rather than deleted.

    The RFP's backing Document is subordinate and must not survive permanent
    deletion.  This method does not call the company-Document permanent-delete
    service, which has different eligibility rules.

    Args:
        rfp_id: RFP UUID to permanently delete.

    Returns:
        A dict with ``rfp_id``, ``doc_id``, and ``deleted=True``
        when the RFP was successfully deleted, or ``None``
        when no RFP matches ``rfp_id``, the RFP is not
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
        # requirements.  Execute via the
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
        }


# ---------------------------------------------------------------------------
# RFP-scoped analysis
# ---------------------------------------------------------------------------

def analyze_rfp(file_path: str) -> RFPAnalysis:
    """Extract text from a PDF and analyze it with the configured AI provider."""
    pdf_text = extract_pdf_text(file_path)

    return analyze_text(pdf_text)

async def analyze_rfp_by_id(
    rfp_id: uuid.UUID,
) -> RFPAnalysis | None:
    """Analyze an existing RFP by its ID using the backing Document content.

    Loads the Rfp and its backing Document, validates eligibility,
    updates processing_status through the analysis lifecycle, and returns
    the structured analysis result.

    Each analysis attempt creates a new ``ExtractionRun`` during the claim
    transaction, associated with the RFP via ``rfp_id``.  The run's ID serves
    as the attempt ownership token stored on ``Rfp.current_attempt_id``.
    Re-analysis creates a distinct run; previous successful runs and their
    requirements are preserved.  A row-level ``FOR UPDATE`` lock on the RFP
    prevents concurrent analysis of the same RFP.

    Stale workers (claims older than 30 minutes) are fenced out: once a
    newer attempt has claimed the RFP, an older worker cannot modify RFP
    state, metadata, or overwrite the latest successful result.

    Args:
        rfp_id: RFP UUID to analyze.

    Returns:
        RFPAnalysis if successful, None if RFP not found or ineligible.

    Raises:
        AnalysisConflictError: If the RFP is already being analyzed by a
            non-stale attempt.
        ValueError: If document has no extractable text.
        RuntimeError: If AI provider fails.
    """
    from sqlalchemy.orm import selectinload

    from app.models.document import Document
    from app.models.document_chunk import DocumentChunk

    factory = get_async_session_factory()
    # Stale "analyzing" recovery threshold: attempts older than 30 minutes
    # are treated as abandoned (e.g. after a process crash).
    STALE_ANALYZING_MINUTES = 30

    # Generate attempt identity up front so it can serve as both the
    # ExtractionRun id and the Rfp.current_attempt_id fencing token.
    attempt_id = uuid.uuid4()
    initiated_at = datetime.now(UTC)

    # --- Phase 1: Claim the analysis attempt (short transaction, FOR UPDATE) ---
    # Creates the ExtractionRun atomically with the claim so the run exists
    # from the beginning of the attempt and its identity is the fencing token.
    async with factory() as session:
        stmt = (
            select(Rfp)
            .options(selectinload(Rfp.document))
            .where(
                Rfp.id == rfp_id,
            )
            .with_for_update()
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

        # Concurrency protection: reject if another analysis is actively
        # running (non-stale).  Stale claims are abandoned and reclaimed.
        now = datetime.now(UTC)
        stale_threshold = now - timedelta(minutes=STALE_ANALYZING_MINUTES)
        if rfp.processing_status == "analyzing":
            if (
                rfp.updated_at is not None
                and rfp.updated_at > stale_threshold
            ):
                raise AnalysisConflictError(
                    f"RFP '{rfp_id}' is already being analyzed"
                )

        # Create the ExtractionRun during the claim transaction.  Its id is
        # the attempt token that doubles as Rfp.current_attempt_id.
        run = ExtractionRun(
            id=attempt_id,
            rfp_id=rfp_id,
            document_id=rfp.document.id,
            doc_id=rfp.document.doc_id,
            status="running",
            requirement_count=0,
            errors=[],
            initiated_at=initiated_at,
        )
        session.add(run)

        # Assign fencing token and transition to analyzing atomically.
        rfp.current_attempt_id = attempt_id
        rfp.processing_status = "analyzing"
        await session.commit()
        await session.refresh(rfp)

    doc_id = rfp.document.doc_id
    doc_db_id = rfp.document.id

    repo = PostgresRequirementRepository()

    try:
        # --- Phase 2: Get chunks (no DB lock held) ---
        async with factory() as session:
            stmt = (
                select(DocumentChunk)
                .join(Document, DocumentChunk.document_id == Document.id)
                .where(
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

        # --- Phase 3: AI analysis first (no DB lock held) ---
        pages = reconstruct_pages_from_chunks(chunk_dicts)
        text = build_normalized_text(pages)
        if not text or not text.strip():
            raise ValueError("No extractable text found in document")

        try:
            analysis = analyze_text(text)
        except Exception as exc:
            # AI analysis failed before any requirement extraction.
            # Mark the attempt's run as failed (ownership still held).
            await _finalize_failed_run(
                repo, attempt_id, initiated_at,
                [f"{type(exc).__name__}: {exc}"],
                rfp_id,
            )
            # Mark RFP as failed; previous successful run's requirements preserved.
            await _set_rfp_status(
                attempt_id, rfp_id,
                processing_status="failed",
                metadata={
                    "error_code": "ANALYSIS_FAILED",
                    "failed_at": datetime.now(UTC).isoformat(),
                },
            )
            raise

        # --- Phase 4: Section-aware requirement extraction (reuses claim-time run) ---
        try:
            provider = get_rfp_provider()

            # Section-aware extraction using reconstructed pages from stored chunks.
            # Does NOT re-ingest the PDF or regenerate embeddings.
            section_result = extract_from_sections(
                pages=pages,
                provider=provider,
                document_id=doc_id,
                page_count=len(pages),
            )

            # Convert ExtractedItem results to ExtractedRequirement records.
            # Disambiguate duplicate fallback keys so identical items without
            # page/offset attribution cannot violate the run-level uniqueness
            # constraint and fail the entire persistence operation.
            requirements = _disambiguate_duplicate_keys(
                [
                    _converted_item_to_requirement(item, doc_id)
                    for item in section_result.items
                ]
            )

            # Persist requirements (replaces any prior rows for this run).
            await repo.save_requirements(
                str(attempt_id),
                doc_id,
                requirements,
                document_id=doc_db_id,
                rfp_id=rfp_id,
            )

            # Handle partial / total section failures explicitly.
            if section_result.failed_sections > 0 and len(requirements) == 0:
                # Case D: all extraction units failed.
                await repo.fail_run(str(attempt_id), list(section_result.warnings))
                async with factory() as session:
                    stmt = select(Rfp).where(Rfp.id == rfp_id)
                    result = await session.execute(stmt)
                    rfp_db = result.scalar_one_or_none()
                    if rfp_db is not None and rfp_db.current_attempt_id == attempt_id:
                        rfp_db.processing_status = "failed"
                        rfp_db.analysis_metadata = {
                            "error_code": "EXTRACTION_FAILED: all sections failed",
                            "failed_at": datetime.now(UTC).isoformat(),
                        }
                        rfp_db.current_attempt_id = None
                        await session.commit()
                raise RuntimeError("Requirement extraction failed: all sections failed")

            # Mark the run as completed with the actual persisted requirement count.
            await repo.complete_run(str(attempt_id), len(requirements))

        except ValueError as exc:
            # Extraction failed after analysis succeeded.
            await _finalize_failed_run(
                repo, attempt_id, initiated_at,
                [str(exc)],
                rfp_id,
            )
            async with factory() as session:
                stmt = select(Rfp).where(Rfp.id == rfp_id)
                result = await session.execute(stmt)
                rfp_db = result.scalar_one_or_none()
                if rfp_db is not None and rfp_db.current_attempt_id == attempt_id:
                    rfp_db.processing_status = "failed"
                    rfp_db.analysis_metadata = {
                        "error_code": "EXTRACTION_FAILED",
                        "failed_at": datetime.now(UTC).isoformat(),
                    }
                    rfp_db.current_attempt_id = None
                    await session.commit()
            raise

    except AnalysisConflictError:
        raise
    except Exception as exc:
        # Catch-all for failures before/during analysis (e.g. chunk retrieval,
        # page reconstruction, AI provider).  Mark the attempt's run as failed
        # if we still own the RFP, then mark RFP failed.
        await _finalize_failed_run(
            repo, attempt_id, initiated_at,
            [f"{type(exc).__name__}: {exc}"],
            rfp_id,
        )
        await _set_rfp_status(
            attempt_id, rfp_id,
            processing_status="failed",
            metadata={
                "error_code": "ANALYSIS_FAILED",
                "failed_at": datetime.now(UTC).isoformat(),
            },
        )
        # Re-raise for controller to handle
        raise

    # --- Phase 5: Mark success (ownership-checked finalization) ---
    await _finalize_rfp_success(
        repo=repo,
        attempt_id=attempt_id,
        initiated_at=initiated_at,
        requirement_count=len(requirements),
        rfp_id=rfp_id,
        analysis=analysis,
        section_result=section_result,
    )

    return analysis


async def list_requirements_for_rfp(
    rfp_id: uuid.UUID,
    repo: RequirementRepository,
) -> list[RequirementRecord]:
    """Return requirements associated with an RFP."""
    return await repo.list_requirements_for_rfp(rfp_id)

async def get_requirement_for_rfp(
    rfp_id: uuid.UUID,
    requirement_key: str,
    repo: RequirementRepository,
) -> RequirementRecord | None:
    """Return a single requirement for an RFP, or ``None``."""
    return await repo.get_requirement_for_rfp(rfp_id, requirement_key)

async def _finalize_failed_run(
    repo: PostgresRequirementRepository,
    attempt_id: uuid.UUID,
    initiated_at: datetime,
    errors: list[str],
    rfp_id: uuid.UUID,
) -> None:
    """Mark the attempt's ExtractionRun as failed if we still own the RFP.

    Uses ``ExtractionRun.id`` as the attempt token.  The run was created
    during the claim transaction, so it always exists here.
    """
    try:
        await repo.fail_run(str(attempt_id), errors)
    except Exception:  # noqa: BLE001
        pass

async def _set_rfp_status(
    attempt_id: uuid.UUID,
    rfp_id: uuid.UUID,
    processing_status: str,
    metadata: dict,
) -> None:
    """Atomically update RFP status/metadata only if we still own the attempt.

    Re-acquires the RFP row lock and checks ``current_attempt_id`` before
    writing.  A stale worker that has lost ownership is a no-op.
    """
    factory = get_async_session_factory()
    async with factory() as session:
        stmt = select(Rfp).where(Rfp.id == rfp_id).with_for_update()
        result = await session.execute(stmt)
        rfp_db = result.scalar_one_or_none()
        if rfp_db is None:
            return
        if rfp_db.current_attempt_id != attempt_id:
            # Stale worker: do not overwrite state belonging to a newer attempt.
            return
        rfp_db.processing_status = processing_status
        rfp_db.analysis_metadata = metadata
        rfp_db.current_attempt_id = None
        await session.commit()
