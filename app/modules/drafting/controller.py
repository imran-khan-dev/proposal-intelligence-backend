"""HTTP controller for requirement-level evidence retrieval and drafting."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import HTTPException
from sqlalchemy import select

from app.ai.factory import get_rfp_provider
from app.ai.embedding_factory import get_embedding_provider
from app.ai.error_handling import handle_ai_exception
from app.core.database import get_async_session_factory
from app.modules.drafting.repository import PostgresDraftingRepository
from app.modules.drafting.export import (
    ExportFormat,
    RfpNotFoundError,
    UnsupportedFormatError,
    build_export_document,
    parse_format,
    render_export,
)
from app.modules.drafting.schema import (
    CitationVerificationResponse,
    DraftListResponse,
    EditAnswerRequest,
    EditAnswerResponse,
    DraftingStatusResponse,
    EvidenceCitationResponse,
    EvidencePassageResponse,
    LEGACY_UNVERIFIED,
    RequirementDraftResponse,
    SingleDraftResponse,
    SourceDocumentStatus,
    StartDraftingRequest,
    StartDraftingResponse,
    apply_legacy_integrity_fallback,
)
from app.modules.drafting.generation import generate_draft_for_requirement
from app.modules.drafting.retrieval import (
    EvidencePassage,
    _build_retrieval_query,
    retrieve_evidence_for_requirement,
)
from app.modules.drafting.assessment import assess_requirement_compliance
from app.modules.drafting.verification import verify_citations
from app.requirements.repository import PostgresRequirementRepository
from app.requirements.service import (
    get_active_requirement_set,
    list_requirements,
    list_requirements_for_rfp,
)
from app.modules.rfp.service import get_rfp
from app.rag.store_factory import get_vector_store
from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
from app.models.evaluation_run import EvaluationRun
from app.models.rfp import Rfp
from app.models.document import Document
from fastapi import Response

logger = logging.getLogger(__name__)


async def _enrich_citation_verifications_with_source_status(
    citations: list,
) -> list:
    """Enrich citation verification responses with current source document status.

    Collects unique source_doc_id values from citations, performs a single batch
    query on Document table by stable ``doc_id``, and maps each citation to
    its source's current lifecycle_status.

    Source availability is resolved using the scoped stable
    ``Document.doc_id`` (not the Document UUID). Known limitation: if a document
    is permanently deleted and another document is later ingested with the same
    ``doc_id``, historical citations may resolve to the replacement
    document's current status. This does not mean the original source has been
    restored.

    Args:
        citations: List of citation dicts from stored draft runs (must have 'source_doc_id' key).

    Returns:
        List of CitationVerificationResponse with source_document_status populated.
    """
    if not citations:
        return []

    # Collect unique, non-empty source_doc_id values
    source_doc_ids = {
        c.get("source_doc_id")
        for c in citations
        if isinstance(c, dict) and c.get("source_doc_id")
    }

    # Map lifecycle_status to response enum values
    status_map = {
        "active": SourceDocumentStatus.ACTIVE,
        "trashed": SourceDocumentStatus.TRASHED,
        "permanently_deleted": SourceDocumentStatus.PERMANENTLY_DELETED,
    }

    # Build doc_status_map from batch query if we have source_doc_ids to look up
    doc_status_map = {}
    if source_doc_ids:
        # Single batch query for Document.lifecycle_status by stable doc_id
        factory = get_async_session_factory()
        async with factory() as session:
            stmt = select(Document.doc_id, Document.lifecycle_status).where(
                Document.doc_id.in_(source_doc_ids),
            )
            result = await session.execute(stmt)
            doc_status_map = {row.doc_id: row.lifecycle_status for row in result}

    # Build enriched responses
    enriched = []
    for c in citations:
        if not isinstance(c, dict) or c.get("verified") is None:
            continue
        source_doc_id = c.get("source_doc_id")
        if source_doc_id:
            current_status = doc_status_map.get(source_doc_id)
            if current_status:
                source_document_status = status_map.get(current_status, SourceDocumentStatus.UNKNOWN)
            else:
                # Citation has source_doc_id but no matching Document row → permanently deleted
                source_document_status = SourceDocumentStatus.PERMANENTLY_DELETED
        else:
            source_document_status = SourceDocumentStatus.UNKNOWN

        enriched.append(
            CitationVerificationResponse(
                evidence_id=c.get("evidence_id", ""),
                excerpt=c.get("excerpt", ""),
                verified=bool(c.get("verified")),
                reason=c.get("reason", ""),
                source_doc_id=source_doc_id,
                source_document_status=source_document_status,
            )
        )
    return enriched



def _get_store():
    """Return a vector store for reading source chunks."""
    store = get_vector_store()
    if isinstance(store, PostgreSQLVectorStore):
        store = PostgreSQLVectorStore()
    return store


def _citation_verifications_from_stored(citations: list) -> list:
    """Build verification responses from persisted citation dicts (M3.3).

    Citations stored before verification ran (no ``verified`` key) yield an
    empty list so legacy drafts remain readable.
    """
    # This is kept for backward compatibility but no longer used directly
    # in controller response paths. Use _enrich_citation_verifications_with_source_status instead.
    results: list = []
    for c in citations or []:
        if not isinstance(c, dict) or c.get("verified") is None:
            continue
        results.append(
            CitationVerificationResponse(
                evidence_id=c.get("evidence_id", ""),
                excerpt=c.get("excerpt", ""),
                verified=bool(c.get("verified")),
                reason=c.get("reason", ""),
                source_doc_id=c.get("source_doc_id"),
                source_document_status=None,
            )
        )
    return results


async def _resolve_rfp_for_doc(
    session, doc_id: str
) -> Optional[uuid.UUID]:
    """Resolve the RFP ID associated with a document, if any.

    Returns ``None`` when no RFP is associated with the document.
    Raises ``HTTPException(400)`` when an RFP exists but is invalid,
    inactive, or trashed — never falling back to document-scoped retrieval.
    """
    stmt = (
        select(Rfp)
        .join(Document, Rfp.document_id == Document.id)
        .where(Document.doc_id == doc_id)
    )
    result = await session.execute(stmt)
    rfp = result.scalar_one_or_none()

    if rfp is None:
        return None

    # If RFP exists but is not active, reject drafting without falling back
    # to document-scoped retrieval.
    if (
        rfp.status != "uploaded"
        or rfp.trashed_at is not None
        or rfp.permanently_deleted_at is not None
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Document '{doc_id}' is associated with an RFP that is not active "
                f"(status: {rfp.status}, trashed: {rfp.trashed_at is not None}, "
                f"permanently deleted: {rfp.permanently_deleted_at is not None}). "
                "Drafting is only allowed for active RFPs."
            ),
        )

    return rfp.id


async def start_drafting_controller(
    request: StartDraftingRequest,
) -> StartDraftingResponse:
    """Start evidence retrieval and draft generation for all requirements of an extracted RFP.

    This is the main M3 entry point. It:
    1. Lists all extracted requirements for the document
    2. For each requirement, retrieves evidence from company knowledge base
    3. Generates an evidence-backed draft response
    4. Persists all runs and results

    If the document is associated with a first-class RFP, creates a parent
    EvaluationRun and links all child runs to it.

    Execution is synchronous and bounded (no background jobs).
    """

    # Get the extracted requirements for this document
    req_repo = PostgresRequirementRepository()

    # Resolve the RFP associated with this document before retrieving
    # requirements. RFP-associated documents must use RFP-scoped,
    # completed-run selection; legacy documents without an RFP retain
    # document-scoped behavior.
    rfp_id: Optional[uuid.UUID] = None
    evaluation_run_id: Optional[uuid.UUID] = None
    requirement_set_id: Optional[uuid.UUID] = None
    requirement_set_version: Optional[int] = None
    requirement_set_items: list = []
    requirements: list = []
    factory = get_async_session_factory()
    async with factory() as session:
        rfp_id = await _resolve_rfp_for_doc(session, request.doc_id)
        if rfp_id is not None:
            # RFP is active - load the active RequirementSet for drafting.
            active_set = await get_active_requirement_set(
                rfp_id, req_repo
            )
            if active_set is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"No active requirement set found for RFP '{rfp_id}'. "
                        "Save requirements first via POST /api/rfp/{rfp_id}/requirements:save."
                    ),
                )
            requirement_set_id = uuid.UUID(active_set["requirement_set_id"])
            requirement_set_version = active_set["version"]
            requirement_set_items = active_set.get("items", [])
            requirements = list(requirement_set_items)

            # Create parent EvaluationRun with set provenance.
            evaluation_run = EvaluationRun(
                rfp_id=rfp_id,
                status="running",
                started_at=datetime.now(timezone.utc),
                requirement_set_id=requirement_set_id,
                requirement_set_version=requirement_set_version,
            )
            session.add(evaluation_run)
            await session.commit()
            await session.refresh(evaluation_run)
            evaluation_run_id = evaluation_run.id
        else:
            # Legacy document without RFP: use document-scoped requirements.
            requirements = await list_requirements(request.doc_id, req_repo)
            if not requirements:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"No extracted requirements found for document '{request.doc_id}'. "
                        "Run requirement extraction first via POST /api/requirements/extract."
                    ),
                )

    # If RFP-associated but no items were loaded (should not happen if
    # active_set check passed), fail safely.
    if rfp_id is not None and not requirement_set_items:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No requirements found in active set for RFP '{rfp_id}'. "
                "Save requirements first via POST /api/rfp/{rfp_id}/requirements:save."
            ),
        )

    if rfp_id is None:
        # Legacy path already validated requirements above.
        pass

    # Query all document_ids associated with RFP records
    # for defense-in-depth citation verification
    rfp_document_ids: set[uuid.UUID] = set()
    async with factory() as session:
        stmt_rfp_docs = select(Rfp.document_id).where(
            Rfp.document_id.is_not(None),
        )
        result_rfp_docs = await session.execute(stmt_rfp_docs)
        # Use scalars().all() for SQLAlchemy 2.0 compatibility; fall back
        # gracefully if the result object doesn't support it (e.g., in tests
        # with minimal mock objects).
        try:
            rfp_document_ids = {row for row in result_rfp_docs.scalars().all() if row is not None}
        except AttributeError:
            # Fallback for test mocks that only implement scalar_one_or_none
            rfp_document_ids = set()

    # Initialize repositories and providers
    drafting_repo = PostgresDraftingRepository()
    store = _get_store()
    embedder = get_embedding_provider()
    try:
        provider = get_rfp_provider()
    except Exception as exc:
        logger.info("AI provider unavailable; drafts will be evidence-gap only: %s", exc)
        provider = None

    # Track orchestration outcome for parent finalization
    orchestration_failed = False
    orchestration_exception: Optional[BaseException] = None
    cancellation_exception: Optional[BaseException] = None

    # Process each requirement
    evidence_runs_created = 0
    draft_runs_created = 0
    errors = []

    try:
        for item in requirement_set_items if rfp_id is not None else requirements:
            try:
                # Get the requirement's database UUID.
                source_req_id = None
                if rfp_id is not None:
                    # RequirementSetItem-based path: use the set item directly.
                    requirement_set_item_id = uuid.UUID(item["id"])
                    requirement_text = item["text"]
                    requirement_key = item["requirement_key"]
                    section_title = None
                    section_path = None
                    category_str = item.get("category", "uncertain")
                    # For AI-extracted items, link to the source Requirement row.
                    source_req_id = item.get("source_requirement_id")
                    requirement_id = (
                        uuid.UUID(source_req_id) if source_req_id else None
                    )
                    # For AI-extracted items, require a valid source Requirement link.
                    # User-added items have no Requirement row (requirement_id=None)
                    # and are still draftable.
                    if source_req_id is not None and requirement_id is None:
                        raise ValueError(
                            f"Requirement {requirement_key} not found in database"
                        )
                else:
                    # Legacy document-scoped path.
                    requirement_id = await req_repo.get_requirement_id(
                        request.doc_id, item.requirement_key
                    )
                    requirement_set_item_id = None
                    requirement_text = item.text
                    requirement_key = item.requirement_key
                    section_title = item.section_title
                    section_path = item.section_path
                    category_str = (
                        item.category.value if hasattr(item.category, 'value')
                        else str(item.category)
                    )
                    if requirement_id is None:
                        raise ValueError(
                            f"Requirement {requirement_key} not found in database"
                        )

                # Build retrieval query
                retrieval_query = _build_retrieval_query(
                    requirement_text=requirement_text,
                    section_title=section_title,
                    section_path=section_path,
                    category=category_str,
                )

                # Create evidence retrieval run with set provenance.
                evidence_run = await drafting_repo.create_evidence_run(
                    requirement_id=requirement_id,
                    requirement_set_item_id=requirement_set_item_id,
                    query_text=retrieval_query,
                    evaluation_run_id=evaluation_run_id,
                    requirement_text_snapshot=requirement_text,
                    requirement_set_id=requirement_set_id,
                    requirement_set_version=requirement_set_version,
                )
                evidence_runs_created += 1

                # Retrieve evidence
                passages = await retrieve_evidence_for_requirement(
                    requirement_text=requirement_text,
                    embedder=embedder,
                    store=store,
                    section_title=section_title,
                    section_path=section_path,
                    category=category_str,
                    top_k=request.top_k,
                )

                # Complete evidence run
                await drafting_repo.complete_evidence_run(
                    run_id=evidence_run.run_id,
                    evidence_count=len(passages),
                    evidence_passages=passages,
                )

                # Create draft generation run with set provenance.
                draft_run = await drafting_repo.create_draft_run(
                    requirement_id=requirement_id,
                    requirement_set_item_id=requirement_set_item_id,
                    retrieval_run_id=evidence_run.run_id,
                    evaluation_run_id=evaluation_run_id,
                    requirement_text_snapshot=requirement_text,
                    requirement_set_id=requirement_set_id,
                    requirement_set_version=requirement_set_version,
                )
                draft_runs_created += 1

                # Generate draft
                draft = generate_draft_for_requirement(
                    requirement_text=requirement_text,
                    requirement_key=requirement_key,
                    requirement_id=requirement_id,
                    passages=passages,
                    section_title=section_title,
                    section_path=section_path,
                    category=category_str,
                    provider=provider,
                )

                # Independently verify citations against the retrieved evidence
                # (M3.3). Runs after generation; the draft answer is preserved and
                # failed citations are reported, not discarded.
                draft.citation_verifications = verify_citations(
                    draft.citations, passages, rfp_document_ids
                )

                # Assign a conservative compliance status from verified evidence
                # only (M3.4). The draft answer and verifications are preserved.
                assessment = assess_requirement_compliance(draft, provider)
                draft.compliance_status = assessment.status
                draft.compliance_rationale = assessment.rationale

                # Complete draft run
                await drafting_repo.complete_draft_run(
                    run_id=draft_run.run_id,
                    draft=draft,
                )

            except Exception as exc:
                logger.exception("Drafting failed for requirement %s: %s", requirement_key, exc)
                errors.append(f"{requirement_key}: {type(exc).__name__}: {exc}")

    except BaseException as exc:
        # Unexpected exception escaped the per-requirement handling
        # Handle cancellation/system-exit specially: attempt finalization then re-raise
        is_cancellation = isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit))
        if is_cancellation:
            cancellation_exception = exc
        else:
            orchestration_failed = True
            orchestration_exception = exc
            logger.exception("Drafting orchestration failed unexpectedly: %s", exc)
    finally:
        # Finalize parent EvaluationRun if it was created
        if evaluation_run_id is not None:
            finalization_error = None
            try:
                async with factory() as session:
                    eval_run = await session.get(EvaluationRun, evaluation_run_id)
                    if eval_run is not None:
                        eval_run.completed_at = datetime.now(timezone.utc)
                        if orchestration_failed:
                            eval_run.status = "failed"
                            if orchestration_exception is not None:
                                eval_run.error_message = f"{type(orchestration_exception).__name__}: {orchestration_exception}"
                            else:
                                eval_run.error_message = "Orchestration failed unexpectedly"
                        elif errors and len(errors) == len(requirements):
                            eval_run.status = "failed"
                            eval_run.error_message = "; ".join(errors) if errors else "All requirements failed"
                        else:
                            eval_run.status = "completed"
                            # Preserve partial failure info in error_message for visibility
                            if errors:
                                eval_run.error_message = "; ".join(errors)
                        await session.commit()
            except Exception as exc:
                # Finalization failed - log and preserve error
                finalization_error = exc
                logger.exception(
                    "Failed to finalize EvaluationRun %s: %s", evaluation_run_id, exc
                )
            
            # If finalization failed, we cannot return a success response
            # Re-raise the original orchestration exception if one exists,
            # otherwise re-raise cancellation exception if one exists,
            # otherwise raise the finalization error
            if finalization_error is not None:
                if orchestration_failed and orchestration_exception is not None:
                    # Original exception takes precedence, but log finalization failure
                    logger.error(
                        "Finalization failed while handling orchestration exception; "
                        "original exception will be raised: %s", finalization_error
                    )
                    raise orchestration_exception
                elif cancellation_exception is not None:
                    # Cancellation takes precedence over finalization error, but log it
                    logger.error(
                        "Finalization failed while handling cancellation; "
                        "cancellation will be raised: %s", finalization_error
                    )
                    raise cancellation_exception
                else:
                    raise finalization_error

        # Re-raise the orchestration exception if one occurred (and no finalization error)
        if orchestration_failed and orchestration_exception is not None:
            raise orchestration_exception

        # Re-raise cancellation exception if one occurred
        if cancellation_exception is not None:
            raise cancellation_exception

    # Determine overall status for response (only reached on normal completion)
    if errors and len(errors) == len(requirements):
        overall_status = "failed"
    elif errors:
        overall_status = "partial_failure"
    else:
        overall_status = "completed"

    return StartDraftingResponse(
        doc_id=request.doc_id,
        requirements_processed=len(requirements),
        evidence_runs_created=evidence_runs_created,
        draft_runs_created=draft_runs_created,
        status=overall_status,
        errors=errors,
        evaluation_run_id=evaluation_run_id,
    )


async def list_drafts_controller(
    doc_id: str,
) -> DraftListResponse:
    """List all draft responses for a document's requirements."""

    # Resolve the RFP associated with this document. RFP-associated documents
    # use RFP-scoped, completed-run selection; legacy documents without an RFP
    # retain document-scoped behavior.
    req_repo = PostgresRequirementRepository()
    factory = get_async_session_factory()
    async with factory() as session:
        rfp_id = await _resolve_rfp_for_doc(session, doc_id)

    try:
        if rfp_id is not None:
            # Use active RequirementSet items, not raw Requirement records, so
            # draft text and requirement text always belong to the same set
            # version.
            active_set = await get_active_requirement_set(rfp_id, req_repo)
            if active_set is None:
                return DraftListResponse(doc_id=doc_id, drafts=[])
            requirement_items = active_set.get("items", [])
        else:
            requirements = await list_requirements(doc_id, req_repo)
            if not requirements:
                return DraftListResponse(doc_id=doc_id, drafts=[])
            requirement_items = None
    except Exception as exc:
        logger.exception("Failed to list requirements for %s", doc_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to list requirements: {exc}"
        ) from exc

    # Get latest draft for each requirement
    drafting_repo = PostgresDraftingRepository()
    drafts = []

    if rfp_id is not None:
        for item in requirement_items:
            if item.get("is_deleted"):
                continue
            requirement_key = item["requirement_key"]
            requirement_text = item["text"]
            requirement_set_item_id = uuid.UUID(item["id"])
            try:
                draft_run = await drafting_repo.get_latest_completed_draft_run(
                    requirement_set_item_id=requirement_set_item_id,
                    requirement_set_id=uuid.UUID(active_set["requirement_set_id"]),
                    requirement_set_version=active_set["version"],
                )
                if draft_run and draft_run.draft_answer is not None:
                    integrity = apply_legacy_integrity_fallback(draft_run).integrity
                    effective_text = (
                        draft_run.requirement_text_snapshot
                        if draft_run.requirement_text_snapshot
                        else requirement_text
                    )
                    drafts.append(
                        RequirementDraftResponse(
                            requirement_id=draft_run.requirement_id,
                            requirement_key=requirement_key,
                            requirement_text=effective_text,
                            draft_answer=draft_run.draft_answer,
                            composed_answer=draft_run.composed_answer,
                            composed_segments=list(
                                draft_run.composed_segments or []
                            ),
                            integrity=integrity,
                            excluded_claims=list(
                                draft_run.excluded_claims or []
                            ),
                            review_notes=list(draft_run.review_notes or []),
                            claim_semantic_results=list(
                                draft_run.claim_semantic_results or []
                            ),
                            edited_answer=draft_run.edited_answer,
                            answer_is_edited=(
                                draft_run.edited_answer is not None
                            ),
                            citations=[
                                EvidenceCitationResponse(
                                    evidence_id=c.get("evidence_id", ""),
                                    excerpt=c.get("excerpt", ""),
                                    score=c.get("score", 0.0),
                                )
                                for c in draft_run.citations
                            ],
                            evidence_found=draft_run.evidence_found,
                            uncertainty=draft_run.uncertainty,
                            uncertainty_notes=draft_run.uncertainty_notes,
                            citation_verifications=(
                                await _enrich_citation_verifications_with_source_status(
                                    draft_run.citations
                                )
                            ),
                            compliance_status=(
                                draft_run.compliance_status
                                or "needs_review"
                            ),
                            compliance_rationale=(
                                draft_run.compliance_rationale
                                or "Assessment not available for this draft."
                            ),
                        )
                    )
            except Exception as exc:
                logger.warning(
                    "Failed to get draft for %s: %s", requirement_key, exc
                )
    else:
        for req in requirements:
            try:
                requirement_id = await req_repo.get_requirement_id(
                    doc_id, req.requirement_key
                )
                if requirement_id is None:
                    continue

                draft_run = await drafting_repo.get_latest_completed_draft_run(
                    requirement_id=requirement_id,
                )
                if draft_run and draft_run.draft_answer is not None:
                    integrity = apply_legacy_integrity_fallback(draft_run).integrity
                    drafts.append(
                        RequirementDraftResponse(
                            requirement_id=draft_run.requirement_id,
                            requirement_key=req.requirement_key,
                            requirement_text=req.text,
                            draft_answer=draft_run.draft_answer,
                            composed_answer=draft_run.composed_answer,
                            composed_segments=list(
                                draft_run.composed_segments or []
                            ),
                            integrity=integrity,
                            excluded_claims=list(
                                draft_run.excluded_claims or []
                            ),
                            review_notes=list(draft_run.review_notes or []),
                            claim_semantic_results=list(
                                draft_run.claim_semantic_results or []
                            ),
                            edited_answer=draft_run.edited_answer,
                            answer_is_edited=(
                                draft_run.edited_answer is not None
                            ),
                            citations=[
                                EvidenceCitationResponse(
                                    evidence_id=c.get("evidence_id", ""),
                                    excerpt=c.get("excerpt", ""),
                                    score=c.get("score", 0.0),
                                )
                                for c in draft_run.citations
                            ],
                            evidence_found=draft_run.evidence_found,
                            uncertainty=draft_run.uncertainty,
                            uncertainty_notes=draft_run.uncertainty_notes,
                            citation_verifications=(
                                await _enrich_citation_verifications_with_source_status(
                                    draft_run.citations
                                )
                            ),
                            compliance_status=(
                                draft_run.compliance_status
                                or "needs_review"
                            ),
                            compliance_rationale=(
                                draft_run.compliance_rationale
                                or "Assessment not available for this draft."
                            ),
                        )
                    )
            except Exception as exc:
                logger.warning("Failed to get draft for %s: %s", req.requirement_key, exc)

    return DraftListResponse(doc_id=doc_id, drafts=drafts)


async def get_draft_controller(
    doc_id: str,
    requirement_key: str,
) -> SingleDraftResponse:
    """Retrieve a single requirement's draft with full evidence and run details."""

    # Resolve the RFP associated with this document. RFP-associated documents
    # use RFP-scoped, completed-run selection; legacy documents without an RFP
    # retain document-scoped behavior.
    req_repo = PostgresRequirementRepository()
    factory = get_async_session_factory()
    async with factory() as session:
        rfp_id = await _resolve_rfp_for_doc(session, doc_id)

    # Get the requirement from the active RequirementSet (or legacy
    # document-scoped latest run when no RFP is associated).
    requirement_set_id: Optional[uuid.UUID] = None
    requirement_set_version: Optional[int] = None
    try:
        if rfp_id is not None:
            active_set = await get_active_requirement_set(rfp_id, req_repo)
            if active_set is None:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"No active requirement set found for RFP '{rfp_id}'. "
                        "Save requirements first via POST /api/rfp/{rfp_id}/requirements:save."
                    ),
                )
            requirement_set_id = uuid.UUID(active_set["requirement_set_id"])
            requirement_set_version = active_set["version"]
            requirement_set_item = None
            for item in active_set.get("items", []):
                if item.get("is_deleted"):
                    continue
                if item["requirement_key"] == requirement_key:
                    requirement_set_item = item
                    break
            if requirement_set_item is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Requirement '{requirement_key}' not found for document '{doc_id}'",
                )
            requirement_key_out = requirement_set_item["requirement_key"]
            requirement_text_out = requirement_set_item["text"]
            requirement_set_item_id = uuid.UUID(requirement_set_item["id"])
            requirement_id = (
                uuid.UUID(requirement_set_item["source_requirement_id"])
                if requirement_set_item.get("source_requirement_id")
                else None
            )
        else:
            requirement = await req_repo.get_requirement(doc_id, requirement_key)
            if requirement is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Requirement '{requirement_key}' not found for document '{doc_id}'",
                )
            requirement_key_out = requirement.requirement_key
            requirement_text_out = requirement.text
            requirement_set_item_id = None
            requirement_id = await req_repo.get_requirement_id(
                doc_id, requirement_key
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to get requirement %s for %s", requirement_key, doc_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to get requirement: {exc}"
        ) from exc

    drafting_repo = PostgresDraftingRepository()

    # Get latest draft run matched by set item version when available.
    # Validate set_id and set_version to prevent cross-version matching.
    draft_run = await drafting_repo.get_latest_draft_run(
        requirement_set_item_id=requirement_set_item_id,
        requirement_id=requirement_id,
        requirement_set_id=requirement_set_id,
        requirement_set_version=requirement_set_version,
    )

    # Get latest evidence run matched by set item version when available.
    # Validate set_id and set_version to prevent cross-version matching.
    evidence_run = await drafting_repo.get_latest_evidence_run(
        requirement_set_item_id=requirement_set_item_id,
        requirement_id=requirement_id,
        requirement_set_id=requirement_set_id,
        requirement_set_version=requirement_set_version,
    )

    # Get evidence passages
    evidence_passages = []
    retrieval_query = ""
    if evidence_run:
        retrieval_query = evidence_run.query_text
        evidence_records = await drafting_repo.list_evidence_for_run(evidence_run.run_id)
        evidence_passages = [
            EvidencePassageResponse(
                text=e.text,
                score=e.score,
                rank=e.rank,
                source_doc_id=e.source_doc_id,
                source_filename=e.source_filename,
                chunk_id=e.chunk_id,
                chunk_index=e.chunk_index,
                page_number=e.page_number,
                character_start=e.character_start,
                character_end=e.character_end,
                section_path=e.section_path,
            )
            for e in evidence_records
        ]

    # Build draft response
    draft_response = None
    if draft_run and draft_run.draft_answer is not None:
        # Apply consistent LEGACY_UNVERIFIED fallback to the nested draft_run
        # so requirement.integrity and draft_run.integrity are always aligned.
        draft_run = apply_legacy_integrity_fallback(draft_run)

        draft_response = RequirementDraftResponse(
            requirement_id=draft_run.requirement_id,
            requirement_key=requirement_key_out,
            requirement_text=(
                draft_run.requirement_text_snapshot
                if draft_run.requirement_text_snapshot
                else requirement_text_out
            ),
            draft_answer=draft_run.draft_answer,
            composed_answer=draft_run.composed_answer,
            composed_segments=list(draft_run.composed_segments or []),
            integrity=draft_run.integrity,
            excluded_claims=list(draft_run.excluded_claims or []),
            review_notes=list(draft_run.review_notes or []),
            claim_semantic_results=list(draft_run.claim_semantic_results or []),
            edited_answer=draft_run.edited_answer,
            answer_is_edited=draft_run.edited_answer is not None,
            citations=[
                EvidenceCitationResponse(
                    evidence_id=c.get("evidence_id", ""),
                    excerpt=c.get("excerpt", ""),
                    score=c.get("score", 0.0),
                )
                for c in draft_run.citations
            ],
            evidence_found=draft_run.evidence_found,
            uncertainty=draft_run.uncertainty,
            uncertainty_notes=draft_run.uncertainty_notes,
            citation_verifications=await _enrich_citation_verifications_with_source_status(
                draft_run.citations
            ),
            compliance_status=draft_run.compliance_status or "needs_review",
            compliance_rationale=draft_run.compliance_rationale
            or "Assessment not available for this draft.",
        )
    else:
        draft_response = RequirementDraftResponse(
            requirement_id=requirement_id,
            requirement_key=requirement_key_out,
            requirement_text=requirement_text_out,
            draft_answer=None,
            composed_answer=None,
            composed_segments=[],
            integrity=None,
            excluded_claims=[],
            review_notes=[],
            claim_semantic_results=[],
            edited_answer=None,
            citations=[],
            evidence_found=False,
            uncertainty="none",
            uncertainty_notes=["Draft not yet generated - use POST /api/drafting/start"],
            compliance_status="needs_review",
            compliance_rationale="Draft not yet generated - use POST /api/drafting/start",
        )

    return SingleDraftResponse(
        requirement=draft_response,
        retrieval_query=retrieval_query,
        evidence_passages=evidence_passages,
        retrieval_run=evidence_run,
        draft_run=draft_run,
    )


async def get_drafting_status_controller(
    doc_id: str,
) -> DraftingStatusResponse:
    """Report drafting status and errors for a document."""

    # Resolve the RFP associated with this document. RFP-associated documents
    # use RFP-scoped, completed-run selection; legacy documents without an RFP
    # retain document-scoped behavior.
    req_repo = PostgresRequirementRepository()
    factory = get_async_session_factory()
    async with factory() as session:
        rfp_id = await _resolve_rfp_for_doc(session, doc_id)

    try:
        if rfp_id is not None:
            active_set = await get_active_requirement_set(rfp_id, req_repo)
            if active_set is not None:
                requirement_set_id = uuid.UUID(active_set["requirement_set_id"])
                requirement_set_version = active_set["version"]
                set_items = [
                    item for item in active_set.get("items", [])
                    if not item.get("is_deleted")
                ]
            else:
                requirement_set_id = None
                requirement_set_version = None
                set_items = []
            requirements_total = len(set_items)
        else:
            requirements = await list_requirements(doc_id, req_repo)
            requirement_set_id = None
            requirement_set_version = None
            set_items = []
            requirements_total = len(requirements)
    except Exception as exc:
        logger.exception("Failed to list requirements for %s", doc_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to list requirements: {exc}"
        ) from exc

    drafting_repo = PostgresDraftingRepository()

    evidence_runs_completed = 0
    draft_runs_completed = 0
    evidence_runs_failed = 0
    draft_runs_failed = 0

    if rfp_id is not None:
        for item in set_items:
            requirement_set_item_id = (
                uuid.UUID(item["id"]) if item.get("id") else None
            )
            source_req_id = item.get("source_requirement_id")
            requirement_id = (
                uuid.UUID(source_req_id) if source_req_id else None
            )

            # Try set-scoped lookup first (works for user-added and AI items).
            evidence_run = await drafting_repo.get_latest_evidence_run(
                requirement_set_item_id=requirement_set_item_id,
                requirement_set_id=requirement_set_id,
                requirement_set_version=requirement_set_version,
            )
            if evidence_run is None and requirement_id is not None:
                # Fall back to legacy lookup for AI items.
                evidence_run = await drafting_repo.get_latest_evidence_run(
                    requirement_id=requirement_id
                )
            if evidence_run:
                if evidence_run.status == "completed":
                    evidence_runs_completed += 1
                elif evidence_run.status == "failed":
                    evidence_runs_failed += 1

            draft_run = await drafting_repo.get_latest_draft_run(
                requirement_set_item_id=requirement_set_item_id,
                requirement_set_id=requirement_set_id,
                requirement_set_version=requirement_set_version,
            )
            if draft_run is None and requirement_id is not None:
                draft_run = await drafting_repo.get_latest_draft_run(
                    requirement_id=requirement_id
                )
            if draft_run:
                if draft_run.status == "completed":
                    draft_runs_completed += 1
                elif draft_run.status == "failed":
                    draft_runs_failed += 1
    else:
        for req in requirements:
            requirement_id = await req_repo.get_requirement_id(
                doc_id, req.requirement_key
            )
            if requirement_id is None:
                continue

            # Check evidence run
            evidence_run = await drafting_repo.get_latest_evidence_run(requirement_id)
            if evidence_run:
                if evidence_run.status == "completed":
                    evidence_runs_completed += 1
                elif evidence_run.status == "failed":
                    evidence_runs_failed += 1

            # Check draft run
            draft_run = await drafting_repo.get_latest_draft_run(requirement_id)
            if draft_run:
                if draft_run.status == "completed":
                    draft_runs_completed += 1
                elif draft_run.status == "failed":
                    draft_runs_failed += 1

    # Determine overall status
    if requirements_total == 0:
        overall_status = "pending"
    elif draft_runs_completed == requirements_total and evidence_runs_completed == requirements_total:
        overall_status = "completed"
    elif draft_runs_failed > 0 or evidence_runs_failed > 0:
        overall_status = "partial_failure" if (draft_runs_completed > 0 or evidence_runs_completed > 0) else "failed"
    else:
        overall_status = "running"

    return DraftingStatusResponse(
        doc_id=doc_id,
        requirements_total=requirements_total,
        evidence_runs_completed=evidence_runs_completed,
        draft_runs_completed=draft_runs_completed,
        evidence_runs_failed=evidence_runs_failed,
        draft_runs_failed=draft_runs_failed,
        overall_status=overall_status,
    )


async def edit_answer_controller(
    doc_id: str,
    requirement_key: str,
    request: EditAnswerRequest,
) -> EditAnswerResponse:

    req_repo = PostgresRequirementRepository()
    factory = get_async_session_factory()
    async with factory() as session:
        rfp_id = await _resolve_rfp_for_doc(session, doc_id)

    requirement_set_id = None
    requirement_set_version = None
    requirement_set_item_id = None
    requirement_id = None

    if rfp_id is not None:
        # RFP-associated document: resolve against the active RequirementSet.
        active_set = await get_active_requirement_set(rfp_id, req_repo)
        if active_set is None:
            raise HTTPException(
                status_code=404,
                detail=f"No active requirement set found for RFP '{rfp_id}'. "
                "Save requirements first via POST /api/rfp/{rfp_id}/requirements:save.",
            )
        requirement_set_id = uuid.UUID(active_set["requirement_set_id"])
        requirement_set_version = active_set["version"]

        # Find the item by key (excluding soft-deleted items).
        for item in active_set.get("items", []):
            if item.get("is_deleted"):
                continue
            if item["requirement_key"] == requirement_key:
                requirement_set_item_id = uuid.UUID(item["id"])
                source_req_id = item.get("source_requirement_id")
                requirement_id = (
                    uuid.UUID(source_req_id) if source_req_id else None
                )
                break

        if requirement_set_item_id is None:
            raise HTTPException(
                status_code=404,
                detail=f"Requirement '{requirement_key}' not found for document '{doc_id}'",
            )
    else:
        # Legacy document without RFP: use document-scoped requirement lookup.
        try:
            requirement = await req_repo.get_requirement(doc_id, requirement_key)
        except Exception as exc:
            logger.exception("Failed to get requirement %s for %s", requirement_key, doc_id)
            raise HTTPException(status_code=500, detail=f"Failed to get requirement: {exc}") from exc

        if requirement is None:
            raise HTTPException(status_code=404, detail=f"Requirement '{requirement_key}' not found for document '{doc_id}'")

        requirement_id = await req_repo.get_requirement_id(doc_id, requirement_key)
        if requirement_id is None:
            raise HTTPException(status_code=404, detail=f"Requirement '{requirement_key}' not found in database")

    drafting_repo = PostgresDraftingRepository()

    # Look up the draft using set-scoped fields first.  For RFP documents,
    # this ensures we never match a draft from a different set version.
    draft_run = await drafting_repo.get_latest_draft_run(
        requirement_set_item_id=requirement_set_item_id,
        requirement_set_id=requirement_set_id,
        requirement_set_version=requirement_set_version,
    )
    if draft_run is None and requirement_id is not None:
        # Fall back to legacy lookup for AI items in legacy (non-RFP) context.
        draft_run = await drafting_repo.get_latest_draft_run(requirement_id=requirement_id)
    if draft_run is None or draft_run.draft_answer is None:
        raise HTTPException(status_code=404, detail=f"No completed draft found for requirement '{requirement_key}'")

    try:
        updated_run = await drafting_repo.update_edited_answer(
            run_id=draft_run.run_id,
            edited_answer=request.edited_answer,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to edit answer for %s", requirement_key)
        raise HTTPException(status_code=500, detail=f"Failed to edit answer: {exc}") from exc

    return EditAnswerResponse(
        requirement_id=updated_run.requirement_id,
        requirement_key=requirement_key,
        edited_answer=updated_run.edited_answer,
        updated_at=updated_run.updated_at,
        draft_answer=updated_run.draft_answer,
        composed_answer=updated_run.composed_answer,
        composed_segments=list(updated_run.composed_segments or []),
        integrity=apply_legacy_integrity_fallback(updated_run).integrity,
        excluded_claims=list(updated_run.excluded_claims or []),
        review_notes=list(updated_run.review_notes or []),
        claim_semantic_results=list(updated_run.claim_semantic_results or []),
        answer_is_edited=updated_run.edited_answer is not None,
    )


async def export_rfp_controller(rfp_id: str, format: str) -> Response:
    """Export an RFP's drafts as a downloadable DOCX or PDF (internal review)."""

    # Validate format early
    try:
        export_format = parse_format(format)
    except UnsupportedFormatError as exc:
        raise HTTPException(status_code=422, detail=f"Unsupported export format: {exc}") from exc

    # Fetch and validate RFP
    try:
        rfp = await get_rfp(uuid.UUID(rfp_id))
    except Exception as exc:
        logger.exception("Failed to fetch RFP %s", rfp_id)
        raise HTTPException(status_code=500, detail=f"Failed to fetch RFP: {exc}") from exc

    if rfp is None:
        raise HTTPException(status_code=404, detail=f"RFP '{rfp_id}' not found")

    # Reject trashed or permanently deleted RFPs
    if rfp.get("trashed_at") is not None or rfp.get("permanently_deleted_at") is not None:
        raise HTTPException(status_code=404, detail=f"RFP '{rfp_id}' not found")

    # Build export document using repositories
    req_repo = PostgresRequirementRepository()
    drafting_repo = PostgresDraftingRepository()

    try:
        export_doc = await build_export_document(rfp, req_repo, drafting_repo)
    except RfpNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to build export document for RFP %s", rfp_id)
        raise HTTPException(status_code=500, detail=f"Failed to build export: {exc}") from exc

    # Render to bytes
    try:
        content_bytes, media_type, extension = render_export(export_doc, export_format)
    except Exception as exc:
        logger.exception("Failed to render export for RFP %s", rfp_id)
        raise HTTPException(status_code=500, detail=f"Failed to render export: {exc}") from exc

    # Sanitize filename
    safe_title = "".join(c if c.isalnum() or c in (" ", "-", "_") else "_" for c in (export_doc.rfp_title or "RFP")).strip()
    filename = f"{safe_title}_{export_doc.rfp_id[:8]}.{extension}"

    return Response(
        content=content_bytes,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
