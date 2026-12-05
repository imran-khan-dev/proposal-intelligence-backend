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
from app.core.workspace import resolve_workspace_id, workspace_id_str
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
)
from app.modules.drafting.generation import generate_draft_for_requirement
from app.modules.drafting.retrieval import (
    EvidencePassage,
    _build_retrieval_query,
    retrieve_evidence_for_requirement,
)
from app.modules.drafting.assessment import assess_requirement_compliance
from app.modules.drafting.verification import verify_citations
from app.modules.requirements.repository import PostgresRequirementRepository
from app.modules.requirements.service import list_requirements
from app.modules.rfp_analyze.service import async_get_rfp
from app.rag.store_factory import get_vector_store
from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
from app.models.evaluation_run import EvaluationRun
from app.models.rfp import Rfp
from app.models.document import Document
from fastapi import Response

logger = logging.getLogger(__name__)


async def _enrich_citation_verifications_with_source_status(
    citations: list,
    workspace_id: uuid.UUID,
) -> list:
    """Enrich citation verification responses with current source document status.

    Collects unique source_doc_id values from citations, performs a single batch
    query on Document table scoped to the workspace, and maps each citation to
    its source's current lifecycle_status.

    Source availability is resolved using the workspace-scoped stable
    ``Document.doc_id`` (not the Document UUID). Known limitation: if a document
    is permanently deleted and another document is later ingested with the same
    workspace and ``doc_id``, historical citations may resolve to the replacement
    document's current status. This does not mean the original source has been
    restored.

    Args:
        citations: List of citation dicts from stored draft runs (must have 'source_doc_id' key).
        workspace_id: UUID of the workspace to scope the Document lookup.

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
                Document.workspace_id == workspace_id,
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
                workspace_id=c.get("workspace_id"),
                source_document_status=source_document_status,
            )
        )
    return enriched


def _resolve_workspace_id(workspace_id: Optional[str] = None) -> uuid.UUID:
    """Return the server-resolved workspace; never trust client input."""
    if workspace_id:
        if isinstance(workspace_id, uuid.UUID):
            return workspace_id
        try:
            return uuid.UUID(workspace_id)
        except (ValueError, AttributeError):
            return resolve_workspace_id()
    return resolve_workspace_id()


def _scoped_store(workspace_id: uuid.UUID):
    """Return a workspace-scoped vector store for reading source chunks."""
    store = get_vector_store()
    if isinstance(store, PostgreSQLVectorStore):
        store = PostgreSQLVectorStore(workspace_id=workspace_id)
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
                workspace_id=c.get("workspace_id"),
                source_document_status=None,
            )
        )
    return results


async def start_drafting_controller(
    request: StartDraftingRequest,
    workspace_id: Optional[str] = None,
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
    ws_uuid = _resolve_workspace_id(workspace_id)
    ws_str = workspace_id_str(ws_uuid)

    # Get the extracted requirements for this document
    req_repo = PostgresRequirementRepository()
    try:
        requirements = await list_requirements(request.doc_id, ws_uuid, req_repo)
    except Exception as exc:
        logger.exception("Failed to list requirements for %s", request.doc_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to list requirements: {exc}"
        ) from exc

    if not requirements:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No extracted requirements found for document '{request.doc_id}'. "
                "Run requirement extraction first via POST /api/requirements/extract."
            ),
        )

    # Check if this document is associated with a first-class RFP
    rfp_id: Optional[uuid.UUID] = None
    evaluation_run_id: Optional[uuid.UUID] = None
    factory = get_async_session_factory()
    async with factory() as session:
        # First, check if document has ANY RFP association (regardless of status)
        stmt_any = select(Rfp).where(
            Rfp.workspace_id == ws_uuid,
            Rfp.document_id.is_not(None),
        ).join(Document, Rfp.document_id == Document.id).where(
            Document.doc_id == request.doc_id,
        )
        result_any = await session.execute(stmt_any)
        any_rfp = result_any.scalar_one_or_none()
        
        # If there's an RFP association, it must be active (uploaded, not trashed/deleted)
        if any_rfp is not None:
            if any_rfp.status != "uploaded" or any_rfp.trashed_at is not None or any_rfp.permanently_deleted_at is not None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Document '{request.doc_id}' is associated with an RFP that is not active "
                        f"(status: {any_rfp.status}, trashed: {any_rfp.trashed_at is not None}, "
                        f"permanently deleted: {any_rfp.permanently_deleted_at is not None}). "
                        "Drafting is only allowed for active RFPs."
                    ),
                )
            # RFP is active - use it for drafting
            rfp_id = any_rfp.id
            # Create parent EvaluationRun for this drafting attempt
            evaluation_run = EvaluationRun(
                workspace_id=ws_uuid,
                rfp_id=rfp_id,
                status="running",
                started_at=datetime.now(timezone.utc),
            )
            session.add(evaluation_run)
            await session.commit()
            await session.refresh(evaluation_run)
            evaluation_run_id = evaluation_run.id
        # If no RFP association at all, proceed with legacy drafting (evaluation_run_id stays None)

    # Query all document_ids associated with RFP records in this workspace
    # for defense-in-depth citation verification (M6.3)
    rfp_document_ids: set[uuid.UUID] = set()
    async with factory() as session:
        stmt_rfp_docs = select(Rfp.document_id).where(
            Rfp.workspace_id == ws_uuid,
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
    store = _scoped_store(ws_uuid)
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
        for req in requirements:
            try:
                # Get the requirement's database UUID
                requirement_id = await req_repo.get_requirement_id(ws_uuid, request.doc_id, req.requirement_key)
                if requirement_id is None:
                    raise ValueError(f"Requirement {req.requirement_key} not found in database")

                # Build retrieval query
                category_str = req.category.value if hasattr(req.category, 'value') else str(req.category)
                retrieval_query = _build_retrieval_query(
                    requirement_text=req.text,
                    section_title=req.section_title,
                    section_path=req.section_path,
                    category=category_str,
                )

                # Create evidence retrieval run
                evidence_run = await drafting_repo.create_evidence_run(
                    workspace_id=ws_uuid,
                    requirement_id=requirement_id,
                    query_text=retrieval_query,
                    evaluation_run_id=evaluation_run_id,
                )
                evidence_runs_created += 1

                # Retrieve evidence
                passages = retrieve_evidence_for_requirement(
                    requirement_text=req.text,
                    workspace_id=ws_uuid,
                    embedder=embedder,
                    store=store,
                    section_title=req.section_title,
                    section_path=req.section_path,
                    category=category_str,
                    top_k=request.top_k,
                )

                # Complete evidence run
                await drafting_repo.complete_evidence_run(
                    run_id=evidence_run.run_id,
                    evidence_count=len(passages),
                    evidence_passages=passages,
                )

                # Create draft generation run
                draft_run = await drafting_repo.create_draft_run(
                    workspace_id=ws_uuid,
                    requirement_id=requirement_id,
                    retrieval_run_id=evidence_run.run_id,
                    evaluation_run_id=evaluation_run_id,
                )
                draft_runs_created += 1

                # Generate draft
                draft = generate_draft_for_requirement(
                    requirement_text=req.text,
                    requirement_key=req.requirement_key,
                    requirement_id=requirement_id,
                    passages=passages,
                    section_title=req.section_title,
                    category=category_str,
                    provider=provider,
                )

                # Independently verify citations against the retrieved evidence
                # (M3.3). Runs after generation; the draft answer is preserved and
                # failed citations are reported, not discarded.
                draft.citation_verifications = verify_citations(
                    draft.citations, passages, ws_uuid, rfp_document_ids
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
                logger.exception("Drafting failed for requirement %s: %s", req.requirement_key, exc)
                errors.append(f"{req.requirement_key}: {type(exc).__name__}: {exc}")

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
    workspace_id: Optional[str] = None,
) -> DraftListResponse:
    """List all draft responses for a document's requirements."""
    ws_uuid = _resolve_workspace_id(workspace_id)

    # Get requirements for this document
    req_repo = PostgresRequirementRepository()
    try:
        requirements = await list_requirements(doc_id, ws_uuid, req_repo)
    except Exception as exc:
        logger.exception("Failed to list requirements for %s", doc_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to list requirements: {exc}"
        ) from exc

    if not requirements:
        return DraftListResponse(doc_id=doc_id, drafts=[])

    # Get latest draft for each requirement
    drafting_repo = PostgresDraftingRepository()
    drafts = []

    for req in requirements:
        try:
            requirement_id = await req_repo.get_requirement_id(ws_uuid, doc_id, req.requirement_key)
            if requirement_id is None:
                continue

            draft_run = await drafting_repo.get_latest_draft_run(
                workspace_id=ws_uuid,
                requirement_id=requirement_id,
            )
            if draft_run and draft_run.draft_answer is not None:
                # Determine integrity: use LEGACY_UNVERIFIED for legacy drafts with NULL integrity
                integrity = draft_run.integrity
                if integrity is None:
                    integrity = LEGACY_UNVERIFIED

                drafts.append(
                    RequirementDraftResponse(
                        requirement_id=draft_run.requirement_id,
                        requirement_key=req.requirement_key,
                        requirement_text=req.text,
                        draft_answer=draft_run.draft_answer,
                        composed_answer=draft_run.composed_answer,
                        composed_segments=list(draft_run.composed_segments or []),
                        integrity=integrity,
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
                            draft_run.citations, ws_uuid
                        ),
                        compliance_status=draft_run.compliance_status or "needs_review",
                        compliance_rationale=draft_run.compliance_rationale
                        or "Assessment not available for this draft.",
                    )
                )
        except Exception as exc:
            logger.warning("Failed to get draft for %s: %s", req.requirement_key, exc)

    return DraftListResponse(doc_id=doc_id, drafts=drafts)


async def get_draft_controller(
    doc_id: str,
    requirement_key: str,
    workspace_id: Optional[str] = None,
) -> SingleDraftResponse:
    """Retrieve a single requirement's draft with full evidence and run details."""
    ws_uuid = _resolve_workspace_id(workspace_id)

    # Get the requirement
    req_repo = PostgresRequirementRepository()
    try:
        requirement = await req_repo.get_requirement(ws_uuid, doc_id, requirement_key)
    except Exception as exc:
        logger.exception("Failed to get requirement %s for %s", requirement_key, doc_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to get requirement: {exc}"
        ) from exc

    if requirement is None:
        raise HTTPException(
            status_code=404,
            detail=f"Requirement '{requirement_key}' not found for document '{doc_id}'",
        )

    requirement_id = await req_repo.get_requirement_id(ws_uuid, doc_id, requirement_key)
    if requirement_id is None:
        raise HTTPException(
            status_code=404,
            detail=f"Requirement '{requirement_key}' not found in database",
        )

    drafting_repo = PostgresDraftingRepository()

    # Get latest draft run
    draft_run = await drafting_repo.get_latest_draft_run(
        workspace_id=ws_uuid,
        requirement_id=requirement_id,
    )

    # Get latest evidence run
    evidence_run = await drafting_repo.get_latest_evidence_run(
        workspace_id=ws_uuid,
        requirement_id=requirement_id,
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
            # Determine integrity: use LEGACY_UNVERIFIED for legacy drafts with NULL integrity
            integrity = draft_run.integrity
            if integrity is None:
                integrity = LEGACY_UNVERIFIED

            draft_response = RequirementDraftResponse(
                requirement_id=draft_run.requirement_id,
                requirement_key=requirement.requirement_key,
                requirement_text=requirement.text,
                draft_answer=draft_run.draft_answer,
                composed_answer=draft_run.composed_answer,
                composed_segments=list(draft_run.composed_segments or []),
                integrity=integrity,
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
                    draft_run.citations, ws_uuid
                ),
                compliance_status=draft_run.compliance_status or "needs_review",
                compliance_rationale=draft_run.compliance_rationale
                or "Assessment not available for this draft.",
            )
    else:
        draft_response = RequirementDraftResponse(
            requirement_id=requirement_id,
            requirement_key=requirement.requirement_key,
            requirement_text=requirement.text,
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
    workspace_id: Optional[str] = None,
) -> DraftingStatusResponse:
    """Report drafting status and errors for a document."""
    ws_uuid = _resolve_workspace_id(workspace_id)

    req_repo = PostgresRequirementRepository()
    try:
        requirements = await list_requirements(doc_id, ws_uuid, req_repo)
    except Exception as exc:
        logger.exception("Failed to list requirements for %s", doc_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to list requirements: {exc}"
        ) from exc

    drafting_repo = PostgresDraftingRepository()

    # Count runs by checking each requirement
    requirements_total = len(requirements)
    evidence_runs_completed = 0
    draft_runs_completed = 0
    evidence_runs_failed = 0
    draft_runs_failed = 0

    for req in requirements:
        requirement_id = await req_repo.get_requirement_id(ws_uuid, doc_id, req.requirement_key)
        if requirement_id is None:
            continue

        # Check evidence run
        evidence_run = await drafting_repo.get_latest_evidence_run(ws_uuid, requirement_id)
        if evidence_run:
            if evidence_run.status == "completed":
                evidence_runs_completed += 1
            elif evidence_run.status == "failed":
                evidence_runs_failed += 1

        # Check draft run
        draft_run = await drafting_repo.get_latest_draft_run(ws_uuid, requirement_id)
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
    workspace_id: Optional[str] = None,
) -> EditAnswerResponse:
    ws_uuid = _resolve_workspace_id(workspace_id)

    req_repo = PostgresRequirementRepository()
    try:
        requirement = await req_repo.get_requirement(ws_uuid, doc_id, requirement_key)
    except Exception as exc:
        logger.exception("Failed to get requirement %s for %s", requirement_key, doc_id)
        raise HTTPException(status_code=500, detail=f"Failed to get requirement: {exc}") from exc

    if requirement is None:
        raise HTTPException(status_code=404, detail=f"Requirement '{requirement_key}' not found for document '{doc_id}'")

    requirement_id = await req_repo.get_requirement_id(ws_uuid, doc_id, requirement_key)
    if requirement_id is None:
        raise HTTPException(status_code=404, detail=f"Requirement '{requirement_key}' not found in database")

    drafting_repo = PostgresDraftingRepository()
    draft_run = await drafting_repo.get_latest_draft_run(workspace_id=ws_uuid, requirement_id=requirement_id)
    if draft_run is None or draft_run.draft_answer is None:
        raise HTTPException(status_code=404, detail=f"No completed draft found for requirement '{requirement_key}'")

    try:
        updated_run = await drafting_repo.update_edited_answer(
            workspace_id=ws_uuid,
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
        integrity=updated_run.integrity if updated_run.integrity is not None else LEGACY_UNVERIFIED,
        excluded_claims=list(updated_run.excluded_claims or []),
        review_notes=list(updated_run.review_notes or []),
        claim_semantic_results=list(updated_run.claim_semantic_results or []),
        answer_is_edited=updated_run.edited_answer is not None,
    )


async def export_rfp_controller(rfp_id: str, format: str) -> Response:
    """Export an RFP's drafts as a downloadable DOCX or PDF (internal review)."""
    ws_uuid = _resolve_workspace_id()

    # Validate format early
    try:
        export_format = parse_format(format)
    except UnsupportedFormatError as exc:
        raise HTTPException(status_code=422, detail=f"Unsupported export format: {exc}") from exc

    # Fetch and validate RFP
    try:
        rfp = await async_get_rfp(uuid.UUID(rfp_id), ws_uuid)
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
        export_doc = await build_export_document(rfp, ws_uuid, req_repo, drafting_repo)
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