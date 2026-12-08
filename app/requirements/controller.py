"""HTTP controller for structured requirement extraction."""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.core.workspace import resolve_workspace_id, workspace_id_str
from app.core.database import get_async_session_factory
from app.modules.documents.service import get_document_chunks as async_get_document_chunks
from app.requirements.repository import PostgresRequirementRepository
from app.requirements.schema import (
    ExtractResponse,
    ExtractionStatusResponse,
    RequirementDetailResponse,
    RequirementListResponse,
    RfpRequirementsListResponse,
    SourceReference,
)
from app.requirements.service import (
    extract_from_chunks,
    get_requirement,
    get_requirement_for_rfp,
    get_status,
    list_requirements,
    list_requirements_for_rfp,
)
from app.rag.store_factory import get_vector_store
from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
from app.models.rfp import Rfp

logger = logging.getLogger(__name__)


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


def _get_provider_optional():
    """Return the RFP AI provider, or ``None`` if it cannot be created.

    Extraction still works rule-based when no provider is configured; the
    ``None`` case is logged rather than failing the request.
    """
    try:
        from app.ai.factory import get_rfp_provider

        return get_rfp_provider()
    except Exception as exc:  # noqa: BLE001
        logger.info("AI provider unavailable; using rule-based only: %s", exc)
        return None


async def extract_requirements_controller(
    doc_id: str,
    workspace_id: Optional[str] = None,
    rfp_id: Optional[str] = None,
) -> ExtractResponse:
    """Start requirement extraction for an ingested RFP (synchronous).

    If rfp_id is provided, performs RFP-scoped extraction:
    - Validates the RFP exists in the server-resolved workspace
    - Validates the doc_id matches the RFP's backing Document
    - Associates the ExtractionRun and Requirements with the RFP
    """
    ws_uuid = _resolve_workspace_id(workspace_id)
    ws_str = workspace_id_str(ws_uuid)
    store = _scoped_store(ws_uuid)

    rfp_uuid = None
    if rfp_id:
        try:
            rfp_uuid = uuid.UUID(rfp_id)
        except (ValueError, AttributeError):
            raise HTTPException(
                status_code=404,
                detail=f"RFP '{rfp_id}' not found",
            ) from None

        # Validate RFP exists and doc_id matches its backing document
        factory = get_async_session_factory()
        async with factory() as session:
            stmt = (
                select(Rfp)
                .options(selectinload(Rfp.document))
                .where(
                    Rfp.id == rfp_uuid,
                    Rfp.workspace_id == ws_uuid,
                )
            )
            result = await session.execute(stmt)
            rfp = result.scalar_one_or_none()

            if rfp is None or rfp.permanently_deleted_at is not None or rfp.status == "trashed":
                raise HTTPException(
                    status_code=404,
                    detail=f"RFP '{rfp_id}' not found",
                )

            if rfp.document is None or rfp.document.doc_id != doc_id:
                raise HTTPException(
                    status_code=422,
                    detail=f"Document '{doc_id}' is not the backing document for RFP '{rfp_id}'",
                )

    try:
        chunks = await async_get_document_chunks(
            store, doc_id, workspace_id=ws_str
        )
    except NotImplementedError as exc:
        raise HTTPException(
            status_code=501,
            detail="Configured store does not support chunk lookup.",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to read chunks for %s", doc_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to read document: {exc}"
        ) from exc

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Document '{doc_id}' not found in the resolved workspace. "
                "Ingest it first via POST /api/documents/ingest."
            ),
        )

    repo = PostgresRequirementRepository()
    provider = _get_provider_optional()

    try:
        run, requirements, warnings = await extract_from_chunks(
            doc_id=doc_id,
            chunks=chunks,
            workspace_id=ws_uuid,
            repo=repo,
            provider=provider,
            rfp_id=rfp_uuid,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        from app.ai.error_handling import handle_ai_exception

        logger.exception("Requirement extraction failed for %s", doc_id)
        raise handle_ai_exception(exc)

    return ExtractResponse(
        doc_id=doc_id,
        run_id=run.run_id,
        status=run.status,
        requirement_count=len(requirements),
        warnings=warnings,
    )


async def list_requirements_controller(
    doc_id: str,
    workspace_id: Optional[str] = None,
) -> RequirementListResponse:
    """List extracted requirements for a document in the resolved workspace."""
    ws_uuid = _resolve_workspace_id(workspace_id)
    repo = PostgresRequirementRepository()
    try:
        requirements = await list_requirements(doc_id, ws_uuid, repo)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to list requirements for %s", doc_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to list requirements: {exc}"
        ) from exc
    return RequirementListResponse(doc_id=doc_id, requirements=requirements)


async def get_requirement_controller(
    doc_id: str,
    requirement_key: str,
    workspace_id: Optional[str] = None,
) -> RequirementDetailResponse:
    """Return a single requirement with its source reference."""
    ws_uuid = _resolve_workspace_id(workspace_id)
    repo = PostgresRequirementRepository()
    try:
        record = await get_requirement(doc_id, requirement_key, ws_uuid, repo)
    except Exception as exc:  # noqa: BLE001
        logger.exception(
            "Failed to get requirement %s for %s", requirement_key, doc_id
        )
        raise HTTPException(
            status_code=500, detail=f"Failed to get requirement: {exc}"
        ) from exc

    if record is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Requirement '{requirement_key}' not found for document "
                f"'{doc_id}'"
            ),
        )

    source = SourceReference(
        doc_id=doc_id,
        source_filename=None,
        page_number=record.page_number,
        character_start=record.character_start,
        character_end=record.character_end,
    )
    return RequirementDetailResponse(requirement=record, source=source)


async def get_status_controller(
    doc_id: str,
    workspace_id: Optional[str] = None,
) -> ExtractionStatusResponse:
    """Report extraction status and errors for a document."""
    ws_uuid = _resolve_workspace_id(workspace_id)
    repo = PostgresRequirementRepository()
    try:
        run = await get_status(doc_id, ws_uuid, repo)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to get status for %s", doc_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to get status: {exc}"
        ) from exc

    if run is None:
        raise HTTPException(
            status_code=404,
            detail=f"No extraction run found for document '{doc_id}'",
        )

    return ExtractionStatusResponse(
        doc_id=doc_id,
        run_id=run.run_id,
        status=run.status,
        requirement_count=run.requirement_count,
        errors=run.errors,
    )


async def _validate_rfp_access(
    rfp_id: str, workspace_id: uuid.UUID
) -> uuid.UUID:
    """Validate an RFP exists in the workspace and is accessible.

    Returns the RFP UUID. Raises ``HTTPException(404)`` when the RFP does not
    exist in the workspace, is trashed, or is permanently deleted.
    """
    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404, detail=f"RFP '{rfp_id}' not found"
        ) from None

    factory = get_async_session_factory()
    async with factory() as session:
        stmt = select(Rfp).where(
            Rfp.id == rfp_uuid,
            Rfp.workspace_id == workspace_id,
        )
        result = await session.execute(stmt)
        rfp = result.scalar_one_or_none()

    if rfp is None:
        raise HTTPException(
            status_code=404, detail=f"RFP '{rfp_id}' not found"
        )
    if rfp.status == "trashed" or rfp.permanently_deleted_at is not None:
        raise HTTPException(
            status_code=404, detail=f"RFP '{rfp_id}' not found"
        )
    return rfp_uuid


async def list_rfps_requirements_controller(
    rfp_id: str,
    workspace_id: Optional[str] = None,
) -> RfpRequirementsListResponse:
    """List requirements for an RFP, workspace-scoped.

    Requirements are filtered by the RFP association (``Requirement.rfp_id``)
    and the server-resolved workspace, not by the RFP's backing document.
    """
    ws_uuid = _resolve_workspace_id(workspace_id)
    await _validate_rfp_access(rfp_id, ws_uuid)

    repo = PostgresRequirementRepository()
    try:
        requirements = await list_requirements_for_rfp(
            uuid.UUID(rfp_id), ws_uuid, repo
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to list requirements for RFP %s", rfp_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to list requirements: {exc}"
        ) from exc

    return RfpRequirementsListResponse(
        rfp_id=rfp_id,
        requirements=requirements,
    )


async def get_rfp_requirement_controller(
    rfp_id: str,
    requirement_key: str,
    workspace_id: Optional[str] = None,
) -> RequirementDetailResponse:
    """Get a single requirement for an RFP, workspace-scoped.

    Retrieves the requirement using its RFP association, workspace, and
    requirement key. Returns 404 when the RFP or requirement does not exist
    or does not belong to that RFP.
    """
    ws_uuid = _resolve_workspace_id(workspace_id)
    await _validate_rfp_access(rfp_id, ws_uuid)

    repo = PostgresRequirementRepository()
    try:
        record = await get_requirement_for_rfp(
            uuid.UUID(rfp_id), ws_uuid, requirement_key, repo
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception(
            "Failed to get requirement %s for RFP %s", requirement_key, rfp_id
        )
        raise HTTPException(
            status_code=500, detail=f"Failed to get requirement: {exc}"
        ) from exc

    if record is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Requirement '{requirement_key}' not found for RFP '{rfp_id}'"
            ),
        )

    source = SourceReference(
        doc_id=record.doc_id,
        source_filename=None,
        page_number=record.page_number,
        character_start=record.character_start,
        character_end=record.character_end,
    )
    return RequirementDetailResponse(requirement=record, source=source)
