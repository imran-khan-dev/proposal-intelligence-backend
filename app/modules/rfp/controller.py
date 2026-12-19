import logging
import os
import tempfile
import uuid
from typing import Optional
from uuid import UUID

from fastapi import HTTPException, UploadFile

from app.core.database import get_async_session_factory
from app.models.rfp import Rfp
from sqlalchemy import select

from app.modules.rfp.schema import (
    RFPAnalysis,
    RfpListResponse,
    RfpPermanentDeleteResponse,
    RfpResponse,
    RfpRestoreResponse,
    RfpTrashResponse,
    RfpAnalyzeResponse,
)
from app.modules.rfp.service import (
    AnalysisConflictError,
    analyze_rfp,
    analyze_rfp_async,
    analyze_rfp_by_id,
    get_rfp,
    list_rfps,
    permanently_delete_rfp,
    restore_rfp,
    trash_rfp,
)
from app.requirements.repository import PostgresRequirementRepository
from app.requirements.schema import (
    BulkSaveRequest,
    BulkSaveResponse,
    ConflictResponse,
    NoOpSaveResponse,
    RequirementDetailResponse,
    RfpRequirementsListResponse,
    RequirementSetItemResponse,
    RequirementSetResponse,
    SourceReference,
)
from app.requirements.service import (
    bulk_save_requirements,
    get_active_requirement_set,
    get_requirement_for_rfp,
    list_requirements_for_rfp,
)

logger = logging.getLogger(__name__)


ALLOWED_CONTENT_TYPES = {"application/pdf"}


# ---------------------------------------------------------------------------
# RFP analysis controllers
# ---------------------------------------------------------------------------


async def analyze_rfp_controller(file: UploadFile) -> RfpAnalyzeResponse:
    """Validate the upload, persist the RFP, and coordinate RFP analysis."""

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        await file.close()
        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported file type. "
                f"Expected PDF, got {file.content_type}."
            ),
        )

    temp_path = None

    try:
        try:
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".pdf"
            ) as temp_file:
                temp_path = temp_file.name

                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break

                    temp_file.write(chunk)

        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to read uploaded file: {exc}",
            ) from exc

        try:
            # Call the async service function that persists everything
            analysis, rfp_id, doc_id = await analyze_rfp_async(
                file_path=temp_path,
                source_filename=file.filename or "rfp.pdf",
            )

            # Return the new response model with rfp_id
            return RfpAnalyzeResponse(
                rfp_id=str(rfp_id),
                doc_id=doc_id,
                analysis=analysis,
                status="uploaded",
                processing_status="completed",
            )
        except Exception as exc:
            print("error", exc)
            from app.ai.error_handling import handle_ai_exception
            raise handle_ai_exception(exc)

    finally:
        await file.close()

        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


async def analyze_rfp_by_id_controller(
    rfp_id: str) -> RFPAnalysis:
    """Analyze an existing RFP by ID using its backing Document."""

    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        ) from None

    try:
        result = await analyze_rfp_by_id(rfp_uuid)
    except AnalysisConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc
    except Exception as exc:  # noqa: BLE001
        from app.ai.error_handling import handle_ai_exception

        raise handle_ai_exception(exc)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        )

    return result


# ---------------------------------------------------------------------------
# RFP resource controllers (list / get)
# ---------------------------------------------------------------------------

async def list_rfps_controller(
) -> RfpListResponse:
    """List non-trashed RFPs."""

    try:
        rfps = await list_rfps()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list RFPs: {exc}",
        ) from exc

    return RfpListResponse(
        rfps=[
            RfpResponse(
                rfp_id=r["rfp_id"],
                doc_id=r["doc_id"],
                title=r["title"],
                issuing_organization=r["issuing_organization"],
                status=r["status"],
                processing_status=r["processing_status"],
                trashed_at=r["trashed_at"],
                retention_expires_at=r["retention_expires_at"],
                permanently_deleted_at=r["permanently_deleted_at"],
            )
            for r in rfps
        ]
    )

async def get_rfp_controller(
    rfp_id: str) -> RfpResponse:
    """Get RFP detail."""

    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        ) from None

    try:
        result = await get_rfp(rfp_uuid)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get RFP: {exc}",
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        )

    return RfpResponse(
        rfp_id=result["rfp_id"],
        doc_id=result["doc_id"],
        title=result["title"],
        issuing_organization=result["issuing_organization"],
        status=result["status"],
        processing_status=result["processing_status"],
        trashed_at=result["trashed_at"],
        retention_expires_at=result["retention_expires_at"],
        permanently_deleted_at=result["permanently_deleted_at"],
    )


# ---------------------------------------------------------------------------
# RFP lifecycle controllers (trash / restore / permanent delete)
# ---------------------------------------------------------------------------

async def trash_rfp_controller(
    rfp_id: str) -> RfpTrashResponse:
    """Trash an RFP.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (permanently deleted, or not in uploaded
    status), or does not exist.
    """

    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        ) from None

    try:
        result = await trash_rfp(rfp_uuid)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=f"Failed to trash RFP: {exc}",
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        )

    return RfpTrashResponse(
        rfp_id=result["rfp_id"],
        doc_id=result["doc_id"],
        trashed=result["trashed"],
        status=result["status"],
        processing_status=result["processing_status"],
        trashed_at=result["trashed_at"],
        retention_expires_at=result["retention_expires_at"],
    )

async def restore_rfp_controller(
    rfp_id: str) -> RfpRestoreResponse:
    """Restore a trashed RFP.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (permanently deleted, or not in trashed
    status), or does not exist.
    """

    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        ) from None

    try:
        result = await restore_rfp(rfp_uuid)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=f"Failed to restore RFP: {exc}",
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        )

    return RfpRestoreResponse(
        rfp_id=result["rfp_id"],
        doc_id=result["doc_id"],
        restored=result["restored"],
        status=result["status"],
        processing_status=result["processing_status"],
        trashed_at=result["trashed_at"],
        retention_expires_at=result["retention_expires_at"],
        permanently_deleted_at=result["permanently_deleted_at"],
    )

async def permanently_delete_rfp_controller(
    rfp_id: str) -> RfpPermanentDeleteResponse:
    """Permanently delete a trashed RFP.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (permanently deleted, or not in trashed
    status), or does not exist.
    """

    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        ) from None

    try:
        result = await permanently_delete_rfp(rfp_uuid)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail="Failed to permanently delete RFP",
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        )

    return RfpPermanentDeleteResponse(
        rfp_id=result["rfp_id"],
        doc_id=result["doc_id"],
        deleted=result["deleted"],
    )


# ---------------------------------------------------------------------------
# RFP requirements controllers
# ---------------------------------------------------------------------------


async def _validate_rfp_access(rfp_id: str):
    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(status_code=404, detail=f"RFP '{rfp_id}' not found") from None
    factory = get_async_session_factory()
    async with factory() as session:
        stmt = select(Rfp).where(Rfp.id == rfp_uuid)
        result = await session.execute(stmt)
        rfp = result.scalar_one_or_none()
    if rfp is None:
        raise HTTPException(status_code=404, detail=f"RFP '{rfp_id}' not found")
    if rfp.status == "trashed" or rfp.permanently_deleted_at is not None:
        raise HTTPException(status_code=404, detail=f"RFP '{rfp_id}' not found")
    return rfp_uuid

async def list_rfps_requirements_controller(rfp_id: str):
    await _validate_rfp_access(rfp_id)
    # Return the active RequirementSet items, not the latest ExtractionRun
    # requirements.  If no active set exists yet, return an empty list with
    # null set metadata.
    active_set = await get_active_requirement_set(
        uuid.UUID(rfp_id), PostgresRequirementRepository()
    )
    if active_set is None:
        return RfpRequirementsListResponse(
            rfp_id=rfp_id,
            requirement_set_id=None,
            version=0,
            requirements=[],
        )
    items = active_set.get("items", [])
    requirements = []
    for item in items:
        if item.get("is_deleted"):
            continue
        requirements.append(
            RequirementSetItemResponse(
                id=UUID(item["id"]),
                requirement_key=item["requirement_key"],
                text=item["text"],
                modality=item["modality"],
                category=item["category"],
                item_type=item.get("item_type"),
                source_references=item.get("source_references", []),
                origin=item.get("origin", "ai_extracted"),
                source_requirement_id=(
                    UUID(str(item["source_requirement_id"]))
                    if item.get("source_requirement_id")
                    else None
                ),
                position=item.get("position", 0),
                is_deleted=item.get("is_deleted", False),
                created_at=item.get("created_at", ""),
            )
        )
    return RfpRequirementsListResponse(
        rfp_id=rfp_id,
        requirement_set_id=UUID(active_set["requirement_set_id"]),
        version=active_set["version"],
        requirements=requirements,
    )


async def bulk_save_requirements_controller(
    rfp_id: str,
    request: BulkSaveRequest,
):
    """Save a complete requirement set as a new version.

    Performs full replacement with optimistic locking via expected_version.
    Creates the new set atomically: inactive first, then items, then
    deactivate old active, then activate new — all in one transaction.
    """
    await _validate_rfp_access(rfp_id)
    repo = PostgresRequirementRepository()
    try:
        result = await bulk_save_requirements(
            rfp_id=uuid.UUID(rfp_id),
            request=request,
            repo=repo,
        )
    except ValueError as exc:
        msg = str(exc)
        if "Stale expected_version" in msg:
            # Extract current version for the conflict response.
            active_set = await get_active_requirement_set(
                uuid.UUID(rfp_id), repo
            )
            raise HTTPException(
                status_code=409,
                detail=ConflictResponse(
                    detail=msg,
                    current_version=(
                        active_set["version"] if active_set else 0
                    ),
                    current_version_id=(
                        UUID(active_set["requirement_set_id"])
                        if active_set
                        else uuid.UUID(int=0)
                    ),
                ).model_dump(),
            ) from exc
        raise HTTPException(status_code=400, detail=msg) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to bulk save requirements for RFP %s", rfp_id)
        raise HTTPException(
            status_code=500, detail=f"Failed to save requirements: {exc}"
        ) from exc

    if isinstance(result, NoOpSaveResponse):
        return result
    return result

async def get_rfp_requirement_controller(rfp_id: str, requirement_key: str):
    await _validate_rfp_access(rfp_id)
    repo = PostgresRequirementRepository()
    try:
        record = await get_requirement_for_rfp(uuid.UUID(rfp_id), requirement_key, repo)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to get requirement %s for RFP %s", requirement_key, rfp_id)
        raise HTTPException(status_code=500, detail=f"Failed to get requirement: {exc}") from exc
    if record is None:
        raise HTTPException(status_code=404, detail=f"Requirement '{requirement_key}' not found for RFP '{rfp_id}'")
    source = SourceReference(
        doc_id=record.doc_id,
        source_filename=None,
        page_number=record.page_number,
        character_start=record.character_start,
        character_end=record.character_end,
    )
    return RequirementDetailResponse(requirement=record, source=source)
