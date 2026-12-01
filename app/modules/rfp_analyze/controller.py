import os
import tempfile
import uuid
from typing import Optional

from fastapi import HTTPException, UploadFile

from app.core.workspace import resolve_workspace_id, workspace_id_str
from app.modules.rfp_analyze.schema import (
    RFPAnalysis,
    RfpListResponse,
    RfpPermanentDeleteResponse,
    RfpResponse,
    RfpRestoreResponse,
    RfpTrashResponse,
    RfpUploadResponse,
)
from app.modules.rfp_analyze.service import (
    AnalysisConflictError,
    async_get_rfp,
    async_list_rfps,
    async_permanently_delete_rfp,
    async_restore_rfp,
    async_trash_rfp,
    async_upload_rfp,
    analyze_rfp,
    async_analyze_rfp_by_id,
)

ALLOWED_CONTENT_TYPES = {"application/pdf"}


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


async def analyze_rfp_controller(file: UploadFile) -> RFPAnalysis:
    """Validate the upload and coordinate RFP analysis."""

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
            return analyze_rfp(temp_path)
        except Exception as exc:
            print("error", exc)
            from app.ai.error_handling import handle_ai_exception
            raise handle_ai_exception(exc)

    finally:
        await file.close()

        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


async def analyze_rfp_by_id_controller(
    rfp_id: str, workspace_id: Optional[str] = None
) -> RFPAnalysis:
    """Analyze an existing RFP by ID using its backing Document.

    The workspace is resolved server-side; clients cannot select a workspace.
    """
    ws_uuid = _resolve_workspace_id(workspace_id)

    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        ) from None

    try:
        result = await async_analyze_rfp_by_id(rfp_uuid, ws_uuid)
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


async def upload_rfp_controller(
    file: UploadFile, workspace_id: Optional[str] = None
) -> RfpUploadResponse:
    """Upload an RFP, creating a backing Document + Rfp row and ingesting chunks.

    The workspace is resolved server-side; clients cannot select a workspace.
    """
    ws_uuid = _resolve_workspace_id(workspace_id)
    ws_str = workspace_id_str(ws_uuid)

    # --- Validate file type ---
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        await file.close()
        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported file type. "
                f"Expected PDF, got {file.content_type}."
            ),
        )

    # --- Read file content ---
    try:
        content = await file.read()
    except Exception as exc:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read uploaded file: {exc}",
        ) from exc
    finally:
        await file.close()

    # --- Upload via service layer ---
    try:
        result = await async_upload_rfp(
            file_content=content,
            filename=file.filename or "",
            workspace_id=ws_uuid,
        )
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
        raise HTTPException(
            status_code=500,
            detail=f"RFP upload failed: {exc}",
        ) from exc

    return RfpUploadResponse(
        rfp_id=result["rfp_id"],
        doc_id=result["doc_id"],
        status=result["status"],
        processing_status=result["processing_status"],
        chunk_count=result["chunk_count"],
        workspace_id=result["workspace_id"],
    )


async def list_rfps_controller(
    workspace_id: Optional[str] = None,
) -> RfpListResponse:
    """List non-trashed RFPs in the resolved workspace."""
    ws_uuid = _resolve_workspace_id(workspace_id)

    try:
        rfps = await async_list_rfps(ws_uuid)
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
                workspace_id=r["workspace_id"],
            )
            for r in rfps
        ]
    )


async def get_rfp_controller(
    rfp_id: str, workspace_id: Optional[str] = None
) -> RfpResponse:
    """Get RFP detail, workspace-scoped."""
    ws_uuid = _resolve_workspace_id(workspace_id)

    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        ) from None

    try:
        result = await async_get_rfp(rfp_uuid, ws_uuid)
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
        workspace_id=result["workspace_id"],
    )


async def trash_rfp_controller(
    rfp_id: str, workspace_id: Optional[str] = None
) -> RfpTrashResponse:
    """Trash an RFP in the resolved workspace.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (wrong workspace, permanently deleted, or not in uploaded
    status), or does not exist.
    """
    ws_uuid = _resolve_workspace_id(workspace_id)

    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        ) from None

    try:
        result = await async_trash_rfp(rfp_uuid, ws_uuid)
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
        workspace_id=result["workspace_id"],
    )


async def restore_rfp_controller(
    rfp_id: str, workspace_id: Optional[str] = None
) -> RfpRestoreResponse:
    """Restore a trashed RFP in the resolved workspace.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (wrong workspace, permanently deleted, or not in trashed
    status), or does not exist.
    """
    ws_uuid = _resolve_workspace_id(workspace_id)

    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        ) from None

    try:
        result = await async_restore_rfp(rfp_uuid, ws_uuid)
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
        workspace_id=result["workspace_id"],
    )


async def permanently_delete_rfp_controller(
    rfp_id: str, workspace_id: Optional[str] = None
) -> RfpPermanentDeleteResponse:
    """Permanently delete a trashed RFP in the resolved workspace.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (wrong workspace, permanently deleted, or not in trashed
    status), or does not exist.
    """
    ws_uuid = _resolve_workspace_id(workspace_id)

    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=404,
            detail=f"RFP '{rfp_id}' not found",
        ) from None

    try:
        result = await async_permanently_delete_rfp(rfp_uuid, ws_uuid)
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
        workspace_id=result["workspace_id"],
    )
