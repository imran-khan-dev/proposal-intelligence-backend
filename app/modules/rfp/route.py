from typing import Optional

from fastapi import APIRouter, File, UploadFile

from app.modules.rfp.controller import (
    bulk_save_requirements_controller,
    get_rfp_requirement_controller,
    list_rfps_requirements_controller,
)
from app.requirements.schema import (
    BulkSaveRequest,
    BulkSaveResponse,
    ConflictResponse,
    NoOpSaveResponse,
    RequirementDetailResponse,
    RfpRequirementsListResponse,
    RequirementSetResponse,
    SourceReference,
)
from app.modules.rfp.controller import (
    analyze_rfp_by_id_controller,
    analyze_rfp_controller,
    get_rfp_controller,
    list_rfps_controller,
    permanently_delete_rfp_controller,
    restore_rfp_controller,
    trash_rfp_controller,
)
from app.modules.rfp.schema import (
    RFPAnalysis,
    RfpAnalyzeResponse,
    RfpListResponse,
    RfpPermanentDeleteResponse,
    RfpResponse,
    RfpRestoreResponse,
    RfpTrashResponse,
)

router = APIRouter(tags=["rfp"])
@router.get("", response_model=RfpListResponse)
async def list_rfps_route(
) -> RfpListResponse:
    """List non-trashed RFPs."""
    return await list_rfps_controller()


@router.get("/{rfp_id}", response_model=RfpResponse)
async def get_rfp_route(
    rfp_id: str,
) -> RfpResponse:
    """Get RFP detail."""
    return await get_rfp_controller(rfp_id)

# List extracted requirements (returns active RequirementSet items)
@router.get("/{rfp_id}/requirements", response_model=RfpRequirementsListResponse)
async def list_rfp_requirements_route(
    rfp_id: str,
) -> RfpRequirementsListResponse:
    """List requirements for an RFP.

    Returns items from the active RequirementSet version, not the latest
    ExtractionRun.  If no active set exists, returns an empty list.
    """
    return await list_rfps_requirements_controller(
        rfp_id)


# Save (bulk replace) the requirement set for an RFP.
@router.post(
    "/{rfp_id}/requirements:save",
    response_model=BulkSaveResponse | NoOpSaveResponse,
    responses={409: {"model": ConflictResponse}},
)
async def save_rfp_requirements_route(
    rfp_id: str,
    request: BulkSaveRequest,
) -> BulkSaveResponse | NoOpSaveResponse:
    """Atomically save a complete requirement set as a new version.

    Performs full replacement with optimistic locking via expected_version.
    Creates the new set as inactive, inserts items, deactivates the old
    active set, then activates the new set — all in one transaction.
    Returns 409 if expected_version is stale.
    """
    return await bulk_save_requirements_controller(rfp_id, request)


# Get a requirement
@router.get(
    "/{rfp_id}/requirements/{requirement_key}",
    response_model=RequirementDetailResponse,
)
async def get_rfp_requirement_route(
    rfp_id: str,
    requirement_key: str,
) -> RequirementDetailResponse:
    """Get a single requirement for an RFP."""
    return await get_rfp_requirement_controller(
        rfp_id, requirement_key)

@router.post("/analyze", response_model=RfpAnalyzeResponse)
async def analyze_rfp_route(
    file: UploadFile = File(...),
) -> RfpAnalyzeResponse:
    """Analyze an uploaded RFP PDF, persist it, and return structured results with RFP ID."""
    return await analyze_rfp_controller(file)


@router.post("/{rfp_id}/analyze", response_model=RFPAnalysis)
async def analyze_rfp_by_id_route(
    rfp_id: str,
) -> RFPAnalysis:
    """Analyze an existing RFP by ID using its backing Document.

        """
    return await analyze_rfp_by_id_controller(rfp_id)


@router.delete("/{rfp_id}", response_model=RfpTrashResponse)
async def trash_rfp_route(
    rfp_id: str,
) -> RfpTrashResponse:
    """Trash an RFP.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (permanently deleted, or not in uploaded
    status), or does not exist.
    """
    return await trash_rfp_controller(rfp_id)


@router.post("/{rfp_id}/restore", response_model=RfpRestoreResponse)
async def restore_rfp_route(
    rfp_id: str,
) -> RfpRestoreResponse:
    """Restore a trashed RFP.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (permanently deleted, or not in trashed
    status), or does not exist.
    """
    return await restore_rfp_controller(rfp_id)


@router.delete("/{rfp_id}/permanent", response_model=RfpPermanentDeleteResponse)
async def permanently_delete_rfp_route(
    rfp_id: str,
) -> RfpPermanentDeleteResponse:
    """Permanently delete a trashed RFP.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (permanently deleted, or not in trashed
    status), or does not exist.
    """
    return await permanently_delete_rfp_controller(
        rfp_id)
