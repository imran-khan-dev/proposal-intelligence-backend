from typing import Optional

from fastapi import APIRouter, File, UploadFile

from app.modules.rfp.controller import (
    get_rfp_requirement_controller,
    list_rfps_requirements_controller,
)
from app.requirements.schema import (
    RequirementDetailResponse,
    RfpRequirementsListResponse,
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

# List extracted requirements
@router.get("/{rfp_id}/requirements", response_model=RfpRequirementsListResponse)
async def list_rfp_requirements_route(
    rfp_id: str,
) -> RfpRequirementsListResponse:
    """List requirements for an RFP.

    Requirements are filtered by the RFP association (``Requirement.rfp_id``).
    """
    return await list_rfps_requirements_controller(
        rfp_id)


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
