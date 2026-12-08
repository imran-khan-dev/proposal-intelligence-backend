from typing import Optional

from fastapi import APIRouter, File, UploadFile

from app.core.workspace import resolve_workspace_id
from app.requirements.controller import (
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
    upload_rfp_controller,
)
from app.modules.rfp.schema import (
    RFPAnalysis,
    RfpListResponse,
    RfpPermanentDeleteResponse,
    RfpResponse,
    RfpRestoreResponse,
    RfpTrashResponse,
    RfpUploadResponse,
)

router = APIRouter(tags=["rfp"])

# no
@router.post("/", response_model=RfpUploadResponse)
async def upload_rfp_route(
    file: UploadFile = File(...),
    workspace_id: Optional[str] = None,
) -> RfpUploadResponse:
    """Upload an RFP, creating a backing Document + Rfp row and ingesting chunks.

    The workspace is resolved server-side; clients cannot select a workspace.
    """
    workspace_id = resolve_workspace_id()
    return await upload_rfp_controller(file, workspace_id=workspace_id)


@router.get("", response_model=RfpListResponse)
async def list_rfps_route(
    workspace_id: Optional[str] = None,
) -> RfpListResponse:
    """List non-trashed RFPs in the server-resolved workspace."""
    workspace_id = resolve_workspace_id()
    return await list_rfps_controller(workspace_id=workspace_id)


@router.get("/{rfp_id}", response_model=RfpResponse)
async def get_rfp_route(
    rfp_id: str,
    workspace_id: Optional[str] = None,
) -> RfpResponse:
    """Get RFP detail, workspace-scoped."""
    workspace_id = resolve_workspace_id()
    return await get_rfp_controller(rfp_id, workspace_id=workspace_id)

# List extracted requirements
@router.get("/{rfp_id}/requirements", response_model=RfpRequirementsListResponse)
async def list_rfp_requirements_route(
    rfp_id: str,
    workspace_id: Optional[str] = None,
) -> RfpRequirementsListResponse:
    """List requirements for an RFP, workspace-scoped.

    Requirements are filtered by the RFP association (``Requirement.rfp_id``)
    and the server-resolved workspace.
    """
    workspace_id = resolve_workspace_id()
    return await list_rfps_requirements_controller(
        rfp_id, workspace_id=workspace_id
    )

# Get a requirement
@router.get(
    "/{rfp_id}/requirements/{requirement_key}",
    response_model=RequirementDetailResponse,
)
async def get_rfp_requirement_route(
    rfp_id: str,
    requirement_key: str,
    workspace_id: Optional[str] = None,
) -> RequirementDetailResponse:
    """Get a single requirement for an RFP, workspace-scoped."""
    workspace_id = resolve_workspace_id()
    return await get_rfp_requirement_controller(
        rfp_id, requirement_key, workspace_id=workspace_id
    )

@router.post("/analyze", response_model=RFPAnalysis)
async def analyze_rfp_route(
    file: UploadFile = File(...),
) -> RFPAnalysis:
    """Analyze an uploaded RFP PDF and return structured results."""
    return await analyze_rfp_controller(file)


@router.post("/{rfp_id}/analyze", response_model=RFPAnalysis)
async def analyze_rfp_by_id_route(
    rfp_id: str,
    workspace_id: Optional[str] = None,
) -> RFPAnalysis:
    """Analyze an existing RFP by ID using its backing Document.

    The workspace is resolved server-side; clients cannot select a workspace.
    """
    workspace_id = resolve_workspace_id()
    return await analyze_rfp_by_id_controller(rfp_id, workspace_id=workspace_id)


@router.delete("/{rfp_id}", response_model=RfpTrashResponse)
async def trash_rfp_route(
    rfp_id: str,
    workspace_id: Optional[str] = None,
) -> RfpTrashResponse:
    """Trash an RFP in the resolved workspace.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (wrong workspace, permanently deleted, or not in uploaded
    status), or does not exist.
    """
    workspace_id = resolve_workspace_id()
    return await trash_rfp_controller(rfp_id, workspace_id=workspace_id)


@router.post("/{rfp_id}/restore", response_model=RfpRestoreResponse)
async def restore_rfp_route(
    rfp_id: str,
    workspace_id: Optional[str] = None,
) -> RfpRestoreResponse:
    """Restore a trashed RFP in the resolved workspace.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (wrong workspace, permanently deleted, or not in trashed
    status), or does not exist.
    """
    workspace_id = resolve_workspace_id()
    return await restore_rfp_controller(rfp_id, workspace_id=workspace_id)


@router.delete("/{rfp_id}/permanent", response_model=RfpPermanentDeleteResponse)
async def permanently_delete_rfp_route(
    rfp_id: str,
    workspace_id: Optional[str] = None,
) -> RfpPermanentDeleteResponse:
    """Permanently delete a trashed RFP in the resolved workspace.

    Delegates to the service layer. Returns 404 if the RFP is missing,
    ineligible (wrong workspace, permanently deleted, or not in trashed
    status), or does not exist.
    """
    workspace_id = resolve_workspace_id()
    return await permanently_delete_rfp_controller(
        rfp_id, workspace_id=workspace_id
    )
