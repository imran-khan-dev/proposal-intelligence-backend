from typing import Optional

from fastapi import APIRouter, File, UploadFile

from app.core.workspace import resolve_workspace_id
from app.modules.rfp_analyze.controller import (
    analyze_rfp_controller,
    get_rfp_controller,
    list_rfps_controller,
    upload_rfp_controller,
)
from app.modules.rfp_analyze.schema import (
    RFPAnalysis,
    RfpListResponse,
    RfpResponse,
    RfpUploadResponse,
)

router = APIRouter(tags=["rfp"])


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


@router.post("/analyze", response_model=RFPAnalysis)
async def analyze_rfp_route(
    file: UploadFile = File(...),
) -> RFPAnalysis:
    """Analyze an uploaded RFP PDF and return structured results."""
    return await analyze_rfp_controller(file)
