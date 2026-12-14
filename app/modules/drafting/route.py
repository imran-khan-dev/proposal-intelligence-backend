"""HTTP routes for requirement-level evidence retrieval and drafting."""

from fastapi import APIRouter, Response

from app.modules.drafting.controller import (
    edit_answer_controller,
    export_rfp_controller,
    get_draft_controller,
    get_drafting_status_controller,
    list_drafts_controller,
    start_drafting_controller,
)
from app.modules.drafting.schema import (
    DraftListResponse,
    DraftingStatusResponse,
    EditAnswerRequest,
    EditAnswerResponse,
    SingleDraftResponse,
    StartDraftingRequest,
    StartDraftingResponse,
)

router = APIRouter(tags=["drafting"])

# Start generating draft answers for a RFP
@router.post("/start", response_model=StartDraftingResponse)
async def start_drafting_route(
    request: StartDraftingRequest,
) -> StartDraftingResponse:
    """Start evidence retrieval and draft generation for all requirements of an extracted RFP."""
    return await start_drafting_controller(request)

# Exporting the drafting results associated with a RFP.
@router.get("/rfps/{rfp_id}/export")
async def export_rfp_route(rfp_id: str, format: str = "docx") -> Response:
    """Export an RFP's drafts as a downloadable DOCX or PDF (internal review)."""
    return await export_rfp_controller(rfp_id, format)

# List of draft answers have been generated for this RFP's requirements
@router.get("/{doc_id}", response_model=DraftListResponse)
async def list_drafts_route(doc_id: str) -> DraftListResponse:
    """List all draft responses for a document's requirements."""
    return await list_drafts_controller(doc_id)


@router.get("/{doc_id}/status", response_model=DraftingStatusResponse)
async def get_drafting_status_route(doc_id: str) -> DraftingStatusResponse:
    """Report drafting status and errors for a document."""
    return await get_drafting_status_controller(doc_id)


@router.get("/{doc_id}/requirements/{requirement_key}", response_model=SingleDraftResponse)
async def get_draft_route(
    doc_id: str, requirement_key: str
) -> SingleDraftResponse:
    """Retrieve a single requirement's draft with full evidence and run details."""
    return await get_draft_controller(doc_id, requirement_key)


@router.put("/{doc_id}/requirements/{requirement_key}/answer", response_model=EditAnswerResponse)
async def edit_answer_route(
    doc_id: str, requirement_key: str, request: EditAnswerRequest
) -> EditAnswerResponse:
    """Manually edit and persist an AI-generated answer."""
    return await edit_answer_controller(doc_id, requirement_key, request)
