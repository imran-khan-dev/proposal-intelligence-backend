"""RFP-specific requirement HTTP controllers."""

import uuid
from typing import Optional

from fastapi import HTTPException

from app.core.database import get_async_session_factory
from app.models.rfp import Rfp
from sqlalchemy import select
from app.core.workspace import resolve_workspace_id, workspace_id_str
from app.requirements.repository import PostgresRequirementRepository
from app.requirements.schema import (
    RequirementDetailResponse,
    RfpRequirementsListResponse,
    SourceReference,
)
from app.requirements.service import (
    get_requirement_for_rfp,
    list_requirements_for_rfp,
)

logger = None
import logging

logger = logging.getLogger(__name__)


def _resolve_workspace_id(workspace_id: Optional[str] = None):
    if workspace_id:
        if isinstance(workspace_id, uuid.UUID):
            return workspace_id
        try:
            return uuid.UUID(workspace_id)
        except (ValueError, AttributeError):
            return resolve_workspace_id()
    return resolve_workspace_id()


async def _validate_rfp_access(rfp_id: str, workspace_id):
    try:
        rfp_uuid = uuid.UUID(rfp_id)
    except (ValueError, AttributeError):
        raise HTTPException(status_code=404, detail=f"RFP '{rfp_id}' not found") from None
    factory = get_async_session_factory()
    async with factory() as session:
        stmt = select(Rfp).where(Rfp.id == rfp_uuid, Rfp.workspace_id == workspace_id)
        result = await session.execute(stmt)
        rfp = result.scalar_one_or_none()
    if rfp is None:
        raise HTTPException(status_code=404, detail=f"RFP '{rfp_id}' not found")
    if rfp.status == "trashed" or rfp.permanently_deleted_at is not None:
        raise HTTPException(status_code=404, detail=f"RFP '{rfp_id}' not found")
    return rfp_uuid


async def list_rfps_requirements_controller(rfp_id: str, workspace_id: Optional[str] = None):
    ws_uuid = _resolve_workspace_id(workspace_id)
    await _validate_rfp_access(rfp_id, ws_uuid)
    repo = PostgresRequirementRepository()
    try:
        requirements = await list_requirements_for_rfp(uuid.UUID(rfp_id), ws_uuid, repo)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to list requirements for RFP %s", rfp_id)
        raise HTTPException(status_code=500, detail=f"Failed to list requirements: {exc}") from exc
    return RfpRequirementsListResponse(rfp_id=rfp_id, requirements=requirements)


async def get_rfp_requirement_controller(rfp_id: str, requirement_key: str, workspace_id: Optional[str] = None):
    ws_uuid = _resolve_workspace_id(workspace_id)
    await _validate_rfp_access(rfp_id, ws_uuid)
    repo = PostgresRequirementRepository()
    try:
        record = await get_requirement_for_rfp(uuid.UUID(rfp_id), ws_uuid, requirement_key, repo)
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
