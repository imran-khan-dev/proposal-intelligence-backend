"""Controller unit tests for RFP-scoped requirements retrieval (M4.3).

The repository and RFP-access validation are patched so no database, network,
or API key is required.  Covers RFP-scoped listing, single retrieval, empty
results, cross-RFP 404, unknown RFP 404, and server-side workspace resolution.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from fastapi import HTTPException

from fixtures import rfp_fixtures as fx
from app.modules.requirements.controller import (
    get_rfp_requirement_controller,
    list_rfps_requirements_controller,
)
from app.modules.requirements.repository import InMemoryRequirementRepository
from app.modules.requirements.schema import RequirementRecord

WS = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
WS_B = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")

RFP_1 = uuid.uuid4()
RFP_2 = uuid.uuid4()


def _requirement_record(key: str, doc_id: str = "doc1", page: int = 1) -> RequirementRecord:
    return RequirementRecord(
        requirement_key=key,
        doc_id=doc_id,
        text=f"Requirement {key}",
        section_title=None,
        section_path=None,
        page_number=page,
        character_start=0,
        character_end=len(f"Requirement {key}"),
        modality="mandatory",
        category="functional",
        cross_references=[],
        confidence=1.0,
        uncertainty_notes=[],
        extraction_method="rule",
    )


def _setup_repo_with_rfps(repo: InMemoryRequirementRepository):
    """Populate the in-memory repo with requirements for two RFPs/workspaces.

    RFP_1 / WS: keys "req-1" and "req-2".
    RFP_2 / WS: key "req-3" (different RFP, same workspace).
    RFP_1 / WS_B: key "req-4" (same RFP, different workspace).
    """

    def add(run_id, workspace_id, rfp_id, doc_id, keys):
        repo._run_order.append(run_id)
        repo._runs[run_id] = MagicMock()
        repo._run_workspaces[run_id] = workspace_id
        repo._run_rfp_ids[run_id] = rfp_id
        repo._requirements[run_id] = [
            _requirement_record(k, doc_id=doc_id, page=i + 1)
            for i, k in enumerate(keys)
        ]

    add(str(uuid.uuid4()), WS, RFP_1, "doc-rfp1", ["req-1", "req-2"])
    add(str(uuid.uuid4()), WS, RFP_2, "doc-rfp2", ["req-3"])
    add(str(uuid.uuid4()), WS_B, RFP_1, "doc-rfp1", ["req-4"])


def _patch_validation(raise_404: bool = False, rfp_id: uuid.UUID = RFP_1):
    """Patch _validate_rfp_access to either pass or raise HTTPException(404)."""
    async def _validate(rfp_id_arg, workspace_id):
        if raise_404:
            raise HTTPException(status_code=404, detail=f"RFP '{rfp_id_arg}' not found")
        return rfp_id

    return patch(
        "app.modules.requirements.controller._validate_rfp_access",
        new=_validate,
    )


def _patch_common(repo):
    return patch(
        "app.modules.requirements.controller.PostgresRequirementRepository",
        return_value=repo,
    )


class TestListRfpRequirementsController:
    @pytest.mark.asyncio
    async def test_list_requirements_for_rfp_returns_only_associated(self):
        repo = InMemoryRequirementRepository()
        _setup_repo_with_rfps(repo)
        with _patch_common(repo), _patch_validation(raise_404=False, rfp_id=RFP_1):
            listing = await list_rfps_requirements_controller(
                str(RFP_1), workspace_id=str(WS)
            )
        assert listing.rfp_id == str(RFP_1)
        keys = sorted(r.requirement_key for r in listing.requirements)
        assert keys == ["req-1", "req-2"]

    @pytest.mark.asyncio
    async def test_list_requirements_for_rfp_excludes_other_workspace(self):
        repo = InMemoryRequirementRepository()
        _setup_repo_with_rfps(repo)
        with _patch_common(repo), _patch_validation(raise_404=False, rfp_id=RFP_1):
            listing = await list_rfps_requirements_controller(
                str(RFP_1), workspace_id=str(WS_B)
            )
        keys = sorted(r.requirement_key for r in listing.requirements)
        assert keys == ["req-4"]

    @pytest.mark.asyncio
    async def test_list_requirements_for_rfp_empty(self):
        repo = InMemoryRequirementRepository()
        _setup_repo_with_rfps(repo)
        unknown_rfp = uuid.uuid4()
        with _patch_common(repo), _patch_validation(
            raise_404=False, rfp_id=unknown_rfp
        ):
            listing = await list_rfps_requirements_controller(
                str(unknown_rfp), workspace_id=str(WS)
            )
        assert listing.rfp_id == str(unknown_rfp)
        assert listing.requirements == []


class TestGetRfpRequirementController:
    @pytest.mark.asyncio
    async def test_get_requirement_for_rfp_found(self):
        repo = InMemoryRequirementRepository()
        _setup_repo_with_rfps(repo)
        with _patch_common(repo), _patch_validation(raise_404=False, rfp_id=RFP_1):
            detail = await get_rfp_requirement_controller(
                str(RFP_1), "req-1", workspace_id=str(WS)
            )
        assert detail.requirement.requirement_key == "req-1"

    @pytest.mark.asyncio
    async def test_get_requirement_for_rfp_other_rfp_404(self):
        repo = InMemoryRequirementRepository()
        _setup_repo_with_rfps(repo)
        # req-3 belongs to RFP_2, not RFP_1.
        with _patch_common(repo), _patch_validation(raise_404=False, rfp_id=RFP_1):
            with pytest.raises(HTTPException) as exc:
                await get_rfp_requirement_controller(
                    str(RFP_1), "req-3", workspace_id=str(WS)
                )
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_get_requirement_for_rfp_unknown_key_404(self):
        repo = InMemoryRequirementRepository()
        _setup_repo_with_rfps(repo)
        with _patch_common(repo), _patch_validation(raise_404=False, rfp_id=RFP_1):
            with pytest.raises(HTTPException) as exc:
                await get_rfp_requirement_controller(
                    str(RFP_1), "does-not-exist", workspace_id=str(WS)
                )
        assert exc.value.status_code == 404


class TestRfpAccessValidationController:
    @pytest.mark.asyncio
    async def test_unknown_rfp_returns_404(self):
        repo = InMemoryRequirementRepository()
        with _patch_common(repo), _patch_validation(raise_404=True, rfp_id=RFP_1):
            with pytest.raises(HTTPException) as exc:
                await list_rfps_requirements_controller(
                    str(RFP_1), workspace_id=str(WS)
                )
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_unknown_rfp_get_returns_404(self):
        repo = InMemoryRequirementRepository()
        with _patch_common(repo), _patch_validation(raise_404=True, rfp_id=RFP_1):
            with pytest.raises(HTTPException) as exc:
                await get_rfp_requirement_controller(
                    str(RFP_1), "req-1", workspace_id=str(WS)
                )
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_cross_workspace_rfp_returns_404(self):
        repo = InMemoryRequirementRepository()
        # Validation raises 404 as if the RFP is not visible in this workspace.
        with _patch_common(repo), _patch_validation(raise_404=True, rfp_id=RFP_1):
            with pytest.raises(HTTPException) as exc:
                await list_rfps_requirements_controller(
                    str(RFP_1), workspace_id=str(WS_B)
                )
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_invalid_rfp_id_format_returns_404(self):
        repo = InMemoryRequirementRepository()
        with _patch_common(repo):
            with pytest.raises(HTTPException) as exc:
                await list_rfps_requirements_controller(
                    "not-a-uuid", workspace_id=str(WS)
                )
        assert exc.value.status_code == 404


class TestExistingEndpointsUnchanged:
    @pytest.mark.asyncio
    async def test_document_scoped_list_still_works(self):
        # Existing document-scoped retrieval is untouched by M4.3.
        from app.modules.requirements.controller import (
            extract_requirements_controller,
            list_requirements_controller,
        )

        repo = InMemoryRequirementRepository()
        pages = fx.numbered_fixture()
        chunks = [
            {
                "doc_id": "doc1",
                "chunk_index": p["page_number"] - 1,
                "page_number": p["page_number"],
                "character_start": p["character_start"],
                "character_end": p["character_end"],
                "text": p["text"],
                "source_filename": "rfp.pdf",
            }
            for p in pages
        ]
        with patch(
            "app.modules.requirements.controller.PostgresRequirementRepository",
            return_value=repo,
        ), patch(
            "app.modules.requirements.controller.async_get_document_chunks",
            new=AsyncMock(return_value=chunks),
        ), patch(
            "app.modules.requirements.controller._scoped_store",
            return_value=MagicMock(),
        ), patch(
            "app.modules.requirements.controller._get_provider_optional",
            return_value=None,
        ):
            await extract_requirements_controller("doc1")
            listing = await list_requirements_controller("doc1")
        assert listing.doc_id == "doc1"
        assert len(listing.requirements) > 0
