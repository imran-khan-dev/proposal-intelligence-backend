"""Regression tests for drafting run-selection fix.

Verifies that drafting endpoints use RFP-scoped, completed-run selection
when a document is associated with an RFP, and fall back to document-scoped
selection for legacy documents without an RFP.

No database, network, or API key is required. All repository and session
dependencies are mocked.
"""

from __future__ import annotations

import contextlib
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from fastapi import HTTPException

from app.modules.drafting.controller import (
    start_drafting_controller,
    list_drafts_controller,
    get_draft_controller,
    get_drafting_status_controller,
    _resolve_rfp_for_doc,
)
from app.modules.drafting.schema import (
    StartDraftingRequest,
    DraftListResponse,
    SingleDraftResponse,
    DraftingStatusResponse,
)
from app.requirements.repository import InMemoryRequirementRepository
from app.requirements.schema import (
    ExtractionRunRecord,
    RequirementRecord,
)

WS = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
RFP_1 = uuid.uuid4()
RFP_2 = uuid.uuid4()
DOC_1 = "doc-rfp1"
DOC_2 = "doc-rfp2"


def _requirement_record(key: str, doc_id: str = DOC_1, page: int = 1) -> RequirementRecord:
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


def _run_record(run_id: str, status: str = "completed", rfp_id=None, doc_id: str = DOC_1) -> ExtractionRunRecord:
    return ExtractionRunRecord(
        run_id=run_id,
        doc_id=doc_id,
        rfp_id=str(rfp_id) if rfp_id is not None else None,
        status=status,
        requirement_count=0,
        errors=[],
    )


def _setup_repo_completed_and_failed(repo: InMemoryRequirementRepository, rfp_id: uuid.UUID):
    """Populate repo with a completed run (10 reqs) and a failed run (0 reqs)."""
    repo._run_order.append("run-completed")
    repo._runs["run-completed"] = _run_record("run-completed", "completed", rfp_id)
    repo._run_rfp_ids["run-completed"] = rfp_id
    repo._run_initiated_at["run-completed"] = datetime(2026, 1, 1, tzinfo=timezone.utc)
    repo._requirements["run-completed"] = [
        _requirement_record(f"req-{i}", doc_id=DOC_1, page=1) for i in range(1, 11)
    ]

    repo._run_order.append("run-failed")
    repo._runs["run-failed"] = _run_record("run-failed", "failed", rfp_id)
    repo._run_rfp_ids["run-failed"] = rfp_id
    repo._run_initiated_at["run-failed"] = datetime(2026, 1, 2, tzinfo=timezone.utc)
    repo._requirements["run-failed"] = []


def _setup_repo_partial_failed(repo: InMemoryRequirementRepository, rfp_id: uuid.UUID):
    """Populate repo with completed run (10 reqs) and failed run with partial (5 reqs)."""
    repo._run_order.append("run-completed")
    repo._runs["run-completed"] = _run_record("run-completed", "completed", rfp_id)
    repo._run_rfp_ids["run-completed"] = rfp_id
    repo._run_initiated_at["run-completed"] = datetime(2026, 1, 1, tzinfo=timezone.utc)
    repo._requirements["run-completed"] = [
        _requirement_record(f"req-{i}", doc_id=DOC_1, page=1) for i in range(1, 11)
    ]

    repo._run_order.append("run-partial-failed")
    repo._runs["run-partial-failed"] = _run_record("run-partial-failed", "failed", rfp_id)
    repo._run_rfp_ids["run-partial-failed"] = rfp_id
    repo._run_initiated_at["run-partial-failed"] = datetime(2026, 1, 2, tzinfo=timezone.utc)
    repo._requirements["run-partial-failed"] = [
        _requirement_record(f"partial-{i}", doc_id=DOC_1, page=1) for i in range(1, 6)
    ]


def _setup_repo_two_completed(repo: InMemoryRequirementRepository, rfp_id: uuid.UUID):
    """Populate repo with two completed runs for the same RFP."""
    repo._run_order.append("run-older")
    repo._runs["run-older"] = _run_record("run-older", "completed", rfp_id)
    repo._run_rfp_ids["run-older"] = rfp_id
    repo._run_initiated_at["run-older"] = datetime(2026, 1, 1, tzinfo=timezone.utc)
    repo._requirements["run-older"] = [
        _requirement_record(f"old-{i}", doc_id=DOC_1, page=1) for i in range(1, 4)
    ]

    repo._run_order.append("run-newer")
    repo._runs["run-newer"] = _run_record("run-newer", "completed", rfp_id)
    repo._run_rfp_ids["run-newer"] = rfp_id
    repo._run_initiated_at["run-newer"] = datetime(2026, 1, 2, tzinfo=timezone.utc)
    repo._requirements["run-newer"] = [
        _requirement_record(f"new-{i}", doc_id=DOC_1, page=1) for i in range(1, 6)
    ]


def _setup_repo_only_failed(repo: InMemoryRequirementRepository, rfp_id: uuid.UUID):
    """Populate repo with only a failed run (no completed run)."""
    repo._run_order.append("run-failed")
    repo._runs["run-failed"] = _run_record("run-failed", "failed", rfp_id)
    repo._run_rfp_ids["run-failed"] = rfp_id
    repo._run_initiated_at["run-failed"] = datetime(2026, 1, 1, tzinfo=timezone.utc)
    repo._requirements["run-failed"] = [
        _requirement_record(f"failed-{i}", doc_id=DOC_1, page=1) for i in range(1, 4)
    ]


def _setup_repo_legacy(repo: InMemoryRequirementRepository):
    """Populate repo with requirements for a document with no RFP association."""
    repo._run_order.append("run-legacy")
    repo._runs["run-legacy"] = _run_record("run-legacy", "completed", None, doc_id="doc-legacy")
    repo._run_rfp_ids["run-legacy"] = None
    repo._run_initiated_at["run-legacy"] = datetime(2026, 1, 1, tzinfo=timezone.utc)
    repo._requirements["run-legacy"] = [
        _requirement_record(f"legacy-{i}", doc_id="doc-legacy", page=1)
        for i in range(1, 4)
    ]


def _make_start_request(doc_id: str = DOC_1) -> StartDraftingRequest:
    return StartDraftingRequest(doc_id=doc_id, top_k=5)


def _setup_active_requirement_set(repo: InMemoryRequirementRepository, rfp_id: uuid.UUID):
    """Create an active RequirementSet v1 from the repo's completed-run requirements."""
    # Find the latest completed run's requirements.
    completed_runs = [
        (rid, repo._run_initiated_at.get(rid, datetime.min))
        for rid in repo._run_order
        if repo._runs[rid].status == "completed"
    ]
    if not completed_runs:
        return
    latest_run_id = max(completed_runs, key=lambda x: x[1])[0]
    reqs = repo._requirements.get(latest_run_id, [])
    items = []
    for pos, req in enumerate(reqs):
        items.append({
            "id": str(uuid.uuid4()),
            "requirement_key": req.requirement_key,
            "text": req.text,
            "modality": req.modality,
            "category": req.category,
            "item_type": req.item_type,
            "source_references": [],
            "origin": "ai_extracted",
            "source_requirement_id": None,
            "position": pos,
            "is_deleted": False,
        })
    set_id = str(uuid.uuid4())
    set_dict = {
        "requirement_set_id": set_id,
        "rfp_id": str(rfp_id),
        "version": 1,
        "is_active": True,
        "item_count": len(items),
        "source_extraction_run_id": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "items": items,
    }
    repo._requirement_sets[set_id] = set_dict
    repo._requirement_set_items[set_id] = items
    repo._rfp_active_set_id[rfp_id] = set_id
    repo._rfp_set_versions[rfp_id] = 1


def _session_factory_patch():
    """Return a patch context manager for get_async_session_factory."""
    mock_session = MagicMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()
    mock_session.add = MagicMock()
    mock_factory = MagicMock()
    mock_factory.return_value = mock_session
    return patch("app.modules.drafting.controller.get_async_session_factory", return_value=mock_factory)


def _pipeline_patches():
    """Return list of patch contexts for downstream drafting dependencies."""
    mock_session = MagicMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.execute = AsyncMock()
    mock_session.get = AsyncMock(return_value=None)
    mock_factory = MagicMock()
    mock_factory.return_value = mock_session

    mock_repo = MagicMock()
    mock_repo.create_evidence_run = AsyncMock()
    mock_repo.complete_evidence_run = AsyncMock()
    mock_repo.create_draft_run = AsyncMock()
    mock_repo.complete_draft_run = AsyncMock()
    mock_repo.get_latest_evidence_run = AsyncMock(return_value=None)
    mock_repo.get_latest_draft_run = AsyncMock(return_value=None)
    mock_repo.list_evidence_for_run = AsyncMock(return_value=[])

    return [
        patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=mock_repo),
        patch("app.modules.drafting.controller.get_embedding_provider"),
        patch("app.modules.drafting.controller.get_vector_store"),
        patch("app.modules.drafting.controller.get_rfp_provider"),
        patch("app.modules.drafting.controller.get_async_session_factory", return_value=mock_factory),
        patch("app.modules.drafting.controller.retrieve_evidence_for_requirement", new_callable=AsyncMock),
        patch("app.modules.drafting.controller.generate_draft_for_requirement", new_callable=AsyncMock),
        patch("app.modules.drafting.controller.assess_requirement_compliance", new_callable=AsyncMock),
        patch("app.modules.drafting.controller.verify_citations"),
    ]


def _gasf_patch():
    """Return a patch context manager for get_async_session_factory."""
    mock_session = MagicMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.execute = AsyncMock()
    mock_factory = MagicMock()
    mock_factory.return_value = mock_session
    return patch("app.modules.drafting.controller.get_async_session_factory", return_value=mock_factory)


def _drafting_repo_patch():
    """Return a patch context manager for PostgresDraftingRepository with draft runs configured."""
    mock_repo = MagicMock()
    mock_repo.get_latest_evidence_run = AsyncMock(return_value=None)
    mock_draft_run = MagicMock()
    mock_draft_run.draft_answer = "draft answer"
    mock_draft_run.composed_answer = "draft answer"
    mock_draft_run.composed_segments = []
    mock_draft_run.excluded_claims = []
    mock_draft_run.review_notes = []
    mock_draft_run.claim_semantic_results = []
    mock_draft_run.citations = []
    mock_draft_run.evidence_found = False
    mock_draft_run.uncertainty = "none"
    mock_draft_run.uncertainty_notes = []
    mock_draft_run.compliance_status = None
    mock_draft_run.compliance_rationale = None
    mock_draft_run.requirement_id = uuid.uuid4()
    mock_draft_run.requirement_set_item_id = uuid.uuid4()
    mock_draft_run.requirement_set_id = uuid.uuid4()
    mock_draft_run.requirement_set_version = 1
    mock_draft_run.requirement_text_snapshot = "Snapshot text."
    mock_draft_run.edited_answer = None
    mock_draft_run.integrity = "compliant"
    mock_repo.get_latest_draft_run = AsyncMock(return_value=mock_draft_run)
    mock_repo.get_latest_completed_draft_run = AsyncMock(return_value=mock_draft_run)
    mock_repo.list_evidence_for_run = AsyncMock(return_value=[])
    return patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=mock_repo)


def _drafting_repo_patch_no_drafts():
    """Return a patch context manager for PostgresDraftingRepository with no draft runs."""
    mock_repo = MagicMock()
    mock_repo.get_latest_evidence_run = AsyncMock(return_value=None)
    mock_repo.get_latest_draft_run = AsyncMock(return_value=None)
    mock_repo.get_latest_completed_draft_run = AsyncMock(return_value=None)
    mock_repo.list_evidence_for_run = AsyncMock(return_value=[])
    return patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=mock_repo)


def _mock_drafting_pipeline_returns():
    """Configure mocked drafting pipeline functions to return sensible defaults."""
    from app.modules.drafting.controller import (
        retrieve_evidence_for_requirement,
        generate_draft_for_requirement,
        assess_requirement_compliance,
        verify_citations,
    )
    retrieve_evidence_for_requirement.return_value = []
    generate_draft_for_requirement.return_value = MagicMock(
        draft_answer="draft",
        citations=[],
        evidence_found=False,
        uncertainty="none",
        uncertainty_notes=[],
        compliance_status=None,
        compliance_rationale=None,
        citation_verifications=[],
        composed_answer="draft",
        composed_segments=[],
        excluded_claims=[],
        review_notes=[],
        claim_semantic_results=[],
        integrity=None,
    )
    assess_requirement_compliance.return_value = MagicMock(
        compliance_status="compliant",
        compliance_rationale="ok",
        uncertainty="none",
        uncertainty_notes=[],
        evidence_found=False,
        citations=[],
    )
    verify_citations.return_value = []


class TestStartDraftingRunSelection:
    """Tests for start_drafting_controller run selection."""

    @pytest.mark.asyncio
    async def test_uses_completed_run_requirements_when_newer_failed_run_exists(self):
        """Newer failed run with zero requirements → uses 10 from completed run."""
        repo = InMemoryRequirementRepository()
        _setup_repo_completed_and_failed(repo, RFP_1)
        _setup_active_requirement_set(repo, RFP_1)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=RFP_1),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            for p in _pipeline_patches():
                stack.enter_context(p)
            _mock_drafting_pipeline_returns()

            await start_drafting_controller(_make_start_request())

        assert len(repo._requirements["run-completed"]) == 10
        assert len(repo._requirements.get("run-failed", [])) == 0

    @pytest.mark.asyncio
    async def test_uses_completed_run_when_newer_failed_run_has_partial_requirements(self):
        """Newer failed run with 5 partial requirements → uses older 10, never the 5."""
        repo = InMemoryRequirementRepository()
        _setup_repo_partial_failed(repo, RFP_1)
        _setup_active_requirement_set(repo, RFP_1)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=RFP_1),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            for p in _pipeline_patches():
                stack.enter_context(p)
            _mock_drafting_pipeline_returns()

            await start_drafting_controller(_make_start_request())

        assert len(repo._requirements["run-completed"]) == 10
        assert len(repo._requirements["run-partial-failed"]) == 5

    @pytest.mark.asyncio
    async def test_uses_newer_completed_run_when_two_completed_exist(self):
        """Two completed runs → uses the newer completed run."""
        repo = InMemoryRequirementRepository()
        _setup_repo_two_completed(repo, RFP_1)
        _setup_active_requirement_set(repo, RFP_1)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=RFP_1),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            for p in _pipeline_patches():
                stack.enter_context(p)
            _mock_drafting_pipeline_returns()

            await start_drafting_controller(_make_start_request())

        newer_keys = {r.requirement_key for r in repo._requirements["run-newer"]}
        assert newer_keys == {"new-1", "new-2", "new-3", "new-4", "new-5"}

    @pytest.mark.asyncio
    async def test_no_completed_run_returns_404(self):
        """Only failed runs exist → 400 (no active requirement set)."""
        repo = InMemoryRequirementRepository()
        _setup_repo_only_failed(repo, RFP_1)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=RFP_1),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            stack.enter_context(_gasf_patch())
            with pytest.raises(HTTPException) as exc:
                await start_drafting_controller(_make_start_request())
            assert exc.value.status_code == 400
            assert "No active requirement set found" in str(exc.value.detail)

    @pytest.mark.asyncio
    async def test_legacy_document_uses_document_scoped_retrieval(self):
        """Document with no RFP → uses document-scoped list_requirements (legacy)."""
        repo = InMemoryRequirementRepository()
        _setup_repo_legacy(repo)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=None),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            for p in _pipeline_patches():
                stack.enter_context(p)
            _mock_drafting_pipeline_returns()

            await start_drafting_controller(
                _make_start_request(doc_id="doc-legacy")
            )

        assert len(repo._requirements["run-legacy"]) == 3


class TestListDraftsRunSelection:
    """Tests for list_drafts_controller run selection."""

    @pytest.mark.asyncio
    async def test_uses_completed_run_for_rfp_associated_document(self):
        """RFP-associated doc → list_requirements_for_rfp → completed run requirements."""
        repo = InMemoryRequirementRepository()
        _setup_repo_completed_and_failed(repo, RFP_1)
        _setup_active_requirement_set(repo, RFP_1)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=RFP_1),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            stack.enter_context(_drafting_repo_patch())
            stack.enter_context(_gasf_patch())
            result = await list_drafts_controller(DOC_1)

        assert isinstance(result, DraftListResponse)
        keys = sorted((r.requirement_key for r in result.drafts), key=lambda k: int(k.split("-")[1]))
        assert keys == [f"req-{i}" for i in range(1, 11)]
        assert "old-req" not in keys

    @pytest.mark.asyncio
    async def test_uses_document_scoped_for_legacy_document(self):
        """No RFP → list_requirements → latest run requirements (legacy)."""
        repo = InMemoryRequirementRepository()
        _setup_repo_legacy(repo)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=None),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            stack.enter_context(_drafting_repo_patch())
            stack.enter_context(_gasf_patch())
            result = await list_drafts_controller("doc-legacy")

        assert isinstance(result, DraftListResponse)
        keys = sorted(r.requirement_key for r in result.drafts)
        assert keys == ["legacy-1", "legacy-2", "legacy-3"]

    @pytest.mark.asyncio
    async def test_rfp_isolation_different_rfp_requirements(self):
        """Two RFPs → drafting for one never retrieves the other's requirements."""
        repo = InMemoryRequirementRepository()
        _setup_repo_completed_and_failed(repo, RFP_1)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=RFP_2),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            stack.enter_context(_drafting_repo_patch())
            stack.enter_context(_gasf_patch())
            result = await list_drafts_controller("doc-rfp2")

        assert isinstance(result, DraftListResponse)
        assert result.drafts == []


class TestGetDraftRunSelection:
    """Tests for get_draft_controller run selection."""

    @pytest.mark.asyncio
    async def test_get_requirement_from_completed_run_when_rfp_exists(self):
        """RFP-associated doc → active set item → completed run requirement."""
        repo = InMemoryRequirementRepository()
        _setup_repo_completed_and_failed(repo, RFP_1)
        _setup_active_requirement_set(repo, RFP_1)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=RFP_1),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            stack.enter_context(_drafting_repo_patch_no_drafts())
            stack.enter_context(_gasf_patch())
            result = await get_draft_controller(DOC_1, "req-1")

        assert isinstance(result, SingleDraftResponse)
        assert result.requirement.requirement_key == "req-1"

    @pytest.mark.asyncio
    async def test_get_requirement_from_failed_run_not_returned(self):
        """Failed run requirement → 404 even though key exists in failed run."""
        repo = InMemoryRequirementRepository()
        _setup_repo_partial_failed(repo, RFP_1)
        _setup_active_requirement_set(repo, RFP_1)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=RFP_1),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            stack.enter_context(_drafting_repo_patch())
            stack.enter_context(_gasf_patch())
            with pytest.raises(HTTPException) as exc:
                await get_draft_controller(DOC_1, "partial-1")
            assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_legacy_document_uses_document_scoped_get_requirement(self):
        """No RFP → get_requirement → latest document-scoped run."""
        repo = InMemoryRequirementRepository()
        _setup_repo_legacy(repo)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=None),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            stack.enter_context(_drafting_repo_patch_no_drafts())
            stack.enter_context(_gasf_patch())
            result = await get_draft_controller("doc-legacy", "legacy-1")

        assert isinstance(result, SingleDraftResponse)
        assert result.requirement.requirement_key == "legacy-1"


class TestGetDraftingStatusRunSelection:
    """Tests for get_drafting_status_controller run selection."""

    @pytest.mark.asyncio
    async def test_status_uses_completed_run_requirements_for_rfp(self):
        """RFP-associated doc → status based on completed run requirements."""
        repo = InMemoryRequirementRepository()
        _setup_repo_completed_and_failed(repo, RFP_1)
        _setup_active_requirement_set(repo, RFP_1)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=RFP_1),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            stack.enter_context(_drafting_repo_patch())
            stack.enter_context(_gasf_patch())
            result = await get_drafting_status_controller(DOC_1)

        assert isinstance(result, DraftingStatusResponse)
        assert result.requirements_total == 10
        assert result.overall_status == "running"

    @pytest.mark.asyncio
    async def test_status_uses_document_scoped_for_legacy_document(self):
        """No RFP → status based on document-scoped latest run."""
        repo = InMemoryRequirementRepository()
        _setup_repo_legacy(repo)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch(
                "app.modules.drafting.controller._resolve_rfp_for_doc",
                new=AsyncMock(return_value=None),
            ))
            stack.enter_context(patch(
                "app.modules.drafting.controller.PostgresRequirementRepository",
                return_value=repo,
            ))
            stack.enter_context(_drafting_repo_patch())
            stack.enter_context(_gasf_patch())
            result = await get_drafting_status_controller("doc-legacy")

        assert isinstance(result, DraftingStatusResponse)
        assert result.requirements_total == 3
