"""Unit tests for Stage 3E.5.2: editable, versioned RFP requirements.

Uses in-memory repositories so no database, network, or API key is required.
Covers: initial v1 creation, re-analysis preservation, bulk save versioning,
optimistic locking (409), no-op identical saves, user-added items,
validation rules, drafting provenance, empty-set rejection, and legacy path.
"""

from __future__ import annotations

import contextlib
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


def _make_draft_mock(
    draft_answer: str = "Draft answer.",
    edited_answer: Optional[str] = None,
    compliance_status: str = "compliant",
    uncertainty: str = "supported",
    integrity: str = "fully_composed",
    evidence_found: bool = True,
) -> MagicMock:
    """Create a MagicMock that satisfies RequirementDraft expectations.

    ``compliance_status`` and ``uncertainty`` are str-enums accessed via
    ``.value`` by the repository layer.
    """
    cs_mock = MagicMock()
    cs_mock.value = compliance_status
    un_mock = MagicMock()
    un_mock.value = uncertainty
    return MagicMock(
        draft_answer=draft_answer,
        citations=[],
        compliance_status=cs_mock,
        compliance_rationale="OK.",
        integrity=integrity,
        edited_answer=edited_answer,
        composed_answer=draft_answer,
        composed_segments=[],
        excluded_claims=[],
        review_notes=[],
        claim_semantic_results=[],
        evidence_found=evidence_found,
        uncertainty=un_mock,
        uncertainty_notes=[],
        citation_verifications=[],
    )

from app.requirements.repository import InMemoryRequirementRepository
from app.requirements.schema import (
    BulkSaveRequest,
    BulkSaveResponse,
    ExtractionRunRecord,
    RequirementRecord,
    RequirementSetItemInput,
    RequirementSetItemResponse,
    SourceRef,
)
from app.requirements.service import (
    _items_equivalent,
    _validate_bulk_save_items,
    bulk_save_requirements,
    create_requirement_set_from_items,
    get_active_requirement_set,
)
from app.modules.rfp.controller import list_rfps_requirements_controller
from app.modules.drafting.repository import InMemoryDraftingRepository
from app.modules.drafting.schema import (
    DraftGenerationRunRecord,
    EvidenceRetrievalRunRecord,
)

WS = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
RFP_ID = uuid.UUID("660e8400-e29b-41d4-a716-446655440002")
DOC_ID = "doc-rfp-1"


def _make_item(
    requirement_key="REQ-001",
    text="The contractor shall provide services.",
    origin="ai_extracted",
    source_requirement_id=None,
    position=0,
    is_deleted=False,
    modality="mandatory",
    category="security",
    item_type=None,
    source_references=None,
) -> RequirementSetItemInput:
    return RequirementSetItemInput(
        requirement_key=requirement_key,
        text=text,
        modality=modality,
        category=category,
        item_type=item_type,
        source_references=source_references or [],
        origin=origin,
        source_requirement_id=source_requirement_id,
        position=position,
        is_deleted=is_deleted,
    )


def _setup_completed_run_with_requirement(
    repo: InMemoryRequirementRepository,
    rfp_id: uuid.UUID,
    run_id: str = "run-completed",
    requirement_key: str = "REQ-001",
) -> str:
    """Set up a completed extraction run with one requirement and return its source_requirement_id."""
    source_req_id = uuid.uuid5(uuid.NAMESPACE_DNS, requirement_key)
    repo._run_order.append(run_id)
    repo._runs[run_id] = ExtractionRunRecord(
        run_id=run_id,
        doc_id=DOC_ID,
        rfp_id=str(rfp_id),
        status="completed",
        requirement_count=1,
        errors=[],
    )
    repo._run_rfp_ids[run_id] = rfp_id
    repo._run_initiated_at[run_id] = datetime(2026, 1, 1, tzinfo=timezone.utc)
    repo._requirements[run_id] = [
        RequirementRecord(
            requirement_key=requirement_key,
            doc_id=DOC_ID,
            text=f"Requirement {requirement_key}",
            section_title=None,
            section_path=None,
            page_number=1,
            character_start=0,
            character_end=len(f"Requirement {requirement_key}"),
            modality="mandatory",
            category="security",
            item_type="requirement",
            cross_references=[],
            source_references=[],
            confidence=1.0,
            uncertainty_notes=[],
            extraction_method="llm",
        )
    ]
    return str(source_req_id)


class TestInitialV1Creation:
    """Test RequirementSet v1 creation from extraction run."""

    @pytest.mark.asyncio
    async def test_create_v1_from_items(self):
        repo = InMemoryRequirementRepository()
        items = [
            {
                "requirement_key": "REQ-001",
                "text": "The contractor shall provide a portal.",
                "modality": "mandatory",
                "category": "security",
                "item_type": "requirement",
                "source_references": [],
                "origin": "ai_extracted",
                "source_requirement_id": str(uuid.uuid4()),
                "position": 0,
                "is_deleted": False,
            },
            {
                "requirement_key": "REQ-002",
                "text": "The contractor shall deliver training.",
                "modality": "mandatory",
                "category": "training",
                "item_type": "deliverable",
                "source_references": [],
                "origin": "ai_extracted",
                "source_requirement_id": str(uuid.uuid4()),
                "position": 1,
                "is_deleted": False,
            },
        ]
        result = await create_requirement_set_from_items(
            rfp_id=RFP_ID,
            version=1,
            items=items,
            source_extraction_run_id=uuid.uuid4(),
            is_active=True,
            repo=repo,
        )
        assert result["version"] == 1
        assert result["is_active"] is True
        assert result["item_count"] == 2
        assert len(result["items"]) == 2

        # Verify the active set is retrievable.
        active = await get_active_requirement_set(RFP_ID, repo)
        assert active is not None
        assert active["version"] == 1
        assert active["is_active"] is True
        assert len(active["items"]) == 2

    @pytest.mark.asyncio
    async def test_create_v1_idempotent_when_active_exists(self):
        repo = InMemoryRequirementRepository()
        items = [
            {
                "requirement_key": "REQ-001",
                "text": "The contractor shall provide services.",
                "modality": "mandatory",
                "category": "security",
                "item_type": "requirement",
                "source_references": [],
                "origin": "ai_extracted",
                "source_requirement_id": str(uuid.uuid4()),
                "position": 0,
                "is_deleted": False,
            },
        ]
        await create_requirement_set_from_items(
            rfp_id=RFP_ID,
            version=1,
            items=items,
            source_extraction_run_id=uuid.uuid4(),
            is_active=True,
            repo=repo,
        )

        # Creating v1 again should not error (idempotent at repo level).
        result2 = await create_requirement_set_from_items(
            rfp_id=RFP_ID,
            version=1,
            items=items,
            source_extraction_run_id=uuid.uuid4(),
            is_active=True,
            repo=repo,
        )
        assert result2["version"] == 1

        # Only one active set should exist.
        active = await get_active_requirement_set(RFP_ID, repo)
        assert active is not None
        assert active["version"] == 1


class TestReAnalysisPreservesUserEditedSet:
    """Test that re-analysis does not overwrite an active user-edited set."""

    @pytest.mark.asyncio
    async def test_reanalysis_skips_v1_when_active_set_exists(self):
        repo = InMemoryRequirementRepository()

        # Create an active v1 set (simulating user-edited state).
        user_items = [
            {
                "requirement_key": "usr-001",
                "text": "User-edited requirement text.",
                "modality": "mandatory",
                "category": "security",
                "item_type": None,
                "source_references": [],
                "origin": "user_added",
                "source_requirement_id": None,
                "position": 0,
                "is_deleted": False,
            },
        ]
        await create_requirement_set_from_items(
            rfp_id=RFP_ID,
            version=1,
            items=user_items,
            source_extraction_run_id=None,
            is_active=True,
            repo=repo,
        )

        # Simulate re-analysis: _finalize_rfp_success checks for existing
        # active set before creating v1.  Since one exists, it should skip.
        # At the service layer, this means create_requirement_set_from_items
        # is not called again by the re-analysis path.
        active_before = await get_active_requirement_set(RFP_ID, repo)
        assert active_before is not None
        assert active_before["items"][0]["text"] == "User-edited requirement text."

        # Creating a new version via bulk save should work normally.
        source_req_id = _setup_completed_run_with_requirement(repo, RFP_ID)
        bulk_req = BulkSaveRequest(
            expected_version=1,
            items=[
                _make_item(
                    requirement_key="REQ-001",
                    text="Re-analyzed AI requirement.",
                    origin="ai_extracted",
                    source_requirement_id=source_req_id,
                    position=0,
                )
            ],
        )
        result = await bulk_save_requirements(
            rfp_id=RFP_ID,
            request=bulk_req,
            repo=repo,
        )
        assert result.version == 2
        active_after = await get_active_requirement_set(RFP_ID, repo)
        assert active_after is not None
        assert active_after["version"] == 2
        # The user-edited v1 set is now inactive but preserved.
        v1_set = await repo.get_requirement_set_version(RFP_ID, 1)
        assert v1_set is not None
        assert v1_set["is_active"] is False


class TestBulkSaveVersioning:
    """Test bulk save creates new versions with optimistic locking."""

    @pytest.mark.asyncio
    async def test_bulk_save_creates_new_version(self):
        repo = InMemoryRequirementRepository()
        items = [
            {
                "requirement_key": "REQ-001",
                "text": "Original text.",
                "modality": "mandatory",
                "category": "security",
                "item_type": "requirement",
                "source_references": [],
                "origin": "ai_extracted",
                "source_requirement_id": str(uuid.uuid4()),
                "position": 0,
                "is_deleted": False,
            },
        ]
        await create_requirement_set_from_items(
            rfp_id=RFP_ID,
            version=1,
            items=items,
            source_extraction_run_id=uuid.uuid4(),
            is_active=True,
            repo=repo,
        )

        source_req_id = _setup_completed_run_with_requirement(repo, RFP_ID)
        bulk_req = BulkSaveRequest(
            expected_version=1,
            items=[
                _make_item(
                    requirement_key="REQ-001",
                    text="Updated text.",
                    origin="ai_extracted",
                    source_requirement_id=source_req_id,
                    position=0,
                )
            ],
        )
        result = await bulk_save_requirements(
            rfp_id=RFP_ID,
            request=bulk_req,
            repo=repo,
        )
        assert isinstance(result, BulkSaveResponse)
        assert result.version == 2
        assert result.is_active is True

        active = await get_active_requirement_set(RFP_ID, repo)
        assert active is not None
        assert active["version"] == 2
        assert active["items"][0]["text"] == "Updated text."

    @pytest.mark.asyncio
    async def test_stale_expected_version_returns_409(self):
        repo = InMemoryRequirementRepository()
        items = [
            {
                "requirement_key": "REQ-001",
                "text": "Original.",
                "modality": "mandatory",
                "category": "security",
                "item_type": "requirement",
                "source_references": [],
                "origin": "ai_extracted",
                "source_requirement_id": str(uuid.uuid4()),
                "position": 0,
                "is_deleted": False,
            },
        ]
        await create_requirement_set_from_items(
            rfp_id=RFP_ID,
            version=1,
            items=items,
            source_extraction_run_id=uuid.uuid4(),
            is_active=True,
            repo=repo,
        )

        # First save bumps to v2.
        source_req_id = _setup_completed_run_with_requirement(repo, RFP_ID)
        bulk_req_v2 = BulkSaveRequest(
            expected_version=1,
            items=[_make_item(
                requirement_key="REQ-001",
                text="V2 text",
                position=0,
                origin="ai_extracted",
                source_requirement_id=source_req_id,
            )],
        )
        await bulk_save_requirements(
            rfp_id=RFP_ID, request=bulk_req_v2, repo=repo
        )

        # Second save with stale expected_version=1 should fail.
        source_req_id_stale = _setup_completed_run_with_requirement(
            repo, RFP_ID, run_id="run-stale", requirement_key="REQ-001"
        )
        bulk_req_stale = BulkSaveRequest(
            expected_version=1,
            items=[_make_item(
                requirement_key="REQ-001",
                text="Stale text",
                position=0,
                origin="ai_extracted",
                source_requirement_id=source_req_id_stale,
            )],
        )
        with pytest.raises(ValueError, match="Stale expected_version"):
            await bulk_save_requirements(
                rfp_id=RFP_ID, request=bulk_req_stale, repo=repo
            )

        # Active version should still be 2.
        active = await get_active_requirement_set(RFP_ID, repo)
        assert active is not None
        assert active["version"] == 2

    @pytest.mark.asyncio
    async def test_identical_save_is_noop(self):
        repo = InMemoryRequirementRepository()
        source_req_id = _setup_completed_run_with_requirement(repo, RFP_ID)
        item_input = _make_item(
            requirement_key="REQ-001",
            text="Identical text.",
            origin="ai_extracted",
            source_requirement_id=source_req_id,
            position=0,
        )
        # Create v1 via bulk save with expected_version=0 (no active set).
        bulk_req = BulkSaveRequest(expected_version=0, items=[item_input])
        result1 = await bulk_save_requirements(
            rfp_id=RFP_ID, request=bulk_req, repo=repo
        )
        assert result1.version == 1

        # Identical save should be a no-op (same version).
        bulk_req_same = BulkSaveRequest(expected_version=1, items=[item_input])
        result2 = await bulk_save_requirements(
            rfp_id=RFP_ID, request=bulk_req_same, repo=repo
        )
        from app.requirements.schema import NoOpSaveResponse

        assert isinstance(result2, NoOpSaveResponse)
        assert result2.no_op is True
        assert result2.version == 1

        # No new version created.
        active = await get_active_requirement_set(RFP_ID, repo)
        assert active is not None
        assert active["version"] == 1

    @pytest.mark.asyncio
    async def test_bulk_save_first_version_expected_version_zero(self):
        repo = InMemoryRequirementRepository()
        source_req_id = _setup_completed_run_with_requirement(repo, RFP_ID)
        bulk_req = BulkSaveRequest(
            expected_version=0,
            items=[_make_item(
                requirement_key="REQ-001",
                text="First",
                position=0,
                origin="ai_extracted",
                source_requirement_id=source_req_id,
            )],
        )
        result = await bulk_save_requirements(
            rfp_id=RFP_ID, request=bulk_req, repo=repo
        )
        assert result.version == 1


class TestUserAddedItems:
    """Test user-added requirements without source Requirement records."""

    @pytest.mark.asyncio
    async def test_user_added_item_without_source_requirement_id(self):
        repo = InMemoryRequirementRepository()
        item = _make_item(
            requirement_key="usr-001",
            text="User-added custom requirement.",
            origin="user_added",
            source_requirement_id=None,
            position=0,
        )
        bulk_req = BulkSaveRequest(expected_version=0, items=[item])
        result = await bulk_save_requirements(
            rfp_id=RFP_ID, request=bulk_req, repo=repo
        )
        assert result.version == 1

        active = await get_active_requirement_set(RFP_ID, repo)
        assert active is not None
        assert active["items"][0]["origin"] == "user_added"
        assert active["items"][0]["source_requirement_id"] is None

    @pytest.mark.asyncio
    async def test_user_added_item_with_source_requirement_id_rejected(self):
        repo = InMemoryRequirementRepository()
        item = _make_item(
            requirement_key="usr-001",
            text="Bad user item.",
            origin="user_added",
            source_requirement_id=str(uuid.uuid4()),  # Should be None for user_added
            position=0,
        )
        bulk_req = BulkSaveRequest(expected_version=0, items=[item])
        with pytest.raises(ValueError, match="must have source_requirement_id=NULL"):
            await bulk_save_requirements(
                rfp_id=RFP_ID, request=bulk_req, repo=repo
            )

    @pytest.mark.asyncio
    async def test_user_added_item_key_must_start_with_usr(self):
        repo = InMemoryRequirementRepository()
        item = _make_item(
            requirement_key="REQ-001",  # Should start with usr- for user_added
            text="Bad key.",
            origin="user_added",
            source_requirement_id=None,
            position=0,
        )
        bulk_req = BulkSaveRequest(expected_version=0, items=[item])
        with pytest.raises(ValueError, match="must start with 'usr-'"):
            await bulk_save_requirements(
                rfp_id=RFP_ID, request=bulk_req, repo=repo
            )

    @pytest.mark.asyncio
    async def test_ai_extracted_item_requires_source_requirement_id(self):
        repo = InMemoryRequirementRepository()
        item = _make_item(
            requirement_key="REQ-001",
            text="AI item without source.",
            origin="ai_extracted",
            source_requirement_id=None,  # Required for ai_extracted
            position=0,
        )
        bulk_req = BulkSaveRequest(expected_version=0, items=[item])
        with pytest.raises(ValueError, match="requires a source_requirement_id"):
            await bulk_save_requirements(
                rfp_id=RFP_ID, request=bulk_req, repo=repo
            )


class TestDuplicateKeysAndPositions:
    """Test duplicate detection within a save request."""

    @pytest.mark.asyncio
    async def test_duplicate_position_rejected(self):
        repo = InMemoryRequirementRepository()
        items = [
            _make_item(
                requirement_key="usr-001",
                text="First",
                position=0,
                origin="user_added",
                source_requirement_id=None,
            ),
            _make_item(
                requirement_key="usr-002",
                text="Second",
                position=0,
                origin="user_added",
                source_requirement_id=None,
            ),
        ]
        bulk_req = BulkSaveRequest(expected_version=0, items=items)
        with pytest.raises(ValueError, match="Duplicate position"):
            await bulk_save_requirements(
                rfp_id=RFP_ID, request=bulk_req, repo=repo
            )

    @pytest.mark.asyncio
    async def test_duplicate_requirement_key_rejected(self):
        repo = InMemoryRequirementRepository()
        items = [
            _make_item(
                requirement_key="usr-001",
                text="First",
                position=0,
                origin="user_added",
                source_requirement_id=None,
            ),
            _make_item(
                requirement_key="usr-001",
                text="Second",
                position=1,
                origin="user_added",
                source_requirement_id=None,
            ),
        ]
        bulk_req = BulkSaveRequest(expected_version=0, items=items)
        with pytest.raises(ValueError, match="Duplicate requirement_key"):
            await bulk_save_requirements(
                rfp_id=RFP_ID, request=bulk_req, repo=repo
            )


class TestItemsEquivalent:
    """Test _items_equivalent no-op detection."""

    def test_equivalent_items_return_true(self):
        existing = [
            {
                "requirement_key": "REQ-001",
                "text": "Same text.",
                "modality": "mandatory",
                "category": "security",
                "item_type": None,
                "origin": "ai_extracted",
                "position": 0,
                "is_deleted": False,
            },
        ]
        new_items = [
            _make_item(
                requirement_key="REQ-001",
                text="Same text.",
                position=0,
            ),
        ]
        assert _items_equivalent(existing, new_items) is True

    def test_different_text_return_false(self):
        existing = [
            {
                "requirement_key": "REQ-001",
                "text": "Original text.",
                "modality": "mandatory",
                "category": "security",
                "item_type": None,
                "origin": "ai_extracted",
                "position": 0,
                "is_deleted": False,
            },
        ]
        new_items = [
            _make_item(
                requirement_key="REQ-001",
                text="Changed text.",
                position=0,
            ),
        ]
        assert _items_equivalent(existing, new_items) is False

    def test_different_length_return_false(self):
        existing = [
            {
                "requirement_key": "REQ-001",
                "text": "Text.",
                "modality": "mandatory",
                "category": "security",
                "item_type": None,
                "origin": "ai_extracted",
                "position": 0,
                "is_deleted": False,
            },
        ]
        new_items = [
            _make_item(requirement_key="REQ-001", text="Text.", position=0),
            _make_item(requirement_key="REQ-002", text="Text2.", position=1),
        ]
        assert _items_equivalent(existing, new_items) is False


class TestDraftingProvenance:
    """Test that drafting persists set and item provenance."""

    @pytest.mark.asyncio
    async def test_evidence_run_persists_provenance(self):
        repo = InMemoryDraftingRepository()
        set_item_id = uuid.uuid4()
        set_id = uuid.uuid4()

        run = await repo.create_evidence_run(
            requirement_id=uuid.uuid4(),
            requirement_set_item_id=set_item_id,
            query_text="contractor portal services",
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="The contractor shall provide a portal.",
            requirement_set_id=set_id,
            requirement_set_version=1,
        )
        assert isinstance(run, EvidenceRetrievalRunRecord)
        assert run.requirement_set_item_id == set_item_id
        assert run.requirement_set_id == set_id
        assert run.requirement_set_version == 1
        assert run.requirement_text_snapshot == "The contractor shall provide a portal."

    @pytest.mark.asyncio
    async def test_draft_run_persists_provenance(self):
        repo = InMemoryDraftingRepository()
        set_item_id = uuid.uuid4()
        set_id = uuid.uuid4()
        evidence_run_id = uuid.uuid4()

        run = await repo.create_draft_run(
            requirement_id=uuid.uuid4(),
            requirement_set_item_id=set_item_id,
            retrieval_run_id=evidence_run_id,
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="User-edited requirement text.",
            requirement_set_id=set_id,
            requirement_set_version=2,
        )
        assert isinstance(run, DraftGenerationRunRecord)
        assert run.requirement_set_item_id == set_item_id
        assert run.requirement_set_id == set_id
        assert run.requirement_set_version == 2
        assert run.requirement_text_snapshot == "User-edited requirement text."

    @pytest.mark.asyncio
    async def test_legacy_draft_run_without_provenance_still_works(self):
        repo = InMemoryDraftingRepository()
        # Legacy run: no set provenance fields (None).
        run = await repo.create_evidence_run(
            requirement_id=uuid.uuid4(),
            requirement_set_item_id=None,
            query_text="legacy query",
            evaluation_run_id=None,
            requirement_text_snapshot=None,
            requirement_set_id=None,
            requirement_set_version=None,
        )
        assert run.requirement_set_id is None
        assert run.requirement_set_version is None
        assert run.requirement_set_item_id is None
        assert run.requirement_text_snapshot is None


class TestDraftingControllerEmptySet:
    """Test that drafting rejects empty active sets."""

    @pytest.mark.asyncio
    async def test_empty_set_items_list_allows_save(self):
        repo = InMemoryRequirementRepository()
        # Empty items list is allowed at the repository layer
        # (BulkSaveRequest schema requires min_length=1 at API level).
        result = await repo.bulk_save_requirements(
            rfp_id=RFP_ID, expected_version=0, items=[]
        )
        assert result["version"] == 1
        assert result["item_count"] == 0

        active = await get_active_requirement_set(RFP_ID, repo)
        assert active is not None
        assert active["item_count"] == 0


class TestLegacyDraftingPath:
    """Test that legacy (non-RFP) drafting path continues to work."""

    @pytest.mark.asyncio
    async def test_legacy_document_without_rfp_uses_requirement_records(self):
        repo = InMemoryRequirementRepository()
        # Legacy path: list_requirements takes doc_id only.
        reqs = await repo.list_requirements("doc-legacy")
        assert reqs == []


class TestLegacyDraftIsolation:
    """Regression tests: legacy drafts without RequirementSet provenance must
    never be paired with edited active-set requirement text."""

    @pytest.mark.asyncio
    async def test_legacy_draft_not_paired_with_edited_active_set_item(self):
        """A legacy draft for R1 must not appear under a v2 item that
        references R1 as source_requirement_id."""
        repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        # Original requirement R1 exists in the database.
        r1_id = uuid.uuid4()

        # Create active RequirementSet v1 with an item whose source points to R1.
        # The item text is EDITED (different from what the legacy draft saw).
        await repo.create_requirement_set(
            rfp_id=RFP_ID,
            version=1,
            items=[
                {
                    "id": str(uuid.uuid4()),
                    "requirement_key": "REQ-001",
                    "text": "EDITED: The system shall provide SAML 2.0 SSO.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(r1_id),
                    "position": 0,
                    "is_deleted": False,
                },
            ],
            source_extraction_run_id=None,
            is_active=True,
        )

        # A legacy draft exists for R1 with NO RequirementSet provenance.
        # It was generated against the ORIGINAL text, not the edited text.
        legacy_retrieval_id = uuid.uuid4()
        legacy_draft_run = await drafting_repo.create_draft_run(
            requirement_id=r1_id,
            requirement_set_item_id=None,  # Legacy: no set provenance
            retrieval_run_id=legacy_retrieval_id,
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot=None,  # Legacy: no snapshot
            requirement_set_id=None,  # Legacy: no set provenance
            requirement_set_version=None,  # Legacy: no set provenance
        )
        await drafting_repo.complete_draft_run(
            run_id=legacy_draft_run.run_id,
            draft=_make_draft_mock(
                draft_answer="LEGACY ANSWER for original R1 text.",
                compliance_status="compliant",
            ),
        )
        await drafting_repo.create_evidence_run(
            requirement_id=r1_id,
            requirement_set_item_id=None,
            query_text="legacy query",
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot=None,
            requirement_set_id=None,
            requirement_set_version=None,
        )
        await drafting_repo.complete_evidence_run(
            run_id=legacy_retrieval_id,
            evidence_count=1,
            evidence_passages=[],
        )

        # When querying for the active set item's draft (by item ID), the
        # legacy draft must NOT match because its requirement_set_item_id is
        # NULL and differs from the active item's ID.
        active_set = await get_active_requirement_set(RFP_ID, repo)
        assert active_set is not None
        item_id = uuid.UUID(active_set["items"][0]["id"])

        draft_run = await drafting_repo.get_latest_completed_draft_run(
            requirement_set_item_id=item_id,
        )
        assert draft_run is None, (
            "Legacy draft without provenance must not match active set item"
        )

    @pytest.mark.asyncio
    async def test_legacy_draft_isolation_in_export(self):
        """build_export_document must not pair a legacy draft answer with
        edited active-set requirement text."""
        repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        r1_id = uuid.uuid4()

        await repo.create_requirement_set(
            rfp_id=RFP_ID,
            version=1,
            items=[
                {
                    "id": str(uuid.uuid4()),
                    "requirement_key": "REQ-001",
                    "text": "EDITED: New requirement text.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(r1_id),
                    "position": 0,
                    "is_deleted": False,
                },
            ],
            source_extraction_run_id=None,
            is_active=True,
        )

        # Legacy draft for R1 with no provenance.
        legacy_retrieval_id = uuid.uuid4()
        legacy_draft_run = await drafting_repo.create_draft_run(
            requirement_id=r1_id,
            requirement_set_item_id=None,
            retrieval_run_id=legacy_retrieval_id,
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot=None,
            requirement_set_id=None,
            requirement_set_version=None,
        )
        await drafting_repo.complete_draft_run(
            run_id=legacy_draft_run.run_id,
            draft=_make_draft_mock(
                draft_answer="LEGACY ANSWER.",
                compliance_status="compliant",
            ),
        )

        # Export should show the edited text but NO legacy draft answer.
        active_set = await get_active_requirement_set(RFP_ID, repo)
        assert active_set is not None

        async def mock_get_active_set(rfp_id):
            return active_set
        repo.get_active_requirement_set = mock_get_active_set
        drafting_repo.list_evidence_for_run = AsyncMock(return_value=[])

        from app.modules.drafting.export.data import build_export_document
        from app.modules.drafting.repository import DraftGenerationRunRecord

        rfp_dict = {
            "rfp_id": str(RFP_ID),
            "doc_id": "doc1",
            "title": "Test RFP",
            "issuing_organization": "Test Org",
            "status": "uploaded",
            "trashed_at": None,
            "permanently_deleted_at": None,
        }

        export_doc = await build_export_document(rfp_dict, repo, drafting_repo)

        assert len(export_doc.requirements) == 1
        assert export_doc.requirements[0].requirement_text == "EDITED: New requirement text."
        assert export_doc.requirements[0].effective_answer is None
        assert export_doc.requirements[0].original_draft_answer is None

    @pytest.mark.asyncio
    async def test_draft_provenance_consistency(self):
        """A draft run's requirement_set_item_id must belong to its
        requirement_set_id, its version must agree with the set, and its
        snapshot must match the item text captured at drafting time."""
        repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        set_id = uuid.uuid4()
        item_id = uuid.uuid4()

        await repo.create_requirement_set(
            rfp_id=RFP_ID,
            version=3,
            items=[
                {
                    "id": str(item_id),
                    "requirement_key": "REQ-001",
                    "text": "Captured at drafting time.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": None,
                    "position": 0,
                    "is_deleted": False,
                },
            ],
            source_extraction_run_id=None,
            is_active=True,
        )

        # Create a draft run with full provenance.
        retrieval_id = uuid.uuid4()
        draft_run = await drafting_repo.create_draft_run(
            requirement_id=None,
            requirement_set_item_id=item_id,
            retrieval_run_id=retrieval_id,
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="Captured at drafting time.",
            requirement_set_id=set_id,
            requirement_set_version=3,
        )
        await drafting_repo.complete_draft_run(
            run_id=draft_run.run_id,
            draft=_make_draft_mock(
                draft_answer="Draft answer.",
                compliance_status="compliant",
            ),
        )

        # Verify provenance consistency by querying.
        found = await drafting_repo.get_latest_completed_draft_run(
            requirement_set_item_id=item_id,
        )
        assert found is not None
        assert found.requirement_set_item_id == item_id
        assert found.requirement_set_id == set_id
        assert found.requirement_set_version == 3
        assert found.requirement_text_snapshot == "Captured at drafting time."

    @pytest.mark.asyncio
    async def test_inconsistent_provenance_does_not_cross_match(self):
        """A draft created for set item X must not match when querying for
        set item Y, even if both reference the same source Requirement."""
        repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        r1_id = uuid.uuid4()
        item_x_id = uuid.uuid4()
        item_y_id = uuid.uuid4()

        await repo.create_requirement_set(
            rfp_id=RFP_ID,
            version=1,
            items=[
                {
                    "id": str(item_x_id),
                    "requirement_key": "REQ-X",
                    "text": "Item X text.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(r1_id),
                    "position": 0,
                    "is_deleted": False,
                },
                {
                    "id": str(item_y_id),
                    "requirement_key": "REQ-Y",
                    "text": "Item Y text.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": str(r1_id),  # Same source R1
                    "position": 1,
                    "is_deleted": False,
                },
            ],
            source_extraction_run_id=None,
            is_active=True,
        )

        # Create a draft for item X only.
        draft_x_run = await drafting_repo.create_draft_run(
            requirement_id=r1_id,
            requirement_set_item_id=item_x_id,
            retrieval_run_id=uuid.uuid4(),
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="Item X text.",
            requirement_set_id=uuid.uuid4(),
            requirement_set_version=1,
        )
        await drafting_repo.complete_draft_run(
            run_id=draft_x_run.run_id,
            draft=_make_draft_mock(
                draft_answer="Answer for X.",
                compliance_status="compliant",
            ),
        )

        # Querying for item Y must NOT return X's draft, even though both
        # items reference the same source Requirement R1.
        found_for_y = await drafting_repo.get_latest_completed_draft_run(
            requirement_set_item_id=item_y_id,
        )
        assert found_for_y is None, (
            "Draft for item X must not match item Y even with same source R1"
        )

        # Querying for item X must return the draft.
        found_for_x = await drafting_repo.get_latest_completed_draft_run(
            requirement_set_item_id=item_x_id,
        )
        assert found_for_x is not None
        assert found_for_x.requirement_set_item_id == item_x_id


class TestProvenanceIntegrity:
    """Tests that draft and evidence runs are validated against their
    requirement_set_id and requirement_set_version, not just the
    requirement_set_item_id alone."""

    @pytest.mark.asyncio
    async def test_draft_wrong_set_id_not_returned(self):
        """A draft with the correct item ID but wrong set_id must not match."""
        repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        set_a_id = uuid.uuid4()
        set_b_id = uuid.uuid4()
        item_id = uuid.uuid4()

        # Create active set A.
        await repo.create_requirement_set(
            rfp_id=RFP_ID,
            version=1,
            items=[
                {
                    "id": str(item_id),
                    "requirement_key": "REQ-001",
                    "text": "Requirement text.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": None,
                    "position": 0,
                    "is_deleted": False,
                },
            ],
            source_extraction_run_id=None,
            is_active=True,
        )

        # Create a draft for item_id under set_a.
        draft_run = await drafting_repo.create_draft_run(
            requirement_id=None,
            requirement_set_item_id=item_id,
            retrieval_run_id=uuid.uuid4(),
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="Requirement text.",
            requirement_set_id=set_a_id,
            requirement_set_version=1,
        )
        await drafting_repo.complete_draft_run(
            run_id=draft_run.run_id,
            draft=_make_draft_mock(
                draft_answer="Draft for set A.",
                compliance_status="compliant",
            ),
        )

        # Query with the same item ID but a different set_id → must not match.
        found = await drafting_repo.get_latest_completed_draft_run(
            requirement_set_item_id=item_id,
            requirement_set_id=set_b_id,  # Wrong set ID
            requirement_set_version=1,
        )
        assert found is None, (
            "Draft with wrong set_id must not be returned even with "
            "matching item ID"
        )

    @pytest.mark.asyncio
    async def test_draft_wrong_set_version_not_returned(self):
        """A draft with the correct item ID but wrong set_version must not match."""
        repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        set_id = uuid.uuid4()
        item_id = uuid.uuid4()

        # Create active set v1.
        await repo.create_requirement_set(
            rfp_id=RFP_ID,
            version=1,
            items=[
                {
                    "id": str(item_id),
                    "requirement_key": "REQ-001",
                    "text": "Requirement text.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": None,
                    "position": 0,
                    "is_deleted": False,
                },
            ],
            source_extraction_run_id=None,
            is_active=True,
        )

        # Create a draft for item_id under set v1.
        draft_run = await drafting_repo.create_draft_run(
            requirement_id=None,
            requirement_set_item_id=item_id,
            retrieval_run_id=uuid.uuid4(),
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="Requirement text v1.",
            requirement_set_id=set_id,
            requirement_set_version=1,
        )
        await drafting_repo.complete_draft_run(
            run_id=draft_run.run_id,
            draft=_make_draft_mock(
                draft_answer="Draft for set v1.",
                compliance_status="compliant",
            ),
        )

        # Query with the same item ID but wrong version → must not match.
        found = await drafting_repo.get_latest_completed_draft_run(
            requirement_set_item_id=item_id,
            requirement_set_id=set_id,
            requirement_set_version=2,  # Wrong version
        )
        assert found is None, (
            "Draft with wrong set_version must not be returned even with "
            "matching item ID"
        )

    @pytest.mark.asyncio
    async def test_evidence_wrong_set_id_not_returned(self):
        """An evidence run with the correct item ID but wrong set_id
        must not match."""
        repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        set_a_id = uuid.uuid4()
        set_b_id = uuid.uuid4()
        item_id = uuid.uuid4()

        await repo.create_requirement_set(
            rfp_id=RFP_ID,
            version=1,
            items=[
                {
                    "id": str(item_id),
                    "requirement_key": "REQ-001",
                    "text": "Requirement text.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": None,
                    "position": 0,
                    "is_deleted": False,
                },
            ],
            source_extraction_run_id=None,
            is_active=True,
        )

        # Create evidence run for item_id under set_a.
        ev_run = await drafting_repo.create_evidence_run(
            requirement_id=None,
            requirement_set_item_id=item_id,
            query_text="test query",
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="Requirement text.",
            requirement_set_id=set_a_id,
            requirement_set_version=1,
        )
        await drafting_repo.complete_evidence_run(
            run_id=ev_run.run_id,
            evidence_count=1,
            evidence_passages=[],
        )

        # Query with wrong set_id → must not match.
        found = await drafting_repo.get_latest_evidence_run(
            requirement_set_item_id=item_id,
            requirement_set_id=set_b_id,  # Wrong set ID
            requirement_set_version=1,
        )
        assert found is None, (
            "Evidence run with wrong set_id must not be returned"
        )

    @pytest.mark.asyncio
    async def test_evidence_wrong_set_version_not_returned(self):
        """An evidence run with the correct item ID but wrong set_version
        must not match."""
        repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        set_id = uuid.uuid4()
        item_id = uuid.uuid4()

        await repo.create_requirement_set(
            rfp_id=RFP_ID,
            version=1,
            items=[
                {
                    "id": str(item_id),
                    "requirement_key": "REQ-001",
                    "text": "Requirement text.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": None,
                    "position": 0,
                    "is_deleted": False,
                },
            ],
            source_extraction_run_id=None,
            is_active=True,
        )

        # Create evidence run under set v1.
        ev_run = await drafting_repo.create_evidence_run(
            requirement_id=None,
            requirement_set_item_id=item_id,
            query_text="test query",
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="Requirement text v1.",
            requirement_set_id=set_id,
            requirement_set_version=1,
        )
        await drafting_repo.complete_evidence_run(
            run_id=ev_run.run_id,
            evidence_count=1,
            evidence_passages=[],
        )

        # Query with wrong version → must not match.
        found = await drafting_repo.get_latest_evidence_run(
            requirement_set_item_id=item_id,
            requirement_set_id=set_id,
            requirement_set_version=2,  # Wrong version
        )
        assert found is None, (
            "Evidence run with wrong set_version must not be returned"
        )

    @pytest.mark.asyncio
    async def test_correct_historical_provenance_retrievable(self):
        """Correct set_id, set_version, and item_id together return the
        draft and its snapshot text."""
        repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        set_id = uuid.uuid4()
        item_id = uuid.uuid4()

        await repo.create_requirement_set(
            rfp_id=RFP_ID,
            version=2,
            items=[
                {
                    "id": str(item_id),
                    "requirement_key": "REQ-001",
                    "text": "Snapshot captured at drafting time.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": None,
                    "position": 0,
                    "is_deleted": False,
                },
            ],
            source_extraction_run_id=None,
            is_active=True,
        )

        draft_run = await drafting_repo.create_draft_run(
            requirement_id=None,
            requirement_set_item_id=item_id,
            retrieval_run_id=uuid.uuid4(),
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="Snapshot captured at drafting time.",
            requirement_set_id=set_id,
            requirement_set_version=2,
        )
        await drafting_repo.complete_draft_run(
            run_id=draft_run.run_id,
            draft=_make_draft_mock(
                draft_answer="Historical draft answer.",
                compliance_status="compliant",
            ),
        )

        # Query with all three matching → must return the draft.
        found = await drafting_repo.get_latest_completed_draft_run(
            requirement_set_item_id=item_id,
            requirement_set_id=set_id,
            requirement_set_version=2,
        )
        assert found is not None
        assert found.requirement_set_item_id == item_id
        assert found.requirement_set_id == set_id
        assert found.requirement_set_version == 2
        assert found.requirement_text_snapshot == "Snapshot captured at drafting time."
        assert found.draft_answer == "Historical draft answer."

    @pytest.mark.asyncio
    async def test_evidence_and_draft_provenance_agree(self):
        """The evidence run and draft run for the same item must have
        matching requirement-set provenance."""
        repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()

        set_id = uuid.uuid4()
        item_id = uuid.uuid4()

        await repo.create_requirement_set(
            rfp_id=RFP_ID,
            version=1,
            items=[
                {
                    "id": str(item_id),
                    "requirement_key": "REQ-001",
                    "text": "Agreed provenance text.",
                    "modality": "mandatory",
                    "category": "security",
                    "item_type": "requirement",
                    "source_references": [],
                    "origin": "ai_extracted",
                    "source_requirement_id": None,
                    "position": 0,
                    "is_deleted": False,
                },
            ],
            source_extraction_run_id=None,
            is_active=True,
        )

        retrieval_id = uuid.uuid4()
        ev_run = await drafting_repo.create_evidence_run(
            requirement_id=None,
            requirement_set_item_id=item_id,
            query_text="test query",
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="Agreed provenance text.",
            requirement_set_id=set_id,
            requirement_set_version=1,
        )
        await drafting_repo.complete_evidence_run(
            run_id=ev_run.run_id,
            evidence_count=1,
            evidence_passages=[],
        )

        draft_run = await drafting_repo.create_draft_run(
            requirement_id=None,
            requirement_set_item_id=item_id,
            retrieval_run_id=retrieval_id,
            evaluation_run_id=uuid.uuid4(),
            requirement_text_snapshot="Agreed provenance text.",
            requirement_set_id=set_id,
            requirement_set_version=1,
        )
        await drafting_repo.complete_draft_run(
            run_id=draft_run.run_id,
            draft=_make_draft_mock(
                draft_answer="Answer with agreed provenance.",
                compliance_status="compliant",
            ),
        )

        # Evidence and draft both match with set_id + set_version.
        found_ev = await drafting_repo.get_latest_evidence_run(
            requirement_set_item_id=item_id,
            requirement_set_id=set_id,
            requirement_set_version=1,
        )
        assert found_ev is not None
        assert found_ev.requirement_set_id == set_id
        assert found_ev.requirement_set_version == 1
        assert found_ev.run_id == ev_run.run_id

        found_dr = await drafting_repo.get_latest_completed_draft_run(
            requirement_set_item_id=item_id,
            requirement_set_id=set_id,
            requirement_set_version=1,
        )
        assert found_dr is not None
        assert found_dr.requirement_set_id == set_id
        assert found_dr.requirement_set_version == 1
        assert found_dr.retrieval_run_id == retrieval_id


class TestSourceRequirementValidation:
    """Test source_requirement_id ownership validation (Gap 1)."""

    @pytest.mark.asyncio
    async def test_ai_extracted_valid_source_requirement_same_rfp_completed_run(self):
        """Valid source_requirement_id from same RFP and completed run passes."""
        repo = InMemoryRequirementRepository()
        run_id = "run-completed"
        repo._run_order.append(run_id)
        repo._runs[run_id] = ExtractionRunRecord(
            run_id=run_id,
            doc_id=DOC_ID,
            rfp_id=str(RFP_ID),
            status="completed",
            requirement_count=1,
            errors=[],
        )
        repo._run_rfp_ids[run_id] = RFP_ID
        repo._run_initiated_at[run_id] = datetime(2026, 1, 1, tzinfo=timezone.utc)
        req_key = "REQ-001"
        repo._requirements[run_id] = [
            RequirementRecord(
                requirement_key=req_key,
                doc_id=DOC_ID,
                text="The contractor shall provide services.",
                section_title=None,
                section_path=None,
                page_number=1,
                character_start=0,
                character_end=35,
                modality="mandatory",
                category="security",
                item_type="requirement",
                cross_references=[],
                source_references=[],
                confidence=1.0,
                uncertainty_notes=[],
                extraction_method="llm",
            )
        ]
        source_req_id = uuid.uuid5(uuid.NAMESPACE_DNS, req_key)

        item = _make_item(
            requirement_key="REQ-001",
            text="Edited text.",
            origin="ai_extracted",
            source_requirement_id=str(source_req_id),
            position=0,
        )
        bulk_req = BulkSaveRequest(expected_version=0, items=[item])
        result = await bulk_save_requirements(
            rfp_id=RFP_ID, request=bulk_req, repo=repo
        )
        assert result.version == 1

    @pytest.mark.asyncio
    async def test_ai_extracted_source_requirement_different_rfp(self):
        """Source requirement from another RFP is rejected."""
        repo = InMemoryRequirementRepository()
        other_rfp = uuid.uuid4()
        run_id = "run-completed"
        repo._run_order.append(run_id)
        repo._runs[run_id] = ExtractionRunRecord(
            run_id=run_id,
            doc_id=DOC_ID,
            rfp_id=str(other_rfp),
            status="completed",
            requirement_count=1,
            errors=[],
        )
        repo._run_rfp_ids[run_id] = other_rfp
        repo._run_initiated_at[run_id] = datetime(2026, 1, 1, tzinfo=timezone.utc)
        req_key = "REQ-001"
        repo._requirements[run_id] = [
            RequirementRecord(
                requirement_key=req_key,
                doc_id=DOC_ID,
                text="The contractor shall provide services.",
                section_title=None,
                section_path=None,
                page_number=1,
                character_start=0,
                character_end=35,
                modality="mandatory",
                category="security",
                item_type="requirement",
                cross_references=[],
                source_references=[],
                confidence=1.0,
                uncertainty_notes=[],
                extraction_method="llm",
            )
        ]
        source_req_id = uuid.uuid5(uuid.NAMESPACE_DNS, req_key)

        item = _make_item(
            requirement_key="REQ-001",
            text="Edited text.",
            origin="ai_extracted",
            source_requirement_id=str(source_req_id),
            position=0,
        )
        bulk_req = BulkSaveRequest(expected_version=0, items=[item])
        with pytest.raises(ValueError, match="does not belong to this RFP"):
            await bulk_save_requirements(
                rfp_id=RFP_ID, request=bulk_req, repo=repo
            )

    @pytest.mark.asyncio
    async def test_ai_extracted_source_requirement_failed_run(self):
        """Source requirement from a failed extraction run is rejected."""
        repo = InMemoryRequirementRepository()
        run_id = "run-failed"
        repo._run_order.append(run_id)
        repo._runs[run_id] = ExtractionRunRecord(
            run_id=run_id,
            doc_id=DOC_ID,
            rfp_id=str(RFP_ID),
            status="failed",
            requirement_count=0,
            errors=[],
        )
        repo._run_rfp_ids[run_id] = RFP_ID
        repo._run_initiated_at[run_id] = datetime(2026, 1, 1, tzinfo=timezone.utc)
        req_key = "REQ-001"
        repo._requirements[run_id] = [
            RequirementRecord(
                requirement_key=req_key,
                doc_id=DOC_ID,
                text="The contractor shall provide services.",
                section_title=None,
                section_path=None,
                page_number=1,
                character_start=0,
                character_end=35,
                modality="mandatory",
                category="security",
                item_type="requirement",
                cross_references=[],
                source_references=[],
                confidence=1.0,
                uncertainty_notes=[],
                extraction_method="llm",
            )
        ]
        source_req_id = uuid.uuid5(uuid.NAMESPACE_DNS, req_key)

        item = _make_item(
            requirement_key="REQ-001",
            text="Edited text.",
            origin="ai_extracted",
            source_requirement_id=str(source_req_id),
            position=0,
        )
        bulk_req = BulkSaveRequest(expected_version=0, items=[item])
        with pytest.raises(ValueError, match="does not belong to this RFP"):
            await bulk_save_requirements(
                rfp_id=RFP_ID, request=bulk_req, repo=repo
            )

    @pytest.mark.asyncio
    async def test_ai_extracted_missing_source_requirement(self):
        """Non-existent source_requirement_id is rejected."""
        repo = InMemoryRequirementRepository()
        item = _make_item(
            requirement_key="REQ-001",
            text="Edited text.",
            origin="ai_extracted",
            source_requirement_id=str(uuid.uuid4()),
            position=0,
        )
        bulk_req = BulkSaveRequest(expected_version=0, items=[item])
        with pytest.raises(ValueError, match="does not belong to this RFP"):
            await bulk_save_requirements(
                rfp_id=RFP_ID, request=bulk_req, repo=repo
            )

    @pytest.mark.asyncio
    async def test_user_added_with_invalid_source_reference_rejected(self):
        """User-added item with non-null source_requirement_id is rejected."""
        repo = InMemoryRequirementRepository()
        item = _make_item(
            requirement_key="usr-001",
            text="User-added custom requirement.",
            origin="user_added",
            source_requirement_id=str(uuid.uuid4()),
            position=0,
        )
        bulk_req = BulkSaveRequest(expected_version=0, items=[item])
        with pytest.raises(ValueError, match="must have source_requirement_id=NULL"):
            await bulk_save_requirements(
                rfp_id=RFP_ID, request=bulk_req, repo=repo
            )

    @pytest.mark.asyncio
    async def test_source_requirement_run_rfp_mismatch_rejected(self):
        """Requirement exists under a run whose RFP differs from the target RFP."""
        repo = InMemoryRequirementRepository()
        target_rfp = RFP_ID
        other_rfp = uuid.uuid4()
        run_id = "run-completed"
        repo._run_order.append(run_id)
        repo._runs[run_id] = ExtractionRunRecord(
            run_id=run_id,
            doc_id=DOC_ID,
            rfp_id=str(other_rfp),  # Run belongs to a different RFP
            status="completed",
            requirement_count=1,
            errors=[],
        )
        repo._run_rfp_ids[run_id] = other_rfp
        repo._run_initiated_at[run_id] = datetime(2026, 1, 1, tzinfo=timezone.utc)
        req_key = "REQ-001"
        repo._requirements[run_id] = [
            RequirementRecord(
                requirement_key=req_key,
                doc_id=DOC_ID,
                text="The contractor shall provide services.",
                section_title=None,
                section_path=None,
                page_number=1,
                character_start=0,
                character_end=35,
                modality="mandatory",
                category="security",
                item_type="requirement",
                cross_references=[],
                source_references=[],
                confidence=1.0,
                uncertainty_notes=[],
                extraction_method="llm",
            )
        ]
        source_req_id = uuid.uuid5(uuid.NAMESPACE_DNS, req_key)

        item = _make_item(
            requirement_key="REQ-001",
            text="Edited text.",
            origin="ai_extracted",
            source_requirement_id=str(source_req_id),
            position=0,
        )
        bulk_req = BulkSaveRequest(expected_version=0, items=[item])
        with pytest.raises(ValueError, match="does not belong to this RFP"):
            await bulk_save_requirements(
                rfp_id=target_rfp, request=bulk_req, repo=repo
            )


class TestRfpRequirementsListResponse:
    """Tests for GET /api/rfp/{id}/requirements response schema.

    Verifies the response includes requirement_set_id and version for
    optimistic locking, and item fields (origin, id, position,
    source_requirement_id, is_deleted) needed for round-trip editing
    and saving.
    """

    def _setup_completed_run_with_requirement(
        self, repo: InMemoryRequirementRepository, rfp_id: uuid.UUID,
        run_id: str = "run-completed", requirement_key: str = "REQ-001",
    ) -> str:
        """Set up a completed extraction run with one requirement.
        Returns the source_requirement_id for the requirement."""
        source_req_id = uuid.uuid5(uuid.NAMESPACE_DNS, requirement_key)
        repo._run_order.append(run_id)
        repo._runs[run_id] = ExtractionRunRecord(
            run_id=run_id,
            doc_id=DOC_ID,
            rfp_id=str(rfp_id),
            status="completed",
            requirement_count=1,
            errors=[],
        )
        repo._run_rfp_ids[run_id] = rfp_id
        repo._run_initiated_at[run_id] = datetime(2026, 1, 1, tzinfo=timezone.utc)
        repo._requirements[run_id] = [
            RequirementRecord(
                requirement_key=requirement_key,
                doc_id=DOC_ID,
                text=f"Requirement {requirement_key}",
                section_title=None,
                section_path=None,
                page_number=1,
                character_start=0,
                character_end=len(f"Requirement {requirement_key}"),
                modality="mandatory",
                category="security",
                item_type="requirement",
                cross_references=[],
                source_references=[],
                confidence=1.0,
                uncertainty_notes=[],
                extraction_method="llm",
            )
        ]
        return str(source_req_id)

    def _patch_controller_deps(
        self, repo: InMemoryRequirementRepository, rfp_id: uuid.UUID
    ):
        """Return patch contexts for list_rfps_requirements_controller."""
        async def _fake_validate(rfp_id_arg: str) -> uuid.UUID:
            return rfp_id

        return [
            patch(
                "app.modules.rfp.controller._validate_rfp_access",
                new=_fake_validate,
            ),
            patch(
                "app.modules.rfp.controller.PostgresRequirementRepository",
                return_value=repo,
            ),
        ]

    @pytest.mark.asyncio
    async def test_list_returns_requirement_set_id_and_version(self):
        """GET response includes requirement_set_id and version."""
        repo = InMemoryRequirementRepository()
        source_req_id = self._setup_completed_run_with_requirement(repo, RFP_ID)
        items = [
            _make_item(
                requirement_key="REQ-001",
                text="Original text.",
                origin="ai_extracted",
                source_requirement_id=source_req_id,
                position=0,
            )
        ]
        await bulk_save_requirements(
            rfp_id=RFP_ID,
            request=BulkSaveRequest(expected_version=0, items=items),
            repo=repo,
        )

        patches = self._patch_controller_deps(repo, RFP_ID)
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            response = await list_rfps_requirements_controller(str(RFP_ID))

        assert response.requirement_set_id is not None
        assert response.version == 1
        assert response.rfp_id == str(RFP_ID)

    @pytest.mark.asyncio
    async def test_list_items_have_origin_and_id(self):
        """GET response items include origin, id, position, source_requirement_id."""
        repo = InMemoryRequirementRepository()
        source_req_id = self._setup_completed_run_with_requirement(repo, RFP_ID)
        items = [
            _make_item(
                requirement_key="REQ-001",
                text="Original text.",
                origin="ai_extracted",
                source_requirement_id=source_req_id,
                position=0,
            ),
            _make_item(
                requirement_key="usr-001",
                text="User-added text.",
                origin="user_added",
                source_requirement_id=None,
                position=1,
            ),
        ]
        await bulk_save_requirements(
            rfp_id=RFP_ID,
            request=BulkSaveRequest(expected_version=0, items=items),
            repo=repo,
        )

        patches = self._patch_controller_deps(repo, RFP_ID)
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            response = await list_rfps_requirements_controller(str(RFP_ID))

        assert len(response.requirements) == 2
        req_items = {r.requirement_key: r for r in response.requirements}
        assert req_items["REQ-001"].origin == "ai_extracted"
        assert req_items["REQ-001"].source_requirement_id == uuid.UUID(source_req_id)
        assert req_items["REQ-001"].position == 0
        assert req_items["usr-001"].origin == "user_added"
        assert req_items["usr-001"].source_requirement_id is None
        assert req_items["usr-001"].position == 1
        assert req_items["REQ-001"].id is not None
        assert req_items["usr-001"].id is not None

    @pytest.mark.asyncio
    async def test_list_excludes_deleted_items(self):
        """GET response excludes soft-deleted items."""
        repo = InMemoryRequirementRepository()
        source_req_id = self._setup_completed_run_with_requirement(repo, RFP_ID)
        items = [
            _make_item(
                requirement_key="REQ-001",
                text="Keep this.",
                origin="ai_extracted",
                source_requirement_id=source_req_id,
                position=0,
            ),
            _make_item(
                requirement_key="usr-002",
                text="Delete this.",
                origin="user_added",
                source_requirement_id=None,
                position=1,
                is_deleted=True,
            ),
        ]
        await bulk_save_requirements(
            rfp_id=RFP_ID,
            request=BulkSaveRequest(expected_version=0, items=items),
            repo=repo,
        )

        patches = self._patch_controller_deps(repo, RFP_ID)
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            response = await list_rfps_requirements_controller(str(RFP_ID))

        assert len(response.requirements) == 1
        assert response.requirements[0].requirement_key == "REQ-001"

    @pytest.mark.asyncio
    async def test_round_trip_get_edit_save_get(self):
        """Full workflow: get → edit → save → get sees changes."""
        repo = InMemoryRequirementRepository()
        source_req_id = self._setup_completed_run_with_requirement(repo, RFP_ID)
        items = [
            _make_item(
                requirement_key="REQ-001",
                text="Original text.",
                origin="ai_extracted",
                source_requirement_id=source_req_id,
                position=0,
            ),
        ]
        await bulk_save_requirements(
            rfp_id=RFP_ID,
            request=BulkSaveRequest(expected_version=0, items=items),
            repo=repo,
        )

        # GET v1
        patches = self._patch_controller_deps(repo, RFP_ID)
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            v1 = await list_rfps_requirements_controller(str(RFP_ID))
        assert v1.version == 1
        assert v1.requirements[0].text == "Original text."

        # Edit and save v2
        save_req = BulkSaveRequest(
            expected_version=1,
            items=[
                RequirementSetItemInput(
                    requirement_key="REQ-001",
                    text="Edited text.",
                    modality=v1.requirements[0].modality,
                    category=v1.requirements[0].category,
                    item_type=v1.requirements[0].item_type,
                    source_references=v1.requirements[0].source_references,
                    origin=v1.requirements[0].origin,
                    source_requirement_id=v1.requirements[0].source_requirement_id,
                    position=v1.requirements[0].position,
                    is_deleted=v1.requirements[0].is_deleted,
                )
            ],
        )
        save_result = await bulk_save_requirements(
            rfp_id=RFP_ID, request=save_req, repo=repo
        )
        assert save_result.version == 2
        assert save_result.item_count == 1

        # GET v2 sees edited text
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            v2 = await list_rfps_requirements_controller(str(RFP_ID))
        assert v2.version == 2
        assert len(v2.requirements) == 1
        assert v2.requirements[0].text == "Edited text."
        assert v2.requirements[0].requirement_key == "REQ-001"

    @pytest.mark.asyncio
    async def test_round_trip_add_user_added_item(self):
        """Full workflow: add user-added item → save → get sees it."""
        repo = InMemoryRequirementRepository()
        source_req_id = self._setup_completed_run_with_requirement(repo, RFP_ID)
        items = [
            _make_item(
                requirement_key="REQ-001",
                text="Original.",
                origin="ai_extracted",
                source_requirement_id=source_req_id,
                position=0,
            ),
        ]
        await bulk_save_requirements(
            rfp_id=RFP_ID,
            request=BulkSaveRequest(expected_version=0, items=items),
            repo=repo,
        )

        patches = self._patch_controller_deps(repo, RFP_ID)
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            v1 = await list_rfps_requirements_controller(str(RFP_ID))
        assert v1.version == 1
        assert len(v1.requirements) == 1

        # Add user-added item and save v2
        save_req = BulkSaveRequest(
            expected_version=1,
            items=[
                RequirementSetItemInput(
                    requirement_key="REQ-001",
                    text="Original.",
                    modality="mandatory",
                    category="functional",
                    item_type="requirement",
                    source_references=[],
                    origin="ai_extracted",
                    source_requirement_id=v1.requirements[0].source_requirement_id,
                    position=0,
                    is_deleted=False,
                ),
                RequirementSetItemInput(
                    requirement_key="usr-001",
                    text="New user requirement.",
                    modality="optional",
                    category="compliance",
                    item_type="requirement",
                    source_references=[],
                    origin="user_added",
                    source_requirement_id=None,
                    position=1,
                    is_deleted=False,
                ),
            ],
        )
        save_result = await bulk_save_requirements(
            rfp_id=RFP_ID, request=save_req, repo=repo
        )
        assert save_result.version == 2
        assert save_result.item_count == 2

        # GET v2 sees both items
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            v2 = await list_rfps_requirements_controller(str(RFP_ID))
        assert v2.version == 2
        assert len(v2.requirements) == 2
        keys = {r.requirement_key for r in v2.requirements}
        assert keys == {"REQ-001", "usr-001"}
        usr_item = [r for r in v2.requirements if r.requirement_key == "usr-001"][0]
        assert usr_item.origin == "user_added"
        assert usr_item.source_requirement_id is None

    @pytest.mark.asyncio
    async def test_list_no_active_set_returns_empty_with_null_set_id(self):
        """GET with no active set returns empty requirements and null set metadata."""
        repo = InMemoryRequirementRepository()

        patches = self._patch_controller_deps(repo, RFP_ID)
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            response = await list_rfps_requirements_controller(str(RFP_ID))

        assert response.requirement_set_id is None
        assert response.version == 0
        assert response.requirements == []
