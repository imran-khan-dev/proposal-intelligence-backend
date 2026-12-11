"""Regression test for GET /api/drafting/{doc_id}/requirements/{requirement_key} endpoint.

Verifies that the retrieval_run and draft_run fields are properly serialized
using the Pydantic response schemas (not raw ORM models).
"""

import os
os.environ['DATABASE_URL'] = 'postgresql+asyncpg://postgres:45.86.86.86@localhost:5432/proposal_intelligence_test'
os.environ['DATABASE_USE_NULL_POOL'] = 'true'

import pytest
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from app.modules.drafting.controller import get_draft_controller
from app.modules.drafting.schema import (
    SingleDraftResponse,
    RequirementDraftResponse,
    EvidenceRetrievalRunRecord,
    DraftGenerationRunRecord,
)
from app.requirements.schema import RequirementRecord
from app.requirements.classification import RequirementCategory, RequirementModality
from app.modules.drafting.repository import PostgresDraftingRepository


@pytest.fixture
def mock_requirement():
    """Create a mock RequirementRecord."""
    return RequirementRecord(
        requirement_id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        doc_id="test-doc",
        requirement_key="REQ-001",
        text="The system shall provide authentication",
        section_title="Authentication",
        section_path="3.1",
        category="security",
        modality="mandatory",
        page_number=1,
        character_start=0,
        character_end=100,
        source_filename="test.pdf",
        confidence=0.9,
        extraction_method="rule",
        cross_references=[],
        uncertainty_notes=[],
    )


@pytest.fixture
def mock_evidence_run():
    """Create a mock EvidenceRetrievalRunRecord (as returned by repository)."""
    return EvidenceRetrievalRunRecord(
        run_id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        requirement_id=uuid.uuid4(),
        query_text="authentication system",
        status="completed",
        evidence_count=3,
        errors=[],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        evaluation_run_id=None,
    )


@pytest.fixture
def mock_draft_run():
    """Create a mock DraftGenerationRunRecord (as returned by repository)."""
    return DraftGenerationRunRecord(
        run_id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        requirement_id=uuid.uuid4(),
        retrieval_run_id=uuid.uuid4(),
        draft_answer="We will implement OAuth2 authentication",
        citations=[
            {"evidence_id": "chunk_1", "excerpt": "OAuth2 is recommended", "score": 0.9}
        ],
        evidence_found=True,
        uncertainty="supported",
        uncertainty_notes=[],
        compliance_status="compliant",
        compliance_rationale="Full evidence support",
        edited_answer=None,
        composed_answer="We will implement OAuth2 authentication",
        composed_segments=[{"claim_id": "1", "claim_text": "OAuth2 auth", "evidence_ids": ["chunk_1"]}],
        integrity="fully_composed",
        excluded_claims=[],
        review_notes=[],
        claim_semantic_results=[],
        status="completed",
        errors=[],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        evaluation_run_id=None,
    )


@pytest.fixture
def mock_evidence_records():
    """Create mock evidence records."""
    return [
        MagicMock(
            id=uuid.uuid4(),
            run_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
            source_doc_id="doc_1",
            source_filename="auth_guide.pdf",
            chunk_id="chunk_1",
            chunk_index=0,
            page_number=1,
            character_start=0,
            character_end=500,
            section_path="2.1",
            text="OAuth2 is recommended for authentication",
            score=0.9,
            rank=1,
            created_at=datetime.now(timezone.utc),
        )
    ]


@pytest.mark.asyncio
async def test_get_draft_controller_serializes_retrieval_run(mock_requirement, mock_evidence_run, mock_draft_run, mock_evidence_records):
    """Test that get_draft_controller returns properly serialized retrieval_run."""
    
    with patch('app.modules.drafting.controller.PostgresRequirementRepository') as mock_req_repo_class, \
         patch('app.modules.drafting.controller.PostgresDraftingRepository') as mock_drafting_repo_class:
        
        # Setup mocks
        mock_req_repo = AsyncMock()
        mock_req_repo.get_requirement.return_value = mock_requirement
        mock_req_repo.get_requirement_id.return_value = uuid.uuid4()
        mock_req_repo_class.return_value = mock_req_repo
        
        mock_drafting_repo = AsyncMock()
        mock_drafting_repo.get_latest_draft_run.return_value = mock_draft_run
        mock_drafting_repo.get_latest_evidence_run.return_value = mock_evidence_run
        mock_drafting_repo.list_evidence_for_run.return_value = mock_evidence_records
        mock_drafting_repo_class.return_value = mock_drafting_repo
        
        # Call the controller
        response = await get_draft_controller(
            doc_id="test-doc",
            requirement_key="REQ-001",
            workspace_id=None,
        )
        
        # Verify response structure
        assert isinstance(response, SingleDraftResponse)
        assert response.requirement is not None
        assert isinstance(response.requirement, RequirementDraftResponse)
        assert response.requirement.requirement_key == "REQ-001"
        
        # Verify retrieval_run is properly serialized as EvidenceRetrievalRunRecord
        assert response.retrieval_run is not None
        assert isinstance(response.retrieval_run, EvidenceRetrievalRunRecord)
        assert response.retrieval_run.run_id == mock_evidence_run.run_id
        assert response.retrieval_run.query_text == "authentication system"
        assert response.retrieval_run.evidence_count == 3
        
        # Verify draft_run is properly serialized as DraftGenerationRunRecord
        assert response.draft_run is not None
        assert isinstance(response.draft_run, DraftGenerationRunRecord)
        assert response.draft_run.run_id == mock_draft_run.run_id
        assert response.draft_run.draft_answer == "We will implement OAuth2 authentication"
        assert response.draft_run.status == "completed"
        
        # Verify evidence_passages are converted to EvidencePassageResponse
        assert len(response.evidence_passages) == 1
        assert response.evidence_passages[0].text == "OAuth2 is recommended for authentication"
        assert response.evidence_passages[0].score == 0.9
        
        # Verify retrieval_query is passed through
        assert response.retrieval_query == "authentication system"


@pytest.mark.asyncio
async def test_get_draft_controller_handles_missing_evidence_run(mock_requirement, mock_draft_run):
    """Test that get_draft_controller handles missing evidence run gracefully."""
    
    with patch('app.modules.drafting.controller.PostgresRequirementRepository') as mock_req_repo_class, \
         patch('app.modules.drafting.controller.PostgresDraftingRepository') as mock_drafting_repo_class:
        
        mock_req_repo = AsyncMock()
        mock_req_repo.get_requirement.return_value = mock_requirement
        mock_req_repo.get_requirement_id.return_value = uuid.uuid4()
        mock_req_repo_class.return_value = mock_req_repo
        
        mock_drafting_repo = AsyncMock()
        mock_drafting_repo.get_latest_draft_run.return_value = mock_draft_run
        mock_drafting_repo.get_latest_evidence_run.return_value = None  # No evidence run
        mock_drafting_repo.list_evidence_for_run.return_value = []
        mock_drafting_repo_class.return_value = mock_drafting_repo
        
        response = await get_draft_controller(
            doc_id="test-doc",
            requirement_key="REQ-001",
            workspace_id=None,
        )
        
        assert isinstance(response, SingleDraftResponse)
        assert response.retrieval_run is None
        assert response.draft_run is not None
        assert response.evidence_passages == []
        assert response.retrieval_query == ""


@pytest.mark.asyncio
async def test_get_draft_controller_handles_missing_draft_run(mock_requirement, mock_evidence_run):
    """Test that get_draft_controller handles missing draft run gracefully."""
    
    with patch('app.modules.drafting.controller.PostgresRequirementRepository') as mock_req_repo_class, \
         patch('app.modules.drafting.controller.PostgresDraftingRepository') as mock_drafting_repo_class:
        
        mock_req_repo = AsyncMock()
        mock_req_repo.get_requirement.return_value = mock_requirement
        mock_req_repo.get_requirement_id.return_value = uuid.uuid4()
        mock_req_repo_class.return_value = mock_req_repo
        
        mock_drafting_repo = AsyncMock()
        mock_drafting_repo.get_latest_draft_run.return_value = None  # No draft run
        mock_drafting_repo.get_latest_evidence_run.return_value = mock_evidence_run
        mock_drafting_repo.list_evidence_for_run.return_value = []
        mock_drafting_repo_class.return_value = mock_drafting_repo
        
        response = await get_draft_controller(
            doc_id="test-doc",
            requirement_key="REQ-001",
            workspace_id=None,
        )
        
        assert isinstance(response, SingleDraftResponse)
        assert response.retrieval_run is not None
        assert response.draft_run is None
        # Draft response should have default "not generated" values
        assert response.requirement.draft_answer is None
        assert response.requirement.uncertainty == "none"


@pytest.fixture
def mock_draft_run_legacy_integrity():
    """Create a mock DraftGenerationRunRecord with NULL integrity (legacy draft)."""
    return DraftGenerationRunRecord(
        run_id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        requirement_id=uuid.uuid4(),
        retrieval_run_id=uuid.uuid4(),
        draft_answer="Legacy draft answer",
        citations=[],
        evidence_found=False,
        uncertainty="none",
        uncertainty_notes=[],
        compliance_status=None,
        compliance_rationale=None,
        edited_answer=None,
        composed_answer=None,
        composed_segments=[],
        integrity=None,
        excluded_claims=[],
        review_notes=[],
        claim_semantic_results=[],
        status="completed",
        errors=[],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        evaluation_run_id=None,
    )


@pytest.fixture
def mock_draft_run_partially_composed():
    """Create a mock DraftGenerationRunRecord with partially_composed integrity."""
    return DraftGenerationRunRecord(
        run_id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        requirement_id=uuid.uuid4(),
        retrieval_run_id=uuid.uuid4(),
        draft_answer="Partially composed answer",
        citations=[],
        evidence_found=True,
        uncertainty="weak",
        uncertainty_notes=[],
        compliance_status="partially_compliant",
        compliance_rationale="Partial evidence support",
        edited_answer=None,
        composed_answer="Partially composed answer",
        composed_segments=[],
        integrity="partially_composed",
        excluded_claims=[],
        review_notes=[],
        claim_semantic_results=[],
        status="completed",
        errors=[],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        evaluation_run_id=None,
    )


@pytest.mark.asyncio
async def test_get_draft_controller_legacy_integrity_fallback_both_locations(
    mock_requirement, mock_evidence_run, mock_draft_run_legacy_integrity, mock_evidence_records
):
    """Legacy draft run (integrity=None) returns legacy_unverified in both requirement.integrity and draft_run.integrity."""

    with patch('app.modules.drafting.controller.PostgresRequirementRepository') as mock_req_repo_class, \
         patch('app.modules.drafting.controller.PostgresDraftingRepository') as mock_drafting_repo_class:

        mock_req_repo = AsyncMock()
        mock_req_repo.get_requirement.return_value = mock_requirement
        mock_req_repo.get_requirement_id.return_value = uuid.uuid4()
        mock_req_repo_class.return_value = mock_req_repo

        mock_drafting_repo = AsyncMock()
        mock_drafting_repo.get_latest_draft_run.return_value = mock_draft_run_legacy_integrity
        mock_drafting_repo.get_latest_evidence_run.return_value = mock_evidence_run
        mock_drafting_repo.list_evidence_for_run.return_value = mock_evidence_records
        mock_drafting_repo_class.return_value = mock_drafting_repo

        response = await get_draft_controller(
            doc_id="test-doc",
            requirement_key="REQ-001",
            workspace_id=None,
        )

        assert isinstance(response, SingleDraftResponse)
        assert response.requirement.integrity == "legacy_unverified"
        assert response.draft_run is not None
        assert response.draft_run.integrity == "legacy_unverified"


@pytest.mark.asyncio
async def test_get_draft_controller_non_null_integrity_preserved_both_locations(
    mock_requirement, mock_evidence_run, mock_draft_run, mock_evidence_records
):
    """New draft run (integrity=fully_composed) retains fully_composed in both locations."""

    with patch('app.modules.drafting.controller.PostgresRequirementRepository') as mock_req_repo_class, \
         patch('app.modules.drafting.controller.PostgresDraftingRepository') as mock_drafting_repo_class:

        mock_req_repo = AsyncMock()
        mock_req_repo.get_requirement.return_value = mock_requirement
        mock_req_repo.get_requirement_id.return_value = uuid.uuid4()
        mock_req_repo_class.return_value = mock_req_repo

        mock_drafting_repo = AsyncMock()
        mock_drafting_repo.get_latest_draft_run.return_value = mock_draft_run
        mock_drafting_repo.get_latest_evidence_run.return_value = mock_evidence_run
        mock_drafting_repo.list_evidence_for_run.return_value = mock_evidence_records
        mock_drafting_repo_class.return_value = mock_drafting_repo

        response = await get_draft_controller(
            doc_id="test-doc",
            requirement_key="REQ-001",
            workspace_id=None,
        )

        assert isinstance(response, SingleDraftResponse)
        assert response.requirement.integrity == "fully_composed"
        assert response.draft_run is not None
        assert response.draft_run.integrity == "fully_composed"


@pytest.mark.asyncio
async def test_get_draft_controller_other_integrity_values_unchanged(
    mock_requirement, mock_evidence_run, mock_draft_run_partially_composed, mock_evidence_records
):
    """Other integrity values (e.g. partially_composed) remain unchanged in both locations."""

    with patch('app.modules.drafting.controller.PostgresRequirementRepository') as mock_req_repo_class, \
         patch('app.modules.drafting.controller.PostgresDraftingRepository') as mock_drafting_repo_class:

        mock_req_repo = AsyncMock()
        mock_req_repo.get_requirement.return_value = mock_requirement
        mock_req_repo.get_requirement_id.return_value = uuid.uuid4()
        mock_req_repo_class.return_value = mock_req_repo

        mock_drafting_repo = AsyncMock()
        mock_drafting_repo.get_latest_draft_run.return_value = mock_draft_run_partially_composed
        mock_drafting_repo.get_latest_evidence_run.return_value = mock_evidence_run
        mock_drafting_repo.list_evidence_for_run.return_value = mock_evidence_records
        mock_drafting_repo_class.return_value = mock_drafting_repo

        response = await get_draft_controller(
            doc_id="test-doc",
            requirement_key="REQ-001",
            workspace_id=None,
        )

        assert isinstance(response, SingleDraftResponse)
        assert response.requirement.integrity == "partially_composed"
        assert response.draft_run is not None
        assert response.draft_run.integrity == "partially_composed"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
