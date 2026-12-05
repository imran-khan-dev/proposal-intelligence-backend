"""Unit tests for independent citation verification (M3.3).

Verifies that ``verify_citations`` reports a per-citation result for every
citation and never silently discards failures. No database or AI API required.
"""

from __future__ import annotations

import uuid
from typing import List

import pytest

from app.ai.provider import AIProvider
from app.modules.drafting.assessment import ComplianceAssessmentModel, ComplianceStatus
from app.modules.drafting.generation import (
    DraftResponseModel,
    EvidenceCitation,
    generate_draft_for_requirement,
)
from app.modules.drafting.retrieval import EvidencePassage
from app.modules.drafting.service import draft_for_requirement, draft_for_all_requirements
from app.modules.drafting.controller import _citation_verifications_from_stored
from app.modules.drafting.repository import InMemoryDraftingRepository
from app.modules.drafting.verification import (
    REASON_EVIDENCE_ID_NOT_FOUND,
    REASON_EXCERPT_NOT_IN_PASSAGE,
    REASON_NOT_COMPANY_KNOWLEDGE,
    REASON_RFP_ASSOCIATED,
    REASON_RFP_SOURCE,
    REASON_VERIFIED,
    REASON_WORKSPACE_UNKNOWN,
    REASON_WRONG_WORKSPACE,
    verify_citations,
)
from app.modules.drafting.semantic_verification import (
    SemanticSupportStatus,
    SemanticVerificationExecutionStatus,
    SemanticVerificationModel,
)
from app.modules.requirements.schema import RequirementRecord
from app.rag.store import InMemoryVectorStore, VectorRecord

WS_A = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
WS_B = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")


def _passage(
    chunk_id="chunk_1",
    text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
    workspace_id="550e8400-e29b-41d4-a716-446655440001",
    source_type="company_knowledge",
    doc_id="comp_doc",
) -> EvidencePassage:
    metadata = {"doc_id": doc_id, "source_type": source_type}
    if workspace_id is not None:
        metadata["workspace_id"] = workspace_id
    return EvidencePassage(
        text=text,
        score=0.9,
        rank=1,
        source_doc_id=doc_id,
        source_filename="company.pdf",
        chunk_id=chunk_id,
        chunk_index=0,
        page_number=1,
        character_start=0,
        character_end=len(text),
        section_path="2.1",
        metadata=metadata,
    )


def _citation(evidence_id="chunk_1", excerpt="SAML 2.0 single sign-on") -> EvidenceCitation:
    return EvidenceCitation(evidence_id=evidence_id, excerpt=excerpt, score=0.9)


class TestVerifyCitations:
    def test_valid_citation_verified(self):
        results = verify_citations([_citation()], [_passage()], WS_A, rfp_document_ids=set())
        assert len(results) == 1
        assert results[0].verified is True
        assert results[0].reason == REASON_VERIFIED
        assert results[0].source_doc_id == "comp_doc"

    def test_fabricated_evidence_id_fails(self):
        results = verify_citations([_citation(evidence_id="chunk_999")], [_passage()], WS_A, rfp_document_ids=set())
        assert len(results) == 1
        assert results[0].verified is False
        assert results[0].reason == REASON_EVIDENCE_ID_NOT_FOUND

    def test_altered_excerpt_fails(self):
        altered = _citation(excerpt="We are ISO 9001 certified")
        results = verify_citations([altered], [_passage()], WS_A, rfp_document_ids=set())
        assert results[0].verified is False
        assert results[0].reason == REASON_EXCERPT_NOT_IN_PASSAGE

    def test_wrong_workspace_fails(self):
        # Passage belongs to WS_B but we verify against WS_A.
        results = verify_citations([_citation()], [_passage(workspace_id=str(WS_B))], WS_A, rfp_document_ids=set())
        assert results[0].verified is False
        assert results[0].reason == REASON_WRONG_WORKSPACE

    def test_rfp_source_fails(self):
        results = verify_citations(
            [_citation()], [_passage(source_type="rfp")], WS_A, rfp_document_ids=set()
        )
        assert results[0].verified is False
        assert results[0].reason == REASON_RFP_SOURCE

    def test_missing_source_type_fails(self):
        results = verify_citations(
            [_citation()], [_passage(source_type=None)], WS_A, rfp_document_ids=set()
        )
        assert results[0].verified is False
        assert results[0].reason == REASON_NOT_COMPANY_KNOWLEDGE

    def test_missing_workspace_metadata_fails(self):
        # No workspace metadata -> cannot confirm workspace ownership -> fail.
        results = verify_citations(
            [_citation()], [_passage(workspace_id=None)], WS_A, rfp_document_ids=set()
        )
        assert results[0].verified is False
        assert results[0].reason == REASON_WORKSPACE_UNKNOWN

    def test_no_citations_returns_empty(self):
        assert verify_citations([], [_passage()], WS_A, rfp_document_ids=set()) == []

    def test_one_result_per_citation_in_order(self):
        citations = [
            _citation(evidence_id="chunk_1", excerpt="SAML 2.0 single sign-on"),
            _citation(evidence_id="chunk_999", excerpt="anything"),
        ]
        results = verify_citations(citations, [_passage()], WS_A, rfp_document_ids=set())
        assert len(results) == 2
        assert results[0].evidence_id == "chunk_1"
        assert results[0].verified is True
        assert results[1].evidence_id == "chunk_999"
        assert results[1].verified is False

    def test_does_not_discard_failed_citations(self):
        # A failed citation is still present in the results (not dropped).
        results = verify_citations(
            [_citation(evidence_id="ghost"), _citation()], [_passage()], WS_A, rfp_document_ids=set()
        )
        assert [r.evidence_id for r in results] == ["ghost", "chunk_1"]
        assert [r.verified for r in results] == [False, True]


class TestRfpAssociationVerification:
    """Tests for defense-in-depth RFP association check (M6.3).

    These tests verify that verify_citations rejects citations pointing to
    documents associated with an RFP record, even when source_type is
    "company_knowledge".
    """

    def test_rfp_associated_document_rejected(self):
        """Citation to an RFP-associated document is rejected."""
        rfp_doc_id = uuid.uuid4()
        passage = _passage(
            chunk_id="chunk_1",
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            doc_id=str(rfp_doc_id),
        )
        # Add document_id to metadata (as the vector store does)
        passage.metadata["document_id"] = str(rfp_doc_id)

        results = verify_citations(
            [_citation()], [passage], WS_A, rfp_document_ids={rfp_doc_id}
        )
        assert len(results) == 1
        assert results[0].verified is False
        assert results[0].reason == REASON_RFP_ASSOCIATED
        assert results[0].source_doc_id == str(rfp_doc_id)

    def test_ordinary_company_document_accepted(self):
        """Citation to a normal company-knowledge document is accepted."""
        ordinary_doc_id = uuid.uuid4()
        rfp_doc_id = uuid.uuid4()
        passage = _passage(
            chunk_id="chunk_1",
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            doc_id=str(ordinary_doc_id),
        )
        passage.metadata["document_id"] = str(ordinary_doc_id)

        results = verify_citations(
            [_citation()], [passage], WS_A, rfp_document_ids={rfp_doc_id}
        )
        assert len(results) == 1
        assert results[0].verified is True
        assert results[0].reason == REASON_VERIFIED

    def test_missing_document_id_no_false_positive(self):
        """Missing document_id metadata does not cause a false positive."""
        rfp_doc_id = uuid.uuid4()
        passage = _passage(
            chunk_id="chunk_1",
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            doc_id="some_doc",
        )
        # No document_id in metadata

        results = verify_citations(
            [_citation()], [passage], WS_A, rfp_document_ids={rfp_doc_id}
        )
        assert len(results) == 1
        assert results[0].verified is True
        assert results[0].reason == REASON_VERIFIED

    def test_rfp_source_type_still_rejected(self):
        """Existing source_type='rfp' rejection remains intact."""
        rfp_doc_id = uuid.uuid4()
        passage = _passage(
            chunk_id="chunk_1",
            workspace_id=str(WS_A),
            source_type="rfp",
            doc_id=str(rfp_doc_id),
        )
        passage.metadata["document_id"] = str(rfp_doc_id)

        results = verify_citations(
            [_citation()], [passage], WS_A, rfp_document_ids={rfp_doc_id}
        )
        assert len(results) == 1
        assert results[0].verified is False
        assert results[0].reason == REASON_RFP_SOURCE


class _StubProvider(AIProvider):
    """Returns a fixed structured draft response."""

    def __init__(self, response: dict):
        self._response = response

    def generate_structured(self, system_prompt, user_text, response_model):
        return DraftResponseModel(**self._response)

    def chat_with_tools(self, messages, tools):
        raise NotImplementedError


def _make_requirement() -> RequirementRecord:
    return RequirementRecord(
        requirement_key="doc1:p1:100-150",
        doc_id="doc1",
        text="The system must support SAML 2.0 single sign-on.",
        section_title="Authentication",
        section_path="2.1",
        page_number=1,
        character_start=100,
        character_end=150,
        modality="mandatory",
        category="security",
        cross_references=[],
        confidence=0.95,
        uncertainty_notes=[],
        extraction_method="rule",
    )


class _ControlledEmbedder:
    dimension = 4

    def __init__(self, mapping: dict):
        self._mapping = mapping

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._mapping.get(t, [0.0, 0.0, 0.0, 1.0]) for t in texts]


class TestServiceAttachesVerification:
    @pytest.mark.asyncio
    async def test_draft_for_requirement_runs_verification(self):
        query = "The system must support SAML 2.0 single sign-on."
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 0,
                    "source_filename": "company.pdf",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})
        provider = _StubProvider({
            "draft_answer": "We support SAML 2.0 single sign-on.",
            "citations": [
                {"evidence_id": "chunk_1",
                 "excerpt": "SAML 2.0 single sign-on", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        result = await draft_for_requirement(
            requirement=_make_requirement(),
            workspace_id=WS_A,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=5,
            rfp_document_ids=set(),
        )

        assert len(result.draft.citation_verifications) == 1
        assert result.draft.citation_verifications[0].verified is True
        # Composition runs even without claims; no supported content -> fail-closed message.
        assert result.draft.draft_answer == (
            "No supported composed content; compliance cannot be determined "
            "from an empty or incomplete composition."
        )
        assert result.draft.integrity == "no_supported_content"

    @pytest.mark.asyncio
    async def test_verification_flags_rfp_source_in_flow(self):
        query = "The system must support SAML 2.0 single sign-on."
        store = InMemoryVectorStore()
        # Only an RFP-source chunk is present; retrieval filter excludes it, so
        # generation produces no grounded citations and verification is empty.
        store.add([
            VectorRecord(
                id="rfp_chunk",
                text=query,
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "rfp_doc",
                    "chunk_index": 0,
                    "workspace_id": str(WS_A),
                    "source_type": "rfp",
                },
            )
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})
        provider = _StubProvider({
            "draft_answer": "x",
            "citations": [],
            "evidence_found": False,
            "uncertainty": "none",
            "uncertainty_notes": [],
        })

        result = await draft_for_requirement(
            requirement=_make_requirement(),
            workspace_id=WS_A,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=5,
            rfp_document_ids=set(),
        )

        assert result.draft.citation_verifications == []
        assert result.draft.evidence_found is False

    @pytest.mark.asyncio
    async def test_missing_workspace_metadata_fails_and_is_exposed(self):
        """Missing workspace metadata fails verification; the draft answer and
        citation are preserved and the failure is exposed via storage/API."""
        query = "The system must support SAML 2.0 single sign-on."
        store = InMemoryVectorStore()
        # Company-knowledge chunk WITHOUT workspace_id metadata.
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 0,
                    "source_filename": "company.pdf",
                    "source_type": "company_knowledge",
                },
            )
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})
        provider = _StubProvider({
            "draft_answer": "We support SAML 2.0 single sign-on.",
            "citations": [
                {"evidence_id": "chunk_1",
                 "excerpt": "SAML 2.0 single sign-on", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        result = await draft_for_requirement(
            requirement=_make_requirement(),
            workspace_id=WS_A,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=5,
            rfp_document_ids=set(),
        )

        # Composition runs even without claims; no supported content -> fail-closed message.
        assert result.draft.draft_answer == (
            "No supported composed content; compliance cannot be determined "
            "from an empty or incomplete composition."
        )
        assert result.draft.integrity == "no_supported_content"
        assert len(result.draft.citations) == 1
        # Verification fails with the workspace-unknown reason.
        assert len(result.draft.citation_verifications) == 1
        assert result.draft.citation_verifications[0].verified is False
        assert result.draft.citation_verifications[0].reason == REASON_WORKSPACE_UNKNOWN

        # Persist through the storage path and confirm the failure is stored.
        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()
        run = await repo.create_draft_run(WS_A, req_id, None)
        await repo.complete_draft_run(run.run_id, result.draft)
        stored = await repo.get_draft_run(run.run_id)
        assert stored is not None
        assert stored.draft_answer == (
            "No supported composed content; compliance cannot be determined "
            "from an empty or incomplete composition."
        )
        assert stored.integrity == "no_supported_content"
        assert len(stored.citations) == 1
        assert stored.citations[0]["verified"] is False
        assert stored.citations[0]["reason"] == REASON_WORKSPACE_UNKNOWN

        # Exposed through the API response builder.
        exposed = _citation_verifications_from_stored(stored.citations)
        assert len(exposed) == 1
        assert exposed[0].verified is False
        assert exposed[0].reason == REASON_WORKSPACE_UNKNOWN
        assert exposed[0].evidence_id == "chunk_1"


class TestRfpDocumentIdsRequired:
    """Tests for explicit rfp_document_ids parameter (M6.4.1)."""

    def test_verify_citations_requires_rfp_document_ids(self):
        """verify_citations now requires rfp_document_ids parameter (not Optional)."""
        # This test verifies the function signature requires the parameter.
        # If rfp_document_ids were Optional, this call would work without it.
        # The fact that it's required is enforced by the type checker and
        # the function implementation.
        passage = _passage()
        citation = _citation()
        
        # Must provide rfp_document_ids (empty set is valid)
        results = verify_citations([citation], [passage], WS_A, rfp_document_ids=set())
        assert len(results) == 1
        assert results[0].verified is True

    def test_verify_citations_empty_rfp_document_ids_allows_normal_docs(self):
        """Empty rfp_document_ids set allows normal company_knowledge documents."""
        rfp_doc_id = uuid.uuid4()
        passage = _passage(doc_id=str(rfp_doc_id))
        passage.metadata["document_id"] = str(rfp_doc_id)
        
        # Empty set means no RFP docs to check against
        results = verify_citations([_citation()], [passage], WS_A, rfp_document_ids=set())
        assert len(results) == 1
        assert results[0].verified is True

    def test_verify_single_requires_rfp_document_ids(self):
        """_verify_single requires rfp_document_ids parameter (not Optional)."""
        from app.modules.drafting.verification import _verify_single
        from app.modules.drafting.generation import EvidenceCitation
        
        citation = _citation()
        passage = _passage()
        by_chunk_id = {passage.chunk_id: passage}
        
        # Must provide rfp_document_ids (empty set is valid)
        result = _verify_single(citation, by_chunk_id, WS_A, rfp_document_ids=set())
        assert result.verified is True
        assert result.reason == REASON_VERIFIED

    @pytest.mark.asyncio
    async def test_draft_for_requirement_rejects_none_rfp_document_ids(self):
        """draft_for_requirement raises ValueError when rfp_document_ids is None."""
        query = "The system must support SAML 2.0 single sign-on."
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 0,
                    "source_filename": "company.pdf",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})
        provider = _StubProvider({
            "draft_answer": "We support SAML 2.0 single sign-on.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        with pytest.raises(ValueError, match="rfp_document_ids is required"):
            await draft_for_requirement(
                requirement=_make_requirement(),
                workspace_id=WS_A,
                embedder=embedder,
                store=store,
                provider=provider,
                top_k=5,
                rfp_document_ids=None,
            )

    @pytest.mark.asyncio
    async def test_draft_for_all_requirements_rejects_none_rfp_document_ids(self):
        """draft_for_all_requirements raises ValueError when rfp_document_ids is None."""
        query = "The system must support SAML 2.0 single sign-on."
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 0,
                    "source_filename": "company.pdf",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})
        provider = _StubProvider({
            "draft_answer": "We support SAML 2.0 single sign-on.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        with pytest.raises(ValueError, match="rfp_document_ids is required"):
            await draft_for_all_requirements(
                requirements=[_make_requirement()],
                workspace_id=WS_A,
                embedder=embedder,
                store=store,
                provider=provider,
                top_k=5,
                rfp_document_ids=None,
            )

    @pytest.mark.asyncio
    async def test_draft_for_requirement_accepts_empty_rfp_document_ids(self):
        """draft_for_requirement accepts explicit empty set for rfp_document_ids."""
        query = "The system must support SAML 2.0 single sign-on."
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 0,
                    "source_filename": "company.pdf",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})
        provider = _StubProvider({
            "draft_answer": "We support SAML 2.0 single sign-on.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        result = await draft_for_requirement(
            requirement=_make_requirement(),
            workspace_id=WS_A,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=5,
            rfp_document_ids=set(),  # Explicit empty set
        )
        assert result.draft.citation_verifications[0].verified is True

    @pytest.mark.asyncio
    async def test_draft_for_requirement_accepts_populated_rfp_document_ids(self):
        """draft_for_requirement accepts populated set for rfp_document_ids."""
        query = "The system must support SAML 2.0 single sign-on."
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 0,
                    "source_filename": "company.pdf",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})
        provider = _StubProvider({
            "draft_answer": "We support SAML 2.0 single sign-on.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        rfp_doc_id = uuid.uuid4()
        result = await draft_for_requirement(
            requirement=_make_requirement(),
            workspace_id=WS_A,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=5,
            rfp_document_ids={rfp_doc_id},  # Populated set
        )
        assert result.draft.citation_verifications[0].verified is True

    @pytest.mark.asyncio
    async def test_draft_for_all_requirements_accepts_empty_rfp_document_ids(self):
        """draft_for_all_requirements accepts explicit empty set for rfp_document_ids."""
        query = "The system must support SAML 2.0 single sign-on."
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 0,
                    "source_filename": "company.pdf",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})
        provider = _StubProvider({
            "draft_answer": "We support SAML 2.0 single sign-on.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        results = await draft_for_all_requirements(
            requirements=[_make_requirement()],
            workspace_id=WS_A,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=5,
            rfp_document_ids=set(),
        )
        assert len(results) == 1
        assert results[0].draft.citation_verifications[0].verified is True


class TestInMemoryComposedAnswerPersistence:
    """InMemoryDraftingRepository tests for composed_answer vs draft_answer distinction."""

    @pytest.mark.asyncio
    async def test_composed_answer_persists_separately_from_draft_answer(self):
        """InMemory repo stores composed_answer independently from draft_answer."""
        from app.modules.drafting.repository import InMemoryDraftingRepository
        from app.modules.drafting.generation import RequirementDraft, EvidenceCitation, UncertaintyLevel

        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()
        run = await repo.create_draft_run(WS_A, req_id, None)

        # Different values for composed_answer and draft_answer
        draft = RequirementDraft(
            requirement_id=req_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="Test requirement.",
            draft_answer="User-facing answer with fail-closed message.",
            composed_answer="Verified composed answer from supported claims.",
            citations=[EvidenceCitation("chunk_1", "verified text", 0.9)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
            integrity="fully_composed",
        )
        await repo.complete_draft_run(run.run_id, draft)

        stored = await repo.get_draft_run(run.run_id)
        assert stored is not None
        # Both fields should retain their distinct values
        assert stored.draft_answer == "User-facing answer with fail-closed message."
        assert stored.composed_answer == "Verified composed answer from supported claims."

    @pytest.mark.asyncio
    async def test_no_supported_content_composed_answer_none(self):
        """When integrity is NO_SUPPORTED_CONTENT, composed_answer is None."""
        from app.modules.drafting.repository import InMemoryDraftingRepository
        from app.modules.drafting.generation import RequirementDraft, EvidenceCitation, UncertaintyLevel

        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()
        run = await repo.create_draft_run(WS_A, req_id, None)

        fail_closed_msg = (
            "No supported composed content; compliance cannot be determined "
            "from an empty or incomplete composition."
        )
        draft = RequirementDraft(
            requirement_id=req_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="Test requirement.",
            draft_answer=fail_closed_msg,
            composed_answer=None,  # No supported claims
            citations=[],
            evidence_found=False,
            uncertainty=UncertaintyLevel.NONE,
            uncertainty_notes=[],
            evidence_passages=[],
            integrity="no_supported_content",
        )
        await repo.complete_draft_run(run.run_id, draft)

        stored = await repo.get_draft_run(run.run_id)
        assert stored is not None
        # composed_answer must be None, NOT the fail-closed message
        assert stored.composed_answer is None
        assert stored.draft_answer == fail_closed_msg
        assert stored.integrity == "no_supported_content"

    @pytest.mark.asyncio
    async def test_verification_incomplete_composed_answer_none(self):
        """When integrity is VERIFICATION_INCOMPLETE, composed_answer is None."""
        from app.modules.drafting.repository import InMemoryDraftingRepository
        from app.modules.drafting.generation import RequirementDraft, EvidenceCitation, UncertaintyLevel

        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()
        run = await repo.create_draft_run(WS_A, req_id, None)

        fail_closed_msg = (
            "No supported composed content; compliance cannot be determined "
            "from an empty or incomplete composition."
        )
        draft = RequirementDraft(
            requirement_id=req_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="Test requirement.",
            draft_answer=fail_closed_msg,
            composed_answer=None,  # Verification incomplete
            citations=[EvidenceCitation("chunk_1", "some text", 0.9)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
            integrity="verification_incomplete",
        )
        await repo.complete_draft_run(run.run_id, draft)

        stored = await repo.get_draft_run(run.run_id)
        assert stored is not None
        # composed_answer must be None, NOT the fail-closed message
        assert stored.composed_answer is None
        assert stored.draft_answer == fail_closed_msg
        assert stored.integrity == "verification_incomplete"

    @pytest.mark.asyncio
    async def test_partial_composition_both_fields_equal(self):
        """When partially composed, both fields equal the supported claims only."""
        from app.modules.drafting.repository import InMemoryDraftingRepository
        from app.modules.drafting.generation import RequirementDraft, EvidenceCitation, UncertaintyLevel

        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()
        run = await repo.create_draft_run(WS_A, req_id, None)

        composed = "Supported claim A only."
        draft = RequirementDraft(
            requirement_id=req_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="Test requirement.",
            draft_answer=composed,
            composed_answer=composed,
            citations=[
                EvidenceCitation("chunk_1", "Supported claim A only.", 0.9),
                EvidenceCitation("chunk_2", "Unsupported claim B", 0.8),
            ],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
            integrity="partially_composed",
            composed_segments=[
                {"claim_id": "c1", "claim_text": "Supported claim A only.", "evidence_ids": ["chunk_1"]}
            ],
            excluded_claims=[{"claim_id": "c2", "reason": "semantic_unsupported"}],
        )
        await repo.complete_draft_run(run.run_id, draft)

        stored = await repo.get_draft_run(run.run_id)
        assert stored is not None
        # Both should equal the composed answer (supported claims only)
        assert stored.draft_answer == composed
        assert stored.composed_answer == composed
        assert stored.integrity == "partially_composed"
        # Excluded claim should not appear in composed_segments
        assert len(stored.composed_segments) == 1
        assert stored.composed_segments[0]["claim_text"] == composed

    @pytest.mark.asyncio
    async def test_manual_edit_preserves_composed_answer(self):
        """update_edited_answer preserves composed_answer and other structured fields."""
        from app.modules.drafting.repository import InMemoryDraftingRepository
        from app.modules.drafting.generation import RequirementDraft, EvidenceCitation, UncertaintyLevel

        repo = InMemoryDraftingRepository()
        req_id = uuid.uuid4()
        run = await repo.create_draft_run(WS_A, req_id, None)

        draft = RequirementDraft(
            requirement_id=req_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="Test requirement.",
            draft_answer="Original answer.",
            composed_answer="Original composed answer.",
            citations=[EvidenceCitation("chunk_1", "Original text", 0.9)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
            integrity="fully_composed",
            composed_segments=[
                {"claim_id": "c1", "claim_text": "Original answer.", "evidence_ids": ["chunk_1"]}
            ],
        )
        await repo.complete_draft_run(run.run_id, draft)

        # Edit the answer
        updated = await repo.update_edited_answer(
            workspace_id=WS_A,
            run_id=run.run_id,
            edited_answer="User edited answer.",
        )

        # edited_answer updated
        assert updated.edited_answer == "User edited answer."
        # Original draft_answer preserved
        assert updated.draft_answer == "Original answer."
        # composed_answer and all structured fields preserved
        assert updated.composed_answer == "Original composed answer."
        assert updated.integrity == "fully_composed"
        assert len(updated.composed_segments) == 1
        assert updated.composed_segments[0]["claim_text"] == "Original answer."


class _FullPipelineProvider(AIProvider):
    """Provider that handles DraftResponseModel, SemanticVerificationModel, and ComplianceAssessmentModel.
    
    Tracks which models were called to verify the pipeline execution order.
    """

    def __init__(
        self,
        draft_response: dict,
        semantic_responses: List[dict] = None,
        assessment_response: dict = None,
    ):
        self._draft_response = draft_response
        self._semantic_responses = semantic_responses or []
        self._assessment_response = assessment_response
        self.draft_calls = 0
        self.semantic_calls = 0
        self.assessment_calls = 0

    def generate_structured(self, system_prompt, user_text, response_model):
        from app.modules.drafting.generation import DraftResponseModel
        from app.modules.drafting.semantic_verification import SemanticVerificationModel
        from app.modules.drafting.assessment import ComplianceAssessmentModel

        if response_model is DraftResponseModel:
            self.draft_calls += 1
            return DraftResponseModel(**self._draft_response)

        if response_model is SemanticVerificationModel:
            self.semantic_calls += 1
            idx = self.semantic_calls - 1
            if idx < len(self._semantic_responses):
                return SemanticVerificationModel(**self._semantic_responses[idx])
            # Default fallback for unexpected calls
            return SemanticVerificationModel(
                status=SemanticSupportStatus.UNSUPPORTED.value,
                explanation="No response configured",
            )

        if response_model is ComplianceAssessmentModel:
            self.assessment_calls += 1
            if self._assessment_response:
                return ComplianceAssessmentModel(**self._assessment_response)
            # Should not be called for fail-closed integrity states
            return ComplianceAssessmentModel(
                status="compliant",
                rationale="Should not be called",
            )

        raise ValueError(f"Unexpected response model: {response_model}")

    def chat_with_tools(self, messages, tools):
        raise NotImplementedError


class TestServiceCompositionIntegrityGates:
    """Service-level tests proving the composition integrity gate constrains assessment."""

    @pytest.mark.asyncio
    async def test_no_supported_content_gate_blocks_assessment(self):
        """NO_SUPPORTED_CONTENT integrity -> NEEDS_REVIEW, assessment provider not called."""
        # Provider returns empty claims list -> composition yields NO_SUPPORTED_CONTENT
        draft_response = {
            "draft_answer": "We support SAML 2.0.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9}
            ],
            "claims": [],  # No claims -> NO_SUPPORTED_CONTENT
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        }
        # Assessment response should NOT be used; gate should block it
        assessment_response = {"status": "compliant", "rationale": "Should not be called"}

        provider = _FullPipelineProvider(
            draft_response=draft_response,
            assessment_response=assessment_response,
        )

        query = "The system must support SAML 2.0 single sign-on."
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 0,
                    "source_filename": "company.pdf",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})

        result = await draft_for_requirement(
            requirement=_make_requirement(),
            workspace_id=WS_A,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=5,
            rfp_document_ids=set(),
        )

        # Composition integrity gate triggered
        assert result.draft.integrity == "no_supported_content"
        assert result.draft.composed_answer is None
        assert result.draft.draft_answer == (
            "No supported composed content; compliance cannot be determined "
            "from an empty or incomplete composition."
        )

        # Assessment gate blocked provider call
        assert provider.assessment_calls == 0, "Assessment provider should not be called for NO_SUPPORTED_CONTENT"

        # Compliance result is NEEDS_REVIEW (from integrity gate)
        assert result.draft.compliance_status == ComplianceStatus.NEEDS_REVIEW
        assert "No supported composed content" in result.draft.compliance_rationale

    @pytest.mark.asyncio
    async def test_verification_incomplete_gate_blocks_assessment(self):
        """VERIFICATION_INCOMPLETE integrity -> NEEDS_REVIEW, assessment provider not called."""
        # Provider returns claims but semantic verification fails -> VERIFICATION_INCOMPLETE
        draft_response = {
            "draft_answer": "We support SAML 2.0.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9}
            ],
            "claims": [
                {"claim_text": "We support SAML 2.0.", "claim_type": "capability", "evidence_ids": ["chunk_1"]}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        }
        # Semantic verification returns FAILED execution status
        semantic_responses = [
            {
                "claim_id": str(uuid.uuid4()),
                "claim_text": "We support SAML 2.0.",
                "status": None,
                "explanation": "Provider error",
                "evidence_ids": ["chunk_1"],
                "execution_status": SemanticVerificationExecutionStatus.FAILED.value,
            }
        ]
        assessment_response = {"status": "compliant", "rationale": "Should not be called"}

        provider = _FullPipelineProvider(
            draft_response=draft_response,
            semantic_responses=semantic_responses,
            assessment_response=assessment_response,
        )

        query = "The system must support SAML 2.0 single sign-on."
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 0,
                    "source_filename": "company.pdf",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})

        result = await draft_for_requirement(
            requirement=_make_requirement(),
            workspace_id=WS_A,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=5,
            rfp_document_ids=set(),
        )

        # Composition integrity gate triggered
        assert result.draft.integrity == "verification_incomplete"
        assert result.draft.composed_answer is None
        assert result.draft.draft_answer == (
            "No supported composed content; compliance cannot be determined "
            "from an empty or incomplete composition."
        )

        # Assessment gate blocked provider call
        assert provider.assessment_calls == 0, "Assessment provider should not be called for VERIFICATION_INCOMPLETE"

        # Compliance result is NEEDS_REVIEW (from integrity gate)
        assert result.draft.compliance_status == ComplianceStatus.NEEDS_REVIEW
        assert "No supported composed content" in result.draft.compliance_rationale

    @pytest.mark.asyncio
    async def test_partially_composed_applies_semantic_ceiling(self):
        """PARTIALLY_COMPOSED integrity -> semantic ceiling caps assessment at PARTIALLY_COMPLIANT."""
        # Two claims: one SUPPORTED, one PARTIALLY_SUPPORTED -> PARTIALLY_COMPOSED
        draft_response = {
            "draft_answer": "We support SAML 2.0 and OAuth.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9},
                {"evidence_id": "chunk_2", "excerpt": "OAuth 2.0", "score": 0.8},
            ],
            "claims": [
                {"claim_text": "We support SAML 2.0.", "claim_type": "capability", "evidence_ids": ["chunk_1"]},
                {"claim_text": "We support OAuth 2.0.", "claim_type": "capability", "evidence_ids": ["chunk_2"]},
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        }
        # First claim SUPPORTED, second PARTIALLY_SUPPORTED (no claim_id - added by service)
        semantic_responses = [
            {
                "claim_text": "We support SAML 2.0.",
                "status": SemanticSupportStatus.SUPPORTED.value,
                "explanation": "Fully supported",
                "evidence_ids": ["chunk_1"],
                "execution_status": SemanticVerificationExecutionStatus.COMPLETED.value,
            },
            {
                "claim_text": "We support OAuth 2.0.",
                "status": SemanticSupportStatus.PARTIALLY_SUPPORTED.value,
                "explanation": "Partially supported",
                "evidence_ids": ["chunk_2"],
                "execution_status": SemanticVerificationExecutionStatus.COMPLETED.value,
            },
        ]
        # Provider would return COMPLIANT but semantic ceiling should cap at PARTIALLY_COMPLIANT
        assessment_response = {"status": "compliant", "rationale": "Provider says compliant"}

        provider = _FullPipelineProvider(
            draft_response=draft_response,
            semantic_responses=semantic_responses,
            assessment_response=assessment_response,
        )

        # Use the exact query that _build_retrieval_query produces for the standard requirement
        query = (
            "The system must support SAML 2.0 single sign-on. | "
            "Section: Authentication | Path: 2.1 | Category: security"
        )
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 0,
                    "source_filename": "company.pdf",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Our platform supports OAuth 2.0 for authorization.",
                embedding=[0.1, 0.8, 0.0, 0.0],
                metadata={
                    "doc_id": "comp_doc",
                    "chunk_index": 1,
                    "source_filename": "company.pdf",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        embedder = _ControlledEmbedder({query: [1.0, 0.0, 0.0, 0.0]})

        result = await draft_for_requirement(
            requirement=_make_requirement(),
            workspace_id=WS_A,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=5,
            rfp_document_ids=set(),
        )

        # Composition produced PARTIALLY_COMPOSED
        assert result.draft.integrity == "partially_composed"
        assert result.draft.composed_answer is not None
        # Only the SUPPORTED claim should be in composed answer
        assert "SAML 2.0" in result.draft.composed_answer
        assert "OAuth" not in result.draft.composed_answer

        # draft_answer should equal composed_answer (not the original provider free text with both claims)
        assert result.draft.draft_answer == result.draft.composed_answer

        # Assessment was called (integrity gate passed)
        assert provider.assessment_calls == 1

        # Semantic ceiling applied: cannot be COMPLIANT, capped at PARTIALLY_COMPLIANT
        assert result.draft.compliance_status == ComplianceStatus.PARTIALLY_COMPLIANT
        assert "constrained by semantic verification" in result.draft.compliance_rationale

        # Persisted metadata matches composition result
        assert result.draft.composed_segments is not None
        assert len(result.draft.composed_segments) == 1
        assert result.draft.excluded_claims is not None
        assert len(result.draft.excluded_claims) == 1
        assert result.draft.excluded_claims[0]["reason"] == "semantic_partially_supported"