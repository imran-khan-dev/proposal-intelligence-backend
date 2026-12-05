"""Unit tests for requirement-level compliance assessment (M3.4).

No database or real AI API required: a stub provider returns structured
assessments. Verifies that only verified citations can support a status, that
no-evidence/conflicting/failed-citation cases are conservative (needs_review),
and that the original draft is preserved.
"""

from __future__ import annotations

import uuid
from typing import List

import pytest

from app.ai.provider import AIProvider
from app.modules.drafting.assessment import (
    ComplianceAssessmentModel,
    ComplianceStatus,
    assess_requirement_compliance,
)
from app.modules.drafting.generation import (
    DraftResponseModel,
    EvidenceCitation,
    RequirementDraft,
    UncertaintyLevel,
)
from app.modules.drafting.repository import InMemoryDraftingRepository
from app.modules.drafting.retrieval import EvidencePassage
from app.modules.drafting.service import draft_for_requirement
from app.modules.drafting.verification import (
    REASON_EVIDENCE_ID_NOT_FOUND,
    REASON_VERIFIED,
    REASON_WRONG_WORKSPACE,
    CitationVerificationResult,
)
from app.modules.drafting.semantic_verification import (
    ClaimSemanticVerificationResult,
    SemanticSupportStatus,
    SemanticVerificationExecutionStatus,
    SemanticVerificationModel,
)
from app.modules.requirements.schema import RequirementRecord
from app.rag.store import InMemoryVectorStore, VectorRecord

WS_A = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")


def _passage(chunk_id="chunk_1", text="Our platform supports SAML 2.0 single sign-on."):
    return EvidencePassage(
        text=text,
        score=0.9,
        rank=1,
        source_doc_id="comp_doc",
        source_filename="company.pdf",
        chunk_id=chunk_id,
        chunk_index=0,
        page_number=1,
        character_start=0,
        character_end=len(text),
        section_path="2.1",
        metadata={"doc_id": "comp_doc", "source_type": "company_knowledge",
                  "workspace_id": str(WS_A)},
    )


def _verified(evidence_id="chunk_1"):
    return CitationVerificationResult(
        evidence_id=evidence_id, excerpt="SAML 2.0 single sign-on",
        verified=True, reason=REASON_VERIFIED, source_doc_id="comp_doc",
        workspace_id=str(WS_A),
    )


def _failed(evidence_id="chunk_1", reason=REASON_EVIDENCE_ID_NOT_FOUND):
    return CitationVerificationResult(
        evidence_id=evidence_id, excerpt="x", verified=False, reason=reason,
    )


def _draft(
    uncertainty=UncertaintyLevel.SUPPORTED,
    citations=None,
    verifications=None,
    answer="We support SAML 2.0 single sign-on.",
    semantic_results=None,
):
    citations = citations if citations is not None else [
        EvidenceCitation("chunk_1", "SAML 2.0 single sign-on", 0.9)
    ]
    verifications = verifications if verifications is not None else [_verified()]
    return RequirementDraft(
        requirement_id=uuid.uuid4(),
        requirement_key="doc1:p1:1-10",
        requirement_text="The system must support SAML 2.0 single sign-on.",
        draft_answer=answer,
        citations=citations,
        evidence_found=True,
        uncertainty=uncertainty,
        uncertainty_notes=[],
        evidence_passages=[_passage()],
        citation_verifications=verifications,
        claim_semantic_verifications=semantic_results or [],
    )


def _semantic_result(
    status: SemanticSupportStatus,
    execution_status: SemanticVerificationExecutionStatus = SemanticVerificationExecutionStatus.COMPLETED,
    evidence_ids=None,
):
    """Create a semantic verification result for testing."""
    return ClaimSemanticVerificationResult(
        claim_text="Test claim",
        claim_type="capability",
        evidence_ids=evidence_ids or ["chunk_1"],
        execution_status=execution_status,
        claim_id=uuid.uuid4(),
        status=status if execution_status == SemanticVerificationExecutionStatus.COMPLETED else None,
        explanation="Test explanation",
        error=None if execution_status == SemanticVerificationExecutionStatus.COMPLETED else "Test error",
    )


class TestSemanticVerificationIntegration:
    """Tests for semantic verification integration with compliance assessment."""

    def test_all_claims_supported_no_downgrade(self):
        """All claims supported -> assessment not downgraded."""
        provider = _AssessmentProvider("compliant", "all claims supported")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.SUPPORTED),
                _semantic_result(SemanticSupportStatus.SUPPORTED),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.COMPLIANT

    def test_supported_and_partially_supported_caps_at_partially(self):
        """Supported + partially_supported -> max PARTIALLY_COMPLIANT."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.SUPPORTED),
                _semantic_result(SemanticSupportStatus.PARTIALLY_SUPPORTED),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.PARTIALLY_COMPLIANT

    def test_supported_and_unsupported_caps_at_partially(self):
        """Supported + unsupported -> max PARTIALLY_COMPLIANT."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.SUPPORTED),
                _semantic_result(SemanticSupportStatus.UNSUPPORTED),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.PARTIALLY_COMPLIANT

    def test_all_unsupported_caps_at_non_compliant(self):
        """All claims unsupported -> max NON_COMPLIANT."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.UNSUPPORTED),
                _semantic_result(SemanticSupportStatus.UNSUPPORTED),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NON_COMPLIANT

    def test_supported_and_contradicted_caps_at_partially(self):
        """Supported + contradicted -> max PARTIALLY_COMPLIANT."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.SUPPORTED),
                _semantic_result(SemanticSupportStatus.CONTRADICTED),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.PARTIALLY_COMPLIANT

    def test_all_contradicted_caps_at_non_compliant(self):
        """All claims contradicted -> max NON_COMPLIANT."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.CONTRADICTED),
                _semantic_result(SemanticSupportStatus.CONTRADICTED),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NON_COMPLIANT

    def test_supported_and_uncertain_caps_at_partially(self):
        """Supported + uncertain -> max PARTIALLY_COMPLIANT."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.SUPPORTED),
                _semantic_result(SemanticSupportStatus.UNCERTAIN),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.PARTIALLY_COMPLIANT

    def test_all_uncertain_caps_at_needs_review(self):
        """All claims uncertain -> max NEEDS_REVIEW (not PARTIALLY_COMPLIANT)."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.UNCERTAIN),
                _semantic_result(SemanticSupportStatus.UNCERTAIN),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_all_uncertain_with_original_non_compliant_remains_non_compliant(self):
        """All uncertain with original NON_COMPLIANT -> remains NON_COMPLIANT (no upgrade)."""
        provider = _AssessmentProvider("non_compliant", "provider says non-compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.UNCERTAIN),
                _semantic_result(SemanticSupportStatus.UNCERTAIN),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NON_COMPLIANT

    def test_all_uncertain_with_original_needs_review_remains_needs_review(self):
        """All uncertain with original NEEDS_REVIEW -> remains NEEDS_REVIEW."""
        provider = _AssessmentProvider("needs_review", "provider says needs review")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.UNCERTAIN),
                _semantic_result(SemanticSupportStatus.UNCERTAIN),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_all_uncertain_plus_failed_execution_caps_at_partially(self):
        """All uncertain with some failed execution -> max PARTIALLY_COMPLIANT (conservative)."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.UNCERTAIN),
                _semantic_result(
                    SemanticSupportStatus.UNCERTAIN,
                    execution_status=SemanticVerificationExecutionStatus.FAILED,
                ),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        # Failed execution caps at PARTIALLY_COMPLIANT (Rule F takes precedence)
        assert result.status == ComplianceStatus.PARTIALLY_COMPLIANT

    def test_one_failed_semantic_verification_caps_at_partially(self):
        """One failed semantic verification among supported -> max PARTIALLY_COMPLIANT."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.SUPPORTED),
                _semantic_result(
                    SemanticSupportStatus.SUPPORTED,
                    execution_status=SemanticVerificationExecutionStatus.FAILED,
                ),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.PARTIALLY_COMPLIANT

    def test_all_failed_semantic_verification_caps_at_partially(self):
        """All semantic verifications failed -> max PARTIALLY_COMPLIANT."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(
                    SemanticSupportStatus.SUPPORTED,
                    execution_status=SemanticVerificationExecutionStatus.FAILED,
                ),
                _semantic_result(
                    SemanticSupportStatus.SUPPORTED,
                    execution_status=SemanticVerificationExecutionStatus.FAILED,
                ),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.PARTIALLY_COMPLIANT

    def test_no_semantic_results_legacy_assessment_unchanged(self):
        """No semantic results -> existing assessment behavior preserved."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(semantic_results=[])
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.COMPLIANT

    def test_citation_verification_failure_not_overridden_by_semantic_support(self):
        """Failed citation verification cannot be overridden by semantic support."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            verifications=[_failed("chunk_1")],  # Citation failed verification
            semantic_results=[_semantic_result(SemanticSupportStatus.SUPPORTED)],
        )
        # No verified citations -> needs_review regardless of semantic results
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_citation_verification_failure_still_takes_precedence_over_semantic(self):
        """Citation verification failure -> NEEDS_REVIEW regardless of semantic support."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            verifications=[_failed("chunk_1")],  # Citation failed verification
            semantic_results=[_semantic_result(SemanticSupportStatus.SUPPORTED)],
        )
        # No verified citations -> needs_review regardless of semantic results
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_semantic_cannot_upgrade_existing_unsupported_assessment(self):
        """Semantic verification cannot upgrade an already unsupported assessment."""
        provider = _AssessmentProvider("non_compliant", "provider says non_compliant")
        draft = _draft(
            uncertainty=UncertaintyLevel.SUPPORTED,  # Required for non_compliant
            semantic_results=[_semantic_result(SemanticSupportStatus.SUPPORTED)],
        )
        result = assess_requirement_compliance(draft, provider)
        # Provider says non_compliant, semantic says supported -> should stay non_compliant
        # (ceiling is None for all supported, so no constraint)
        assert result.status == ComplianceStatus.NON_COMPLIANT

    def test_semantic_cannot_upgrade_needs_review(self):
        """Semantic verification cannot upgrade a needs_review assessment."""
        provider = _AssessmentProvider("needs_review", "insufficient evidence")
        draft = _draft(
            semantic_results=[_semantic_result(SemanticSupportStatus.SUPPORTED)],
        )
        result = assess_requirement_compliance(draft, provider)
        # Provider says needs_review, semantic says supported -> stays needs_review
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_claims_with_no_grounded_evidence_unsupported(self):
        """Claims with no grounded evidence yield unsupported semantic status."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.UNSUPPORTED, evidence_ids=["chunk_999"]),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NON_COMPLIANT

    def test_multiple_claims_independent_semantic_results(self):
        """Multiple claims with independent semantic results."""
        provider = _AssessmentProvider("compliant", "provider says compliant")
        draft = _draft(
            semantic_results=[
                _semantic_result(SemanticSupportStatus.SUPPORTED, evidence_ids=["chunk_1"]),
                _semantic_result(SemanticSupportStatus.PARTIALLY_SUPPORTED, evidence_ids=["chunk_2"]),
                _semantic_result(SemanticSupportStatus.SUPPORTED, evidence_ids=["chunk_3"]),
            ]
        )
        result = assess_requirement_compliance(draft, provider)
        # Supported + partially_supported -> PARTIALLY_COMPLIANT
        assert result.status == ComplianceStatus.PARTIALLY_COMPLIANT


class _AssessmentProvider(AIProvider):
    def __init__(self, status, rationale="rationale"):
        self._status = status
        self._rationale = rationale
        self.calls = 0

    def generate_structured(self, system_prompt, user_text, response_model):
        self.calls += 1
        return ComplianceAssessmentModel(status=self._status, rationale=self._rationale)

    def chat_with_tools(self, messages, tools):
        raise NotImplementedError


class _RaisingProvider(AIProvider):
    def generate_structured(self, system_prompt, user_text, response_model):
        raise RuntimeError("provider boom")

    def chat_with_tools(self, messages, tools):
        raise NotImplementedError


class _RecordingProvider(AIProvider):
    """Captures the prompt and returns a fixed assessment."""

    def __init__(self, status, rationale):
        self._status = status
        self._rationale = rationale
        self.user_text = None
        self.system_prompt = None

    def generate_structured(self, system_prompt, user_text, response_model):
        self.system_prompt = system_prompt
        self.user_text = user_text
        return ComplianceAssessmentModel(status=self._status, rationale=self._rationale)

    def chat_with_tools(self, messages, tools):
        raise NotImplementedError


class TestAssessmentStatuses:
    def test_adequately_supported_is_compliant(self):
        provider = _AssessmentProvider("compliant")
        result = assess_requirement_compliance(_draft(), provider)
        assert result.status == ComplianceStatus.COMPLIANT
        assert result.supporting_citation_count == 1
        assert provider.calls == 1

    def test_partial_is_partially_compliant(self):
        provider = _AssessmentProvider("partially_compliant")
        result = assess_requirement_compliance(_draft(), provider)
        assert result.status == ComplianceStatus.PARTIALLY_COMPLIANT

    def test_explicit_unsupported_with_evidence_is_non_compliant(self):
        provider = _AssessmentProvider("non_compliant")
        result = assess_requirement_compliance(_draft(), provider)
        assert result.status == ComplianceStatus.NON_COMPLIANT

    def test_no_verified_evidence_is_needs_review(self):
        provider = _AssessmentProvider("compliant")
        draft = _draft(verifications=[_failed()], citations=[
            EvidenceCitation("chunk_1", "SAML 2.0 single sign-on", 0.9)
        ])
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW
        assert provider.calls == 0  # provider not consulted

    def test_failed_citation_cannot_support_compliance(self):
        # Only a failed (fabricated-id) verification is present.
        provider = _AssessmentProvider("compliant")
        draft = _draft(
            citations=[EvidenceCitation("ghost", "anything", 0.9)],
            verifications=[_failed("ghost")],
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW
        assert provider.calls == 0

    def test_conflicting_evidence_is_needs_review(self):
        provider = _AssessmentProvider("compliant")
        draft = _draft(uncertainty=UncertaintyLevel.CONFLICTING)
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW
        assert provider.calls == 0

    def test_wrong_workspace_citation_cannot_support_compliance(self):
        provider = _AssessmentProvider("compliant")
        draft = _draft(
            citations=[EvidenceCitation("chunk_1", "SAML 2.0 single sign-on", 0.9)],
            verifications=[_failed("chunk_1", REASON_WRONG_WORKSPACE)],
        )
        result = assess_requirement_compliance(draft, provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW
        assert provider.calls == 0

    def test_invalid_status_defaults_needs_review(self):
        provider = _AssessmentProvider("maybe")
        result = assess_requirement_compliance(_draft(), provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_provider_error_is_needs_review(self):
        result = assess_requirement_compliance(_draft(), _RaisingProvider())
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_provider_none_is_needs_review(self):
        result = assess_requirement_compliance(_draft(), None)
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_original_draft_preserved(self):
        draft = _draft()
        before_answer = draft.draft_answer
        before_citations = list(draft.citations)
        before_verifications = list(draft.citation_verifications)
        assess_requirement_compliance(draft, _AssessmentProvider("compliant"))
        # Assessment does not mutate the draft.
        assert draft.draft_answer == before_answer
        assert draft.citations == before_citations
        assert draft.citation_verifications == before_verifications
        assert draft.compliance_status is None


class TestAssessmentGuards:
    def test_empty_rationale_is_needs_review(self):
        provider = _AssessmentProvider("compliant", rationale="")
        result = assess_requirement_compliance(_draft(), provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_whitespace_rationale_is_needs_review(self):
        provider = _AssessmentProvider("compliant", rationale="   ")
        result = assess_requirement_compliance(_draft(), provider)
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_non_compliant_with_weak_uncertainty_is_needs_review(self):
        provider = _AssessmentProvider("non_compliant")
        result = assess_requirement_compliance(
            _draft(uncertainty=UncertaintyLevel.WEAK), provider
        )
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_non_compliant_with_none_uncertainty_is_needs_review(self):
        provider = _AssessmentProvider("non_compliant")
        result = assess_requirement_compliance(
            _draft(uncertainty=UncertaintyLevel.NONE), provider
        )
        assert result.status == ComplianceStatus.NEEDS_REVIEW

    def test_non_compliant_with_supported_uncertainty_allowed(self):
        provider = _AssessmentProvider("non_compliant")
        result = assess_requirement_compliance(
            _draft(uncertainty=UncertaintyLevel.SUPPORTED), provider
        )
        assert result.status == ComplianceStatus.NON_COMPLIANT

    def test_status_is_normalized_case_and_whitespace(self):
        provider = _AssessmentProvider("  COMPLIANT  ", rationale="ok")
        result = assess_requirement_compliance(_draft(), provider)
        assert result.status == ComplianceStatus.COMPLIANT

    def test_rationale_preserved_in_result(self):
        provider = _AssessmentProvider("compliant", rationale="meets requirement")
        result = assess_requirement_compliance(_draft(), provider)
        assert result.rationale == "meets requirement"

    def test_prompt_includes_only_verified_evidence(self):
        draft = _draft(
            citations=[
                EvidenceCitation("chunk_1", "SAML 2.0 single sign-on", 0.9),
                EvidenceCitation("ghost", "SECRET FABRICATED", 0.9),
            ],
            verifications=[_verified("chunk_1"), _failed("ghost")],
        )
        provider = _RecordingProvider("compliant", "ok")
        assess_requirement_compliance(draft, provider)
        # Complete requirement context is present.
        assert draft.requirement_text in provider.user_text
        assert draft.requirement_key in provider.user_text
        # Only the verified citation is present; failed/fabricated is excluded.
        assert "SAML 2.0 single sign-on" in provider.user_text
        assert "SECRET FABRICATED" not in provider.user_text
        assert "ghost" not in provider.user_text


class TestAssessmentPersistence:
    @pytest.mark.asyncio
    async def test_compliance_persisted_and_readable(self):
        draft = _draft()
        draft.compliance_status = ComplianceStatus.COMPLIANT
        draft.compliance_rationale = "Verified evidence meets the requirement."

        repo = InMemoryDraftingRepository()
        run = await repo.create_draft_run(WS_A, uuid.uuid4(), None)
        # Older/unassessed record is readable (NULL compliance).
        assert run.compliance_status is None

        await repo.complete_draft_run(run.run_id, draft)
        stored = await repo.get_draft_run(run.run_id)
        assert stored is not None
        assert stored.compliance_status == "compliant"
        assert stored.compliance_rationale == "Verified evidence meets the requirement."
        # Original answer and citations preserved.
        assert stored.draft_answer == draft.draft_answer
        assert len(stored.citations) == 1


class _CombinedProvider(AIProvider):
    """Returns a draft for DraftResponseModel and an assessment otherwise."""

    def __init__(self, draft: dict, assessment: dict):
        self._draft = draft
        self._assessment = assessment

    def generate_structured(self, system_prompt, user_text, response_model):
        if response_model is DraftResponseModel:
            return DraftResponseModel(**self._draft)
        if response_model is ComplianceAssessmentModel:
            return ComplianceAssessmentModel(**self._assessment)
        if response_model is SemanticVerificationModel:
            # Return a successful semantic verification for the claim
            return SemanticVerificationModel(
                status=SemanticSupportStatus.SUPPORTED.value,
                explanation="Claim is fully supported by the evidence."
            )
        raise ValueError(response_model)

    def chat_with_tools(self, messages, tools):
        raise NotImplementedError


class _ControlledEmbedder:
    dimension = 4

    def __init__(self, mapping: dict):
        self._mapping = mapping

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._mapping.get(t, [0.0, 0.0, 0.0, 1.0]) for t in texts]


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


class TestServiceAssessment:
    @pytest.mark.asyncio
    async def test_service_sets_compliance_and_preserves(self):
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
        provider = _CombinedProvider(
            draft={
                "draft_answer": "We support SAML 2.0 single sign-on.",
                "citations": [
                    {"evidence_id": "chunk_1",
                     "excerpt": "SAML 2.0 single sign-on", "score": 0.9}
                ],
                "claims": [
                    {
                        "claim_text": "We support SAML 2.0 single sign-on.",
                        "claim_type": "capability",
                        "evidence_ids": ["chunk_1"]
                    }
                ],
                "evidence_found": True,
                "uncertainty": "supported",
                "uncertainty_notes": [],
            },
            assessment={"status": "compliant", "rationale": "meets requirement"},
        )

        result = await draft_for_requirement(
            requirement=_make_requirement(),
            workspace_id=WS_A,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=5,
            rfp_document_ids=set(),
        )

        assert result.draft.compliance_status == ComplianceStatus.COMPLIANT
        assert result.draft.compliance_rationale == "meets requirement"
        # Preservation.
        assert result.draft.draft_answer == "We support SAML 2.0 single sign-on."
        assert len(result.draft.citations) == 1
        assert len(result.draft.citation_verifications) == 1
        assert result.draft.citation_verifications[0].verified is True