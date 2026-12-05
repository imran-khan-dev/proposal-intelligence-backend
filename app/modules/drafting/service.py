"""Drafting service orchestrating evidence retrieval and draft generation.

Provides the main entry point for M3: for each extracted requirement,
retrieve company evidence and generate an evidence-backed draft response.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import List, Optional

from app.ai.embeddings import EmbeddingProvider
from app.ai.embedding_factory import get_embedding_provider
from app.core.workspace import resolve_workspace_id
from app.modules.drafting.generation import (
    RequirementDraft,
    UncertaintyLevel,
    generate_draft_for_requirement,
)
from app.modules.drafting.retrieval import (
    EvidencePassage,
    retrieve_evidence_for_requirement,
)
from app.modules.drafting.assessment import assess_requirement_compliance
from app.modules.drafting.verification import verify_citations
from app.modules.drafting.semantic_verification import (
    ClaimSemanticVerificationResult,
    verify_claims_semantically,
)
from app.modules.drafting.composition import compose_answer, CompositionResult, AnswerIntegrity
from app.modules.requirements.schema import RequirementRecord
from app.rag.store import VectorStore
from app.rag.store_factory import get_vector_store
from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore

logger = logging.getLogger(__name__)


@dataclass
class DraftingResult:
    """Result of drafting for a single requirement."""

    requirement: RequirementRecord
    draft: RequirementDraft
    retrieval_query: str
    evidence_count: int


def _scoped_vector_store(workspace_id: uuid.UUID) -> VectorStore:
    """Return a workspace-scoped vector store for the company knowledge base."""
    store = get_vector_store()
    if isinstance(store, PostgreSQLVectorStore):
        store = PostgreSQLVectorStore(workspace_id=workspace_id)
    return store


async def draft_for_requirement(
    requirement: RequirementRecord,
    workspace_id: uuid.UUID,
    embedder: Optional[EmbeddingProvider] = None,
    store: Optional[VectorStore] = None,
    provider=None,
    top_k: int = 5,
    rfp_document_ids: set[uuid.UUID] = None,
) -> DraftingResult:
    """Retrieve evidence and generate a draft for a single requirement.

    This is the main M3 entry point for a single requirement.

    Args:
        requirement: The extracted requirement (from M2).
        workspace_id: Workspace UUID for scoping.
        embedder: Embedding provider (optional, uses singleton if None).
        store: Vector store (optional, creates workspace-scoped if None).
        provider: AI provider for draft generation (optional, uses RFP provider if None).
        top_k: Maximum evidence passages to retrieve.
        rfp_document_ids: Set of document UUIDs associated with RFP records in
            the workspace. Citation verification will reject citations to these
            documents even if their source_type is "company_knowledge"
            (defense-in-depth against inconsistent records). This parameter is
            required. Callers with database access MUST query Rfp.document_id
            and pass the set. Callers without database access MUST pass an
            empty set if they know no RFP-associated documents exist in the
            workspace. Passing None is not allowed.

    Returns:
        DraftingResult with the draft, evidence, and metadata.
    """
    # Resolve dependencies
    if embedder is None:
        embedder = get_embedding_provider()
    if store is None:
        store = _scoped_vector_store(workspace_id)

    if rfp_document_ids is None:
        raise ValueError(
            "rfp_document_ids is required. "
            "Callers with database access must query Rfp.document_id and pass the set. "
            "Callers without database access must pass an empty set if they "
            "know no RFP-associated documents exist."
        )

    # Build retrieval query (same logic as retrieval module)
    from app.modules.drafting.retrieval import _build_retrieval_query
    retrieval_query = _build_retrieval_query(
        requirement_text=requirement.text,
        section_title=requirement.section_title,
        section_path=requirement.section_path,
        category=requirement.category.value if hasattr(requirement.category, 'value') else str(requirement.category),
    )

    # Retrieve evidence
    passages = retrieve_evidence_for_requirement(
        requirement_text=requirement.text,
        workspace_id=workspace_id,
        embedder=embedder,
        store=store,
        section_title=requirement.section_title,
        section_path=requirement.section_path,
        category=requirement.category.value if hasattr(requirement.category, 'value') else str(requirement.category),
        top_k=top_k,
    )

    # Generate draft
    draft = generate_draft_for_requirement(
        requirement_text=requirement.text,
        requirement_key=requirement.requirement_key,
        requirement_id=uuid.UUID(requirement.requirement_key) if False else None,  # We'll fix this
        passages=passages,
        section_title=requirement.section_title,
        category=requirement.category.value if hasattr(requirement.category, 'value') else str(requirement.category),
        provider=provider,
    )

    # Independently verify each citation against the retrieved evidence
    # (M3.3). This runs after generation and never alters the draft answer.
    draft.citation_verifications = verify_citations(
        draft.citations, passages, workspace_id, rfp_document_ids
    )

    # Semantic verification of claims against their grounded evidence
    # (M6.4.2.3). Runs after citation verification; does not alter draft
    # answer, citations, or citation verifications.
    draft.claim_semantic_verifications = verify_claims_semantically(
        draft.claims, passages, provider
    )

    # Deterministic answer composition from verified claims (M6.5.3).
    # Populates composed answer metadata without mutating the original draft.
    # Must run before assessment so integrity gate can constrain compliance.
    composition: CompositionResult = compose_answer(
        claims=draft.claims,
        citation_verifications=draft.citation_verifications,
        semantic_results=draft.claim_semantic_verifications,
    )
    draft.composed_segments = [
        {"claim_id": str(s.claim_id), "claim_text": s.claim_text, "evidence_ids": s.evidence_ids}
        for s in composition.composed_segments
    ]
    draft.integrity = composition.integrity.value
    draft.excluded_claims = [
        {"claim_id": str(e.claim_id), "reason": e.reason}
        for e in composition.excluded_claims
    ]
    draft.review_notes = composition.review_notes
    draft.claim_semantic_results = [
        {
            "claim_id": str(sr.claim_id),
            "status": sr.status.value if sr.status else None,
            "explanation": sr.explanation,
            "evidence_ids": sr.evidence_ids,
            "execution_status": sr.execution_status.value,
        }
        for sr in draft.claim_semantic_verifications
    ]
    # Persist the composed answer from supported claims only (may be None).
    # This is separate from draft_answer which may contain fail-closed messages.
    draft.composed_answer = composition.composed_answer

    # Fail-closed: when composition has no supported content or verification
    # is incomplete, replace the draft answer with the fail-closed message.
    if composition.integrity in (
        AnswerIntegrity.NO_SUPPORTED_CONTENT,
        AnswerIntegrity.VERIFICATION_INCOMPLETE,
    ):
        draft.draft_answer = (
            "No supported composed content; compliance cannot be determined "
            "from an empty or incomplete composition."
        )
    elif composition.composed_answer is not None:
        # Use composed answer when fully/partially composed
        draft.draft_answer = composition.composed_answer

    # Assign a conservative compliance status from verified evidence only
    # (M3.4). Never mutates the draft answer, citations, or verifications.
    # Composition integrity gate in assessment constrains NO_SUPPORTED_CONTENT
    # and VERIFICATION_INCOMPLETE to NEEDS_REVIEW.
    assessment = assess_requirement_compliance(draft, provider)
    draft.compliance_status = assessment.status
    draft.compliance_rationale = assessment.rationale

    return DraftingResult(
        requirement=requirement,
        draft=draft,
        retrieval_query=retrieval_query,
        evidence_count=len(passages),
    )


async def draft_for_all_requirements(
    requirements: List[RequirementRecord],
    workspace_id: uuid.UUID,
    embedder: Optional[EmbeddingProvider] = None,
    store: Optional[VectorStore] = None,
    provider=None,
    top_k: int = 5,
    rfp_document_ids: set[uuid.UUID] = None,
) -> List[DraftingResult]:
    """Generate drafts for all requirements in a document.

    Sequential execution (no background jobs). Each requirement is processed
    independently with its own retrieval and generation.

    Args:
        requirements: List of extracted requirements from M2.
        workspace_id: Workspace UUID for scoping.
        embedder: Embedding provider (optional).
        store: Vector store (optional).
        provider: AI provider for draft generation (optional).
        top_k: Maximum evidence passages per requirement.
        rfp_document_ids: Set of document UUIDs associated with RFP records in
            the workspace. Passed to draft_for_requirement for defense-in-depth
            citation verification. This parameter is required. Callers with
            database access MUST query Rfp.document_id and pass the set.
            Callers without database access MUST pass an empty set if they
            know no RFP-associated documents exist. Passing None is not allowed.

    Returns:
        List of DraftingResult, one per requirement.
    """
    if rfp_document_ids is None:
        raise ValueError(
            "rfp_document_ids is required. "
            "Callers with database access must query Rfp.document_id and pass the set. "
            "Callers without database access must pass an empty set if they "
            "know no RFP-associated documents exist."
        )

    results = []
    for req in requirements:
        try:
            result = await draft_for_requirement(
                requirement=req,
                workspace_id=workspace_id,
                embedder=embedder,
                store=store,
                provider=provider,
                top_k=top_k,
                rfp_document_ids=rfp_document_ids,
            )
            results.append(result)
        except Exception as exc:
            logger.exception("Drafting failed for requirement %s: %s", req.requirement_key, exc)
            # Create a failed result
            from app.modules.drafting.generation import RequirementDraft, EvidenceCitation
            failed_draft = RequirementDraft(
                requirement_id=uuid.uuid4(),
                requirement_key=req.requirement_key,
                requirement_text=req.text,
                draft_answer=None,
                citations=[],
                evidence_found=False,
                uncertainty=UncertaintyLevel.NONE,
                uncertainty_notes=[f"Drafting error: {type(exc).__name__}: {exc}"],
                evidence_passages=[],
            )
            results.append(DraftingResult(
                requirement=req,
                draft=failed_draft,
                retrieval_query="",
                evidence_count=0,
            ))

    return results