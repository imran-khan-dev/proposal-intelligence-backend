"""Deterministic answer composition engine (M6.5.3.1).

Composes a verified affirmative answer from grounded, semantically supported
claims. The engine is standalone: it makes no LLM calls, mutates no inputs,
and fails closed on any verification inconsistency.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from app.modules.drafting.generation import Claim
from app.modules.drafting.semantic_verification import (
    ClaimSemanticVerificationResult,
    SemanticSupportStatus,
    SemanticVerificationExecutionStatus,
)
from app.modules.drafting.verification import CitationVerificationResult


class AnswerIntegrity(str, Enum):
    """Integrity state of a composed answer."""

    FULLY_COMPOSED = "fully_composed"
    PARTIALLY_COMPOSED = "partially_composed"
    NO_SUPPORTED_CONTENT = "no_supported_content"
    VERIFICATION_INCOMPLETE = "verification_incomplete"
    LEGACY_UNVERIFIED = "legacy_unverified"


@dataclass
class ComposedSegment:
    """A verbatim claim segment included in the composed answer."""

    claim_id: uuid.UUID
    claim_text: str
    evidence_ids: List[str]


@dataclass
class ExcludedClaim:
    """A claim excluded from the composed answer, with the reason."""

    claim_id: uuid.UUID
    reason: str


@dataclass
class CompositionResult:
    """Result of deterministic answer composition."""

    composed_answer: Optional[str]
    composed_segments: List[ComposedSegment]
    integrity: AnswerIntegrity
    excluded_claims: List[ExcludedClaim]
    review_notes: List[str] = field(default_factory=list)


def _fail_closed(reason: str) -> CompositionResult:
    """Return a VERIFICATION_INCOMPLETE result with no composed content.

    Used for structural verification failures (duplicate IDs, unexpected
    results, mismatches). No composed answer is produced.
    """
    return CompositionResult(
        composed_answer=None,
        composed_segments=[],
        integrity=AnswerIntegrity.VERIFICATION_INCOMPLETE,
        excluded_claims=[],
        review_notes=[reason],
    )


def compose_answer(
    claims: List[Claim],
    citation_verifications: List[CitationVerificationResult],
    semantic_results: List[ClaimSemanticVerificationResult],
) -> CompositionResult:
    """Compose a deterministic affirmative answer from verified claims.

    Only claims that are SUPPORTED, have grounded evidence, and have fully
    verified citations are included. All other claims are excluded with an
    explicit reason. Any missing or inconsistent verification result fails
    closed with VERIFICATION_INCOMPLETE.

    Input claims and verification results are not mutated.
    """
    # --- Build citation index with duplicate detection (fail closed) ---
    cit_by_evid: dict[str, CitationVerificationResult] = {}
    for cv in citation_verifications:
        if cv.evidence_id in cit_by_evid:
            return _fail_closed(f"duplicate_citation_verification: {cv.evidence_id}")
        cit_by_evid[cv.evidence_id] = cv

    # --- Build semantic result index with duplicate detection (fail closed) ---
    sem_by_claim: dict[uuid.UUID, ClaimSemanticVerificationResult] = {}
    for sr in semantic_results:
        if sr.claim_id in sem_by_claim:
            return _fail_closed(f"duplicate_semantic_result: {sr.claim_id}")
        sem_by_claim[sr.claim_id] = sr

    # --- Detect unexpected semantic results referencing unknown claims ---
    known_claim_ids = {c.claim_id for c in claims}
    for sr in semantic_results:
        if sr.claim_id not in known_claim_ids:
            return _fail_closed(f"unexpected_semantic_result: {sr.claim_id}")

    # --- Detect duplicate claim IDs among input claims ---
    seen_claim_ids: set[uuid.UUID] = set()
    for claim in claims:
        if claim.claim_id in seen_claim_ids:
            return _fail_closed(f"duplicate_claim_id: {claim.claim_id}")
        seen_claim_ids.add(claim.claim_id)

    # --- Process claims in original order ---
    segments: List[ComposedSegment] = []
    excluded: List[ExcludedClaim] = []
    review_notes: List[str] = []
    verification_incomplete = False
    included_count = 0
    total_claims = len(claims)

    for claim in claims:
        # Missing claim ID
        if claim.claim_id is None:
            verification_incomplete = True
            continue

        # Empty claim text
        if not claim.claim_text or not claim.claim_text.strip():
            excluded.append(ExcludedClaim(claim.claim_id, "empty_claim_text"))
            continue

        # Deduplicate evidence IDs locally without mutating input
        claim_evidence_ids = list(dict.fromkeys(claim.evidence_ids))

        # Look up semantic result by claim_id (never by text or position)
        sem = sem_by_claim.get(claim.claim_id)

        # Missing semantic result
        if sem is None:
            verification_incomplete = True
            excluded.append(ExcludedClaim(claim.claim_id, "missing_semantic_result"))
            continue

        # Claim ID mismatch
        if sem.claim_id != claim.claim_id:
            verification_incomplete = True
            excluded.append(ExcludedClaim(claim.claim_id, "inconsistent_claim_id"))
            continue

        # Claim text mismatch
        if sem.claim_text != claim.claim_text:
            verification_incomplete = True
            excluded.append(ExcludedClaim(claim.claim_id, "inconsistent_claim_text"))
            continue

        # Evidence ID mismatch
        if set(sem.evidence_ids) != set(claim_evidence_ids):
            verification_incomplete = True
            excluded.append(ExcludedClaim(claim.claim_id, "inconsistent_evidence_ids"))
            continue

        # Completed semantic result with status=None -> inconsistent
        if (
            sem.execution_status == SemanticVerificationExecutionStatus.COMPLETED
            and sem.status is None
        ):
            verification_incomplete = True
            excluded.append(ExcludedClaim(claim.claim_id, "semantic_status_none"))
            continue

        # Semantic execution failed
        if sem.execution_status == SemanticVerificationExecutionStatus.FAILED:
            verification_incomplete = True
            excluded.append(ExcludedClaim(claim.claim_id, "semantic_failed"))
            continue

        # Semantic status exclusion (non-SUPPORTED)
        if sem.status != SemanticSupportStatus.SUPPORTED:
            if sem.status in (
                SemanticSupportStatus.PARTIALLY_SUPPORTED,
                SemanticSupportStatus.UNCERTAIN,
            ):
                review_notes.append(
                    f"Claim {claim.claim_id}: {sem.status.value} — {sem.explanation}"
                )
            excluded.append(
                ExcludedClaim(claim.claim_id, f"semantic_{sem.status.value}")
            )
            continue

        # sem.status == SUPPORTED: require grounded + citation-verified evidence
        if not claim_evidence_ids:
            excluded.append(ExcludedClaim(claim.claim_id, "no_grounded_evidence"))
            continue

        # Check citation verification per evidence_id
        all_verified = True
        any_missing = False
        for eid in claim_evidence_ids:
            cv = cit_by_evid.get(eid)
            if cv is None:
                any_missing = True
                all_verified = False
            elif not cv.verified:
                all_verified = False  # completed negative verification
        if any_missing:
            verification_incomplete = True
        if not all_verified:
            excluded.append(ExcludedClaim(claim.claim_id, "citation_failed"))
            continue

        # ELIGIBLE: SUPPORTED, grounded, fully citation-verified
        included_count += 1
        segments.append(
            ComposedSegment(
                claim_id=claim.claim_id,
                claim_text=claim.claim_text,
                evidence_ids=list(claim_evidence_ids),
            )
        )

    # --- Integrity decision ---
    if total_claims == 0:
        integrity = AnswerIntegrity.NO_SUPPORTED_CONTENT
    elif verification_incomplete:
        integrity = AnswerIntegrity.VERIFICATION_INCOMPLETE
    elif included_count == total_claims:
        integrity = AnswerIntegrity.FULLY_COMPOSED
    elif included_count > 0:
        integrity = AnswerIntegrity.PARTIALLY_COMPOSED
    else:
        integrity = AnswerIntegrity.NO_SUPPORTED_CONTENT

    composed_answer = " ".join(s.claim_text for s in segments) if segments else None

    return CompositionResult(
        composed_answer=composed_answer,
        composed_segments=segments,
        integrity=integrity,
        excluded_claims=excluded,
        review_notes=review_notes,
    )
