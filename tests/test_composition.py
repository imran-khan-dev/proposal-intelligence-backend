import uuid
import pytest

from app.modules.drafting.composition import (
    AnswerIntegrity,
    compose_answer,
)
from app.modules.drafting.generation import Claim, ClaimType
from app.modules.drafting.semantic_verification import (
    ClaimSemanticVerificationResult,
    SemanticSupportStatus,
    SemanticVerificationExecutionStatus,
)
from app.modules.drafting.verification import CitationVerificationResult


def _claim(text="c", evids=None, cid=None):
    return Claim(claim_text=text, claim_type=ClaimType.GENERAL, evidence_ids=list(evids or []), claim_id=cid or uuid.uuid4())


def _sem(claim, status=SemanticSupportStatus.SUPPORTED, exec_status=SemanticVerificationExecutionStatus.COMPLETED):
    return ClaimSemanticVerificationResult(
        claim_text=claim.claim_text,
        claim_type=claim.claim_type.value,
        evidence_ids=list(claim.evidence_ids),
        execution_status=exec_status,
        claim_id=claim.claim_id,
        status=status,
    )


def _cit(eid, verified=True):
    return CitationVerificationResult(evidence_id=eid, excerpt="x", verified=verified, reason="ok")


def test_single_supported():
    c = _claim(text="A", evids=["e1"])
    r = compose_answer([c], [_cit("e1")], [_sem(c)])
    assert r.integrity == AnswerIntegrity.FULLY_COMPOSED
    assert r.composed_answer == "A"
    assert [(s.claim_id, s.claim_text, s.evidence_ids) for s in r.composed_segments] == [(c.claim_id, "A", ["e1"])]


def test_multiple_supported_order():
    c1 = _claim(text="A", evids=["e1"])
    c2 = _claim(text="B", evids=["e2"])
    r = compose_answer([c1, c2], [_cit("e1"), _cit("e2")], [_sem(c1), _sem(c2)])
    assert r.composed_answer == "A B"
    assert [s.claim_text for s in r.composed_segments] == ["A", "B"]


def test_duplicate_claim_text_distinct_ids():
    c1 = _claim(text="same", evids=["e1"])
    c2 = _claim(text="same", evids=["e2"])
    r = compose_answer([c1, c2], [_cit("e1"), _cit("e2")], [_sem(c1), _sem(c2)])
    assert r.integrity == AnswerIntegrity.FULLY_COMPOSED
    assert len(r.composed_segments) == 2


def test_non_supported_statuses():
    for st in [SemanticSupportStatus.PARTIALLY_SUPPORTED, SemanticSupportStatus.UNSUPPORTED,
               SemanticSupportStatus.CONTRADICTED, SemanticSupportStatus.UNCERTAIN]:
        c = _claim(text="A", evids=["e1"])
        r = compose_answer([c], [_cit("e1")], [_sem(c, status=st)])
        assert r.integrity == AnswerIntegrity.NO_SUPPORTED_CONTENT
        assert r.composed_answer is None
        assert r.composed_segments == []
        assert r.excluded_claims[0].claim_id == c.claim_id


def test_mixed_supported_excluded():
    c1 = _claim(text="A", evids=["e1"])
    c2 = _claim(text="B", evids=["e2"])
    r = compose_answer([c1, c2], [_cit("e1"), _cit("e2")],
                       [_sem(c1), _sem(c2, status=SemanticSupportStatus.UNSUPPORTED)])
    assert r.integrity == AnswerIntegrity.PARTIALLY_COMPOSED
    assert r.composed_answer == "A"
    assert len(r.excluded_claims) == 1


def test_missing_semantic():
    c = _claim(text="A", evids=["e1"])
    r = compose_answer([c], [_cit("e1")], [])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_failed_semantic():
    c = _claim(text="A", evids=["e1"])
    r = compose_answer([c], [_cit("e1")], [_sem(c, exec_status=SemanticVerificationExecutionStatus.FAILED)])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_completed_null_status():
    c = _claim(text="A", evids=["e1"])
    sem = _sem(c)
    sem.status = None
    r = compose_answer([c], [_cit("e1")], [sem])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_missing_citation():
    c = _claim(text="A", evids=["e1"])
    r = compose_answer([c], [], [_sem(c)])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_citation_verified_false():
    c = _claim(text="A", evids=["e1"])
    r = compose_answer([c], [_cit("e1", verified=False)], [_sem(c)])
    assert r.integrity == AnswerIntegrity.NO_SUPPORTED_CONTENT
    assert r.composed_answer is None


def test_empty_evidence_ids():
    c = _claim(text="A", evids=[])
    r = compose_answer([c], [], [_sem(c)])
    assert r.excluded_claims[0].reason == "no_grounded_evidence"


def test_duplicate_evidence_ids():
    c = _claim(text="A", evids=["e1", "e1"])
    r = compose_answer([c], [_cit("e1")], [_sem(c)])
    assert r.composed_segments[0].evidence_ids == ["e1"]


def test_duplicate_claim_ids():
    cid = uuid.uuid4()
    c1 = _claim(text="A", evids=["e1"], cid=cid)
    c2 = _claim(text="B", evids=["e2"], cid=cid)
    r = compose_answer([c1, c2], [_cit("e1"), _cit("e2")], [_sem(c1), _sem(c2)])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_duplicate_semantic_results():
    c = _claim(text="A", evids=["e1"])
    r = compose_answer([c], [_cit("e1")], [_sem(c), _sem(c)])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_duplicate_citation_results():
    c = _claim(text="A", evids=["e1"])
    r = compose_answer([c], [_cit("e1"), _cit("e1")], [_sem(c)])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_unexpected_semantic_id():
    c = _claim(text="A", evids=["e1"])
    other = _claim(text="B", evids=["e2"])
    r = compose_answer([c], [_cit("e1")], [_sem(c), _sem(other)])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_claim_text_mismatch():
    c = _claim(text="A", evids=["e1"])
    sem = _sem(c)
    sem.claim_text = "Z"
    r = compose_answer([c], [_cit("e1")], [sem])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_evidence_id_mismatch():
    c = _claim(text="A", evids=["e1"])
    sem = _sem(c)
    sem.evidence_ids = ["x"]
    r = compose_answer([c], [_cit("e1")], [sem])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_missing_claim_id():
    c = _claim(text="A", evids=["e1"])
    c.claim_id = None
    r = compose_answer([c], [_cit("e1")], [])
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_empty_claim_text():
    c = _claim(text="", evids=["e1"])
    r = compose_answer([c], [_cit("e1")], [_sem(c)])
    assert r.excluded_claims and r.excluded_claims[0].reason == "empty_claim_text"


def test_empty_claims_list():
    r = compose_answer([], [], [])
    assert r.integrity == AnswerIntegrity.NO_SUPPORTED_CONTENT


def test_integrity_precedence():
    c1 = _claim(text="A", evids=["e1"])
    c2 = _claim(text="B", evids=["e2"])
    r = compose_answer([c1, c2], [_cit("e1")], [_sem(c1), _sem(c2)])
    # missing citation for c2 -> incomplete takes precedence
    assert r.integrity == AnswerIntegrity.VERIFICATION_INCOMPLETE


def test_input_immutability():
    c = _claim(text="A", evids=["e1", "e1"])
    sems = [_sem(c)]
    cites = [_cit("e1")]
    ids_before = list(c.evidence_ids)
    compose_answer([c], cites, sems)
    assert c.evidence_ids == ids_before
    assert len(sems) == 1
    assert len(cites) == 1
