"""Normalized export data and retrieval orchestration for RFP draft export.

This module turns persisted RFP, requirement, draft, evidence, and citation
records into a small, renderer-agnostic structure. It performs no rendering and
no LLM/provider work; the DOCX and PDF renderers consume the same
:class:`ExportDocument` so both formats carry equivalent information.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional

from app.modules.drafting.repository import (
    DraftGenerationRunRecord,
    DraftingRepository,
    EvidenceRecordRecord,
)
from app.modules.requirements.repository import RequirementRepository
from app.modules.requirements.schema import RequirementRecord


class ExportError(Exception):
    """Base class for export failures that map to a client error."""


class RfpNotFoundError(ExportError):
    """The RFP is missing, cross-workspace, trashed, or permanently deleted."""


class UnsupportedFormatError(ExportError):
    """The requested export format is not supported."""


@dataclass
class ExportCitation:
    """A single citation with the source details available from persistence."""

    evidence_id: str
    excerpt: Optional[str] = None
    verified: Optional[bool] = None
    reason: Optional[str] = None
    source_doc_id: Optional[str] = None
    source_filename: Optional[str] = None
    page_number: Optional[int] = None
    section_path: Optional[str] = None
    source_details_available: bool = False


@dataclass
class ExportRequirement:
    """One requirement with its effective answer and original metadata."""

    requirement_key: str
    requirement_text: str
    effective_answer: Optional[str]
    answer_is_edited: bool
    original_draft_answer: Optional[str] = None
    compliance_status: Optional[str] = None
    compliance_rationale: Optional[str] = None
    integrity: Optional[str] = None
    review_notes: List[str] = field(default_factory=list)
    citations: List[ExportCitation] = field(default_factory=list)

    @property
    def answered(self) -> bool:
        """Whether an effective answer is present (exactly ``is not None``)."""
        return self.effective_answer is not None


@dataclass
class ExportDocument:
    """A complete, renderer-agnostic export payload for one RFP."""

    rfp_id: str
    doc_id: str
    rfp_title: Optional[str]
    issuing_organization: Optional[str]
    export_date: date
    requirements: List[ExportRequirement] = field(default_factory=list)


def _effective_answer(draft_run: Optional[DraftGenerationRunRecord]) -> Optional[str]:
    """Return the effective answer using the exact ``is not None`` contract."""
    if draft_run is None:
        return None
    if draft_run.edited_answer is not None:
        return draft_run.edited_answer
    return draft_run.draft_answer


def _citations_for_run(
    draft_run: Optional[DraftGenerationRunRecord],
    evidence: List[EvidenceRecordRecord],
) -> List[ExportCitation]:
    if draft_run is None or not draft_run.citations:
        return []
    evidence_by_id = {e.chunk_id: e for e in evidence if e.chunk_id}
    citations: List[ExportCitation] = []
    for raw in draft_run.citations:
        if not isinstance(raw, dict):
            continue
        evidence_id = raw.get("evidence_id") or ""
        ev = evidence_by_id.get(evidence_id)
        citations.append(
            ExportCitation(
                evidence_id=evidence_id,
                excerpt=raw.get("excerpt"),
                verified=raw.get("verified"),
                reason=raw.get("reason"),
                source_doc_id=raw.get("source_doc_id"),
                source_filename=ev.source_filename if ev is not None else None,
                page_number=ev.page_number if ev is not None else None,
                section_path=ev.section_path if ev is not None else None,
                source_details_available=ev is not None,
            )
        )
    return citations


async def build_export_document(
    rfp: dict,
    workspace_id: uuid.UUID,
    req_repo: RequirementRepository,
    drafting_repo: DraftingRepository,
) -> ExportDocument:
    """Build a normalized export document from persisted records.

    ``rfp`` is the dict produced by ``rfp_analyze.service.async_get_rfp`` and
    must already be validated for lifecycle (not trashed/permanently deleted).
    """
    rfp_id = rfp["rfp_id"]
    doc_id = rfp.get("doc_id") or ""
    requirements: List[RequirementRecord] = await req_repo.list_requirements_for_rfp(
        workspace_id, uuid.UUID(rfp_id)
    )

    export_requirements: List[ExportRequirement] = []
    for req in requirements:
        # Resolve the requirement id from the exact successful run that supplied
        # the exported requirements (never by doc_id + key alone).
        requirement_id = await req_repo.get_requirement_id_for_rfp(
            workspace_id, uuid.UUID(rfp_id), req.requirement_key
        )
        draft_run: Optional[DraftGenerationRunRecord] = None
        if requirement_id is not None:
            # Use the latest *completed* draft so a newer failed/in-progress
            # attempt cannot replace the last successful answer.
            draft_run = await drafting_repo.get_latest_completed_draft_run(
                workspace_id, requirement_id
            )

        evidence: List[EvidenceRecordRecord] = []
        if draft_run is not None and draft_run.retrieval_run_id is not None:
            evidence = await drafting_repo.list_evidence_for_run(
                draft_run.retrieval_run_id
            )

        export_requirements.append(
            ExportRequirement(
                requirement_key=req.requirement_key,
                requirement_text=req.text,
                effective_answer=_effective_answer(draft_run),
                answer_is_edited=(
                    draft_run.edited_answer is not None
                    if draft_run is not None
                    else False
                ),
                original_draft_answer=(
                    draft_run.draft_answer if draft_run is not None else None
                ),
                compliance_status=(
                    draft_run.compliance_status if draft_run is not None else None
                ),
                compliance_rationale=(
                    draft_run.compliance_rationale if draft_run is not None else None
                ),
                integrity=draft_run.integrity if draft_run is not None else None,
                review_notes=(
                    list(draft_run.review_notes) if draft_run is not None else []
                ),
                citations=_citations_for_run(draft_run, evidence),
            )
        )

    return ExportDocument(
        rfp_id=rfp_id,
        doc_id=doc_id,
        rfp_title=rfp.get("title"),
        issuing_organization=rfp.get("issuing_organization"),
        export_date=date.today(),
        requirements=export_requirements,
    )