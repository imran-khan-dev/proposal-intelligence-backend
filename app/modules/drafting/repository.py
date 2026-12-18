"""Persistence for evidence retrieval runs, evidence records, and draft generation runs.

Two implementations:
- PostgresDraftingRepository — production, uses the shared async engine/session.
- InMemoryDraftingRepository — deterministic, dependency-free for unit tests.

Both return Pydantic records so the service layer is persistence-agnostic.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import select

from app.core.database import get_async_session_factory
from app.models.drafting import (
    DraftGenerationRun,
    EvidenceRecord,
    EvidenceRetrievalRun,
)
from app.modules.drafting.generation import EvidenceCitation, RequirementDraft, UncertaintyLevel
from app.modules.drafting.retrieval import EvidencePassage
from app.modules.drafting.schema import (
    DraftGenerationRunRecord,
    EvidenceRetrievalRunRecord,
)
from app.modules.drafting.service import DraftingResult
from app.requirements.schema import RequirementRecord


class DraftingRepository(ABC):
    """Abstract persistence interface for drafting."""

    # --- Evidence Retrieval Runs ---

    @abstractmethod
    async def create_evidence_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        query_text: str = "",
        evaluation_run_id: Optional[uuid.UUID] = None,
        requirement_text_snapshot: Optional[str] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> "EvidenceRetrievalRunRecord":
        """Create a pending evidence retrieval run.

        Either ``requirement_id`` or ``requirement_set_item_id`` must be
        provided.  ``requirement_set_item_id`` is used for new drafts from
        the active RequirementSet; ``requirement_id`` is kept for backward
        compatibility with legacy runs.
        """
        ...

    @abstractmethod
    async def complete_evidence_run(
        self,
        run_id: uuid.UUID,
        evidence_count: int,
        evidence_passages: List[EvidencePassage],
    ) -> None:
        """Mark an evidence run completed with its passages."""
        ...

    @abstractmethod
    async def fail_evidence_run(self, run_id: uuid.UUID, errors: List[str]) -> None:
        """Mark an evidence run failed."""
        ...

    @abstractmethod
    async def get_evidence_run(
        self, run_id: uuid.UUID
    ) -> Optional["EvidenceRetrievalRunRecord"]:
        """Get an evidence retrieval run by ID."""
        ...

    @abstractmethod
    async def get_latest_evidence_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> Optional["EvidenceRetrievalRunRecord"]:
        """Get the latest evidence run for a requirement or set item.

        When ``requirement_set_id`` and ``requirement_set_version`` are
        provided, they are validated against the run's stored provenance to
        prevent cross-version matching.
        """
        ...

    @abstractmethod
    async def list_evidence_for_run(
        self, run_id: uuid.UUID
    ) -> List["EvidenceRecordRecord"]:
        """List evidence records for a run."""
        ...

    # --- Draft Generation Runs ---

    @abstractmethod
    async def create_draft_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        retrieval_run_id: Optional[uuid.UUID] = None,
        evaluation_run_id: Optional[uuid.UUID] = None,
        requirement_text_snapshot: Optional[str] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> "DraftGenerationRunRecord":
        """Create a pending draft generation run."""
        ...

    @abstractmethod
    async def complete_draft_run(
        self,
        run_id: uuid.UUID,
        draft: RequirementDraft,
    ) -> None:
        """Mark a draft run completed with the generated draft."""
        ...

    @abstractmethod
    async def fail_draft_run(self, run_id: uuid.UUID, errors: List[str]) -> None:
        """Mark a draft run failed."""
        ...

    @abstractmethod
    async def get_draft_run(
        self, run_id: uuid.UUID
    ) -> Optional["DraftGenerationRunRecord"]:
        """Get a draft generation run by ID."""
        ...

    @abstractmethod
    async def get_latest_draft_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> Optional["DraftGenerationRunRecord"]:
        """Get the latest draft run for a requirement or set item.

        When ``requirement_set_id`` and ``requirement_set_version`` are
        provided, they are validated against the run's stored provenance to
        prevent cross-version matching.
        """
        ...

    @abstractmethod
    async def get_latest_completed_draft_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> Optional["DraftGenerationRunRecord"]:
        """Get the latest completed draft run for a requirement or set item.

        When ``requirement_set_id`` and ``requirement_set_version`` are
        provided, they are validated against the run's stored provenance to
        prevent cross-version matching.
        """
        ...

    @abstractmethod
    async def list_draft_runs_for_requirement(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> List["DraftGenerationRunRecord"]:
        """List all draft runs for a requirement or set item (for history).

        When ``requirement_set_id`` and ``requirement_set_version`` are
        provided, they are validated against the run's stored provenance to
        prevent cross-version matching.
        """
        ...

    @abstractmethod
    async def update_edited_answer(
        self,
        run_id: uuid.UUID,
        edited_answer: str,
    ) -> "DraftGenerationRunRecord":
        """Persist a manually edited answer without creating a review or audit event."""
        ...


# --- Pydantic Records for API/Service Layer ---

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class EvidenceRecordRecord(BaseModel):
    id: uuid.UUID
    run_id: uuid.UUID
    source_doc_id: str
    source_filename: Optional[str]
    chunk_id: Optional[str]
    chunk_index: Optional[int]
    page_number: Optional[int]
    character_start: Optional[int]
    character_end: Optional[int]
    section_path: Optional[str]
    text: str
    score: float
    rank: int
    created_at: datetime


# --- Conversion Helpers ---

def _citations_with_verification(draft: RequirementDraft) -> List[dict]:
    """Serialize citations enriched with their verification outcome (M3.3).

    Each stored citation dict carries ``evidence_id``, ``excerpt``, ``score``
    plus the independent verification ``verified``/``reason``/``source_doc_id``
    so failed citations are persisted and reported rather than discarded.
    """
    verification_by_id = {
        v.evidence_id: v for v in (draft.citation_verifications or [])
    }
    serialized: List[dict] = []
    for c in draft.citations:
        verification = verification_by_id.get(c.evidence_id)
        serialized.append(
            {
                "evidence_id": c.evidence_id,
                "excerpt": c.excerpt,
                "score": c.score,
                "verified": verification.verified if verification else None,
                "reason": verification.reason if verification else None,
                "source_doc_id": verification.source_doc_id if verification else None,
            }
        )
    return serialized


def _evidence_run_to_record(run: EvidenceRetrievalRun) -> EvidenceRetrievalRunRecord:
    return EvidenceRetrievalRunRecord(
        run_id=run.id,
        requirement_id=run.requirement_id,
        requirement_set_item_id=run.requirement_set_item_id,
        requirement_text_snapshot=run.requirement_text_snapshot,
        requirement_set_id=run.requirement_set_id,
        requirement_set_version=run.requirement_set_version,
        query_text=run.query_text,
        status=run.status,
        evidence_count=run.evidence_count,
        errors=list(run.errors or []),
        created_at=run.created_at,
        updated_at=run.updated_at,
        evaluation_run_id=run.evaluation_run_id,
    )


def _evidence_to_record(ev: EvidenceRecord) -> EvidenceRecordRecord:
    return EvidenceRecordRecord(
        id=ev.id,
        run_id=ev.run_id,
        source_doc_id=ev.source_doc_id,
        source_filename=ev.source_filename,
        chunk_id=ev.chunk_id,
        chunk_index=ev.chunk_index,
        page_number=ev.page_number,
        character_start=ev.character_start,
        character_end=ev.character_end,
        section_path=ev.section_path,
        text=ev.text,
        score=ev.score,
        rank=ev.rank,
        created_at=ev.created_at,
    )


def _draft_run_to_record(run: DraftGenerationRun) -> DraftGenerationRunRecord:
    return DraftGenerationRunRecord(
        run_id=run.id,
        requirement_id=run.requirement_id,
        requirement_set_item_id=run.requirement_set_item_id,
        requirement_text_snapshot=run.requirement_text_snapshot,
        requirement_set_id=run.requirement_set_id,
        requirement_set_version=run.requirement_set_version,
        retrieval_run_id=run.retrieval_run_id,
        draft_answer=run.draft_answer,
        citations=list(run.citations or []),
        evidence_found=run.evidence_found,
        uncertainty=run.uncertainty,
        uncertainty_notes=list(run.uncertainty_notes or []),
        compliance_status=run.compliance_status,
        compliance_rationale=run.compliance_rationale,
        edited_answer=run.edited_answer,
        composed_answer=run.composed_answer,
        composed_segments=list(run.composed_segments or []),
        integrity=run.integrity,
        excluded_claims=list(run.excluded_claims or []),
        review_notes=list(run.review_notes or []),
        claim_semantic_results=list(run.claim_semantic_results or []),
        status=run.status,
        errors=list(run.errors or []),
        created_at=run.created_at,
        updated_at=run.updated_at,
        evaluation_run_id=run.evaluation_run_id,
    )


# --- PostgreSQL Implementation ---

class PostgresDraftingRepository(DraftingRepository):
    """PostgreSQL-backed repository using the shared async engine."""

    def __init__(self, session_factory=None) -> None:
        self._session_factory = session_factory or get_async_session_factory()

    # Evidence Retrieval Runs

    async def create_evidence_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        query_text: str = "",
        evaluation_run_id: Optional[uuid.UUID] = None,
        requirement_text_snapshot: Optional[str] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> EvidenceRetrievalRunRecord:
        async with self._session_factory() as session:
            run = EvidenceRetrievalRun(
                requirement_id=requirement_id,
                requirement_set_item_id=requirement_set_item_id,
                requirement_text_snapshot=requirement_text_snapshot,
                requirement_set_id=requirement_set_id,
                requirement_set_version=requirement_set_version,
                query_text=query_text,
                status="running",
                evidence_count=0,
                errors=[],
                evaluation_run_id=evaluation_run_id,
            )
            session.add(run)
            await session.commit()
            await session.refresh(run)
            return _evidence_run_to_record(run)

    async def complete_evidence_run(
        self,
        run_id: uuid.UUID,
        evidence_count: int,
        evidence_passages: List[EvidencePassage],
    ) -> None:
        async with self._session_factory() as session:
            run = await session.get(EvidenceRetrievalRun, run_id)
            if run is not None:
                run.status = "completed"
                run.evidence_count = evidence_count
                # Add evidence records
                for passage in evidence_passages:
                    session.add(
                        EvidenceRecord(
                            run_id=run_id,
                            source_doc_id=passage.source_doc_id,
                            source_filename=passage.source_filename,
                            chunk_id=passage.chunk_id,
                            chunk_index=passage.chunk_index,
                            page_number=passage.page_number,
                            character_start=passage.character_start,
                            character_end=passage.character_end,
                            section_path=passage.section_path,
                            text=passage.text,
                            score=passage.score,
                            rank=passage.rank,
                        )
                    )
                await session.commit()

    async def fail_evidence_run(self, run_id: uuid.UUID, errors: List[str]) -> None:
        async with self._session_factory() as session:
            run = await session.get(EvidenceRetrievalRun, run_id)
            if run is not None:
                run.status = "failed"
                run.errors = errors
                await session.commit()

    async def get_evidence_run(
        self, run_id: uuid.UUID
    ) -> Optional[EvidenceRetrievalRunRecord]:
        async with self._session_factory() as session:
            run = await session.get(EvidenceRetrievalRun, run_id)
            return _evidence_run_to_record(run) if run else None

    async def get_latest_evidence_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> Optional[EvidenceRetrievalRunRecord]:
        async with self._session_factory() as session:
            if requirement_set_item_id is not None:
                conditions = [
                    EvidenceRetrievalRun.requirement_set_item_id
                    == requirement_set_item_id,
                ]
                if requirement_set_id is not None:
                    conditions.append(
                        EvidenceRetrievalRun.requirement_set_id
                        == requirement_set_id
                    )
                if requirement_set_version is not None:
                    conditions.append(
                        EvidenceRetrievalRun.requirement_set_version
                        == requirement_set_version
                    )
                stmt = (
                    select(EvidenceRetrievalRun)
                    .where(*conditions)
                    .order_by(EvidenceRetrievalRun.created_at.desc())
                    .limit(1)
                )
            elif requirement_id is not None:
                stmt = (
                    select(EvidenceRetrievalRun)
                    .where(
                        EvidenceRetrievalRun.requirement_id == requirement_id,
                    )
                    .order_by(EvidenceRetrievalRun.created_at.desc())
                    .limit(1)
                )
            else:
                return None
            result = await session.execute(stmt)
            run = result.scalar_one_or_none()
            return _evidence_run_to_record(run) if run else None

    async def list_evidence_for_run(
        self, run_id: uuid.UUID
    ) -> List[EvidenceRecordRecord]:
        async with self._session_factory() as session:
            stmt = (
                select(EvidenceRecord)
                .where(EvidenceRecord.run_id == run_id)
                .order_by(EvidenceRecord.rank)
            )
            result = await session.execute(stmt)
            return [_evidence_to_record(e) for e in result.scalars().all()]

    # Draft Generation Runs

    async def create_draft_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        retrieval_run_id: Optional[uuid.UUID] = None,
        evaluation_run_id: Optional[uuid.UUID] = None,
        requirement_text_snapshot: Optional[str] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> DraftGenerationRunRecord:
        async with self._session_factory() as session:
            run = DraftGenerationRun(
                requirement_id=requirement_id,
                requirement_set_item_id=requirement_set_item_id,
                requirement_text_snapshot=requirement_text_snapshot,
                requirement_set_id=requirement_set_id,
                requirement_set_version=requirement_set_version,
                retrieval_run_id=retrieval_run_id,
                evaluation_run_id=evaluation_run_id,
                status="running",
                draft_answer=None,
                citations=[],
                evidence_found=False,
                uncertainty="none",
                uncertainty_notes=[],
                compliance_status=None,
                compliance_rationale=None,
                errors=[],
            )
            session.add(run)
            await session.commit()
            await session.refresh(run)
            return _draft_run_to_record(run)

    async def complete_draft_run(
        self,
        run_id: uuid.UUID,
        draft: RequirementDraft,
    ) -> None:
        async with self._session_factory() as session:
            run = await session.get(DraftGenerationRun, run_id)
            if run is not None:
                run.status = "completed"
                run.draft_answer = draft.draft_answer
                run.citations = _citations_with_verification(draft)
                run.evidence_found = draft.evidence_found
                run.uncertainty = draft.uncertainty.value
                run.uncertainty_notes = list(draft.uncertainty_notes)
                run.compliance_status = (
                    draft.compliance_status.value
                    if draft.compliance_status is not None
                    else None
                )
                run.compliance_rationale = draft.compliance_rationale
                run.composed_answer = draft.composed_answer
                run.composed_segments = list(draft.composed_segments or [])
                run.integrity = draft.integrity
                run.excluded_claims = list(draft.excluded_claims or [])
                run.review_notes = list(draft.review_notes or [])
                run.claim_semantic_results = list(draft.claim_semantic_results or [])
                await session.commit()

    async def fail_draft_run(self, run_id: uuid.UUID, errors: List[str]) -> None:
        async with self._session_factory() as session:
            run = await session.get(DraftGenerationRun, run_id)
            if run is not None:
                run.status = "failed"
                run.errors = errors
                await session.commit()

    async def get_draft_run(
        self, run_id: uuid.UUID
    ) -> Optional[DraftGenerationRunRecord]:
        async with self._session_factory() as session:
            run = await session.get(DraftGenerationRun, run_id)
            return _draft_run_to_record(run) if run else None

    async def get_latest_draft_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> Optional[DraftGenerationRunRecord]:
        async with self._session_factory() as session:
            if requirement_set_item_id is not None:
                conditions = [
                    DraftGenerationRun.requirement_set_item_id
                    == requirement_set_item_id,
                ]
                if requirement_set_id is not None:
                    conditions.append(
                        DraftGenerationRun.requirement_set_id
                        == requirement_set_id
                    )
                if requirement_set_version is not None:
                    conditions.append(
                        DraftGenerationRun.requirement_set_version
                        == requirement_set_version
                    )
                stmt = (
                    select(DraftGenerationRun)
                    .where(*conditions)
                    .order_by(
                        DraftGenerationRun.created_at.desc().nullslast(),
                        DraftGenerationRun.id.desc(),
                    )
                    .limit(1)
                )
            elif requirement_id is not None:
                stmt = (
                    select(DraftGenerationRun)
                    .where(
                        DraftGenerationRun.requirement_id == requirement_id,
                    )
                    .order_by(
                        DraftGenerationRun.created_at.desc().nullslast(),
                        DraftGenerationRun.id.desc(),
                    )
                    .limit(1)
                )
            else:
                return None
            result = await session.execute(stmt)
            run = result.scalar_one_or_none()
            return _draft_run_to_record(run) if run else None

    async def get_latest_completed_draft_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> Optional[DraftGenerationRunRecord]:
        async with self._session_factory() as session:
            if requirement_set_item_id is not None:
                conditions = [
                    DraftGenerationRun.requirement_set_item_id
                    == requirement_set_item_id,
                    DraftGenerationRun.status == "completed",
                ]
                if requirement_set_id is not None:
                    conditions.append(
                        DraftGenerationRun.requirement_set_id
                        == requirement_set_id
                    )
                if requirement_set_version is not None:
                    conditions.append(
                        DraftGenerationRun.requirement_set_version
                        == requirement_set_version
                    )
                stmt = (
                    select(DraftGenerationRun)
                    .where(*conditions)
                    .order_by(
                        DraftGenerationRun.created_at.desc().nullslast(),
                        DraftGenerationRun.id.desc(),
                    )
                    .limit(1)
                )
            elif requirement_id is not None:
                stmt = (
                    select(DraftGenerationRun)
                    .where(
                        DraftGenerationRun.requirement_id == requirement_id,
                        DraftGenerationRun.status == "completed",
                    )
                    .order_by(
                        DraftGenerationRun.created_at.desc().nullslast(),
                        DraftGenerationRun.id.desc(),
                    )
                    .limit(1)
                )
            else:
                return None
            result = await session.execute(stmt)
            run = result.scalar_one_or_none()
            return _draft_run_to_record(run) if run else None

    async def list_draft_runs_for_requirement(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> List[DraftGenerationRunRecord]:
        async with self._session_factory() as session:
            if requirement_set_item_id is not None:
                conditions = [
                    DraftGenerationRun.requirement_set_item_id
                    == requirement_set_item_id,
                ]
                if requirement_set_id is not None:
                    conditions.append(
                        DraftGenerationRun.requirement_set_id
                        == requirement_set_id
                    )
                if requirement_set_version is not None:
                    conditions.append(
                        DraftGenerationRun.requirement_set_version
                        == requirement_set_version
                    )
                stmt = (
                    select(DraftGenerationRun)
                    .where(*conditions)
                    .order_by(DraftGenerationRun.created_at.desc())
                )
            elif requirement_id is not None:
                stmt = (
                    select(DraftGenerationRun)
                    .where(
                        DraftGenerationRun.requirement_id == requirement_id,
                    )
                    .order_by(DraftGenerationRun.created_at.desc())
                )
            else:
                return []
            result = await session.execute(stmt)
            return [_draft_run_to_record(r) for r in result.scalars().all()]

    async def update_edited_answer(
        self,
        run_id: uuid.UUID,
        edited_answer: str,
    ) -> DraftGenerationRunRecord:
        async with self._session_factory() as session:
            run = await session.get(DraftGenerationRun, run_id)
            if run is None:
                raise ValueError(f"Draft run {run_id} not found")
            run.edited_answer = edited_answer
            run.updated_at = datetime.now(timezone.utc)
            await session.commit()
            await session.refresh(run)
            return _draft_run_to_record(run)


# --- In-Memory Implementation for Tests ---

class InMemoryDraftingRepository(DraftingRepository):
    """Deterministic in-memory repository for tests."""

    def __init__(self) -> None:
        self._evidence_runs: dict[uuid.UUID, EvidenceRetrievalRunRecord] = {}
        self._evidence_records: dict[uuid.UUID, List[EvidenceRecordRecord]] = {}
        self._draft_runs: dict[uuid.UUID, DraftGenerationRunRecord] = {}

    # Evidence Retrieval Runs

    async def create_evidence_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        query_text: str = "",
        evaluation_run_id: Optional[uuid.UUID] = None,
        requirement_text_snapshot: Optional[str] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> EvidenceRetrievalRunRecord:
        run_id = uuid.uuid4()
        record = EvidenceRetrievalRunRecord(
            run_id=run_id,
            requirement_id=requirement_id,
            requirement_set_item_id=requirement_set_item_id,
            requirement_text_snapshot=requirement_text_snapshot,
            requirement_set_id=requirement_set_id,
            requirement_set_version=requirement_set_version,
            query_text=query_text,
            status="running",
            evidence_count=0,
            errors=[],
            created_at=datetime.now(),
            updated_at=datetime.now(),
            evaluation_run_id=evaluation_run_id,
        )
        self._evidence_runs[run_id] = record
        self._evidence_records[run_id] = []
        return record

    async def complete_evidence_run(
        self,
        run_id: uuid.UUID,
        evidence_count: int,
        evidence_passages: List[EvidencePassage],
    ) -> None:
        record = self._evidence_runs.get(run_id)
        if record:
            record.status = "completed"
            record.evidence_count = evidence_count
            record.updated_at = datetime.now()
            self._evidence_records[run_id] = [
                EvidenceRecordRecord(
                    id=uuid.uuid4(),
                    run_id=run_id,
                    source_doc_id=p.source_doc_id,
                    source_filename=p.source_filename,
                    chunk_id=p.chunk_id,
                    chunk_index=p.chunk_index,
                    page_number=p.page_number,
                    character_start=p.character_start,
                    character_end=p.character_end,
                    section_path=p.section_path,
                    text=p.text,
                    score=p.score,
                    rank=p.rank,
                    created_at=datetime.now(),
                )
                for p in evidence_passages
            ]

    async def fail_evidence_run(self, run_id: uuid.UUID, errors: List[str]) -> None:
        record = self._evidence_runs.get(run_id)
        if record:
            record.status = "failed"
            record.errors = errors
            record.updated_at = datetime.now()

    async def get_evidence_run(
        self, run_id: uuid.UUID
    ) -> Optional[EvidenceRetrievalRunRecord]:
        return self._evidence_runs.get(run_id)

    async def get_latest_evidence_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> Optional[EvidenceRetrievalRunRecord]:
        matching = []
        for run in self._evidence_runs.values():
            if requirement_set_item_id is not None:
                if (
                    run.requirement_set_item_id == requirement_set_item_id
                    and (
                        requirement_set_id is None
                        or run.requirement_set_id == requirement_set_id
                    )
                    and (
                        requirement_set_version is None
                        or run.requirement_set_version == requirement_set_version
                    )
                ):
                    matching.append(run)
            elif requirement_id is not None:
                if run.requirement_id == requirement_id:
                    matching.append(run)
        if not matching:
            return None
        def _normalize(dt):
            if dt is None:
                return datetime.min.replace(tzinfo=timezone.utc)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        matching.sort(
            key=lambda r: _normalize(r.created_at),
            reverse=True,
        )
        return matching[0]

    async def list_evidence_for_run(
        self, run_id: uuid.UUID
    ) -> List[EvidenceRecordRecord]:
        return self._evidence_records.get(run_id, [])

    # Draft Generation Runs

    async def create_draft_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        retrieval_run_id: Optional[uuid.UUID] = None,
        evaluation_run_id: Optional[uuid.UUID] = None,
        requirement_text_snapshot: Optional[str] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> DraftGenerationRunRecord:
        run_id = uuid.uuid4()
        record = DraftGenerationRunRecord(
            run_id=run_id,
            requirement_id=requirement_id,
            requirement_set_item_id=requirement_set_item_id,
            requirement_text_snapshot=requirement_text_snapshot,
            requirement_set_id=requirement_set_id,
            requirement_set_version=requirement_set_version,
            retrieval_run_id=retrieval_run_id,
            evaluation_run_id=evaluation_run_id,
            status="running",
            draft_answer=None,
            citations=[],
            evidence_found=False,
            uncertainty="none",
            uncertainty_notes=[],
            compliance_status=None,
            compliance_rationale=None,
            edited_answer=None,
            errors=[],
            created_at=datetime.now(),
            updated_at=datetime.now(),
        )
        self._draft_runs[run_id] = record
        return record

    async def complete_draft_run(
        self,
        run_id: uuid.UUID,
        draft: RequirementDraft,
    ) -> None:
        record = self._draft_runs.get(run_id)
        if record:
            record.status = "completed"
            record.draft_answer = draft.draft_answer
            record.citations = _citations_with_verification(draft)
            record.evidence_found = draft.evidence_found
            record.uncertainty = draft.uncertainty.value
            record.uncertainty_notes = list(draft.uncertainty_notes)
            record.compliance_status = (
                draft.compliance_status.value
                if draft.compliance_status is not None
                else None
            )
            record.compliance_rationale = draft.compliance_rationale
            record.composed_answer = draft.composed_answer
            record.composed_segments = list(draft.composed_segments or [])
            record.integrity = draft.integrity
            record.excluded_claims = list(draft.excluded_claims or [])
            record.review_notes = list(draft.review_notes or [])
            record.claim_semantic_results = list(draft.claim_semantic_results or [])
            record.updated_at = datetime.now()

    async def fail_draft_run(self, run_id: uuid.UUID, errors: List[str]) -> None:
        record = self._draft_runs.get(run_id)
        if record:
            record.status = "failed"
            record.errors = errors
            record.updated_at = datetime.now()

    async def get_draft_run(
        self, run_id: uuid.UUID
    ) -> Optional[DraftGenerationRunRecord]:
        return self._draft_runs.get(run_id)

    async def get_latest_draft_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> Optional[DraftGenerationRunRecord]:
        # Filter and sort by created_at DESC, then run_id DESC (tie-breaker)
        # This matches PostgreSQL ordering contract.
        matching = []
        for run in self._draft_runs.values():
            if requirement_set_item_id is not None:
                if (
                    run.requirement_set_item_id == requirement_set_item_id
                    and (
                        requirement_set_id is None
                        or run.requirement_set_id == requirement_set_id
                    )
                    and (
                        requirement_set_version is None
                        or run.requirement_set_version == requirement_set_version
                    )
                ):
                    matching.append(run)
            elif requirement_id is not None:
                if run.requirement_id == requirement_id:
                    matching.append(run)
        if not matching:
            return None
        # Use timezone-aware minimum datetime for null handling
        def _normalize(dt):
            if dt is None:
                return datetime.min.replace(tzinfo=timezone.utc)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)

        matching.sort(
            key=lambda r: (
                _normalize(r.created_at),
                r.run_id,
            ),
            reverse=True,
        )
        return matching[0]

    async def get_latest_completed_draft_run(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> Optional[DraftGenerationRunRecord]:
        # Filter and sort by created_at DESC, then run_id DESC (tie-breaker)
        # This matches PostgreSQL ordering contract.
        matching = []
        for run in self._draft_runs.values():
            if requirement_set_item_id is not None:
                if (
                    run.requirement_set_item_id == requirement_set_item_id
                    and run.status == "completed"
                    and (
                        requirement_set_id is None
                        or run.requirement_set_id == requirement_set_id
                    )
                    and (
                        requirement_set_version is None
                        or run.requirement_set_version == requirement_set_version
                    )
                ):
                    matching.append(run)
            elif requirement_id is not None:
                if (
                    run.requirement_id == requirement_id
                    and run.status == "completed"
                ):
                    matching.append(run)
        if not matching:
            return None
        # Use timezone-aware minimum datetime for null handling
        def _normalize(dt):
            if dt is None:
                return datetime.min.replace(tzinfo=timezone.utc)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)

        matching.sort(
            key=lambda r: (
                _normalize(r.created_at),
                r.run_id,
            ),
            reverse=True,
        )
        return matching[0]

    async def list_draft_runs_for_requirement(
        self,
        requirement_id: Optional[uuid.UUID] = None,
        requirement_set_item_id: Optional[uuid.UUID] = None,
        requirement_set_id: Optional[uuid.UUID] = None,
        requirement_set_version: Optional[int] = None,
    ) -> List[DraftGenerationRunRecord]:
        result = []
        for r in self._draft_runs.values():
            if requirement_set_item_id is not None:
                if (
                    r.requirement_set_item_id == requirement_set_item_id
                    and (
                        requirement_set_id is None
                        or r.requirement_set_id == requirement_set_id
                    )
                    and (
                        requirement_set_version is None
                        or r.requirement_set_version == requirement_set_version
                    )
                ):
                    result.append(r)
            elif requirement_id is not None:
                if r.requirement_id == requirement_id:
                    result.append(r)
        return result

    async def update_edited_answer(
        self,
        run_id: uuid.UUID,
        edited_answer: str,
    ) -> DraftGenerationRunRecord:
        record = self._draft_runs.get(run_id)
        if record is None:
            raise ValueError(f"Draft run {run_id} not found")
        record.edited_answer = edited_answer
        record.updated_at = datetime.now(timezone.utc)
        return record
