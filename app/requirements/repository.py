"""Persistence for extracted requirements and extraction runs.

Two implementations:

- :class:`PostgresRequirementRepository` — production, uses the shared async
  engine/session factory and the SQLAlchemy models.
- :class:`InMemoryRequirementRepository` — deterministic, dependency-free
  store used by unit tests.

Both return Pydantic records from :mod:`app.requirements.schema` so
the service layer is persistence-agnostic.
"""

from __future__ import annotations

from datetime import datetime, timezone
import uuid
from abc import ABC, abstractmethod
from typing import List, Optional

import sqlalchemy as sa
from sqlalchemy import select

from app.core.database import get_async_session_factory
from app.models.document import Document
from app.models.extraction_run import ExtractionRun
from app.models.requirement import Requirement
from app.models.requirement_set import RequirementSet, RequirementSetItem
from app.models.rfp import Rfp
from app.requirements.extraction import ExtractedRequirement
from app.requirements.schema import (
    ExtractionRunRecord,
    RequirementRecord,
    SourceRef,
)


class RequirementRepository(ABC):
    """Abstract persistence interface for requirements."""

    @abstractmethod
    async def create_run(
        self,
        doc_id: str,
        rfp_id: Optional[uuid.UUID] = None,
        run_id: Optional[str] = None,
    ) -> ExtractionRunRecord:
        """Create a pending run and return its record."""
        ...

    @abstractmethod
    async def save_requirements(
        self,
        run_id: str,
        doc_id: str,
        requirements: List[ExtractedRequirement],
        document_id: Optional[uuid.UUID] = None,
        rfp_id: Optional[uuid.UUID] = None,
    ) -> None:
        """Persist requirements for a run (replacing any prior rows)."""
        ...

    @abstractmethod
    async def complete_run(self, run_id: str, requirement_count: int) -> None:
        """Mark a run completed with the given requirement count."""
        ...

    @abstractmethod
    async def fail_run(self, run_id: str, errors: List[str]) -> None:
        """Mark a run failed with error details."""
        ...

    @abstractmethod
    async def get_latest_run(
        self, doc_id: str
    ) -> Optional[ExtractionRunRecord]:
        """Return the most recent run for a document, if any."""
        ...

    @abstractmethod
    async def list_requirements(
        self, doc_id: str
    ) -> List[RequirementRecord]:
        """List requirements for the latest completed run of a document."""
        ...


    @abstractmethod
    async def get_requirement_id(
        self, doc_id: str, requirement_key: str
    ) -> Optional[uuid.UUID]:
        """Return the primary key UUID of a requirement by key."""
        ...

    @abstractmethod
    async def get_requirement_id_for_rfp(
        self, rfp_id: uuid.UUID, requirement_key: str
    ) -> Optional[uuid.UUID]:
        """Return the requirement UUID for a key within the RFP's latest successful run.

        Unlike :meth:`get_requirement_id`, this constrains the lookup to the
        extraction run that supplied the RFP's exported requirements, so a
        requirement key cannot resolve to a row from another run or RFP.
        """
        ...

    @abstractmethod
    async def list_requirements_for_rfp(
        self, rfp_id: uuid.UUID
    ) -> List[RequirementRecord]:
        """Return requirements associated with an RFP."""
        ...

    @abstractmethod
    async def get_requirement_for_rfp(
        self,
        rfp_id: uuid.UUID,
        requirement_key: str,
    ) -> Optional[RequirementRecord]:
        """Return a single requirement for an RFP, or ``None``."""
        ...

    # --- RequirementSet management ---

    @abstractmethod
    async def create_requirement_set(
        self,
        rfp_id: uuid.UUID,
        version: int,
        items: List[dict],
        source_extraction_run_id: Optional[uuid.UUID] = None,
        is_active: bool = False,
    ) -> dict:
        """Create a new RequirementSet with its items.

        Returns a dict with the set fields and a list of item dicts.
        """
        ...

    @abstractmethod
    async def get_active_requirement_set(
        self, rfp_id: uuid.UUID
    ) -> Optional[dict]:
        """Return the active RequirementSet for an RFP, or None."""
        ...

    @abstractmethod
    async def get_requirement_set_version(
        self, rfp_id: uuid.UUID, version: int
    ) -> Optional[dict]:
        """Return a specific RequirementSet version for an RFP, or None."""
        ...

    @abstractmethod
    async def validate_source_requirement(
        self, rfp_id: uuid.UUID, source_requirement_id: uuid.UUID
    ) -> bool:
        """Validate that source_requirement_id belongs to the same RFP and a completed extraction run.

        Returns True if the requirement exists, belongs to rfp_id, and its
        ExtractionRun status is "completed". Returns False otherwise.
        """
        ...

    @abstractmethod
    async def bulk_save_requirements(
        self,
        rfp_id: uuid.UUID,
        expected_version: int,
        items: List[dict],
    ) -> dict:
        """Atomically save a complete requirement set as a new version.

        Creates the new set as inactive, inserts items, deactivates the old
        active set, then activates the new set in the same transaction.
        Returns the saved set dict.
        """
        ...



def _run_to_record(run: ExtractionRun) -> ExtractionRunRecord:
    return ExtractionRunRecord(
        run_id=str(run.id),
        doc_id=run.doc_id,
        rfp_id=str(run.rfp_id) if run.rfp_id is not None else None,
        status=run.status,
        requirement_count=run.requirement_count,
        errors=list(run.errors or []),
    )


def _req_to_record(req: Requirement) -> RequirementRecord:
    return RequirementRecord(
        requirement_key=req.requirement_key,
        doc_id=req.doc_id,
        text=req.text,
        section_title=req.section_title,
        section_path=req.section_path,
        page_number=req.page_number,
        character_start=req.character_start,
        character_end=req.character_end,
        modality=req.modality,
        category=req.category,
        item_type=req.item_type,
        cross_references=list(req.cross_references or []),
        source_references=[
            SourceRef(**ref) if isinstance(ref, dict) else ref
            for ref in (req.source_references or [])
        ],
        confidence=req.confidence,
        uncertainty_notes=list(req.uncertainty_notes or []),
        extraction_method=req.extraction_method,
    )


def _req_set_to_dict(rs: RequirementSet) -> dict:
    return {
        "requirement_set_id": str(rs.id),
        "rfp_id": str(rs.rfp_id),
        "version": rs.version,
        "is_active": rs.is_active,
        "item_count": rs.item_count,
        "source_extraction_run_id": (
            str(rs.source_extraction_run_id)
            if rs.source_extraction_run_id is not None
            else None
        ),
        "created_at": rs.created_at.isoformat(),
    }


def _req_set_item_to_dict(item: RequirementSetItem) -> dict:
    return {
        "id": str(item.id),
        "requirement_key": item.requirement_key,
        "text": item.text,
        "modality": item.modality,
        "category": item.category,
        "item_type": item.item_type,
        "source_references": (
            [SourceRef(**ref) if isinstance(ref, dict) else ref for ref in (item.source_references or [])]
        ),
        "origin": item.origin,
        "source_requirement_id": (
            str(item.source_requirement_id)
            if item.source_requirement_id is not None
            else None
        ),
        "position": item.position,
        "is_deleted": item.is_deleted,
        "created_at": item.created_at.isoformat(),
    }


class PostgresRequirementRepository(RequirementRepository):
    """PostgreSQL-backed repository using the shared async engine."""

    def __init__(self) -> None:
        self._session_factory = get_async_session_factory()

    async def _resolve_document_id(
        self, session, doc_id: str
    ) -> Optional[uuid.UUID]:
        stmt = select(Document).where(
            Document.doc_id == doc_id,
        )
        result = await session.execute(stmt)
        document = result.scalar_one_or_none()
        return document.id if document is not None else None

    async def create_run(
        self,
        doc_id: str,
        rfp_id: Optional[uuid.UUID] = None,
        run_id: Optional[str] = None,
    ) -> ExtractionRunRecord:
        async with self._session_factory() as session:
            document_id = await self._resolve_document_id(
                session, doc_id
            )
            run = ExtractionRun(
                id=uuid.UUID(run_id) if run_id is not None else None,
                rfp_id=rfp_id,
                document_id=document_id,
                doc_id=doc_id,
                status="running",
                requirement_count=0,
                errors=[],
                initiated_at=datetime.now(timezone.utc),
            )
            session.add(run)
            await session.commit()
            await session.refresh(run)
            return _run_to_record(run)

    async def save_requirements(
        self,
        run_id: str,
        doc_id: str,
        requirements: List[ExtractedRequirement],
        document_id: Optional[uuid.UUID] = None,
        rfp_id: Optional[uuid.UUID] = None,
    ) -> None:
        run_uuid = uuid.UUID(run_id)
        async with self._session_factory() as session:
            if document_id is None:
                document_id = await self._resolve_document_id(
                    session, doc_id
                )
            # Replace any prior rows for this run (idempotent re-run).
            await session.execute(
                Requirement.__table__.delete().where(
                    Requirement.run_id == run_uuid
                )
            )
            for req in requirements:
                session.add(
                    Requirement(
                        rfp_id=rfp_id,
                        document_id=document_id,
                        run_id=run_uuid,
                        requirement_key=req.requirement_key,
                        doc_id=doc_id,
                        text=req.text,
                        section_title=req.section_title,
                        section_path=req.section_path,
                        page_number=req.page_number,
                        character_start=req.character_start,
                        character_end=req.character_end,
                        modality=req.modality.value,
                        category=req.category.value,
                        item_type=getattr(req, "item_type", None),
                        cross_references=list(req.cross_references),
                        source_references=[
                            ref.model_dump() if hasattr(ref, "model_dump") else ref
                            for ref in getattr(req, "source_references", [])
                        ],
                        confidence=req.confidence,
                        uncertainty_notes=list(req.uncertainty_notes),
                        extraction_method=req.extraction_method,
                    )
                )
            await session.commit()

    async def complete_run(self, run_id: str, requirement_count: int) -> None:
        async with self._session_factory() as session:
            run = await session.get(ExtractionRun, uuid.UUID(run_id))
            if run is not None:
                run.status = "completed"
                run.requirement_count = requirement_count
                await session.commit()

    async def fail_run(self, run_id: str, errors: List[str]) -> None:
        async with self._session_factory() as session:
            run = await session.get(ExtractionRun, uuid.UUID(run_id))
            if run is not None:
                run.status = "failed"
                run.errors = errors
                await session.commit()

    async def get_latest_run(
        self, doc_id: str
    ) -> Optional[ExtractionRunRecord]:
        async with self._session_factory() as session:
            stmt = (
                select(ExtractionRun)
                .where(
                    ExtractionRun.doc_id == doc_id,
                )
                .order_by(ExtractionRun.created_at.desc())
                .limit(1)
            )
            result = await session.execute(stmt)
            run = result.scalar_one_or_none()
            return _run_to_record(run) if run is not None else None

    async def _latest_run_model(
        self, session, doc_id: str
    ) -> Optional[ExtractionRun]:
        stmt = (
            select(ExtractionRun)
            .where(
                ExtractionRun.doc_id == doc_id,
            )
            .order_by(ExtractionRun.created_at.desc())
            .limit(1)
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_requirements(
        self, doc_id: str
    ) -> List[RequirementRecord]:
        async with self._session_factory() as session:
            run = await self._latest_run_model(session, doc_id)
            if run is None:
                return []
            stmt = (
                select(Requirement)
                .where(Requirement.run_id == run.id)
                .order_by(
                    Requirement.page_number,
                    Requirement.character_start,
                )
            )
            result = await session.execute(stmt)
            return [_req_to_record(r) for r in result.scalars().all()]

    async def get_requirement(
        self, doc_id: str, requirement_key: str
    ) -> Optional[RequirementRecord]:
        async with self._session_factory() as session:
            stmt = (
                select(Requirement)
                .join(ExtractionRun, Requirement.run_id == ExtractionRun.id)
                .where(
                    Requirement.doc_id == doc_id,
                    Requirement.requirement_key == requirement_key,
                )
                .order_by(ExtractionRun.created_at.desc())
                .limit(1)
            )
            result = await session.execute(stmt)
            req = result.scalar_one_or_none()
            return _req_to_record(req) if req is not None else None

    async def get_requirement_id(
        self, doc_id: str, requirement_key: str
    ) -> Optional[uuid.UUID]:
        """Return the primary key UUID of a requirement by key."""
        async with self._session_factory() as session:
            stmt = (
                select(Requirement.id)
                .join(ExtractionRun, Requirement.run_id == ExtractionRun.id)
                .where(
                    Requirement.doc_id == doc_id,
                    Requirement.requirement_key == requirement_key,
                )
                .order_by(ExtractionRun.created_at.desc())
                .limit(1)
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def get_requirement_id_for_rfp(
        self, rfp_id: uuid.UUID, requirement_key: str
    ) -> Optional[uuid.UUID]:
        """Return the requirement UUID for a key within the RFP's latest successful run."""
        async with self._session_factory() as session:
            run = await self._latest_successful_run_for_rfp(
                session, rfp_id
            )
            if run is None:
                return None
            stmt = select(Requirement.id).where(
                Requirement.run_id == run.id,
                Requirement.requirement_key == requirement_key,
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def list_requirements_for_rfp(
        self, rfp_id: uuid.UUID
    ) -> List[RequirementRecord]:
        async with self._session_factory() as session:
            run = await self._latest_successful_run_for_rfp(
                session, rfp_id
            )
            if run is None:
                return []
            stmt = (
                select(Requirement)
                .where(Requirement.run_id == run.id)
                .order_by(
                    Requirement.page_number,
                    Requirement.character_start,
                )
            )
            result = await session.execute(stmt)
            return [_req_to_record(r) for r in result.scalars().all()]

    async def get_requirement_for_rfp(
        self,
        rfp_id: uuid.UUID,
        requirement_key: str,
    ) -> Optional[RequirementRecord]:
        async with self._session_factory() as session:
            run = await self._latest_successful_run_for_rfp(
                session, rfp_id
            )
            if run is None:
                return None
            stmt = (
                select(Requirement)
                .where(
                    Requirement.run_id == run.id,
                    Requirement.requirement_key == requirement_key,
                )
            )
            result = await session.execute(stmt)
            req = result.scalar_one_or_none()
            return _req_to_record(req) if req is not None else None

    async def _latest_successful_run_for_rfp(
        self,
        session,
        rfp_id: uuid.UUID,
    ) -> Optional[ExtractionRun]:
        """Return the most recent completed ExtractionRun for an RFP.

        Ordered by ``initiated_at`` (when the attempt was claimed), then by
        ``id`` as a deterministic tie-breaker.  Legacy runs without an
        ``initiated_at`` value sort after initiated runs because NULL sorts
        last in descending order.
        """
        stmt = (
            select(ExtractionRun)
            .where(
                ExtractionRun.rfp_id == rfp_id,
                ExtractionRun.status == "completed",
            )
            .order_by(
                ExtractionRun.initiated_at.desc().nullslast(),
                ExtractionRun.id.desc(),
            )
            .limit(1)
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def create_requirement_set(
        self,
        rfp_id: uuid.UUID,
        version: int,
        items: List[dict],
        source_extraction_run_id: Optional[uuid.UUID] = None,
        is_active: bool = False,
    ) -> dict:
        async with self._session_factory() as session:
            req_set = RequirementSet(
                rfp_id=rfp_id,
                version=version,
                is_active=is_active,
                source_extraction_run_id=source_extraction_run_id,
                item_count=len(items),
            )
            session.add(req_set)
            await session.flush()
            for item_data in items:
                item = RequirementSetItem(
                    requirement_set_id=req_set.id,
                    requirement_key=item_data["requirement_key"],
                    text=item_data["text"],
                    modality=item_data["modality"],
                    category=item_data["category"],
                    item_type=item_data.get("item_type"),
                    source_references=item_data.get("source_references", []),
                    origin=item_data["origin"],
                    source_requirement_id=item_data.get("source_requirement_id"),
                    position=item_data.get("position", 0),
                    is_deleted=item_data.get("is_deleted", False),
                )
                session.add(item)
            await session.commit()
            await session.refresh(req_set)
            result = _req_set_to_dict(req_set)
            result["items"] = [
                _req_set_item_to_dict(item) for item in req_set.items
            ]
            return result

    async def get_active_requirement_set(
        self, rfp_id: uuid.UUID
    ) -> Optional[dict]:
        async with self._session_factory() as session:
            stmt = (
                select(RequirementSet)
                .options(
                    sa.orm.selectinload(RequirementSet.items)
                )
                .where(
                    RequirementSet.rfp_id == rfp_id,
                    RequirementSet.is_active == True,  # noqa: E712
                )
            )
            result = await session.execute(stmt)
            req_set = result.scalar_one_or_none()
            if req_set is None:
                return None
            result_dict = _req_set_to_dict(req_set)
            result_dict["items"] = [
                _req_set_item_to_dict(item) for item in req_set.items
            ]
            return result_dict

    async def get_requirement_set_version(
        self, rfp_id: uuid.UUID, version: int
    ) -> Optional[dict]:
        async with self._session_factory() as session:
            stmt = (
                select(RequirementSet)
                .options(
                    sa.orm.selectinload(RequirementSet.items)
                )
                .where(
                    RequirementSet.rfp_id == rfp_id,
                    RequirementSet.version == version,
                )
            )
            result = await session.execute(stmt)
            req_set = result.scalar_one_or_none()
            if req_set is None:
                return None
            result_dict = _req_set_to_dict(req_set)
            result_dict["items"] = [
                _req_set_item_to_dict(item) for item in req_set.items
            ]
            return result_dict

    async def validate_source_requirement(
        self, rfp_id: uuid.UUID, source_requirement_id: uuid.UUID
    ) -> bool:
        async with self._session_factory() as session:
            stmt = (
                select(Requirement.id)
                .join(ExtractionRun, Requirement.run_id == ExtractionRun.id)
                .where(
                    Requirement.id == source_requirement_id,
                    Requirement.rfp_id == rfp_id,
                    ExtractionRun.rfp_id == rfp_id,
                    ExtractionRun.status == "completed",
                )
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none() is not None

    async def bulk_save_requirements(
        self,
        rfp_id: uuid.UUID,
        expected_version: int,
        items: List[dict],
    ) -> dict:
        async with self._session_factory() as session:
            # Lock the RFP row to serialize concurrent saves.
            stmt_rfp = select(Rfp).where(Rfp.id == rfp_id).with_for_update()
            result_rfp = await session.execute(stmt_rfp)
            rfp = result_rfp.scalar_one_or_none()
            if rfp is None:
                raise ValueError(f"RFP '{rfp_id}' not found")

            # Lock the current active set and validate expected_version.
            stmt_active = (
                select(RequirementSet)
                .where(
                    RequirementSet.rfp_id == rfp_id,
                    RequirementSet.is_active == True,  # noqa: E712
                )
                .with_for_update()
            )
            result_active = await session.execute(stmt_active)
            active_set = result_active.scalar_one_or_none()

            if active_set is not None:
                if active_set.version != expected_version:
                    raise ValueError(
                        f"Stale expected_version {expected_version}; "
                        f"current active version is {active_set.version}"
                    )
            else:
                # No active set exists; expected_version should be 0
                # (or the caller is creating the first version).
                if expected_version != 0:
                    raise ValueError(
                        f"No active requirement set exists for RFP '{rfp_id}'; "
                        f"expected_version must be 0, got {expected_version}"
                    )

            # Create the new set as inactive first (avoids partial unique
            # index violation while the old active set is still active).
            new_version = (active_set.version if active_set else 0) + 1
            new_set = RequirementSet(
                rfp_id=rfp_id,
                version=new_version,
                is_active=False,
                item_count=len(items),
            )
            session.add(new_set)
            await session.flush()

            # Insert all items for the new (inactive) set.
            for item_data in items:
                item = RequirementSetItem(
                    requirement_set_id=new_set.id,
                    requirement_key=item_data["requirement_key"],
                    text=item_data["text"],
                    modality=item_data["modality"],
                    category=item_data["category"],
                    item_type=item_data.get("item_type"),
                    source_references=item_data.get("source_references", []),
                    origin=item_data["origin"],
                    source_requirement_id=item_data.get("source_requirement_id"),
                    position=item_data.get("position", 0),
                    is_deleted=item_data.get("is_deleted", False),
                )
                session.add(item)

            # Deactivate the old active set (if any).
            if active_set is not None:
                active_set.is_active = False

            # Activate the new set.
            new_set.is_active = True

            await session.commit()
            await session.refresh(new_set)

            result = _req_set_to_dict(new_set)
            result["items"] = [
                _req_set_item_to_dict(item) for item in new_set.items
            ]
            return result


class InMemoryRequirementRepository(RequirementRepository):
    """Deterministic in-memory repository for tests."""

    def __init__(self) -> None:
        self._runs: dict[str, ExtractionRunRecord] = {}
        self._run_order: List[str] = []
        self._run_rfp_ids: dict[str, Optional[uuid.UUID]] = {}
        self._run_initiated_at: dict[str, datetime] = {}
        self._requirements: dict[str, List[RequirementRecord]] = {}
        self._requirement_sets: dict[str, dict] = {}  # set_id -> set dict
        self._requirement_set_items: dict[str, List[dict]] = {}  # set_id -> items
        self._rfp_active_set_id: dict[uuid.UUID, str] = {}  # rfp_id -> active set_id
        self._rfp_set_versions: dict[uuid.UUID, int] = {}  # rfp_id -> latest version

    async def create_run(
        self,
        doc_id: str,
        rfp_id: Optional[uuid.UUID] = None,
        run_id: Optional[str] = None,
    ) -> ExtractionRunRecord:
        run_id = run_id or str(uuid.uuid4())
        record = ExtractionRunRecord(
            run_id=run_id,
            doc_id=doc_id,
            rfp_id=str(rfp_id) if rfp_id is not None else None,
            status="running",
            requirement_count=0,
            errors=[],
        )
        self._runs[run_id] = record
        self._run_rfp_ids[run_id] = rfp_id
        self._run_initiated_at[run_id] = datetime.now(timezone.utc)
        self._run_order.append(run_id)
        return record

    async def save_requirements(
        self,
        run_id: str,
        doc_id: str,
        requirements: List[ExtractedRequirement],
        document_id: Optional[uuid.UUID] = None,
        rfp_id: Optional[uuid.UUID] = None,
    ) -> None:
        self._requirements[run_id] = [
            RequirementRecord(
                requirement_key=r.requirement_key,
                doc_id=doc_id,
                text=r.text,
                section_title=r.section_title,
                section_path=r.section_path,
                page_number=r.page_number,
                character_start=r.character_start,
                character_end=r.character_end,
                modality=r.modality,
                category=r.category,
                item_type=getattr(r, "item_type", None),
                cross_references=list(r.cross_references),
                source_references=[
                    SourceRef(**ref) if isinstance(ref, dict) else ref
                    for ref in getattr(r, "source_references", [])
                ],
                confidence=r.confidence,
                uncertainty_notes=list(r.uncertainty_notes),
                extraction_method=r.extraction_method,
            )
            for r in requirements
        ]

    async def complete_run(self, run_id: str, requirement_count: int) -> None:
        record = self._runs.get(run_id)
        if record is not None:
            record.status = "completed"
            record.requirement_count = requirement_count

    async def fail_run(self, run_id: str, errors: List[str]) -> None:
        record = self._runs.get(run_id)
        if record is not None:
            record.status = "failed"
            record.errors = errors

    def _latest_run_id(self, doc_id: str) -> Optional[str]:
        for run_id in reversed(self._run_order):
            record = self._runs[run_id]
            if record.doc_id == doc_id:
                return run_id
        return None

    async def get_latest_run(
        self, doc_id: str
    ) -> Optional[ExtractionRunRecord]:
        run_id = self._latest_run_id(doc_id)
        return self._runs.get(run_id) if run_id else None

    async def list_requirements(
        self, doc_id: str
    ) -> List[RequirementRecord]:
        run_id = self._latest_run_id(doc_id)
        if run_id is None:
            return []
        return list(self._requirements.get(run_id, []))

    async def get_requirement(
        self, doc_id: str, requirement_key: str
    ) -> Optional[RequirementRecord]:
        for req in await self.list_requirements(doc_id):
            if req.requirement_key == requirement_key:
                return req
        return None

    async def get_requirement_id(
        self, doc_id: str, requirement_key: str
    ) -> Optional[uuid.UUID]:
        # In-memory doesn't have persistent UUIDs; generate deterministic one
        # based on the requirement key for consistency within a test run
        for req in await self.list_requirements(doc_id):
            if req.requirement_key == requirement_key:
                # Generate a deterministic UUID from the requirement key
                return uuid.uuid5(uuid.NAMESPACE_DNS, requirement_key)
        return None

    async def get_requirement_id_for_rfp(
        self, rfp_id: uuid.UUID, requirement_key: str
    ) -> Optional[uuid.UUID]:
        run_id = self._latest_successful_run_id_for_rfp(rfp_id)
        if run_id is None:
            return None
        for req in self._requirements.get(run_id, []):
            if req.requirement_key == requirement_key:
                return uuid.uuid5(uuid.NAMESPACE_DNS, requirement_key)
        return None

    async def list_requirements_for_rfp(
        self, rfp_id: uuid.UUID
    ) -> List[RequirementRecord]:
        run_id = self._latest_successful_run_id_for_rfp(rfp_id)
        if run_id is None:
            return []
        return list(self._requirements.get(run_id, []))

    async def get_requirement_for_rfp(
        self,
        rfp_id: uuid.UUID,
        requirement_key: str,
    ) -> Optional[RequirementRecord]:
        run_id = self._latest_successful_run_id_for_rfp(rfp_id)
        if run_id is None:
            return None
        for r in self._requirements.get(run_id, []):
            if r.requirement_key == requirement_key:
                return r
        return None

    def _latest_successful_run_id_for_rfp(
        self, rfp_id: uuid.UUID
    ) -> Optional[str]:
        candidates = []
        for run_id in self._run_order:
            record = self._runs.get(run_id)
            if (
                record is not None
                and record.rfp_id is not None
                and uuid.UUID(record.rfp_id) == rfp_id
                and record.status == "completed"
            ):
                initiated_at = self._run_initiated_at.get(run_id)
                candidates.append((run_id, initiated_at))
        if not candidates:
            return None
        # Sort by initiated_at DESC, then run_id DESC for deterministic tie-breaking.
        # Legacy runs without initiated_at sort after initiated runs (None sorts last in DESC).
        candidates.sort(
            key=lambda item: (
                item[1] is not None,
                item[1] or datetime.min.replace(tzinfo=timezone.utc),
                item[0],
            ),
            reverse=True,
        )
        return candidates[0][0]

    async def create_requirement_set(
        self,
        rfp_id: uuid.UUID,
        version: int,
        items: List[dict],
        source_extraction_run_id: Optional[uuid.UUID] = None,
        is_active: bool = False,
    ) -> dict:
        set_id = str(uuid.uuid4())
        set_dict = {
            "requirement_set_id": set_id,
            "rfp_id": str(rfp_id),
            "version": version,
            "is_active": is_active,
            "item_count": len(items),
            "source_extraction_run_id": (
                str(source_extraction_run_id)
                if source_extraction_run_id is not None
                else None
            ),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._requirement_sets[set_id] = set_dict
        # Assign stable IDs to items so they can be referenced in responses.
        items_with_ids = []
        for item_data in items:
            item_dict = dict(item_data)
            if "id" not in item_dict:
                item_dict["id"] = str(uuid.uuid4())
            items_with_ids.append(item_dict)
        self._requirement_set_items[set_id] = items_with_ids
        if is_active:
            self._rfp_active_set_id[rfp_id] = set_id
        self._rfp_set_versions[rfp_id] = version
        set_dict["items"] = list(items_with_ids)
        return set_dict

    async def get_active_requirement_set(
        self, rfp_id: uuid.UUID
    ) -> Optional[dict]:
        set_id = self._rfp_active_set_id.get(rfp_id)
        if set_id is None:
            return None
        set_dict = self._requirement_sets.get(set_id)
        if set_dict is None:
            return None
        result = dict(set_dict)
        result["items"] = list(self._requirement_set_items.get(set_id, []))
        return result

    async def get_requirement_set_version(
        self, rfp_id: uuid.UUID, version: int
    ) -> Optional[dict]:
        for set_dict in self._requirement_sets.values():
            if (
                set_dict["rfp_id"] == str(rfp_id)
                and set_dict["version"] == version
            ):
                result = dict(set_dict)
                result["items"] = list(
                    self._requirement_set_items.get(result["requirement_set_id"], [])
                )
                return result
        return None

    async def validate_source_requirement(
        self, rfp_id: uuid.UUID, source_requirement_id: uuid.UUID
    ) -> bool:
        for run_id, requirements in self._requirements.items():
            run = self._runs.get(run_id)
            if run is None:
                continue
            if run.rfp_id is None or uuid.UUID(run.rfp_id) != rfp_id:
                continue
            if run.status != "completed":
                continue
            for req in requirements:
                req_id = uuid.uuid5(uuid.NAMESPACE_DNS, req.requirement_key)
                if req_id == source_requirement_id:
                    return True
        return False

    async def bulk_save_requirements(
        self,
        rfp_id: uuid.UUID,
        expected_version: int,
        items: List[dict],
    ) -> dict:
        active_set = await self.get_active_requirement_set(rfp_id)
        if active_set is not None:
            if active_set["version"] != expected_version:
                raise ValueError(
                    f"Stale expected_version {expected_version}; "
                    f"current active version is {active_set['version']}"
                )
        else:
            if expected_version != 0:
                raise ValueError(
                    f"No active requirement set exists for RFP '{rfp_id}'; "
                    f"expected_version must be 0, got {expected_version}"
                )

        new_version = (active_set["version"] if active_set else 0) + 1
        set_id = str(uuid.uuid4())
        set_dict = {
            "requirement_set_id": set_id,
            "rfp_id": str(rfp_id),
            "version": new_version,
            "is_active": False,
            "item_count": len(items),
            "source_extraction_run_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._requirement_sets[set_id] = set_dict
        # Assign stable IDs to items so they can be referenced in responses.
        items_with_ids = []
        for item_data in items:
            item_dict = dict(item_data)
            if "id" not in item_dict:
                item_dict["id"] = str(uuid.uuid4())
            items_with_ids.append(item_dict)
        self._requirement_set_items[set_id] = items_with_ids

        # Deactivate old active set.
        if active_set is not None:
            old_set_id = active_set["requirement_set_id"]
            if old_set_id in self._requirement_sets:
                self._requirement_sets[old_set_id]["is_active"] = False

        # Activate new set.
        set_dict["is_active"] = True
        self._rfp_active_set_id[rfp_id] = set_id
        self._rfp_set_versions[rfp_id] = new_version

        result = dict(set_dict)
        result["items"] = list(items_with_ids)
        return result
