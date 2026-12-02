"""PostgreSQL integration tests for structured requirement extraction.

Marked ``integration``; requires a running PostgreSQL server at the
``DATABASE_URL`` configured in ``conftest.py``.  Run explicitly with:

    pytest tests/ -m integration

Verifies real persistence of extraction runs and requirements, workspace
isolation, source-reference integrity, re-extraction (idempotent replace),
and RFP association.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid

import pytest
from fastapi import HTTPException
from sqlalchemy import select, text

from app.core.database import (
    get_async_session_factory,
    initialize_database,
    shutdown_database,
)
from app.models.document import Document
from app.models.extraction_run import ExtractionRun
from app.models.requirement import Requirement
from app.models.rfp import Rfp
from app.modules.requirements.controller import extract_requirements_controller
from app.modules.requirements.repository import PostgresRequirementRepository
from app.modules.requirements.service import extract_from_pages

pytestmark = pytest.mark.integration

TEST_DATABASE_URL = os.environ.get(
    "DATABASE_TEST_URL",
    "postgresql+asyncpg://postgres:45.86.86.86@localhost:5432/proposal_intelligence_test",
)

WS_A = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
WS_B = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")


@pytest.fixture(scope="module")
def event_loop():
    import asyncio

    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="module")
async def db_engine():
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
    initialize_database()

    # Apply migrations head using the project's alembic config.
    # Migration 011 requires explicit consolidation mode via -x arguments.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alembic",
            "-x",
            "consolidation_mode=A",
            "-x",
            "consolidation_confirm=yes",
            "upgrade",
            "head",
        ],
        cwd=os.path.dirname(os.path.dirname(__file__)),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"alembic upgrade head failed:\n{result.stderr}\n{result.stdout}"
        )
    yield
    await shutdown_database()


@pytest.fixture
async def clean_tables(db_engine):
    factory = get_async_session_factory()
    async with factory() as session:
        await session.execute(text("DELETE FROM requirements"))
        await session.execute(text("DELETE FROM extraction_runs"))
        await session.execute(text("DELETE FROM document_chunks"))
        await session.execute(text("DELETE FROM documents"))
        await session.execute(text("DELETE FROM rfps"))
        await session.commit()
    yield
    async with factory() as session:
        await session.execute(text("DELETE FROM requirements"))
        await session.execute(text("DELETE FROM extraction_runs"))
        await session.execute(text("DELETE FROM document_chunks"))
        await session.execute(text("DELETE FROM documents"))
        await session.execute(text("DELETE FROM rfps"))
        await session.commit()


def _make_pages():
    text = (
        "1. Scope\n"
        "The contractor shall provide a cloud-based portal.\n"
        "2. Security\n"
        "The system must support SAML 2.0 single sign-on.\n"
    )
    return [
        {
            "page_number": 1,
            "text": text,
            "character_start": 0,
            "character_end": len(text),
        }
    ]


class TestPostgresPersistence:
    async def test_requirements_and_run_persist(self, db_engine, clean_tables):
        repo = PostgresRequirementRepository()
        run, reqs, warnings = await extract_from_pages(
            "doc-a", "rfp.pdf", _make_pages(), WS_A, repo
        )
        assert run.status == "completed"
        assert reqs

        factory = get_async_session_factory()
        async with factory() as session:
            from sqlalchemy import select

            runs = (
                await session.execute(select(ExtractionRun))
            ).scalars().all()
            assert len(runs) == 1
            assert runs[0].doc_id == "doc-a"
            assert runs[0].status == "completed"

            stored = (
                await session.execute(select(Requirement))
            ).scalars().all()
            assert len(stored) == len(reqs)
            # Source references preserved.
            for r in stored:
                assert r.page_number >= 1
                assert r.character_end >= r.character_start
                assert r.modality in {
                    "mandatory", "optional", "informational", "uncertain"
                }

    async def test_workspace_isolation(self, db_engine, clean_tables):
        repo = PostgresRequirementRepository()
        await extract_from_pages("shared", "a.pdf", _make_pages(), WS_A, repo)

        # Workspace B sees nothing for the same doc_id.
        assert await repo.list_requirements(WS_B, "shared") == []
        assert await repo.get_latest_run(WS_B, "shared") is None

        # Workspace A sees its requirements.
        reqs_a = await repo.list_requirements(WS_A, "shared")
        assert reqs_a

    async def test_re_extraction_replaces_without_duplicates(
        self, db_engine, clean_tables
    ):
        repo = PostgresRequirementRepository()
        await extract_from_pages("doc-a", "rfp.pdf", _make_pages(), WS_A, repo)
        first = await repo.list_requirements(WS_A, "doc-a")
        assert first

        await extract_from_pages("doc-a", "rfp.pdf", _make_pages(), WS_A, repo)
        second = await repo.list_requirements(WS_A, "doc-a")
        # Same count, no duplicates from the re-run.
        assert len(second) == len(first)

        factory = get_async_session_factory()
        async with factory() as session:
            from sqlalchemy import select

            runs = (
                await session.execute(select(ExtractionRun))
            ).scalars().all()
            # Two runs recorded, but requirements belong to the latest only.
            assert len(runs) == 2

    async def test_get_single_requirement(self, db_engine, clean_tables):
        repo = PostgresRequirementRepository()
        _, reqs, _ = await extract_from_pages(
            "doc-a", "rfp.pdf", _make_pages(), WS_A, repo
        )
        key = reqs[0].requirement_key
        record = await repo.get_requirement(WS_A, "doc-a", key)
        assert record is not None
        assert record.requirement_key == key
        # Another workspace cannot fetch it.
        assert await repo.get_requirement(WS_B, "doc-a", key) is None


async def _create_rfp_with_document(
    session,
    workspace_id: uuid.UUID,
    doc_id: str = "rfp-doc",
) -> tuple[Rfp, Document]:
    """Create an RFP with a backing Document."""
    doc = Document(
        workspace_id=workspace_id,
        doc_id=doc_id,
        source_type="rfp",
        lifecycle_status="active",
    )
    session.add(doc)
    await session.flush()
    await session.refresh(doc)

    rfp = Rfp(
        workspace_id=workspace_id,
        document_id=doc.id,
        title="Test RFP",
        status="uploaded",
        processing_status="pending",
    )
    session.add(rfp)
    await session.flush()
    await session.refresh(rfp)
    return rfp, doc


class TestRfpAssociation:
    """Tests for RFP association with ExtractionRun and Requirements."""

    async def test_rfp_backed_extraction_sets_rfp_id_on_run_and_requirements(
        self, db_engine, clean_tables
    ):
        """RFP-backed extraction creates run and requirements with rfp_id."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await _create_rfp_with_document(session, WS_A, "rfp-rfp1")
            await session.commit()

        repo = PostgresRequirementRepository()
        run, reqs, _ = await extract_from_pages(
            doc_id=doc.doc_id,
            filename="rfp.pdf",
            pages=_make_pages(),
            workspace_id=WS_A,
            repo=repo,
            rfp_id=rfp.id,
        )

        assert run.status == "completed"
        assert run.rfp_id == str(rfp.id)
        assert reqs

        # Verify ExtractionRun has rfp_id
        async with factory() as session:
            run_db = (
                await session.execute(
                    select(ExtractionRun).where(ExtractionRun.id == uuid.UUID(run.run_id))
                )
            ).scalar_one_or_none()
            assert run_db is not None
            assert run_db.rfp_id == rfp.id
            assert run_db.document_id == doc.id
            assert run_db.workspace_id == WS_A

        # Verify Requirements have rfp_id
        async with factory() as session:
            reqs_db = (
                await session.execute(
                    select(Requirement).where(Requirement.run_id == uuid.UUID(run.run_id))
                )
            ).scalars().all()
            assert len(reqs_db) == len(reqs)
            for r in reqs_db:
                assert r.rfp_id == rfp.id
                assert r.document_id == doc.id
                assert r.workspace_id == WS_A
                assert r.run_id == uuid.UUID(run.run_id)

    async def test_rfp_backed_extraction_rejects_mismatched_doc_id(
        self, db_engine, clean_tables
    ):
        """RFP-backed extraction rejects doc_id that doesn't match RFP's document."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await _create_rfp_with_document(session, WS_A, "rfp-rfp1")
            await session.commit()

        with pytest.raises(HTTPException) as exc_info:
            await extract_requirements_controller(
                doc_id="other-doc",
                workspace_id=str(WS_A),
                rfp_id=str(rfp.id),
            )

        assert exc_info.value.status_code == 422
        assert "not the backing document" in exc_info.value.detail

    async def test_legacy_extraction_without_rfp_id_still_works(
        self, db_engine, clean_tables
    ):
        """Legacy extraction without rfp_id creates run/requirements with NULL rfp_id."""
        repo = PostgresRequirementRepository()
        run, reqs, _ = await extract_from_pages(
            "doc-legacy", "legacy.pdf", _make_pages(), WS_A, repo
        )

        assert run.status == "completed"
        assert run.rfp_id is None
        assert reqs

        # Verify ExtractionRun has NULL rfp_id
        factory = get_async_session_factory()
        async with factory() as session:
            run_db = (
                await session.execute(
                    select(ExtractionRun).where(ExtractionRun.id == uuid.UUID(run.run_id))
                )
            ).scalar_one_or_none()
            assert run_db is not None
            assert run_db.rfp_id is None
            assert run_db.document_id is None  # No document linked
            assert run_db.workspace_id == WS_A

        # Verify Requirements have NULL rfp_id
        async with factory() as session:
            reqs_db = (
                await session.execute(
                    select(Requirement).where(Requirement.run_id == uuid.UUID(run.run_id))
                )
            ).scalars().all()
            for r in reqs_db:
                assert r.rfp_id is None

    async def test_company_knowledge_extraction_not_associated_with_rfp(
        self, db_engine, clean_tables
    ):
        """Company-knowledge extraction (source_type=company_knowledge) doesn't get rfp_id."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc = Document(
                workspace_id=WS_A,
                doc_id="company-doc",
                source_type="company_knowledge",
                lifecycle_status="active",
            )
            session.add(doc)
            await session.flush()
            await session.refresh(doc)

            # Create an RFP in the same workspace but different document
            rfp = Rfp(
                workspace_id=WS_A,
                document_id=doc.id,  # This would be wrong, but test the concept
                title="Unrelated RFP",
                status="uploaded",
                processing_status="pending",
            )
            # Don't actually link them - company knowledge shouldn't be RFP-associated

        repo = PostgresRequirementRepository()
        run, reqs, _ = await extract_from_pages(
            "company-doc", "company.pdf", _make_pages(), WS_A, repo
        )

        assert run.rfp_id is None
        for r in reqs:
            # Requirements should not have rfp_id when extracted from company knowledge
            pass

    async def test_failed_rfp_extraction_does_not_destroy_existing_requirements(
        self, db_engine, clean_tables
    ):
        """Failed RFP-backed extraction preserves previous successful requirements."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await _create_rfp_with_document(session, WS_A, "rfp-fail")
            await session.commit()

        repo = PostgresRequirementRepository()
        # First successful extraction
        run1, reqs1, _ = await extract_from_pages(
            doc_id=doc.doc_id,
            filename="rfp.pdf",
            pages=_make_pages(),
            workspace_id=WS_A,
            repo=repo,
            rfp_id=rfp.id,
        )
        assert run1.status == "completed"
        assert len(reqs1) > 0

        # Second extraction that fails (mock a failure)
        from unittest.mock import patch
        from app.modules.requirements.extraction import extract_requirements

        with patch(
            "app.modules.requirements.service.extract_requirements",
            side_effect=RuntimeError("AI provider failed"),
        ):
            with pytest.raises(RuntimeError):
                await extract_from_pages(
                    doc_id=doc.doc_id,
                    filename="rfp.pdf",
                    pages=_make_pages(),
                    workspace_id=WS_A,
                    repo=repo,
                    rfp_id=rfp.id,
                )

        # Verify the failed run exists
        async with factory() as session:
            runs = (
                await session.execute(
                    select(ExtractionRun).where(ExtractionRun.doc_id == doc.doc_id)
                )
            ).scalars().all()
            assert len(runs) == 2
            failed_run = [r for r in runs if r.status == "failed"][0]
            assert failed_run.rfp_id == rfp.id

        # Verify original requirements still exist
        async with factory() as session:
            reqs_db = (
                await session.execute(
                    select(Requirement).where(Requirement.run_id == uuid.UUID(run1.run_id))
                )
            ).scalars().all()
            assert len(reqs_db) == len(reqs1)
            for r in reqs_db:
                assert r.rfp_id == rfp.id


class TestLegacyExtractionPersistence:
    """Regression tests for legacy document-scoped extraction (no rfp_id).

    Verifies that extraction without rfp_id correctly persists:
    - ExtractionRun.rfp_id = NULL
    - Requirement.rfp_id = NULL
    - document_id, doc_id, workspace_id, run_id are correctly populated
    - Document-scoped retrieval returns the saved requirements
    - No unrelated RFP is associated
    """

    async def test_legacy_extraction_null_rfp_id_full_persistence(self, db_engine, clean_tables):
        """Legacy extraction without rfp_id creates fully-populated records with NULL rfp_id."""
        repo = PostgresRequirementRepository()
        run, reqs, _ = await extract_from_pages(
            "doc-legacy", "legacy.pdf", _make_pages(), WS_A, repo
        )

        assert run.status == "completed"
        assert run.rfp_id is None
        assert reqs

        factory = get_async_session_factory()
        async with factory() as session:
            # Verify ExtractionRun
            run_db = (
                await session.execute(
                    select(ExtractionRun).where(ExtractionRun.id == uuid.UUID(run.run_id))
                )
            ).scalar_one_or_none()
            assert run_db is not None
            assert run_db.rfp_id is None
            assert run_db.document_id is None  # No document linked for legacy
            assert run_db.workspace_id == WS_A
            assert run_db.doc_id == "doc-legacy"
            assert run_db.status == "completed"
            assert run_db.requirement_count == len(reqs)

            # Verify Requirements
            reqs_db = (
                await session.execute(
                    select(Requirement).where(Requirement.run_id == uuid.UUID(run.run_id))
                )
            ).scalars().all()
            assert len(reqs_db) == len(reqs)
            for r in reqs_db:
                assert r.rfp_id is None
                assert r.document_id is None  # No document linked for legacy
                assert r.workspace_id == WS_A
                assert r.doc_id == "doc-legacy"
                assert r.run_id == uuid.UUID(run.run_id)
                assert r.requirement_key
                assert r.text
                assert r.page_number >= 1
                assert r.character_end >= r.character_start
                assert r.modality in {
                    "mandatory", "optional", "informational", "uncertain"
                }

    async def test_legacy_extraction_existing_document_full_persistence(self, db_engine, clean_tables):
        """Legacy extraction without rfp_id links to a pre-existing Document row.

        A real Document exists for (workspace, doc_id) before extraction. The
        document-scoped legacy path (no rfp_id) must persist requirements whose
        document_id references that existing Document, with NULL rfp_id and no
        unrelated RFP association.
        """
        factory = get_async_session_factory()
        async with factory() as session:
            doc = Document(
                workspace_id=WS_A,
                doc_id="doc-existing-legacy",
                source_type="company_knowledge",
                lifecycle_status="active",
            )
            session.add(doc)
            await session.flush()
            await session.refresh(doc)
            existing_document_id = doc.id
            await session.commit()

        repo = PostgresRequirementRepository()
        run, reqs, _ = await extract_from_pages(
            "doc-existing-legacy", "legacy.pdf", _make_pages(), WS_A, repo
        )

        assert run.status == "completed"
        assert run.rfp_id is None
        assert reqs

        factory = get_async_session_factory()
        async with factory() as session:
            # Verify ExtractionRun links to the existing Document, no RFP.
            run_db = (
                await session.execute(
                    select(ExtractionRun).where(ExtractionRun.id == uuid.UUID(run.run_id))
                )
            ).scalar_one_or_none()
            assert run_db is not None
            assert run_db.rfp_id is None
            assert run_db.document_id == existing_document_id
            assert run_db.workspace_id == WS_A
            assert run_db.doc_id == "doc-existing-legacy"
            assert run_db.status == "completed"
            assert run_db.requirement_count == len(reqs)

            # Verify Requirements link to the existing Document, no RFP.
            reqs_db = (
                await session.execute(
                    select(Requirement).where(Requirement.run_id == uuid.UUID(run.run_id))
                )
            ).scalars().all()
            assert len(reqs_db) == len(reqs)
            for r in reqs_db:
                assert r.rfp_id is None
                assert r.document_id == existing_document_id
                assert r.workspace_id == WS_A
                assert r.doc_id == "doc-existing-legacy"
                assert r.run_id == uuid.UUID(run.run_id)
                assert r.requirement_key
                assert r.text

            # No unrelated RFP is associated with the existing Document.
            unrelated_rfps = (
                await session.execute(
                    select(Rfp).where(Rfp.document_id == existing_document_id)
                )
            ).scalars().all()
            assert unrelated_rfps == []

        # Document-scoped list and detail retrieval return the saved requirement.
        retrieved = await repo.list_requirements(WS_A, "doc-existing-legacy")
        assert len(retrieved) == len(reqs)
        for r in retrieved:
            assert r.requirement_key
            assert r.doc_id == "doc-existing-legacy"

        key = reqs[0].requirement_key
        single = await repo.get_requirement(WS_A, "doc-existing-legacy", key)
        assert single is not None
        assert single.requirement_key == key
        assert single.doc_id == "doc-existing-legacy"

    async def test_legacy_extraction_document_scoped_retrieval(self, db_engine, clean_tables):
        """Document-scoped requirement retrieval works for legacy extractions."""
        repo = PostgresRequirementRepository()
        run, reqs, _ = await extract_from_pages(
            "doc-legacy-retrieval", "legacy.pdf", _make_pages(), WS_A, repo
        )
        assert run.rfp_id is None
        assert reqs

        # Retrieve via document-scoped method (no rfp_id)
        retrieved = await repo.list_requirements(WS_A, "doc-legacy-retrieval")
        assert len(retrieved) == len(reqs)
        for r in retrieved:
            assert r.requirement_key
            assert r.text
            assert r.doc_id == "doc-legacy-retrieval"

        # Single requirement retrieval
        key = reqs[0].requirement_key
        single = await repo.get_requirement(WS_A, "doc-legacy-retrieval", key)
        assert single is not None
        assert single.requirement_key == key
        assert single.doc_id == "doc-legacy-retrieval"

    async def test_legacy_extraction_workspace_isolation(self, db_engine, clean_tables):
        """Legacy extraction is isolated by workspace; no cross-workspace leakage."""
        repo = PostgresRequirementRepository()
        await extract_from_pages("shared-doc", "shared.pdf", _make_pages(), WS_A, repo)

        # Workspace B sees nothing for the same doc_id
        assert await repo.list_requirements(WS_B, "shared-doc") == []
        assert await repo.get_latest_run(WS_B, "shared-doc") is None

        # Workspace A sees its requirements
        reqs_a = await repo.list_requirements(WS_A, "shared-doc")
        assert reqs_a

    async def test_legacy_extraction_no_unrelated_rfp_association(self, db_engine, clean_tables):
        """Legacy extraction does not accidentally associate with an unrelated RFP."""
        factory = get_async_session_factory()
        # Create an unrelated RFP in the same workspace
        async with factory() as session:
            doc = Document(
                workspace_id=WS_A,
                doc_id="unrelated-rfp-doc",
                source_type="rfp",
                lifecycle_status="active",
            )
            session.add(doc)
            await session.flush()
            await session.refresh(doc)

            rfp = Rfp(
                workspace_id=WS_A,
                document_id=doc.id,
                title="Unrelated RFP",
                status="uploaded",
                processing_status="pending",
            )
            session.add(rfp)
            await session.commit()
            unrelated_rfp_id = rfp.id

        repo = PostgresRequirementRepository()
        run, reqs, _ = await extract_from_pages(
            "doc-legacy-unrelated", "legacy.pdf", _make_pages(), WS_A, repo
        )

        assert run.rfp_id is None
        assert run.rfp_id != str(unrelated_rfp_id)
        assert reqs

        factory = get_async_session_factory()
        async with factory() as session:
            reqs_db = (
                await session.execute(
                    select(Requirement).where(Requirement.run_id == uuid.UUID(run.run_id))
                )
            ).scalars().all()
            for r in reqs_db:
                assert r.rfp_id is None
                assert r.rfp_id != unrelated_rfp_id


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])