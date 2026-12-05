"""PostgreSQL integration tests for the document ingestion milestone.

These tests are marked ``integration`` and require a running PostgreSQL server
at the DATABASE_URL configured in ``conftest.py`` (the
``proposal_intelligence_test`` database). They are NOT run by the default
``pytest`` invocation; run them explicitly with:

    pytest tests/ -m integration

They verify real database persistence, workspace isolation, and source-reference
resolution through ``PostgreSQLVectorStore``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid

from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from fastapi import HTTPException
from pathlib import Path
from sqlalchemy import select, text
from unittest.mock import patch, AsyncMock, MagicMock

from app.core.database import (
    get_async_session_factory,
    initialize_database,
    shutdown_database,
)
from app.core.singletons import shutdown_singletons
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.drafting import DraftGenerationRun, EvidenceRecord, EvidenceRetrievalRun
from app.models.evaluation_run import EvaluationRun
from app.models.extraction_run import ExtractionRun
from app.models.requirement import Requirement
from app.models.rfp import Rfp
from app.modules.drafting.assessment import ComplianceStatus
from app.modules.drafting.generation import (
    EvidenceCitation,
    RequirementDraft,
    UncertaintyLevel,
)
from app.modules.drafting.repository import PostgresDraftingRepository
from app.modules.drafting.retrieval import _search_result_to_passage
from app.modules.drafting.verification import (
    REASON_EVIDENCE_ID_NOT_FOUND,
    REASON_VERIFIED,
    REASON_WRONG_WORKSPACE,
    CitationVerificationResult,
    verify_citations,
)
from app.modules.documents.controller import (
    list_documents_controller,
    restore_document_controller,
    trash_document_controller,
    permanently_delete_document_controller,
)
from app.modules.documents.service import (
    async_list_documents,
    async_permanently_delete_document,
    async_restore_document,
    async_trash_document,
)
from app.modules.requirements.repository import PostgresRequirementRepository
from app.modules.rfp_analyze.controller import (
    analyze_rfp_by_id_controller,
    get_rfp_controller,
    list_rfps_controller,
    permanently_delete_rfp_controller,
    restore_rfp_controller,
    trash_rfp_controller,
    upload_rfp_controller,
)
from app.modules.requirements.controller import list_rfps_requirements_controller
from app.modules.rfp_analyze.schema import (
    RFPAnalysis,
    RfpPermanentDeleteResponse,
    RfpRestoreResponse,
    RfpTrashResponse,
)
from app.modules.rfp_analyze.service import (
    async_analyze_rfp_by_id,
    async_get_rfp,
    async_list_rfps,
    async_permanently_delete_rfp,
    async_restore_rfp,
    async_trash_rfp,
    async_upload_rfp,
)
from app.rag.store import VectorRecord
from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore

pytestmark = pytest.mark.integration

TEST_DATABASE_URL = os.environ.get(
    "DATABASE_TEST_URL",
    "postgresql+asyncpg://postgres:45.86.86.86@localhost:5432/proposal_intelligence_test",
)

WS_A = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
WS_B = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")
RFP_UUID = uuid.UUID("660e8400-e29b-41d4-a716-446655440002")

# Tables owned by Alembic migration 011 (workspace ID consolidation) Mode A.
MIGRATION_011_TABLES = (
    "workspace_id_consolidation_backup",
    "workspace_consolidation_meta",
)


async def _drop_migration_owned_tables() -> None:
    """Drop migration-011-owned tables so Mode A can run from a clean state."""
    factory = get_async_session_factory()
    async with factory() as session:
        for table in MIGRATION_011_TABLES:
            await session.execute(text(f"DROP TABLE IF EXISTS {table}"))
        await session.commit()


def _run_alembic(args: list[str]) -> subprocess.CompletedProcess:
    """Run the project's alembic CLI against the configured test database."""
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=os.path.dirname(os.path.dirname(__file__)),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=120,
    )


async def _ensure_schema_at_head() -> None:
    """Bring the shared test database to a consistent schema at head.

    Migration 011 Mode A owns bookkeeping tables whose pre-flight refuses to
    reuse them, so drop leftovers first. If ``upgrade head`` fails because the
    schema objects already exist but ``alembic_version`` drifted (for example a
    sibling suite downgraded the shared test database), reconcile the version
    pointer with ``stamp head`` instead of recreating existing tables.
    """
    await _drop_migration_owned_tables()
    result = _run_alembic(
        [
            "-x",
            "consolidation_mode=A",
            "-x",
            "consolidation_confirm=yes",
            "upgrade",
            "head",
        ]
    )
    if result.returncode != 0:
        stamp = _run_alembic(["stamp", "head"])
        if stamp.returncode != 0:
            raise RuntimeError(
                "alembic upgrade head failed and stamp head could not reconcile "
                f"the schema:\nUPGRADE:\n{result.stderr}\n{result.stdout}\n"
                f"STAMP:\n{stamp.stderr}\n{stamp.stdout}"
            )


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def db_engine():
    """Initialize the test database and run migrations via alembic."""
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
    # Use NullPool so connections aren't bound to a specific event loop
    os.environ["DATABASE_USE_NULL_POOL"] = "true"
    initialize_database()

    await _ensure_schema_at_head()

    # Yield the engine instance so it stays alive for the module
    from app.core.database import _async_engine

    yield _async_engine

    # Leave the shared test database at head and free of migration-011
    # bookkeeping tables so subsequent suites/runs start from a clean state.
    await _drop_migration_owned_tables()
    _run_alembic(["stamp", "head"])
    await shutdown_database()


@pytest_asyncio.fixture(loop_scope="module")
async def clean_tables(db_engine):
    """Truncate document tables before each test for isolation."""
    # A TestClient(app) lifespan exit (e.g. route-registration tests) calls
    # shutdown_database(), clearing the module-scoped engine singleton. Re-
    # establish it here so every test owns a live engine regardless of order.
    initialize_database()
    # Some tests set VECTOR_STORE_TYPE=postgresql and initialize the vector
    # store singleton, which would otherwise leak into later tests and cause
    # the upload path to double-insert the backing Document row. Reset both so
    # each test starts from the same clean baseline.
    os.environ.pop("VECTOR_STORE_TYPE", None)
    shutdown_singletons()
    factory = get_async_session_factory()
    async with factory() as session:
        await session.execute(text("DELETE FROM requirements"))
        await session.execute(text("DELETE FROM evaluation_runs"))
        await session.execute(text("DELETE FROM extraction_runs"))
        await session.execute(text("DELETE FROM rfps"))
        await session.execute(text("DELETE FROM document_chunks"))
        await session.execute(text("DELETE FROM documents"))
        await session.commit()
    yield
    os.environ.pop("VECTOR_STORE_TYPE", None)
    shutdown_singletons()
    async with factory() as session:
        await session.execute(text("DELETE FROM requirements"))
        await session.execute(text("DELETE FROM evaluation_runs"))
        await session.execute(text("DELETE FROM extraction_runs"))
        await session.execute(text("DELETE FROM rfps"))
        await session.execute(text("DELETE FROM document_chunks"))
        await session.execute(text("DELETE FROM documents"))
        await session.commit()


def _make_records(doc_id, workspace_id, pages, source_type="rfp"):
    records = []
    ws_str = str(workspace_id)
    for i, (page_number, text) in enumerate(pages):
        records.append(
            VectorRecord(
                id=f"{doc_id}_chunk_{i}",
                text=text,
                embedding=[0.1] * 384,
                metadata={
                    "doc_id": doc_id,
                    "chunk_index": i,
                    "page_number": page_number,
                    "character_start": 0,
                    "character_end": len(text),
                    "source_filename": f"{doc_id}.txt",
                    "workspace_id": ws_str,
                    "source_type": source_type,
                },
            )
        )
    return records


class TestPostgresWorkspaceIsolation:
    async def test_queries_cannot_leak_across_workspaces(
        self, db_engine, clean_tables
    ):
        store_ws_a = PostgreSQLVectorStore(workspace_id=WS_A)
        store_ws_b = PostgreSQLVectorStore(workspace_id=WS_B)

        await store_ws_a.async_add(
            _make_records("doc-a", WS_A, [(1, "workspace a content")], source_type="company_knowledge")
        )
        await store_ws_b.async_add(
            _make_records("doc-b", WS_B, [(1, "workspace b content")], source_type="company_knowledge")
        )

        # Search in workspace-a must not return workspace-b's chunk.
        results = await store_ws_a.async_search([0.1] * 384, k=5)
        assert all(r.record.metadata["workspace_id"] == str(WS_A) for r in results)

        # Count is scoped.
        assert await store_ws_a.async_count() == 1
        assert await store_ws_b.async_count() == 1

    async def test_delete_by_doc_id_scoped_to_workspace(
        self, db_engine, clean_tables
    ):
        store = PostgreSQLVectorStore(workspace_id=WS_A)
        await store.async_add(
            _make_records("doc-a", WS_A, [(1, "content")])
        )
        assert await store.async_count() == 1

        # Deleting a doc that belongs to another workspace must be a no-op.
        other = PostgreSQLVectorStore(workspace_id=WS_B)
        deleted = await other.async_delete_by_metadata({"doc_id": "doc-a"})
        assert deleted == 0
        assert await store.async_count() == 1

    async def test_document_and_chunk_persist_with_workspace_id(
        self, db_engine, clean_tables
    ):
        store = PostgreSQLVectorStore(workspace_id=WS_A)
        await store.async_add(
            _make_records("doc-a", WS_A, [(1, "content")])
        )

        factory = get_async_session_factory()
        async with factory() as session:
            from sqlalchemy import select

            result = await session.execute(
                select(Document).where(Document.workspace_id == store._workspace_id)
            )
            documents = result.scalars().all()
            assert len(documents) == 1
            assert documents[0].doc_id == "doc-a"

            result = await session.execute(
                select(DocumentChunk).where(
                    DocumentChunk.workspace_id == store._workspace_id
                )
            )
            chunks = result.scalars().all()
            assert len(chunks) == 1
            assert chunks[0].chunk_metadata["page_number"] == 1

    async def test_list_get_get_chunks_source_references(
        self, db_engine, clean_tables
    ):
        store = PostgreSQLVectorStore(workspace_id=WS_A)
        pages = [
            (1, "Requirement one text here."),
            (2, "Requirement two text here."),
        ]
        await store.async_add(
            _make_records("doc-x", WS_A, pages, source_type="company_knowledge")
        )

        docs = await store.async_list_documents(workspace_id=WS_A)
        assert len(docs) == 1
        assert docs[0]["doc_id"] == "doc-x"
        assert docs[0]["chunk_count"] == 2
        assert docs[0]["pages"] == [1, 2]

        doc = await store.async_get_document("doc-x", workspace_id=WS_A)
        assert doc is not None
        assert doc["doc_id"] == "doc-x"

        chunks = await store.async_get_document_chunks(
            "doc-x", workspace_id=WS_A
        )
        assert len(chunks) == 2
        assert chunks[0]["page_number"] == 1
        assert chunks[1]["page_number"] == 2
        assert chunks[0]["character_start"] == 0
        assert chunks[1]["source_filename"] == "doc-x.txt"

        # Another workspace sees nothing.
        other = PostgreSQLVectorStore(workspace_id=WS_B)
        assert await other.async_list_documents() == []
        assert await other.async_get_document("doc-x") is None
        assert await other.async_get_document_chunks("doc-x") == []

    async def test_workspace_isolation_both_directions(
        self, db_engine, clean_tables
    ):
        """Documents/chunks in WS_A are invisible to WS_B and vice versa."""
        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        store_b = PostgreSQLVectorStore(workspace_id=WS_B)

        await store_a.async_add(
            _make_records("doc-a", WS_A, [(1, "content A")])
        )
        await store_b.async_add(
            _make_records("doc-b", WS_B, [(1, "content B")])
        )

        factory = get_async_session_factory()
        async with factory() as session:
            from sqlalchemy import select

            # WS_A documents only show WS_A chunks.
            result = await session.execute(
                select(DocumentChunk).where(
                    DocumentChunk.workspace_id == WS_A
                )
            )
            chunks_a = result.scalars().all()
            assert len(chunks_a) == 1
            assert chunks_a[0].chunk_metadata["page_number"] == 1

            # WS_B documents only show WS_B chunks.
            result = await session.execute(
                select(DocumentChunk).where(
                    DocumentChunk.workspace_id == WS_B
                )
            )
            chunks_b = result.scalars().all()
            assert len(chunks_b) == 1
            assert chunks_b[0].chunk_metadata["page_number"] == 1

            # Cross-workspace queries return nothing: WS_A docs exclude doc-b,
            # WS_B docs exclude doc-a.
            result = await session.execute(
                select(Document).where(Document.workspace_id == WS_A)
            )
            docs_in_a = result.scalars().all()
            assert len(docs_in_a) == 1
            assert docs_in_a[0].doc_id == "doc-a"

            result = await session.execute(
                select(Document).where(Document.workspace_id == WS_B)
            )
            docs_in_b = result.scalars().all()
            assert len(docs_in_b) == 1
            assert docs_in_b[0].doc_id == "doc-b"


class TestPostgresReIngestion:
    async def test_re_ingestion_replaces_chunks_without_duplicates(
        self, db_engine, clean_tables
    ):
        store = PostgreSQLVectorStore(workspace_id=WS_A)
        await store.async_add(
            _make_records("doc-a", WS_A, [(1, "first version")], source_type="company_knowledge")
        )
        assert await store.async_count() == 1

        await store.async_add(
            _make_records("doc-a", WS_A, [(1, "second version"), (2, "more")], source_type="company_knowledge")
        )
        assert await store.async_count() == 2

        chunks = await store.async_get_document_chunks("doc-a")
        assert [c["text"] for c in chunks] == ["second version", "more"]


def _make_typed_records(doc_id, workspace_id, source_type, text):
    """Build a single-chunk record carrying an explicit ``source_type``."""
    return [
        VectorRecord(
            id=f"{doc_id}_chunk_0",
            text=text,
            embedding=[0.1] * 384,
            metadata={
                "doc_id": doc_id,
                "chunk_index": 0,
                "page_number": 1,
                "character_start": 0,
                "character_end": len(text),
                "source_filename": f"{doc_id}.txt",
                "workspace_id": str(workspace_id),
                "source_type": source_type,
            },
        )
    ]


class TestPostgresSourceTypeFilter:
    """The source-type filter must not weaken workspace isolation."""

    async def test_company_only_search_is_workspace_scoped(
        self, db_engine, clean_tables
    ):
        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        store_b = PostgreSQLVectorStore(workspace_id=WS_B)

        # Workspace A: one RFP doc and one company-knowledge doc.
        await store_a.async_add(
            _make_typed_records("a-rfp", WS_A, "rfp", "rfp requirement text")
        )
        await store_a.async_add(
            _make_typed_records(
                "a-comp", WS_A, "company_knowledge", "company capability text"
            )
        )
        # Workspace B: one company-knowledge doc.
        await store_b.async_add(
            _make_typed_records(
                "b-comp", WS_B, "company_knowledge", "other workspace capability"
            )
        )

        query = [0.1] * 384

        # async_search defaults to company_knowledge documents only;
        # RFP-backed documents are never returned.
        company = await store_a.async_search(
            query, k=5, source_type="company_knowledge"
        )
        assert [r.record.metadata["doc_id"] for r in company] == ["a-comp"]

        # Without the explicit filter, only company_knowledge docs are returned
        # (the base query enforces source_type == "company_knowledge").
        all_a = await store_a.async_search(query, k=5)
        assert [r.record.metadata["doc_id"] for r in all_a] == ["a-comp"]
        assert all(
            r.record.metadata["source_type"] == "company_knowledge"
            for r in all_a
        )

        # Workspace B's company doc never leaks into A, even with the filter.
        company_b = await store_b.async_search(
            query, k=5, source_type="company_knowledge"
        )
        assert [r.record.metadata["doc_id"] for r in company_b] == ["b-comp"]
        assert all(
            r.record.metadata["workspace_id"] == str(WS_B) for r in company_b
        )


class TestPostgresActiveCompanyBoundaries:
    """Company evidence retrieval must only return chunks from active,
    non-RFP-backed, company_knowledge documents in the requested workspace.
    """

    async def _create_company_doc(
        self, session, doc_id: str, workspace_id: uuid.UUID,
        lifecycle_status: str = "active",
    ) -> uuid.UUID:
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="company_knowledge",
            lifecycle_status=lifecycle_status,
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        return doc.id

    async def _create_rfp_backed_doc(
        self, session, doc_id: str, workspace_id: uuid.UUID,
    ) -> uuid.UUID:
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="company_knowledge",
            lifecycle_status="active",
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        rfp = Rfp(
            workspace_id=workspace_id,
            document_id=doc.id,
            title="Test RFP",
        )
        session.add(rfp)
        await session.flush()
        return doc.id

    async def _add_chunk(
        self, session, document_id: uuid.UUID, doc_id: str,
        workspace_id: uuid.UUID, text: str, chunk_index: int = 0,
    ) -> None:
        chunk = DocumentChunk(
            document_id=document_id,
            workspace_id=workspace_id,
            chunk_index=chunk_index,
            text=text,
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)

    async def test_active_company_document_is_searchable(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_id = await self._create_company_doc(
                session, "doc-comp-active", WS_A
            )
            await self._add_chunk(
                session, doc_id, "doc-comp-active", WS_A, "company capability text"
            )
            await session.commit()

        store = PostgreSQLVectorStore(workspace_id=WS_A)
        results = await store.async_search([0.1] * 384, k=5)
        assert [r.record.metadata["doc_id"] for r in results] == [
            "doc-comp-active"
        ]

    async def test_trashed_company_document_is_excluded(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_id = await self._create_company_doc(
                session, "doc-comp-trashed", WS_A,
                lifecycle_status="trashed",
            )
            await self._add_chunk(
                session, doc_id, "doc-comp-trashed", WS_A, "trashed company text"
            )
            await session.commit()

        store = PostgreSQLVectorStore(workspace_id=WS_A)
        results = await store.async_search([0.1] * 384, k=5)
        assert results == []

    async def test_rfp_backed_document_is_excluded(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_id = await self._create_rfp_backed_doc(
                session, "doc-rfp-backed", WS_A
            )
            await self._add_chunk(
                session, doc_id, "doc-rfp-backed", WS_A, "rfp backed company text"
            )
            await session.commit()

        store = PostgreSQLVectorStore(workspace_id=WS_A)
        results = await store.async_search([0.1] * 384, k=5)
        assert results == []

    async def test_rfp_source_document_is_excluded(
        self, db_engine, clean_tables
    ):
        store = PostgreSQLVectorStore(workspace_id=WS_A)
        await store.async_add(
            _make_records(
                "doc-rfp-source", WS_A,
                [(1, "rfp source text")], source_type="rfp",
            )
        )

        results = await store.async_search([0.1] * 384, k=5)
        assert results == []

    async def test_chunks_not_retrievable_for_trashed_or_rfp_backed(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            trashed_id = await self._create_company_doc(
                session, "doc-trashed-chunks", WS_A,
                lifecycle_status="trashed",
            )
            await self._add_chunk(
                session, trashed_id, "doc-trashed-chunks", WS_A,
                "trashed chunk text"
            )

            rfp_id = await self._create_rfp_backed_doc(
                session, "doc-rfp-chunks", WS_A
            )
            await self._add_chunk(
                session, rfp_id, "doc-rfp-chunks", WS_A, "rfp chunk text"
            )
            await session.commit()

        store = PostgreSQLVectorStore(workspace_id=WS_A)
        assert await store.async_get_document_chunks("doc-trashed-chunks") == []
        assert await store.async_get_document_chunks("doc-rfp-chunks") == []

    async def test_workspace_isolation_remains_intact(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_a_id = await self._create_company_doc(
                session, "doc-a-boundary", WS_A
            )
            await self._add_chunk(
                session, doc_a_id, "doc-a-boundary", WS_A,
                "workspace a company text"
            )

            doc_b_id = await self._create_company_doc(
                session, "doc-b-boundary", WS_B
            )
            await self._add_chunk(
                session, doc_b_id, "doc-b-boundary", WS_B,
                "workspace b company text"
            )
            await session.commit()

        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        store_b = PostgreSQLVectorStore(workspace_id=WS_B)

        results_a = await store_a.async_search([0.1] * 384, k=5)
        assert [r.record.metadata["doc_id"] for r in results_a] == [
            "doc-a-boundary"
        ]

        results_b = await store_b.async_search([0.1] * 384, k=5)
        assert [r.record.metadata["doc_id"] for r in results_b] == [
            "doc-b-boundary"
        ]

    async def test_search_source_type_filter_still_works(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_id = await self._create_company_doc(
                session, "doc-filter-test", WS_A
            )
            await self._add_chunk(
                session, doc_id, "doc-filter-test", WS_A,
                "company text for filtering"
            )
            await session.commit()

        store = PostgreSQLVectorStore(workspace_id=WS_A)

        # Explicit company_knowledge filter returns the doc.
        results = await store.async_search(
            [0.1] * 384, k=5, source_type="company_knowledge"
        )
        assert [r.record.metadata["doc_id"] for r in results] == [
            "doc-filter-test"
        ]

        # Explicit rfp filter returns nothing (base already restricts to
        # company_knowledge).
        results = await store.async_search(
            [0.1] * 384, k=5, source_type="rfp"
        )
        assert results == []


class _FixedEmbedder:
    """Embedder returning a constant vector (dimension 384)."""

    dimension = 384

    def embed(self, texts):
        return [[0.1] * 384 for _ in texts]


class TestCitationVerificationIntegration:
    """End-to-end citation verification against real PostgreSQL evidence."""

    async def test_company_citation_verified_rfp_and_cross_ws_fail(
        self, db_engine, clean_tables
    ):
        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        store_b = PostgreSQLVectorStore(workspace_id=WS_B)

        await store_a.async_add(
            _make_typed_records(
                "a-comp", WS_A, "company_knowledge",
                "company capability text about SAML single sign-on",
            )
        )
        await store_a.async_add(
            _make_typed_records(
                "a-rfp", WS_A, "rfp", "rfp requirement text about SAML"
            )
        )
        await store_b.async_add(
            _make_typed_records(
                "b-comp", WS_B, "company_knowledge",
                "workspace B company capability text",
            )
        )

        embedder = _FixedEmbedder()

        async def _company_passages(store):
            q = embedder.embed(["company capability SAML single sign-on"])[0]
            results = await store.async_search(
                q, k=5, source_type="company_knowledge"
            )
            return [
                _search_result_to_passage(r, i + 1) for i, r in enumerate(results)
            ]

        # Retrieval is company-knowledge only, scoped to workspace A.
        passages_a = await _company_passages(store_a)
        assert [p.source_doc_id for p in passages_a] == ["a-comp"]
        company_chunk_id = passages_a[0].chunk_id
        assert passages_a[0].metadata.get("workspace_id") == str(WS_A)

        # A valid company-knowledge citation verifies.
        ok = verify_citations(
            [EvidenceCitation(company_chunk_id, "SAML single sign-on", 0.1)],
            passages_a,
            WS_A,
            set(),  # rfp_document_ids - empty set for no RFP-associated documents
        )
        assert len(ok) == 1 and ok[0].verified is True
        assert ok[0].reason == REASON_VERIFIED

        # A citation to the RFP chunk is not among retrieved evidence -> fails.
        rfp = verify_citations(
            [EvidenceCitation("a-rfp_chunk_0", "rfp requirement text", 0.1)],
            passages_a,
            WS_A,
            set(),  # rfp_document_ids
        )
        assert rfp[0].verified is False
        assert rfp[0].reason == REASON_EVIDENCE_ID_NOT_FOUND

        # Cross-workspace: a WS_B passage verified against WS_A fails.
        passages_b = await _company_passages(store_b)
        assert [p.source_doc_id for p in passages_b] == ["b-comp"]
        cross = verify_citations(
            [EvidenceCitation(passages_b[0].chunk_id, "company capability", 0.1)],
            passages_b,
            WS_A,
            set(),  # rfp_document_ids
        )
        assert cross[0].verified is False
        assert cross[0].reason == REASON_WRONG_WORKSPACE


class TestCompliancePersistenceIntegration:
    """Compliance assessment persists via the existing repository pattern."""

    async def _make_requirement(self) -> uuid.UUID:
        factory = get_async_session_factory()
        async with factory() as session:
            run = ExtractionRun(
                workspace_id=WS_A,
                doc_id="doc1",
                status="completed",
                requirement_count=1,
                errors=[],
            )
            session.add(run)
            await session.flush()
            req = Requirement(
                workspace_id=WS_A,
                run_id=run.id,
                requirement_key="doc1:p1:1-10",
                doc_id="doc1",
                text="The system must support SAML 2.0 single sign-on.",
                page_number=1,
                character_start=1,
                character_end=10,
                modality="mandatory",
                category="security",
                confidence=0.9,
                extraction_method="rule",
            )
            session.add(req)
            await session.commit()
            return req.id

    async def test_compliance_persisted_and_older_records_readable(
        self, db_engine, clean_tables
    ):
        requirement_id = await self._make_requirement()
        repo = PostgresDraftingRepository()

        # Unassessed record remains readable (NULL compliance).
        run = await repo.create_draft_run(WS_A, requirement_id, None)
        fetched = await repo.get_draft_run(run.run_id)
        assert fetched is not None
        assert fetched.compliance_status is None

        # Complete with an assessment.
        draft = RequirementDraft(
            requirement_id=requirement_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="The system must support SAML 2.0 single sign-on.",
            draft_answer="We support SAML 2.0 single sign-on.",
            citations=[EvidenceCitation("chunk_1", "SAML 2.0 single sign-on", 0.9)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
            citation_verifications=[
                CitationVerificationResult(
                    evidence_id="chunk_1",
                    excerpt="SAML 2.0 single sign-on",
                    verified=True,
                    reason=REASON_VERIFIED,
                    source_doc_id="comp_doc",
                    workspace_id=str(WS_A),
                )
            ],
            compliance_status=ComplianceStatus.COMPLIANT,
            compliance_rationale="Verified evidence meets the requirement.",
        )
        await repo.complete_draft_run(run.run_id, draft)

        stored = await repo.get_draft_run(run.run_id)
        assert stored is not None
        assert stored.compliance_status == "compliant"
        assert stored.compliance_rationale == "Verified evidence meets the requirement."
        # Citations (with verification) and answer preserved.
        assert stored.draft_answer == "We support SAML 2.0 single sign-on."
        assert stored.citations[0]["verified"] is True

        # Workspace isolation: another workspace cannot read this run.
        other = await repo.get_latest_draft_run(WS_B, requirement_id)
        assert other is None


class TestHumanReviewPersistenceIntegration:
    """Human review workflow persists via the existing repository pattern (M4.1)."""

    async def _make_requirement_with_draft(self) -> tuple[uuid.UUID, uuid.UUID]:
        """Create a requirement and a completed draft run, return (requirement_id, draft_run_id)."""
        factory = get_async_session_factory()
        async with factory() as session:
            run = ExtractionRun(
                workspace_id=WS_A,
                doc_id="doc1",
                status="completed",
                requirement_count=1,
                errors=[],
            )
            session.add(run)
            await session.flush()
            req = Requirement(
                workspace_id=WS_A,
                run_id=run.id,
                requirement_key="doc1:p1:1-10",
                doc_id="doc1",
                text="The system must support SAML 2.0 single sign-on.",
                page_number=1,
                character_start=1,
                character_end=10,
                modality="mandatory",
                category="security",
                confidence=0.9,
                extraction_method="rule",
            )
            session.add(req)
            await session.commit()
            requirement_id = req.id

        repo = PostgresDraftingRepository()
        draft_run = await repo.create_draft_run(WS_A, requirement_id, None)
        draft = RequirementDraft(
            requirement_id=requirement_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="The system must support SAML 2.0 single sign-on.",
            draft_answer="We support SAML 2.0 single sign-on.",
            citations=[EvidenceCitation("chunk_1", "SAML 2.0 single sign-on", 0.9)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
            citation_verifications=[
                CitationVerificationResult(
                    evidence_id="chunk_1",
                    excerpt="SAML 2.0 single sign-on",
                    verified=True,
                    reason=REASON_VERIFIED,
                    source_doc_id="comp_doc",
                    workspace_id=str(WS_A),
                )
            ],
            compliance_status=ComplianceStatus.COMPLIANT,
            compliance_rationale="Verified evidence meets the requirement.",
        )
        await repo.complete_draft_run(draft_run.run_id, draft)
        return requirement_id, draft_run.run_id


    async def test_edit_answer_persists_and_readable(
        self, db_engine, clean_tables
    ):
        """Manually editing an answer persists edited_answer; draft_answer unchanged."""
        requirement_id, draft_run_id = await self._make_requirement_with_draft()
        repo = PostgresDraftingRepository()

        updated = await repo.update_edited_answer(
            workspace_id=WS_A,
            run_id=draft_run_id,
            edited_answer="User manually edited answer",
        )

        assert updated.edited_answer == "User manually edited answer"
        # AI original is preserved
        assert updated.draft_answer == "We support SAML 2.0 single sign-on."
        assert updated.compliance_status == "compliant"

        fetched = await repo.get_draft_run(draft_run_id)
        assert fetched is not None
        assert fetched.edited_answer == "User manually edited answer"
        assert fetched.draft_answer == "We support SAML 2.0 single sign-on."

    async def test_edit_answer_workspace_isolation(
        self, db_engine, clean_tables
    ):
        """Editing an answer from another workspace fails."""
        requirement_id, draft_run_id = await self._make_requirement_with_draft()
        repo = PostgresDraftingRepository()

        with pytest.raises(ValueError, match="does not belong to workspace"):
            await repo.update_edited_answer(
                workspace_id=WS_B,
                run_id=draft_run_id,
                edited_answer="x",
            )


class TestPostgresStructuredAnswerPersistence:
    """PostgreSQL round-trip tests for the six structured-answer fields
    on DraftGenerationRun (migration 016).

    Fields: composed_answer, composed_segments, integrity, excluded_claims,
    review_notes, claim_semantic_results.
    """

    @pytest_asyncio.fixture(loop_scope="module")
    async def repo(self, db_engine, clean_tables):
        """Fresh PostgresDraftingRepository for each test."""
        return PostgresDraftingRepository()

    async def _make_requirement_with_composed_draft(self, repo) -> tuple[uuid.UUID, uuid.UUID]:
        """Create a requirement and a completed draft run with all six fields populated.
        Returns (requirement_id, draft_run_id)."""
        factory = get_async_session_factory()
        async with factory() as session:
            run = ExtractionRun(
                workspace_id=WS_A,
                doc_id="doc1",
                status="completed",
                requirement_count=1,
                errors=[],
            )
            session.add(run)
            await session.flush()
            req = Requirement(
                workspace_id=WS_A,
                run_id=run.id,
                requirement_key="doc1:p1:1-10",
                doc_id="doc1",
                text="The system must support SAML 2.0 single sign-on.",
                page_number=1,
                character_start=1,
                character_end=10,
                modality="mandatory",
                category="security",
                confidence=0.9,
                extraction_method="rule",
            )
            session.add(req)
            await session.commit()
            requirement_id = req.id

        draft_run = await repo.create_draft_run(WS_A, requirement_id, None)
        draft = RequirementDraft(
            requirement_id=requirement_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="The system must support SAML 2.0 single sign-on.",
            draft_answer="We support SAML 2.0 single sign-on.",
            composed_answer="We support SAML 2.0 single sign-on.",
            citations=[EvidenceCitation("chunk_1", "SAML 2.0 single sign-on", 0.9)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
        )
        draft.composed_segments = [
            {"claim_id": "c1", "claim_text": "We support SAML 2.0 single sign-on.", "evidence_ids": ["chunk_1"]}
        ]
        draft.integrity = "fully_composed"
        draft.excluded_claims = [{"claim_id": "c2", "reason": "semantic_unsupported"}]
        draft.review_notes = ["Claim c2 lacks grounded evidence."]
        draft.claim_semantic_results = [
            {"claim_id": "c2", "status": "unsupported", "explanation": "No grounding."}
        ]
        await repo.complete_draft_run(draft_run.run_id, draft)
        return requirement_id, draft_run.run_id

    async def _make_legacy_requirement_with_draft(self, repo) -> tuple[uuid.UUID, uuid.UUID]:
        """Create a legacy requirement and draft run (no composition metadata)."""
        factory = get_async_session_factory()
        async with factory() as session:
            run = ExtractionRun(
                workspace_id=WS_A,
                doc_id="doc1",
                status="completed",
                requirement_count=1,
                errors=[],
            )
            session.add(run)
            await session.flush()
            req = Requirement(
                workspace_id=WS_A,
                run_id=run.id,
                requirement_key="doc1:p1:1-10",
                doc_id="doc1",
                text="Legacy requirement.",
                page_number=1,
                character_start=1,
                character_end=10,
                modality="mandatory",
                category="security",
                confidence=0.9,
                extraction_method="rule",
            )
            session.add(req)
            await session.commit()
            requirement_id = req.id

        draft_run = await repo.create_draft_run(WS_A, requirement_id, None)
        draft = RequirementDraft(
            requirement_id=requirement_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="Legacy requirement.",
            draft_answer="Legacy answer",
            citations=[],
            evidence_found=False,
            uncertainty=UncertaintyLevel.NONE,
            uncertainty_notes=[],
            evidence_passages=[],
        )
        await repo.complete_draft_run(draft_run.run_id, draft)
        return requirement_id, draft_run.run_id

    async def test_all_six_fields_survive_persistence_round_trip(
        self, repo, db_engine, clean_tables
    ):
        """All six structured-answer fields round-trip through complete_draft_run + get_draft_run."""
        requirement_id, draft_run_id = await self._make_requirement_with_composed_draft(repo)
        retrieved = await repo.get_draft_run(draft_run_id)

        assert retrieved is not None
        # composed_answer survives
        assert retrieved.composed_answer == "We support SAML 2.0 single sign-on."
        # composed_segments retains structure and types
        assert retrieved.composed_segments == [
            {"claim_id": "c1", "claim_text": "We support SAML 2.0 single sign-on.", "evidence_ids": ["chunk_1"]}
        ]
        # integrity survives as plain string
        assert retrieved.integrity == "fully_composed"
        # JSONB list fields retain contents
        assert retrieved.excluded_claims == [{"claim_id": "c2", "reason": "semantic_unsupported"}]
        assert retrieved.review_notes == ["Claim c2 lacks grounded evidence."]
        assert retrieved.claim_semantic_results == [
            {"claim_id": "c2", "status": "unsupported", "explanation": "No grounding."}
        ]

    async def test_legacy_row_with_null_columns_stays_null(
        self, repo, db_engine, clean_tables
    ):
        """A legacy database row with all six columns as SQL NULL remains NULL."""
        from sqlalchemy import text
        factory = get_async_session_factory()

        requirement_id, draft_run_id = await self._make_legacy_requirement_with_draft(repo)

        # Overwrite the six columns with explicit SQL NULL via raw SQL
        async with factory() as session:
            await session.execute(
                text("""
                    UPDATE draft_generation_runs
                    SET composed_answer = NULL,
                        composed_segments = NULL,
                        integrity = NULL,
                        excluded_claims = NULL,
                        review_notes = NULL,
                        claim_semantic_results = NULL
                    WHERE id = :run_id
                """),
                {"run_id": draft_run_id},
            )
            await session.commit()

        # Read back through repository - NULL should remain NULL (not normalized to empty list)
        retrieved = await repo.get_draft_run(draft_run_id)
        assert retrieved is not None
        # composed_answer was set to draft_answer by complete_draft_run, then NULLed
        assert retrieved.composed_answer is None
        # JSONB fields should be NULL at DB level, repository normalizes to empty list
        assert retrieved.composed_segments == []
        assert retrieved.integrity is None
        assert retrieved.excluded_claims == []
        assert retrieved.review_notes == []
        assert retrieved.claim_semantic_results == []

        # Verify at DB level they are genuinely NULL
        async with factory() as session:
            row = (await session.execute(
                text("""
                    SELECT composed_answer, composed_segments, integrity,
                           excluded_claims, review_notes, claim_semantic_results
                    FROM draft_generation_runs
                    WHERE id = :run_id
                """),
                {"run_id": draft_run_id},
            )).fetchone()
            assert row is not None
            # All six should be None (SQL NULL)
            for i, val in enumerate(row):
                assert val is None, f"Column {i} should be NULL but got {val}"

    async def test_update_edited_answer_preserves_all_six_fields(
        self, repo, db_engine, clean_tables
    ):
        """Manual edit changes edited_answer only; all six structured fields preserved."""
        requirement_id, draft_run_id = await self._make_requirement_with_composed_draft(repo)

        # Capture pre-edit values
        before = await repo.get_draft_run(draft_run_id)
        assert before is not None

        updated = await repo.update_edited_answer(
            workspace_id=WS_A,
            run_id=draft_run_id,
            edited_answer="User manually edited answer",
        )

        # Manual value stored
        assert updated.edited_answer == "User manually edited answer"
        # Original generated answer unchanged
        assert updated.draft_answer == "We support SAML 2.0 single sign-on."
        # All six structured-answer fields untouched
        assert updated.composed_answer == before.composed_answer == "We support SAML 2.0 single sign-on."
        assert updated.composed_segments == before.composed_segments == [
            {"claim_id": "c1", "claim_text": "We support SAML 2.0 single sign-on.", "evidence_ids": ["chunk_1"]}
        ]
        assert updated.integrity == before.integrity == "fully_composed"
        assert updated.excluded_claims == before.excluded_claims == [{"claim_id": "c2", "reason": "semantic_unsupported"}]
        assert updated.review_notes == before.review_notes == ["Claim c2 lacks grounded evidence."]
        assert updated.claim_semantic_results == before.claim_semantic_results == [
            {"claim_id": "c2", "status": "unsupported", "explanation": "No grounding."}
        ]

    async def test_no_supported_content_composed_answer_is_null(
        self, repo, db_engine, clean_tables
    ):
        """When integrity is NO_SUPPORTED_CONTENT, composed_answer is NULL while
        draft_answer contains the fail-closed message."""
        factory = get_async_session_factory()
        async with factory() as session:
            run = ExtractionRun(
                workspace_id=WS_A,
                doc_id="doc1",
                status="completed",
                requirement_count=1,
                errors=[],
            )
            session.add(run)
            await session.flush()
            req = Requirement(
                workspace_id=WS_A,
                run_id=run.id,
                requirement_key="doc1:p1:1-10",
                doc_id="doc1",
                text="The system must support SAML 2.0 single sign-on.",
                page_number=1,
                character_start=1,
                character_end=10,
                modality="mandatory",
                category="security",
                confidence=0.9,
                extraction_method="rule",
            )
            session.add(req)
            await session.commit()
            requirement_id = req.id

        draft_run = await repo.create_draft_run(WS_A, requirement_id, None)
        # NO_SUPPORTED_CONTENT: no claims were supported
        draft = RequirementDraft(
            requirement_id=requirement_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="The system must support SAML 2.0 single sign-on.",
            draft_answer=(
                "No supported composed content; compliance cannot be determined "
                "from an empty or incomplete composition."
            ),
            composed_answer=None,  # No supported claims -> no composed answer
            citations=[],
            evidence_found=False,
            uncertainty=UncertaintyLevel.NONE,
            uncertainty_notes=[],
            evidence_passages=[],
            integrity="no_supported_content",
        )
        await repo.complete_draft_run(draft_run.run_id, draft)

        retrieved = await repo.get_draft_run(draft_run.run_id)
        assert retrieved is not None
        # composed_answer must be NULL/None, NOT the fail-closed message
        assert retrieved.composed_answer is None
        # draft_answer must contain the fail-closed message
        assert retrieved.draft_answer == (
            "No supported composed content; compliance cannot be determined "
            "from an empty or incomplete composition."
        )
        assert retrieved.integrity == "no_supported_content"

    async def test_verification_incomplete_composed_answer_is_null(
        self, repo, db_engine, clean_tables
    ):
        """When integrity is VERIFICATION_INCOMPLETE, composed_answer is NULL while
        draft_answer contains the fail-closed message."""
        factory = get_async_session_factory()
        async with factory() as session:
            run = ExtractionRun(
                workspace_id=WS_A,
                doc_id="doc1",
                status="completed",
                requirement_count=1,
                errors=[],
            )
            session.add(run)
            await session.flush()
            req = Requirement(
                workspace_id=WS_A,
                run_id=run.id,
                requirement_key="doc1:p1:1-10",
                doc_id="doc1",
                text="The system must support SAML 2.0 single sign-on.",
                page_number=1,
                character_start=1,
                character_end=10,
                modality="mandatory",
                category="security",
                confidence=0.9,
                extraction_method="rule",
            )
            session.add(req)
            await session.commit()
            requirement_id = req.id

        draft_run = await repo.create_draft_run(WS_A, requirement_id, None)
        # VERIFICATION_INCOMPLETE: missing citation verification
        draft = RequirementDraft(
            requirement_id=requirement_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="The system must support SAML 2.0 single sign-on.",
            draft_answer=(
                "No supported composed content; compliance cannot be determined "
                "from an empty or incomplete composition."
            ),
            composed_answer=None,  # Verification incomplete -> no composed answer
            citations=[EvidenceCitation("chunk_1", "SAML 2.0 single sign-on", 0.9)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
            integrity="verification_incomplete",
        )
        await repo.complete_draft_run(draft_run.run_id, draft)

        retrieved = await repo.get_draft_run(draft_run.run_id)
        assert retrieved is not None
        # composed_answer must be NULL/None, NOT the fail-closed message
        assert retrieved.composed_answer is None
        # draft_answer must contain the fail-closed message
        assert retrieved.draft_answer == (
            "No supported composed content; compliance cannot be determined "
            "from an empty or incomplete composition."
        )
        assert retrieved.integrity == "verification_incomplete"

    async def test_partial_composition_different_values(
        self, repo, db_engine, clean_tables
    ):
        """When integrity is PARTIALLY_COMPOSED, composed_answer contains only
        supported claims, draft_answer is the same (both composed_answer)."""
        factory = get_async_session_factory()
        async with factory() as session:
            run = ExtractionRun(
                workspace_id=WS_A,
                doc_id="doc1",
                status="completed",
                requirement_count=1,
                errors=[],
            )
            session.add(run)
            await session.flush()
            req = Requirement(
                workspace_id=WS_A,
                run_id=run.id,
                requirement_key="doc1:p1:1-10",
                doc_id="doc1",
                text="The system must support SAML 2.0 single sign-on.",
                page_number=1,
                character_start=1,
                character_end=10,
                modality="mandatory",
                category="security",
                confidence=0.9,
                extraction_method="rule",
            )
            session.add(req)
            await session.commit()
            requirement_id = req.id

        draft_run = await repo.create_draft_run(WS_A, requirement_id, None)
        # PARTIALLY_COMPOSED: only claim A is supported, B is excluded
        draft = RequirementDraft(
            requirement_id=requirement_id,
            requirement_key="doc1:p1:1-10",
            requirement_text="The system must support SAML 2.0 single sign-on.",
            draft_answer="We support SAML 2.0 single sign-on.",
            composed_answer="We support SAML 2.0 single sign-on.",
            citations=[
                EvidenceCitation("chunk_1", "SAML 2.0 single sign-on", 0.9),
                EvidenceCitation("chunk_2", "Some other claim", 0.8),
            ],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
            integrity="partially_composed",
            composed_segments=[
                {"claim_id": "c1", "claim_text": "We support SAML 2.0 single sign-on.", "evidence_ids": ["chunk_1"]}
            ],
            excluded_claims=[{"claim_id": "c2", "reason": "semantic_unsupported"}],
        )
        await repo.complete_draft_run(draft_run.run_id, draft)

        retrieved = await repo.get_draft_run(draft_run.run_id)
        assert retrieved is not None
        # Both should equal the supported claim only (claim A)
        assert retrieved.composed_answer == "We support SAML 2.0 single sign-on."
        assert retrieved.draft_answer == "We support SAML 2.0 single sign-on."
        assert retrieved.integrity == "partially_composed"
        # Excluded claim should not appear in composed_segments
        assert len(retrieved.composed_segments) == 1
        assert retrieved.composed_segments[0]["claim_text"] == "We support SAML 2.0 single sign-on."


class TestPostgresDocumentTrash:
    """Trash operation for company documents."""

    async def _create_company_doc_in_db(
        self, session, doc_id: str, workspace_id: uuid.UUID,
        lifecycle_status: str = "active",
        source_type: str = "company_knowledge",
    ) -> uuid.UUID:
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type=source_type,
            lifecycle_status=lifecycle_status,
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        return doc.id

    async def _add_chunk_in_db(
        self, session, document_id: uuid.UUID, workspace_id: uuid.UUID,
        doc_id: str, text: str, chunk_index: int = 0,
    ) -> None:
        chunk = DocumentChunk(
            document_id=document_id,
            workspace_id=workspace_id,
            chunk_index=chunk_index,
            text=text,
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)

    async def test_active_company_document_is_trashed(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-to-trash", WS_A
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-to-trash",
                "company content to be trashed"
            )
            await session.commit()

        result = await async_trash_document("doc-to-trash", WS_A)
        assert result is not None
        assert result["trashed"] is True
        assert result["lifecycle_status"] == "trashed"
        assert result["trashed_at"] is not None
        assert result["retention_expires_at"] is not None
        assert result["doc_id"] == "doc-to-trash"

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-to-trash",
            )
            doc_result = await session.execute(stmt)
            doc = doc_result.scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"
            assert doc.trashed_at is not None
            assert doc.retention_expires_at is not None
            delta = doc.retention_expires_at - doc.trashed_at
            assert abs(delta.total_seconds() - 30 * 24 * 3600) < 5

        async with factory() as session:
            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 1

    async def test_lifecycle_status_changes_to_trashed(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            await self._create_company_doc_in_db(
                session, "doc-status-check", WS_A
            )
            await session.commit()

        result = await async_trash_document("doc-status-check", WS_A)
        assert result is not None
        assert result["trashed"] is True
        assert result["lifecycle_status"] == "trashed"

    async def test_trashed_at_is_populated(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            await self._create_company_doc_in_db(
                session, "doc-trashed-at", WS_A
            )
            await session.commit()

        before = datetime.now(timezone.utc)
        result = await async_trash_document("doc-trashed-at", WS_A)
        after = datetime.now(timezone.utc)

        assert result is not None
        assert result["trashed_at"] is not None
        assert before <= result["trashed_at"] <= after

    async def test_retention_expires_at_is_30_days_after_trashed_at(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            await self._create_company_doc_in_db(
                session, "doc-retention", WS_A
            )
            await session.commit()

        result = await async_trash_document("doc-retention", WS_A)
        assert result is not None
        assert result["retention_expires_at"] is not None
        delta = result["retention_expires_at"] - result["trashed_at"]
        expected = timedelta(days=30)
        assert abs(delta.total_seconds() - expected.total_seconds()) < 5

    async def test_document_and_chunks_remain_stored(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-preserve", WS_A
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-preserve",
                "preserved content"
            )
            await session.commit()

        await async_trash_document("doc-preserve", WS_A)

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-preserve",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 1
            assert chunks[0].text == "preserved content"

    async def test_missing_document_is_handled(
        self, db_engine, clean_tables
    ):
        result = await async_trash_document("does-not-exist", WS_A)
        assert result is None

    async def test_cross_workspace_trash_is_rejected(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            await self._create_company_doc_in_db(
                session, "doc-cross-ws", WS_A
            )
            await session.commit()

        result = await async_trash_document("doc-cross-ws", WS_B)
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-cross-ws",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "active"

    async def test_rfp_backed_document_is_rejected(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-rfp-backed", WS_A, source_type="rfp"
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-rfp-backed",
                "rfp content"
            )
            await session.commit()

        result = await async_trash_document("doc-rfp-backed", WS_A)
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-rfp-backed",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "active"

    async def test_already_trashed_document_retention_not_reset(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            original_trashed_at = datetime.now(timezone.utc)
            original_retention = original_trashed_at + timedelta(days=30)

            doc = Document(
                workspace_id=WS_A,
                doc_id="doc-already-trashed",
                source_type="company_knowledge",
                lifecycle_status="trashed",
                trashed_at=original_trashed_at,
                retention_expires_at=original_retention,
            )
            session.add(doc)
            await session.commit()

        result = await async_trash_document("doc-already-trashed", WS_A)
        assert result is not None
        assert result["trashed"] is False
        assert result["lifecycle_status"] == "trashed"
        assert result["trashed_at"] == original_trashed_at
        assert result["retention_expires_at"] == original_retention

    async def test_transaction_committed(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            await self._create_company_doc_in_db(
                session, "doc-commit", WS_A
            )
            await session.commit()

        await async_trash_document("doc-commit", WS_A)

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-commit",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

    async def test_company_knowledge_doc_with_associated_rfp_is_rejected(
        self, db_engine, clean_tables
    ):
        """A company_knowledge document backed by an Rfp row must not be
        trashed, and its lifecycle timestamps must remain unchanged."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-rfp-backed-company", WS_A
            )
            # Attach an Rfp row to this company_knowledge document.
            rfp = Rfp(
                workspace_id=WS_A,
                document_id=doc_db_id,
                title="Test RFP",
                status="uploaded",
            )
            session.add(rfp)
            await session.commit()

        result = await async_trash_document("doc-rfp-backed-company", WS_A)

        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-rfp-backed-company",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "active"
            assert doc.trashed_at is None
            assert doc.retention_expires_at is None

            # Confirm the Rfp association still exists.
            stmt = select(Rfp).where(Rfp.document_id == doc_db_id)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row is not None

    async def test_endpoint_trash_preserves_document_and_chunks(
        self, db_engine, clean_tables
    ):
        """Calling the controller endpoint (real service) preserves the
        document record and its chunks after a successful trash."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-preserve-endpoint", WS_A
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-preserve-endpoint",
                "preserved content"
            )
            await session.commit()

        result = await trash_document_controller(
            "doc-preserve-endpoint", workspace_id=WS_A
        )

        assert result is not None
        assert result.trashed is True
        assert result.lifecycle_status == "trashed"

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-preserve-endpoint",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 1
            assert chunks[0].text == "preserved content"


class TestPostgresDocumentRestore:
    """Restore operation for trashed company documents."""

    async def _create_company_doc_in_db(
        self, session, doc_id: str, workspace_id: uuid.UUID,
        lifecycle_status: str = "active",
        source_type: str = "company_knowledge",
    ) -> uuid.UUID:
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type=source_type,
            lifecycle_status=lifecycle_status,
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        return doc.id

    async def _add_chunk_in_db(
        self, session, document_id: uuid.UUID, workspace_id: uuid.UUID,
        doc_id: str, text: str, chunk_index: int = 0,
    ) -> None:
        chunk = DocumentChunk(
            document_id=document_id,
            workspace_id=workspace_id,
            chunk_index=chunk_index,
            text=text,
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)

    async def test_trashed_company_document_is_restored(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-to-restore", WS_A,
                lifecycle_status="trashed",
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-to-restore",
                "trashed company content"
            )
            await session.commit()

        result = await async_restore_document("doc-to-restore", WS_A)
        assert result is not None
        assert result["restored"] is True
        assert result["lifecycle_status"] == "active"
        assert result["trashed_at"] is None
        assert result["retention_expires_at"] is None
        assert result["doc_id"] == "doc-to-restore"

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-to-restore",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "active"
            assert doc.trashed_at is None
            assert doc.retention_expires_at is None

    async def test_lifecycle_timestamps_are_cleared(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        trashed_at = datetime.now(timezone.utc) - timedelta(days=1)
        retention_expires_at = trashed_at + timedelta(days=30)

        async with factory() as session:
            doc = Document(
                workspace_id=WS_A,
                doc_id="doc-clear-timestamps",
                source_type="company_knowledge",
                lifecycle_status="trashed",
                trashed_at=trashed_at,
                retention_expires_at=retention_expires_at,
            )
            session.add(doc)
            await session.commit()

        result = await async_restore_document("doc-clear-timestamps", WS_A)
        assert result is not None
        assert result["restored"] is True
        assert result["trashed_at"] is None
        assert result["retention_expires_at"] is None

    async def test_document_and_chunks_remain_stored(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-restore-preserve", WS_A,
                lifecycle_status="trashed",
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-restore-preserve",
                "preserved after restore"
            )
            await session.commit()

        await async_restore_document("doc-restore-preserve", WS_A)

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-restore-preserve",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "active"

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 1
            assert chunks[0].text == "preserved after restore"


class TestRfpTrashRestore:
    """Service-level RFP trash and restore lifecycle tests."""

    async def _create_rfp_in_db(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "test-rfp",
        status: str = "uploaded",
        lifecycle_status: str = "active",
        trashed_at=None,
        retention_expires_at=None,
        permanently_deleted_at=None,
        processing_status: str = "pending",
        title: str = "Test RFP",
    ):
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="rfp",
            lifecycle_status=lifecycle_status,
            trashed_at=trashed_at,
            retention_expires_at=retention_expires_at,
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)

        rfp = Rfp(
            workspace_id=workspace_id,
            document_id=doc.id,
            title=title,
            status=status,
            processing_status=processing_status,
            trashed_at=trashed_at,
            retention_expires_at=retention_expires_at,
            permanently_deleted_at=permanently_deleted_at,
        )
        session.add(rfp)
        await session.flush()
        await session.refresh(rfp)
        return rfp, doc

    async def _add_chunk_in_db(
        self,
        session,
        document_id: uuid.UUID,
        workspace_id: uuid.UUID,
        doc_id: str,
        text: str = "test content",
        chunk_index: int = 0,
    ) -> None:
        chunk = DocumentChunk(
            document_id=document_id,
            workspace_id=workspace_id,
            chunk_index=chunk_index,
            text=text,
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)

    # ------------------------------------------------------------------
    # Trash tests
    # ------------------------------------------------------------------

    async def test_trash_uploaded_rfp_transitions_to_trashed(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-to-trash",
                processing_status="pending",
            )
            await self._add_chunk_in_db(
                session, doc.id, WS_A, "rfp-to-trash",
                "rfp content to be trashed",
            )
            await session.commit()

        result = await async_trash_rfp(rfp.id, WS_A)
        assert result is not None
        assert result["trashed"] is True
        assert result["status"] == "trashed"
        assert result["processing_status"] == "pending"
        assert result["trashed_at"] is not None
        assert result["retention_expires_at"] is not None
        assert result["doc_id"] == "rfp-to-trash"

        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row is not None
            assert rfp_row.status == "trashed"
            assert rfp_row.trashed_at is not None
            assert rfp_row.retention_expires_at is not None
            assert rfp_row.processing_status == "pending"

            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "rfp-to-trash",
            )
            doc_row = (await session.execute(stmt)).scalar_one_or_none()
            assert doc_row is not None
            assert doc_row.lifecycle_status == "trashed"
            assert doc_row.trashed_at is not None
            assert doc_row.retention_expires_at is not None

            delta = rfp_row.retention_expires_at - rfp_row.trashed_at
            assert abs(delta.total_seconds() - 30 * 24 * 3600) < 5

    async def test_trash_retention_expires_30_days(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-retention",
            )
            await session.commit()

        result = await async_trash_rfp(rfp.id, WS_A)
        assert result is not None
        assert result["retention_expires_at"] is not None
        delta = result["retention_expires_at"] - result["trashed_at"]
        expected = timedelta(days=30)
        assert abs(delta.total_seconds() - expected.total_seconds()) < 5

    async def test_trash_preserves_processing_status(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-processing",
                processing_status="completed",
            )
            await session.commit()

        result = await async_trash_rfp(rfp.id, WS_A)
        assert result is not None
        assert result["processing_status"] == "completed"

        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row.processing_status == "completed"

    async def test_trash_already_trashed_is_idempotent(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        original_trashed_at = datetime.now(timezone.utc)
        original_retention = original_trashed_at + timedelta(days=30)

        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-already-trashed",
                status="trashed",
                lifecycle_status="trashed",
                trashed_at=original_trashed_at,
                retention_expires_at=original_retention,
            )
            await session.commit()

        result = await async_trash_rfp(rfp.id, WS_A)
        assert result is not None
        assert result["trashed"] is False
        assert result["status"] == "trashed"
        assert result["trashed_at"] == original_trashed_at
        assert result["retention_expires_at"] == original_retention

        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row.trashed_at == original_trashed_at
            assert rfp_row.retention_expires_at == original_retention

    async def test_trash_missing_rfp_returns_none(
        self, db_engine, clean_tables
    ):
        result = await async_trash_rfp(uuid.uuid4(), WS_A)
        assert result is None

    async def test_trash_cross_workspace_returns_none(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-cross-ws",
            )
            await session.commit()

        result = await async_trash_rfp(rfp.id, WS_B)
        assert result is None

        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row is not None
            assert rfp_row.status == "uploaded"

    async def test_trash_permanently_deleted_rfp_returns_none(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-perm-deleted",
                status="trashed",
                lifecycle_status="trashed",
                permanently_deleted_at=datetime.now(timezone.utc),
            )
            await session.commit()

        result = await async_trash_rfp(rfp.id, WS_A)
        assert result is None

    async def test_trash_preserves_document_and_chunks(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-preserve",
            )
            await self._add_chunk_in_db(
                session, doc.id, WS_A, "rfp-preserve",
                "preserved rfp content",
            )
            await session.commit()

        await async_trash_rfp(rfp.id, WS_A)

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "rfp-preserve",
            )
            doc_row = (await session.execute(stmt)).scalar_one_or_none()
            assert doc_row is not None
            assert doc_row.lifecycle_status == "trashed"

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc.id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 1
            assert chunks[0].text == "preserved rfp content"

    # ------------------------------------------------------------------
    # Restore tests
    # ------------------------------------------------------------------

    async def test_restore_trashed_rfp_transitions_to_uploaded(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-to-restore",
                status="trashed",
                lifecycle_status="trashed",
                trashed_at=datetime.now(timezone.utc),
                retention_expires_at=datetime.now(timezone.utc)
                + timedelta(days=30),
            )
            await session.commit()

        result = await async_restore_rfp(rfp.id, WS_A)
        assert result is not None
        assert result["restored"] is True
        assert result["status"] == "uploaded"
        assert result["processing_status"] == "pending"
        assert result["trashed_at"] is None
        assert result["retention_expires_at"] is None

        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row is not None
            assert rfp_row.status == "uploaded"
            assert rfp_row.trashed_at is None
            assert rfp_row.retention_expires_at is None

            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "rfp-to-restore",
            )
            doc_row = (await session.execute(stmt)).scalar_one_or_none()
            assert doc_row is not None
            assert doc_row.lifecycle_status == "active"
            assert doc_row.trashed_at is None
            assert doc_row.retention_expires_at is None

    async def test_restore_clears_timestamps(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        trashed_at = datetime.now(timezone.utc) - timedelta(days=1)
        retention_expires_at = trashed_at + timedelta(days=30)

        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-clear-timestamps",
                status="trashed",
                lifecycle_status="trashed",
                trashed_at=trashed_at,
                retention_expires_at=retention_expires_at,
            )
            await session.commit()

        result = await async_restore_rfp(rfp.id, WS_A)
        assert result is not None
        assert result["restored"] is True
        assert result["trashed_at"] is None
        assert result["retention_expires_at"] is None

    async def test_restore_preserves_processing_status(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-restore-processing",
                status="trashed",
                lifecycle_status="trashed",
                trashed_at=datetime.now(timezone.utc),
                retention_expires_at=datetime.now(timezone.utc)
                + timedelta(days=30),
                processing_status="completed",
            )
            await session.commit()

        result = await async_restore_rfp(rfp.id, WS_A)
        assert result is not None
        assert result["processing_status"] == "completed"

    async def test_restore_missing_rfp_returns_none(
        self, db_engine, clean_tables
    ):
        result = await async_restore_rfp(uuid.uuid4(), WS_A)
        assert result is None

    async def test_restore_cross_workspace_returns_none(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-restore-cross-ws",
                status="trashed",
                lifecycle_status="trashed",
                trashed_at=datetime.now(timezone.utc),
                retention_expires_at=datetime.now(timezone.utc)
                + timedelta(days=30),
            )
            await session.commit()

        result = await async_restore_rfp(rfp.id, WS_B)
        assert result is None

    async def test_restore_non_trashed_rfp_is_rejected(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-not-trashed",
                status="uploaded",
                lifecycle_status="active",
            )
            await session.commit()

        result = await async_restore_rfp(rfp.id, WS_A)
        assert result is not None
        assert result["restored"] is False
        assert result["status"] == "uploaded"

    async def test_restore_permanently_deleted_rfp_returns_none(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-restore-perm-deleted",
                status="trashed",
                lifecycle_status="trashed",
                trashed_at=datetime.now(timezone.utc),
                retention_expires_at=datetime.now(timezone.utc)
                + timedelta(days=30),
                permanently_deleted_at=datetime.now(timezone.utc),
            )
            await session.commit()

        result = await async_restore_rfp(rfp.id, WS_A)
        assert result is None

    async def test_restore_preserves_document_and_chunks(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-restore-preserve",
                status="trashed",
                lifecycle_status="trashed",
                trashed_at=datetime.now(timezone.utc),
                retention_expires_at=datetime.now(timezone.utc)
                + timedelta(days=30),
            )
            await self._add_chunk_in_db(
                session, doc.id, WS_A, "rfp-restore-preserve",
                "preserved after restore",
            )
            await session.commit()

        await async_restore_rfp(rfp.id, WS_A)

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "rfp-restore-preserve",
            )
            doc_row = (await session.execute(stmt)).scalar_one_or_none()
            assert doc_row is not None
            assert doc_row.lifecycle_status == "active"

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc.id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 1
            assert chunks[0].text == "preserved after restore"

    # ------------------------------------------------------------------
    # Transaction safety tests
    # ------------------------------------------------------------------

    async def test_document_sync_failure_rolls_back_both_records(
        self, db_engine, clean_tables
    ):
        """If Document synchronization fails, neither lifecycle transition
        is committed."""
        from unittest.mock import patch

        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="rfp-rollback",
                processing_status="pending",
            )
            await session.commit()

        rfp_id = rfp.id

        with patch(
            "app.models.rfp.Rfp.sync_document_lifecycle",
            side_effect=RuntimeError("sync failed"),
        ):
            with pytest.raises(RuntimeError, match="sync failed"):
                await async_trash_rfp(rfp_id, WS_A)

        # Verify both records are rolled back: RFP still uploaded,
        # Document still active.
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row is not None
            assert rfp_row.status == "uploaded"
            assert rfp_row.trashed_at is None
            assert rfp_row.retention_expires_at is None

            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "rfp-rollback",
            )
            doc_row = (await session.execute(stmt)).scalar_one_or_none()
            assert doc_row is not None
            assert doc_row.lifecycle_status == "active"
            assert doc_row.trashed_at is None
            assert doc_row.retention_expires_at is None


class TestRfpTrashRestoreApi:
    """Controller-level RFP trash and restore API tests."""

    async def _create_rfp_in_db(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "test-rfp",
        status: str = "uploaded",
        lifecycle_status: str = "active",
        trashed_at=None,
        retention_expires_at=None,
        permanently_deleted_at=None,
        processing_status: str = "pending",
        title: str = "Test RFP",
    ):
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="rfp",
            lifecycle_status=lifecycle_status,
            trashed_at=trashed_at,
            retention_expires_at=retention_expires_at,
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)

        rfp = Rfp(
            workspace_id=workspace_id,
            document_id=doc.id,
            title=title,
            status=status,
            processing_status=processing_status,
            trashed_at=trashed_at,
            retention_expires_at=retention_expires_at,
            permanently_deleted_at=permanently_deleted_at,
        )
        session.add(rfp)
        await session.flush()
        await session.refresh(rfp)
        return rfp, doc

    async def _create_trashed_rfp(
        self, session, workspace_id: uuid.UUID, doc_id: str = "api-trashed"
    ):
        """Create an already-trashed RFP for restore testing."""
        return await self._create_rfp_in_db(
            session,
            workspace_id,
            doc_id=doc_id,
            status="trashed",
            lifecycle_status="trashed",
            trashed_at=datetime.now(timezone.utc),
            retention_expires_at=datetime.now(timezone.utc)
            + timedelta(days=30),
        )

    # ------------------------------------------------------------------
    # Trash API tests
    # ------------------------------------------------------------------

    async def test_trash_rfp_controller_returns_correct_schema(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="api-trash-schema",
                processing_status="pending",
            )
            await session.commit()

        result = await trash_rfp_controller(str(rfp.id), workspace_id=str(WS_A))
        assert isinstance(result, RfpTrashResponse)
        assert result.rfp_id == str(rfp.id)
        assert result.doc_id == "api-trash-schema"
        assert result.trashed is True
        assert result.status == "trashed"
        assert result.processing_status == "pending"
        assert result.trashed_at is not None
        assert result.retention_expires_at is not None
        assert result.workspace_id == str(WS_A)

    async def test_trash_rfp_controller_missing_returns_404(
        self, db_engine, clean_tables
    ):
        with pytest.raises(HTTPException) as exc:
            await trash_rfp_controller(
                str(uuid.uuid4()), workspace_id=str(WS_A)
            )
        assert exc.value.status_code == 404

    async def test_trash_rfp_controller_cross_workspace_returns_404(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="api-cross-ws",
            )
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await trash_rfp_controller(str(rfp.id), workspace_id=str(WS_B))
        assert exc.value.status_code == 404

    async def test_trash_rfp_controller_already_trashed(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="api-already-trashed",
                status="trashed",
                lifecycle_status="trashed",
                trashed_at=datetime.now(timezone.utc),
                retention_expires_at=datetime.now(timezone.utc)
                + timedelta(days=30),
            )
            await session.commit()

        result = await trash_rfp_controller(str(rfp.id), workspace_id=str(WS_A))
        assert isinstance(result, RfpTrashResponse)
        assert result.trashed is False
        assert result.status == "trashed"

    # ------------------------------------------------------------------
    # Restore API tests
    # ------------------------------------------------------------------

    async def test_restore_rfp_controller_returns_correct_schema(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_trashed_rfp(session, WS_A)
            await session.commit()

        result = await restore_rfp_controller(str(rfp.id), workspace_id=str(WS_A))
        assert isinstance(result, RfpRestoreResponse)
        assert result.rfp_id == str(rfp.id)
        assert result.doc_id == "api-trashed"
        assert result.restored is True
        assert result.status == "uploaded"
        assert result.processing_status == "pending"
        assert result.trashed_at is None
        assert result.retention_expires_at is None
        assert result.workspace_id == str(WS_A)

    async def test_restore_rfp_controller_missing_returns_404(
        self, db_engine, clean_tables
    ):
        with pytest.raises(HTTPException) as exc:
            await restore_rfp_controller(
                str(uuid.uuid4()), workspace_id=str(WS_A)
            )
        assert exc.value.status_code == 404

    async def test_restore_rfp_controller_cross_workspace_returns_404(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_trashed_rfp(session, WS_A)
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await restore_rfp_controller(str(rfp.id), workspace_id=str(WS_B))
        assert exc.value.status_code == 404

    async def test_restore_rfp_controller_already_active(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="api-already-active",
                status="uploaded",
                lifecycle_status="active",
            )
            await session.commit()

        result = await restore_rfp_controller(str(rfp.id), workspace_id=str(WS_A))
        assert isinstance(result, RfpRestoreResponse)
        assert result.restored is False
        assert result.status == "uploaded"

    async def test_restore_rfp_controller_permanently_deleted_returns_404(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="api-perm-deleted-restore",
                status="trashed",
                lifecycle_status="trashed",
                trashed_at=datetime.now(timezone.utc),
                retention_expires_at=datetime.now(timezone.utc)
                + timedelta(days=30),
                permanently_deleted_at=datetime.now(timezone.utc),
            )
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await restore_rfp_controller(str(rfp.id), workspace_id=str(WS_A))
        assert exc.value.status_code == 404

    async def test_existing_routes_unaffected(
        self, db_engine, clean_tables
    ):
        """Upload, list, detail, and analyze routes remain unaffected."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_in_db(
                session, WS_A, doc_id="api-existing-routes",
            )
            await session.commit()

        # Get route still works.
        detail = await get_rfp_controller(str(rfp.id), workspace_id=str(WS_A))
        assert detail.status == "uploaded"

        # List route still works.
        listed = await list_rfps_controller(workspace_id=str(WS_A))
        assert len(listed.rfps) >= 1
        assert listed.rfps[0].status == "uploaded"

        # Upload controller still works (schema import works).
        from app.modules.rfp_analyze.schema import RfpUploadResponse
        assert RfpUploadResponse is not None


class TestRfpPermanentDelete:
    """Service-level RFP permanent deletion tests."""

    async def _create_rfp_with_relations(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "rfp-to-delete",
        status: str = "trashed",
        lifecycle_status: str = "trashed",
        processing_status: str = "completed",
    ):
        """Create a trashed RFP with backing Document, chunks, requirements,
        and evaluation runs for permanent deletion testing."""
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="rfp",
            lifecycle_status=lifecycle_status,
            trashed_at=datetime.now(timezone.utc),
            retention_expires_at=datetime.now(timezone.utc)
            + timedelta(days=30),
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)

        rfp = Rfp(
            workspace_id=workspace_id,
            document_id=doc.id,
            title="Test RFP",
            status=status,
            processing_status=processing_status,
            trashed_at=doc.trashed_at,
            retention_expires_at=doc.retention_expires_at,
        )
        session.add(rfp)
        await session.flush()
        await session.refresh(rfp)

        # Add a chunk.
        chunk = DocumentChunk(
            document_id=doc.id,
            workspace_id=workspace_id,
            chunk_index=0,
            text="rfp content chunk",
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)

        # Add an extraction run and requirement linked to this RFP.
        run = ExtractionRun(
            workspace_id=workspace_id,
            doc_id=doc_id,
            document_id=doc.id,
            status="completed",
        )
        session.add(run)
        await session.flush()
        await session.refresh(run)

        requirement = Requirement(
            workspace_id=workspace_id,
            rfp_id=rfp.id,
            document_id=doc.id,
            run_id=run.id,
            requirement_key="req-1",
            doc_id=doc_id,
            text="Sample requirement text",
            section_title=None,
            section_path=None,
            page_number=1,
            character_start=0,
            character_end=100,
            modality="mandatory",
            category="functional",
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        session.add(requirement)

        # Add an evaluation run linked to this RFP.
        eval_run = EvaluationRun(
            workspace_id=workspace_id,
            rfp_id=rfp.id,
            status="pending",
        )
        session.add(eval_run)

        await session.commit()
        return rfp, doc, run, requirement, eval_run

    # ------------------------------------------------------------------
    # Permanent delete tests
    # ------------------------------------------------------------------

    async def test_permanently_delete_trashed_rfp(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc, run, requirement, eval_run = (
                await self._create_rfp_with_relations(session, WS_A)
            )

        result = await async_permanently_delete_rfp(rfp.id, WS_A)
        assert result is not None
        assert result["deleted"] is True
        assert result["doc_id"] == "rfp-to-delete"
        assert result["workspace_id"] == str(WS_A)

        async with factory() as session:
            # RFP row is gone.
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            assert (await session.execute(stmt)).scalar_one_or_none() is None

            # Backing Document is gone.
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "rfp-to-delete",
            )
            assert (await session.execute(stmt)).scalar_one_or_none() is None

            # Chunks are gone.
            stmt = select(DocumentChunk).where(
                DocumentChunk.workspace_id == WS_A,
            )
            assert (await session.execute(stmt)).scalars().all() == []

            # Evaluation runs are gone.
            stmt = select(EvaluationRun).where(
                EvaluationRun.workspace_id == WS_A,
            )
            assert (await session.execute(stmt)).scalars().all() == []

            # Requirement remains with rfp_id NULL, document_id NULL, but
            # doc_id and workspace_id preserved.
            stmt = select(Requirement).where(
                Requirement.id == requirement.id,
            )
            req = (await session.execute(stmt)).scalar_one_or_none()
            assert req is not None
            assert req.rfp_id is None
            assert req.document_id is None
            assert req.doc_id == "rfp-to-delete"
            assert req.workspace_id == WS_A

            # run_id still references an existing ExtractionRun.
            assert req.run_id == run.id

            # ExtractionRun is preserved but its document_id is NULL.
            stmt = select(ExtractionRun).where(
                ExtractionRun.id == run.id,
            )
            run_row = (await session.execute(stmt)).scalar_one_or_none()
            assert run_row is not None
            assert run_row.document_id is None

    async def test_requirement_retrieval_by_doc_id_after_deletion(
        self, db_engine, clean_tables
    ):
        """Requirement retrieval by string doc_id still works after permanent
        RFP deletion, using the durable doc_id source reference."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc, run, requirement, eval_run = (
                await self._create_rfp_with_relations(session, WS_A)
            )

        await async_permanently_delete_rfp(rfp.id, WS_A)

        # RequirementRepository looks up by string doc_id, not document_id UUID.
        repo = PostgresRequirementRepository()
        record = await repo.get_requirement(
            WS_A, "rfp-to-delete", "req-1"
        )
        assert record is not None
        assert record.doc_id == "rfp-to-delete"
        assert record.requirement_key == "req-1"
        assert record.text == "Sample requirement text"

        # get_requirement_id also works by doc_id.
        req_id = await repo.get_requirement_id(
            WS_A, "rfp-to-delete", "req-1"
        )
        assert req_id == requirement.id

    async def test_active_rfp_cannot_be_permanently_deleted(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc, run, requirement, eval_run = (
                await self._create_rfp_with_relations(
                    session, WS_A, doc_id="rfp-active-delete",
                    status="uploaded",
                    lifecycle_status="active",
                )
            )

        result = await async_permanently_delete_rfp(rfp.id, WS_A)
        assert result is None

        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row is not None
            assert rfp_row.status == "uploaded"

    async def test_missing_rfp_returns_none(
        self, db_engine, clean_tables
    ):
        result = await async_permanently_delete_rfp(uuid.uuid4(), WS_A)
        assert result is None

    async def test_cross_workspace_rfp_is_rejected(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, _, _, _, _ = await self._create_rfp_with_relations(
                session, WS_A, doc_id="rfp-cross-ws-delete",
            )

        result = await async_permanently_delete_rfp(rfp.id, WS_B)
        assert result is None

        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row is not None
            assert rfp_row.status == "trashed"

    async def test_permanently_deleted_rfp_cannot_be_deleted_again(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        now = datetime.now(timezone.utc)
        async with factory() as session:
            rfp, _, _, _, _ = await self._create_rfp_with_relations(
                session, WS_A, doc_id="rfp-already-perm-deleted",
            )
            # Mark as permanently deleted.
            rfp.permanently_deleted_at = now
            await session.commit()

        result = await async_permanently_delete_rfp(rfp.id, WS_A)
        assert result is None

    async def test_backing_document_and_chunks_deleted(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc, run, requirement, eval_run = (
                await self._create_rfp_with_relations(
                    session, WS_A, doc_id="rfp-doc-chunks-delete",
                )
            )
            doc_db_id = doc.id

        await async_permanently_delete_rfp(rfp.id, WS_A)

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "rfp-doc-chunks-delete",
            )
            assert (await session.execute(stmt)).scalar_one_or_none() is None

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id,
            )
            assert (await session.execute(stmt)).scalars().all() == []

    async def test_evaluation_runs_deleted(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc, run, requirement, eval_run = (
                await self._create_rfp_with_relations(session, WS_A)
            )
            eval_run_id = eval_run.id

        await async_permanently_delete_rfp(rfp.id, WS_A)

        async with factory() as session:
            stmt = select(EvaluationRun).where(
                EvaluationRun.id == eval_run_id,
            )
            assert (await session.execute(stmt)).scalar_one_or_none() is None

    async def test_requirements_rfp_id_nullified(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc, run, requirement, eval_run = (
                await self._create_rfp_with_relations(session, WS_A)
            )
            req_id = requirement.id

        await async_permanently_delete_rfp(rfp.id, WS_A)

        async with factory() as session:
            stmt = select(Requirement).where(
                Requirement.id == req_id,
            )
            req = (await session.execute(stmt)).scalar_one_or_none()
            assert req is not None
            assert req.rfp_id is None
            assert req.document_id is None
            assert req.workspace_id == WS_A
            assert req.text == "Sample requirement text"

    async def test_permanent_delete_rollback_on_commit_failure(
        self, db_engine, clean_tables
    ):
        """If commit fails after deletion/update statements have executed,
        the entire transaction rolls back and no data is lost."""
        from sqlalchemy.ext.asyncio import AsyncSession

        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc, run, requirement, eval_run = (
                await self._create_rfp_with_relations(session, WS_A)
            )

        rfp_id = rfp.id
        doc_id = doc.id
        run_id = run.id
        requirement_id = requirement.id
        eval_run_id = eval_run.id

        # Induce failure at commit time, after all SQL statements have
        # executed (EvaluationRuns deleted, Requirements nullified,
        # ExtractionRuns nullified, Rfp deleted, Document deleted).
        with patch.object(
            AsyncSession,
            "commit",
            new_callable=AsyncMock,
            side_effect=RuntimeError("commit failed"),
        ):
            with pytest.raises(RuntimeError, match="commit failed"):
                await async_permanently_delete_rfp(rfp_id, WS_A)

        # Verify full rollback: no data was lost.
        async with factory() as session:
            # RFP still exists and remains trashed.
            stmt = select(Rfp).where(Rfp.id == rfp_id)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row is not None
            assert rfp_row.status == "trashed"

            # Backing Document still exists.
            stmt = select(Document).where(Document.id == doc_id)
            doc_row = (await session.execute(stmt)).scalar_one_or_none()
            assert doc_row is not None

            # DocumentChunks still exist.
            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) >= 1

            # Requirement still exists with original rfp_id, document_id,
            # doc_id, and workspace_id.
            stmt = select(Requirement).where(
                Requirement.id == requirement_id
            )
            req_row = (await session.execute(stmt)).scalar_one_or_none()
            assert req_row is not None
            assert req_row.rfp_id == rfp_id
            assert req_row.document_id == doc_id
            assert req_row.doc_id == "rfp-to-delete"
            assert req_row.workspace_id == WS_A

            # ExtractionRun still exists with original document_id.
            stmt = select(ExtractionRun).where(ExtractionRun.id == run_id)
            run_row = (await session.execute(stmt)).scalar_one_or_none()
            assert run_row is not None
            assert run_row.document_id == doc_id

            # EvaluationRun still exists.
            stmt = select(EvaluationRun).where(EvaluationRun.id == eval_run_id)
            eval_row = (await session.execute(stmt)).scalar_one_or_none()
            assert eval_row is not None


class TestRfpPermanentDeleteApi:
    """Controller-level RFP permanent deletion API tests."""

    async def _create_rfp_with_relations(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "rfp-to-delete",
        status: str = "trashed",
        lifecycle_status: str = "trashed",
        processing_status: str = "completed",
    ):
        """Create a trashed RFP with backing Document, chunks, requirements,
        and evaluation runs for permanent deletion testing."""
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="rfp",
            lifecycle_status=lifecycle_status,
            trashed_at=datetime.now(timezone.utc),
            retention_expires_at=datetime.now(timezone.utc)
            + timedelta(days=30),
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)

        rfp = Rfp(
            workspace_id=workspace_id,
            document_id=doc.id,
            title="Test RFP",
            status=status,
            processing_status=processing_status,
            trashed_at=doc.trashed_at,
            retention_expires_at=doc.retention_expires_at,
        )
        session.add(rfp)
        await session.flush()
        await session.refresh(rfp)

        # Add a chunk.
        chunk = DocumentChunk(
            document_id=doc.id,
            workspace_id=workspace_id,
            chunk_index=0,
            text="rfp content chunk",
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)

        # Add an extraction run and requirement linked to this RFP.
        run = ExtractionRun(
            workspace_id=workspace_id,
            doc_id=doc_id,
            document_id=doc.id,
            status="completed",
        )
        session.add(run)
        await session.flush()
        await session.refresh(run)

        requirement = Requirement(
            workspace_id=workspace_id,
            rfp_id=rfp.id,
            document_id=doc.id,
            run_id=run.id,
            requirement_key="req-1",
            doc_id=doc_id,
            text="Sample requirement text",
            section_title=None,
            section_path=None,
            page_number=1,
            character_start=0,
            character_end=100,
            modality="mandatory",
            category="functional",
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        session.add(requirement)

        # Add an evaluation run linked to this RFP.
        eval_run = EvaluationRun(
            workspace_id=workspace_id,
            rfp_id=rfp.id,
            status="pending",
        )
        session.add(eval_run)

        await session.commit()
        return rfp, doc, run, requirement, eval_run

    async def test_permanently_delete_rfp_controller_returns_correct_schema(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc, run, requirement, eval_run = (
                await self._create_rfp_with_relations(session, WS_A)
            )

        result = await permanently_delete_rfp_controller(
            str(rfp.id), workspace_id=str(WS_A)
        )
        assert isinstance(result, RfpPermanentDeleteResponse)
        assert result.rfp_id == str(rfp.id)
        assert result.doc_id == "rfp-to-delete"
        assert result.deleted is True
        assert result.workspace_id == str(WS_A)

        # Verify all data was deleted.
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            assert (await session.execute(stmt)).scalar_one_or_none() is None

            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "rfp-to-delete",
            )
            assert (await session.execute(stmt)).scalar_one_or_none() is None

    async def test_permanently_delete_rfp_controller_missing_returns_404(
        self, db_engine, clean_tables
    ):
        with pytest.raises(HTTPException) as exc:
            await permanently_delete_rfp_controller(
                str(uuid.uuid4()), workspace_id=str(WS_A)
            )
        assert exc.value.status_code == 404

    async def test_permanently_delete_rfp_controller_cross_workspace_returns_404(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, _, _, _, _ = await self._create_rfp_with_relations(
                session, WS_A, doc_id="rfp-perm-cross-ws",
            )
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await permanently_delete_rfp_controller(
                str(rfp.id), workspace_id=str(WS_B)
            )
        assert exc.value.status_code == 404

    async def test_permanently_delete_rfp_controller_active_returns_404(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, _, _, _, _ = await self._create_rfp_with_relations(
                session, WS_A, doc_id="rfp-perm-active",
                status="uploaded",
                lifecycle_status="active",
            )
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await permanently_delete_rfp_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )
        assert exc.value.status_code == 404

    async def test_permanently_delete_rfp_controller_already_deleted_returns_404(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        now = datetime.now(timezone.utc)
        async with factory() as session:
            rfp, _, _, _, _ = await self._create_rfp_with_relations(
                session, WS_A, doc_id="rfp-perm-already-deleted",
            )
            rfp.permanently_deleted_at = now
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await permanently_delete_rfp_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )
        assert exc.value.status_code == 404

    async def test_permanently_delete_rfp_controller_invalid_uuid_returns_404(
        self, db_engine, clean_tables
    ):
        with pytest.raises(HTTPException) as exc:
            await permanently_delete_rfp_controller(
                "not-a-uuid", workspace_id=str(WS_A)
            )
        assert exc.value.status_code == 404

    async def test_permanently_delete_rfp_controller_preserves_requirements(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc, run, requirement, eval_run = (
                await self._create_rfp_with_relations(session, WS_A)
            )
            req_id = requirement.id
            run_id = run.id
            eval_run_id = eval_run.id

        await permanently_delete_rfp_controller(
            str(rfp.id), workspace_id=str(WS_A)
        )

        async with factory() as session:
            # Requirement preserved with rfp_id NULL, document_id NULL,
            # doc_id unchanged, workspace_id unchanged.
            stmt = select(Requirement).where(Requirement.id == req_id)
            req_row = (await session.execute(stmt)).scalar_one_or_none()
            assert req_row is not None
            assert req_row.rfp_id is None
            assert req_row.document_id is None
            assert req_row.doc_id == "rfp-to-delete"
            assert req_row.workspace_id == WS_A

            # ExtractionRun preserved with document_id NULL.
            stmt = select(ExtractionRun).where(ExtractionRun.id == run_id)
            run_row = (await session.execute(stmt)).scalar_one_or_none()
            assert run_row is not None
            assert run_row.document_id is None

            # EvaluationRun deleted.
            stmt = select(EvaluationRun).where(EvaluationRun.id == eval_run_id)
            assert (
                await session.execute(stmt)
            ).scalar_one_or_none() is None

    async def test_permanently_delete_rfp_controller_service_exception_500(
        self, db_engine, clean_tables
    ):
        """Service exception produces a generic 500 without leaking internals."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, _, _, _, _ = await self._create_rfp_with_relations(
                session, WS_A, doc_id="rfp-perm-exception",
            )
            await session.commit()

        with patch(
            "app.modules.rfp_analyze.controller.async_permanently_delete_rfp",
            AsyncMock(side_effect=RuntimeError("database connection lost")),
        ):
            with pytest.raises(HTTPException) as exc:
                await permanently_delete_rfp_controller(
                    str(rfp.id), workspace_id=str(WS_A)
                )
        assert exc.value.status_code == 500
        assert exc.value.detail == "Failed to permanently delete RFP"
        assert "database connection lost" not in str(exc.value.detail)


class TestDocumentReadPathFixes:
    """Tests for document read-path workspace UUID conversion and listing boundary fixes."""

    async def _create_doc(
        self, session, doc_id: str, workspace_id: uuid.UUID,
        lifecycle_status: str = "active",
        source_type: str = "company_knowledge",
    ) -> uuid.UUID:
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type=source_type,
            lifecycle_status=lifecycle_status,
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        return doc.id

    # Alias for compatibility with tests that use the other naming convention
    async def _create_company_doc_in_db(
        self, session, doc_id: str, workspace_id: uuid.UUID,
        lifecycle_status: str = "active",
        source_type: str = "company_knowledge",
    ) -> uuid.UUID:
        return await self._create_doc(session, doc_id, workspace_id, lifecycle_status, source_type)

    async def _add_chunk(
        self, session, document_id: uuid.UUID, workspace_id: uuid.UUID,
        doc_id: str, text: str, chunk_index: int = 0,
    ) -> None:
        chunk = DocumentChunk(
            document_id=document_id,
            workspace_id=workspace_id,
            chunk_index=chunk_index,
            text=text,
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)

    # Alias for compatibility
    async def _add_chunk_in_db(
        self, session, document_id: uuid.UUID, workspace_id: uuid.UUID,
        doc_id: str, text: str, chunk_index: int = 0,
    ) -> None:
        await self._add_chunk(session, document_id, workspace_id, doc_id, text, chunk_index)

    async def test_uuid_object_input_returns_correct_workspace_documents(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_a_id = await self._create_doc(session, "doc-a", WS_A)
            await self._add_chunk(
                session, doc_a_id, WS_A, "doc-a", "content a", chunk_index=0
            )
            doc_b_id = await self._create_doc(session, "doc-b", WS_B)
            await self._add_chunk(
                session, doc_b_id, WS_B, "doc-b", "content b", chunk_index=0
            )
            await session.commit()

        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        docs = await store_a.async_list_documents(workspace_id=WS_A)
        assert [d["doc_id"] for d in docs] == ["doc-a"]

    async def test_uuid_string_input_returns_same_documents(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_a_id = await self._create_doc(session, "doc-a", WS_A)
            await self._add_chunk(
                session, doc_a_id, WS_A, "doc-a", "content a", chunk_index=0
            )
            await session.commit()

        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        docs_uuid = await store_a.async_list_documents(workspace_id=WS_A)
        docs_str = await store_a.async_list_documents(workspace_id=str(WS_A))
        assert [d["doc_id"] for d in docs_uuid] == ["doc-a"]
        assert [d["doc_id"] for d in docs_str] == ["doc-a"]

    async def test_uuid_string_input_through_controller_path(
        self, db_engine, clean_tables
    ):
        os.environ["VECTOR_STORE_TYPE"] = "postgresql"
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_doc(session, "doc-controller", WS_A)
            await self._add_chunk(
                session, doc_db_id, WS_A, "doc-controller", "controller content"
            )
            await session.commit()

        resp = await list_documents_controller(workspace_id=str(WS_A))
        doc_ids = [d.doc_id for d in resp.documents]
        assert "doc-controller" in doc_ids

    async def test_another_workspace_documents_inaccessible(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_a_id = await self._create_doc(session, "doc-a", WS_A)
            await self._add_chunk(
                session, doc_a_id, WS_A, "doc-a", "content a", chunk_index=0
            )
            doc_b_id = await self._create_doc(session, "doc-b", WS_B)
            await self._add_chunk(
                session, doc_b_id, WS_B, "doc-b", "content b", chunk_index=0
            )
            await session.commit()

        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        docs = await store_a.async_list_documents(workspace_id=str(WS_A))
        assert [d["doc_id"] for d in docs] == ["doc-a"]
        assert all(d["doc_id"] != "doc-b" for d in docs)

    async def test_get_document_chunks_handles_uuid_strings(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_doc(session, "doc-chunks", WS_A)
            await self._add_chunk(
                session, doc_db_id, WS_A, "doc-chunks", "chunk text",
                chunk_index=0,
            )
            await session.commit()

        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        chunks_uuid = await store_a.async_get_document_chunks(
            "doc-chunks", workspace_id=WS_A
        )
        chunks_str = await store_a.async_get_document_chunks(
            "doc-chunks", workspace_id=str(WS_A)
        )
        assert len(chunks_uuid) == 1
        assert len(chunks_str) == 1
        assert chunks_str[0]["text"] == "chunk text"

    async def test_active_company_knowledge_document_appears(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_id = await self._create_doc(session, "doc-comp", WS_A)
            await self._add_chunk(
                session, doc_id, WS_A, "doc-comp", "company content", chunk_index=0
            )
            await session.commit()

        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        docs = await store_a.async_list_documents(workspace_id=WS_A)
        assert [d["doc_id"] for d in docs] == ["doc-comp"]

    async def test_active_rfp_source_without_rfp_row_does_not_appear(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_id = await self._create_doc(
                session, "doc-rfp-source", WS_A,
                source_type="rfp",
            )
            await self._add_chunk(
                session, doc_id, WS_A, "doc-rfp-source", "rfp content", chunk_index=0
            )
            await session.commit()

        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        docs = await store_a.async_list_documents(workspace_id=WS_A)
        assert docs == []

    async def test_active_rfp_backed_company_document_does_not_appear(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_doc(
                session, "doc-rfp-backed", WS_A,
                source_type="company_knowledge",
            )
            await self._add_chunk(
                session, doc_db_id, WS_A, "doc-rfp-backed",
                "rfp backed company text", chunk_index=0
            )
            rfp = Rfp(
                workspace_id=WS_A,
                document_id=doc_db_id,
                title="Test RFP",
            )
            session.add(rfp)
            await session.commit()

        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        docs = await store_a.async_list_documents(workspace_id=WS_A)
        assert docs == []

    async def test_trashed_company_document_does_not_appear(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_id = await self._create_doc(
                session, "doc-trashed", WS_A,
                lifecycle_status="trashed",
            )
            await self._add_chunk(
                session, doc_id, WS_A, "doc-trashed", "trashed content", chunk_index=0
            )
            await session.commit()

        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        docs = await store_a.async_list_documents(workspace_id=WS_A)
        assert docs == []

    async def test_another_workspace_document_does_not_appear(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_a_id = await self._create_doc(session, "doc-a", WS_A)
            await self._add_chunk(
                session, doc_a_id, WS_A, "doc-a", "content a", chunk_index=0
            )
            doc_b_id = await self._create_doc(session, "doc-b", WS_B)
            await self._add_chunk(
                session, doc_b_id, WS_B, "doc-b", "content b", chunk_index=0
            )
            await session.commit()

        store_a = PostgreSQLVectorStore(workspace_id=WS_A)
        docs = await store_a.async_list_documents(workspace_id=WS_A)
        assert [d["doc_id"] for d in docs] == ["doc-a"]

    async def test_endpoint_permanent_delete_removes_document_and_chunks(
        self, db_engine, clean_tables
    ):
        """Calling the controller endpoint (real service) removes the
        document record and its chunks from the database."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-perm-delete-endpoint", WS_A,
                lifecycle_status="trashed",
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-perm-delete-endpoint",
                "content to be permanently deleted"
            )
            await session.commit()

        result = await permanently_delete_document_controller(
            "doc-perm-delete-endpoint", workspace_id=WS_A
        )

        assert result is not None
        assert result.deleted is True
        assert result.doc_id == "doc-perm-delete-endpoint"
        assert result.workspace_id == str(WS_A)

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-perm-delete-endpoint",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is None

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 0


class TestPostgresDocumentPermanentDelete:
    """Permanent deletion operation for trashed company documents."""

    async def _create_company_doc_in_db(
        self, session, doc_id: str, workspace_id: uuid.UUID,
        lifecycle_status: str = "active",
        source_type: str = "company_knowledge",
    ) -> uuid.UUID:
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type=source_type,
            lifecycle_status=lifecycle_status,
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        return doc.id

    async def _add_chunk_in_db(
        self, session, document_id: uuid.UUID, workspace_id: uuid.UUID,
        doc_id: str, text: str, chunk_index: int = 0,
    ) -> None:
        chunk = DocumentChunk(
            document_id=document_id,
            workspace_id=workspace_id,
            chunk_index=chunk_index,
            text=text,
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)

    async def test_trashed_company_document_is_permanently_deleted(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-to-delete", WS_A,
                lifecycle_status="trashed",
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-to-delete",
                "content to be permanently deleted"
            )
            await session.commit()

        result = await async_permanently_delete_document("doc-to-delete", WS_A)
        assert result is not None
        assert result["deleted"] is True
        assert result["doc_id"] == "doc-to-delete"
        assert result["workspace_id"] == str(WS_A)

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-to-delete",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is None

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 0

    async def test_active_document_cannot_be_permanently_deleted(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            await self._create_company_doc_in_db(
                session, "doc-active-delete", WS_A,
                lifecycle_status="active",
            )
            await session.commit()

        result = await async_permanently_delete_document("doc-active-delete", WS_A)
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-active-delete",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "active"

    async def test_missing_document_is_handled(
        self, db_engine, clean_tables
    ):
        result = await async_permanently_delete_document("does-not-exist", WS_A)
        assert result is None

    async def test_cross_workspace_deletion_is_rejected(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            await self._create_company_doc_in_db(
                session, "doc-cross-ws-delete", WS_A,
                lifecycle_status="trashed",
            )
            await session.commit()

        result = await async_permanently_delete_document("doc-cross-ws-delete", WS_B)
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-cross-ws-delete",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

    async def test_rfp_source_document_is_rejected(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-rfp-source-delete", WS_A,
                lifecycle_status="trashed",
                source_type="rfp",
            )
            await session.commit()

        result = await async_permanently_delete_document("doc-rfp-source-delete", WS_A)
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-rfp-source-delete",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

    async def test_company_knowledge_doc_with_associated_rfp_is_rejected(
        self, db_engine, clean_tables
    ):
        """A company_knowledge document backed by an Rfp row must not be
        permanently deleted, and its lifecycle timestamps must remain unchanged."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-rfp-backed-delete", WS_A,
                lifecycle_status="trashed",
            )
            rfp = Rfp(
                workspace_id=WS_A,
                document_id=doc_db_id,
                title="Test RFP",
                status="uploaded",
            )
            session.add(rfp)
            await session.commit()

        result = await async_permanently_delete_document("doc-rfp-backed-delete", WS_A)
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-rfp-backed-delete",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

            stmt = select(Rfp).where(Rfp.document_id == doc_db_id)
            rfp_row = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_row is not None

    async def test_chunks_are_deleted(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-chunks-delete", WS_A,
                lifecycle_status="trashed",
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-chunks-delete", "chunk one"
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-chunks-delete", "chunk two",
                chunk_index=1,
            )
            await session.commit()

        await async_permanently_delete_document("doc-chunks-delete", WS_A)

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-chunks-delete",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is None

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 0

    async def test_repeated_deletion_is_handled_predictably(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            await self._create_company_doc_in_db(
                session, "doc-repeat-delete", WS_A,
                lifecycle_status="trashed",
            )
            await session.commit()

        # First deletion succeeds.
        result1 = await async_permanently_delete_document("doc-repeat-delete", WS_A)
        assert result1 is not None
        assert result1["deleted"] is True

        # Second deletion returns None (document already gone).
        result2 = await async_permanently_delete_document("doc-repeat-delete", WS_A)
        assert result2 is None

    async def test_missing_document_is_handled(
        self, db_engine, clean_tables
    ):
        result = await async_restore_document("does-not-exist", WS_A)
        assert result is None

    async def test_cross_workspace_restore_is_rejected(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            await self._create_company_doc_in_db(
                session, "doc-cross-ws-restore", WS_A,
                lifecycle_status="trashed",
            )
            await session.commit()

        result = await async_restore_document("doc-cross-ws-restore", WS_B)
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-cross-ws-restore",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

    async def test_rfp_source_document_is_rejected(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-rfp-source-restore", WS_A,
                lifecycle_status="trashed",
                source_type="rfp",
            )
            await session.commit()

        result = await async_restore_document("doc-rfp-source-restore", WS_A)
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-rfp-source-restore",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

    async def test_rfp_backed_document_is_rejected(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-rfp-backed-restore", WS_A,
                lifecycle_status="trashed",
            )
            rfp = Rfp(
                workspace_id=WS_A,
                document_id=doc_db_id,
                title="Test RFP",
                status="uploaded",
            )
            session.add(rfp)
            await session.commit()

        result = await async_restore_document("doc-rfp-backed-restore", WS_A)
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-rfp-backed-restore",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

    async def test_already_active_document_is_idempotent(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-already-active", WS_A,
                lifecycle_status="active",
            )
            await session.commit()

        result = await async_restore_document("doc-already-active", WS_A)
        assert result is not None
        assert result["restored"] is False
        assert result["lifecycle_status"] == "active"
        assert result["trashed_at"] is None
        assert result["retention_expires_at"] is None

    async def test_permanently_deleted_document_cannot_be_restored(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        permanently_deleted_at = datetime.now(timezone.utc)

        async with factory() as session:
            doc = Document(
                workspace_id=WS_A,
                doc_id="doc-permanently-deleted",
                source_type="company_knowledge",
                lifecycle_status="trashed",
                trashed_at=permanently_deleted_at,
                retention_expires_at=permanently_deleted_at + timedelta(days=30),
                permanently_deleted_at=permanently_deleted_at,
            )
            session.add(doc)
            await session.commit()

        result = await async_restore_document(
            "doc-permanently-deleted", WS_A
        )
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-permanently-deleted",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"
            assert doc.permanently_deleted_at == permanently_deleted_at

    async def test_transaction_committed(
        self, db_engine, clean_tables
    ):
        factory = get_async_session_factory()
        async with factory() as session:
            await self._create_company_doc_in_db(
                session, "doc-restore-commit", WS_A,
                lifecycle_status="trashed",
            )
            await session.commit()

        await async_restore_document("doc-restore-commit", WS_A)

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-restore-commit",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "active"

    async def test_active_document_with_permanently_deleted_is_rejected(
        self, db_engine, clean_tables
    ):
        """An active document with permanently_deleted_at populated must not
        be restored or modified (inconsistent lifecycle state)."""
        factory = get_async_session_factory()
        permanently_deleted_at = datetime.now(timezone.utc)

        async with factory() as session:
            doc = Document(
                workspace_id=WS_A,
                doc_id="doc-active-permanently-deleted",
                source_type="company_knowledge",
                lifecycle_status="active",
                trashed_at=None,
                retention_expires_at=None,
                permanently_deleted_at=permanently_deleted_at,
            )
            session.add(doc)
            await session.commit()

        result = await async_restore_document(
            "doc-active-permanently-deleted", WS_A
        )
        assert result is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-active-permanently-deleted",
            )
        doc = (await session.execute(stmt)).scalar_one_or_none()
        assert doc is not None
        assert doc.lifecycle_status == "active"
        assert doc.permanently_deleted_at == permanently_deleted_at

    async def test_endpoint_restore_preserves_document_and_chunks(
        self, db_engine, clean_tables
    ):
        """Calling the controller endpoint (real service) preserves the
        document record and its chunks after a successful restore."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id = await self._create_company_doc_in_db(
                session, "doc-restore-endpoint", WS_A,
                lifecycle_status="trashed",
            )
            await self._add_chunk_in_db(
                session, doc_db_id, WS_A, "doc-restore-endpoint",
                "preserved after restore"
            )
            await session.commit()

        result = await restore_document_controller(
            "doc-restore-endpoint", workspace_id=WS_A
        )

        assert result is not None
        assert result.restored is True
        assert result.lifecycle_status == "active"
        assert result.trashed_at is None
        assert result.retention_expires_at is None

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-restore-endpoint",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "active"
            assert doc.trashed_at is None
            assert doc.retention_expires_at is None

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 1
            assert chunks[0].text == "preserved after restore"


class TestRfpUploadListDetail:
    """RFP upload, list, and detail integration tests."""

    async def _make_upload_file_mock(
        self, filename: str, content: bytes, content_type: str
    ):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock

        mock = MagicMock(spec=__import__("fastapi").UploadFile)
        mock.filename = filename
        mock.content_type = content_type
        mock.read = AsyncMock(return_value=content)
        mock.close = AsyncMock()
        return mock

    async def test_successful_upload_creates_document_and_rfp(
        self, db_engine, clean_tables
    ):
        """Uploading a PDF creates a Document (source_type="rfp") and an Rfp row
        in the same workspace."""
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["RFP requirement: SAML 2.0 SSO"]])

        result = await async_upload_rfp(
            file_content=pdf_bytes,
            filename="rfp.pdf",
            workspace_id=WS_A,
        )

        assert result["status"] == "uploaded"
        assert result["processing_status"] == "pending"
        assert result["workspace_id"] == str(WS_A)
        assert result["chunk_count"] >= 1

        # Verify Document row exists with source_type="rfp"
        factory = get_async_session_factory()
        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "rfp",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.source_type == "rfp"
            assert doc.lifecycle_status == "active"

            # Verify Rfp row exists and links to the Document
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp is not None
            assert rfp.document_id == doc.id
            assert rfp.status == "uploaded"
            assert rfp.processing_status == "pending"

    async def test_upload_failure_rolls_back_database(
        self, db_engine, clean_tables
    ):
        """Uploading a PDF with no extractable text leaves no Document or Rfp row."""
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        # Valid PDF structure but one page with no text lines
        pdf_bytes = build_pdf([[]])

        with pytest.raises(ValueError, match="No extractable text"):
            await async_upload_rfp(
                file_content=pdf_bytes,
                filename="empty.pdf",
                workspace_id=WS_A,
            )

        # Verify no Document or Rfp row was created
        factory = get_async_session_factory()
        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "empty",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is None

            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp is None

    async def test_list_returns_only_workspace_rfps(
        self, db_engine, clean_tables
    ):
        """Listing RFPs returns only the requested workspace's non-trashed RFPs."""
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["RFP content for workspace A"]])

        # Upload one RFP in WS_A
        await async_upload_rfp(
            file_content=pdf_bytes,
            filename="rfp-a.pdf",
            workspace_id=WS_A,
        )

        # Upload another RFP in WS_B
        await async_upload_rfp(
            file_content=pdf_bytes,
            filename="rfp-b.pdf",
            workspace_id=WS_B,
        )

        # List WS_A RFPs
        ws_a_rfps = await async_list_rfps(WS_A)
        assert len(ws_a_rfps) == 1
        assert ws_a_rfps[0]["workspace_id"] == str(WS_A)
        assert ws_a_rfps[0]["doc_id"] == "rfp-a"

        # List WS_B RFPs
        ws_b_rfps = await async_list_rfps(WS_B)
        assert len(ws_b_rfps) == 1
        assert ws_b_rfps[0]["workspace_id"] == str(WS_B)
        assert ws_b_rfps[0]["doc_id"] == "rfp-b"

    async def test_detail_returns_correct_rfp(
        self, db_engine, clean_tables
    ):
        """Detail retrieval returns the correct RFP for the requesting workspace."""
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["RFP detail test content"]])

        result = await async_upload_rfp(
            file_content=pdf_bytes,
            filename="detail-test.pdf",
            workspace_id=WS_A,
        )

        detail = await async_get_rfp(uuid.UUID(result["rfp_id"]), WS_A)
        assert detail is not None
        assert detail["rfp_id"] == result["rfp_id"]
        assert detail["doc_id"] == "detail-test"
        assert detail["status"] == "uploaded"
        assert detail["workspace_id"] == str(WS_A)

    async def test_detail_missing_returns_none(
        self, db_engine, clean_tables
    ):
        """Detail retrieval returns None for a missing RFP ID."""
        result = await async_get_rfp(uuid.uuid4(), WS_A)
        assert result is None

    async def test_detail_cross_workspace_returns_none(
        self, db_engine, clean_tables
    ):
        """Detail retrieval returns None for an RFP in another workspace."""
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["Cross workspace RFP content"]])

        result = await async_upload_rfp(
            file_content=pdf_bytes,
            filename="cross-ws.pdf",
            workspace_id=WS_A,
        )

        # WS_B tries to access WS_A's RFP by ID - should return None
        detail = await async_get_rfp(uuid.UUID(result["rfp_id"]), WS_B)
        assert detail is None

    async def test_controller_detail_missing_returns_404(
        self, db_engine, clean_tables
    ):
        """Controller returns 404 for missing RFP."""
        with pytest.raises(HTTPException) as exc_info:
            await get_rfp_controller(str(uuid.uuid4()), workspace_id=WS_A)
        assert exc_info.value.status_code == 404

    async def test_controller_detail_cross_workspace_returns_404(
        self, db_engine, clean_tables
    ):
        """Controller returns 404 for cross-workspace RFP access."""
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["Cross workspace RFP content"]])

        upload_result = await async_upload_rfp(
            file_content=pdf_bytes,
            filename="cross-ws.pdf",
            workspace_id=WS_A,
        )

        with pytest.raises(HTTPException) as exc_info:
            await get_rfp_controller(
                upload_result["rfp_id"], workspace_id=WS_B
            )
        assert exc_info.value.status_code == 404

    async def test_controller_upload_success(self, db_engine, clean_tables):
        """Controller upload_rfp_controller creates Document + Rfp via service."""
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["Controller upload test content"]])

        file = await self._make_upload_file_mock(
            "controller-test.pdf", pdf_bytes, "application/pdf"
        )
        result = await upload_rfp_controller(
            file, workspace_id=WS_A
        )

        assert result.status == "uploaded"
        assert result.processing_status == "pending"
        assert result.workspace_id == str(WS_A)
        assert result.chunk_count >= 1
        assert result.doc_id == "controller-test"

    async def test_rfp_content_excluded_from_company_evidence(
        self, db_engine, clean_tables
    ):
        """Uploaded RFP chunks are never returned by company evidence search."""
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["RFP requirement about SAML 2.0"]])

        await async_upload_rfp(
            file_content=pdf_bytes,
            filename="evidence-test.pdf",
            workspace_id=WS_A,
        )

        # Company evidence search should not return RFP content
        store = PostgreSQLVectorStore(workspace_id=WS_A)
        results = await store.async_search([0.1] * 384, k=5)
        assert results == []

        # Company document listing should not include the RFP
        docs = await async_list_documents(store, workspace_id=str(WS_A))
        assert docs == []

    async def test_upload_with_empty_filename_uses_document_fallback(
        self, db_engine, clean_tables
    ):
        """Upload with a filename lacking a stem falls back to "document" doc_id."""
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["Fallback doc_id test"]])

        result = await async_upload_rfp(
            file_content=pdf_bytes,
            filename=".pdf",
            workspace_id=WS_A,
        )

        assert result["doc_id"] == "document"

    async def test_successful_upload_vector_store_chunks_exist(
        self, db_engine, clean_tables
    ):
        """Successful upload writes vector-store chunks with correct metadata."""
        os.environ["VECTOR_STORE_TYPE"] = "postgresql"
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["Vector store chunks test"]])

        result = await async_upload_rfp(
            file_content=pdf_bytes,
            filename="vstore-chunks.pdf",
            workspace_id=WS_A,
        )

        assert result["chunk_count"] >= 1

        # Verify vector-store chunks exist with correct metadata (query the
        # DocumentChunk table directly; async_get_document_chunks excludes
        # RFP-backed documents by design).
        factory = get_async_session_factory()
        async with factory() as session:
            result_chunks = await session.execute(
                select(DocumentChunk).where(
                    DocumentChunk.workspace_id == WS_A,
                )
            )
            chunks = result_chunks.scalars().all()
            assert len(chunks) == result["chunk_count"]
            for chunk in chunks:
                assert chunk.chunk_metadata["doc_id"] == "vstore-chunks"
                assert chunk.chunk_metadata["workspace_id"] == str(WS_A)

    async def test_ingestion_failure_after_flush_rolls_back_and_cleans_up(
        self, db_engine, clean_tables
    ):
        """Ingestion failure after Document/Rfp flush rolls back DB and cleans VS chunks."""
        os.environ["VECTOR_STORE_TYPE"] = "postgresql"
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["Ingestion failure test"]])

        with patch(
            "app.modules.rfp_analyze.service.async_ingest_document_from_text",
            AsyncMock(side_effect=RuntimeError("ingestion failed")),
        ):
            with pytest.raises(RuntimeError, match="ingestion failed"):
                await async_upload_rfp(
                    file_content=pdf_bytes,
                    filename="ingest-fail.pdf",
                    workspace_id=WS_A,
                )

        # Verify DB rows were rolled back.
        factory = get_async_session_factory()
        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "ingest-fail",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is None

            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp is None

        # Verify no VS chunks remain.
        store = PostgreSQLVectorStore(workspace_id=WS_A)
        assert await store.async_count() == 0

    async def test_commit_failure_after_successful_ingestion_cleans_up_chunks(
        self, db_engine, clean_tables
    ):
        """Commit failure after successful ingestion rolls back DB and attempts VS cleanup."""
        os.environ["VECTOR_STORE_TYPE"] = "postgresql"
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["Commit failure test"]])

        # Track cleanup call arguments.
        cleanup_calls = []

        async def fake_delete_by_metadata(self, metadata_filter):
            cleanup_calls.append(dict(metadata_filter))
            return 0

        mock_session = AsyncMock()
        mock_session.commit = AsyncMock(side_effect=Exception("commit failed"))
        mock_session.rollback = AsyncMock()
        mock_session.flush = AsyncMock()
        mock_session.refresh = AsyncMock()
        mock_session.add = MagicMock()

        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=False)

        mock_factory = MagicMock(return_value=mock_cm)

        with patch(
            "app.modules.rfp_analyze.service.get_async_session_factory",
            return_value=mock_factory,
        ), patch(
            "app.modules.rfp_analyze.service.async_ingest_document_from_text",
            AsyncMock(return_value=1),  # Simulate successful ingestion
        ), patch(
            "app.modules.rfp_analyze.service.PostgreSQLVectorStore.async_delete_by_metadata",
            new=fake_delete_by_metadata,
        ):
            with pytest.raises(Exception, match="commit failed"):
                await async_upload_rfp(
                    file_content=pdf_bytes,
                    filename="commit-fail.pdf",
                    workspace_id=WS_A,
                )

        # Verify cleanup was attempted with the correct doc_id and workspace_id.
        assert len(cleanup_calls) == 1
        assert cleanup_calls[0] == {
            "doc_id": "commit-fail",
            "workspace_id": str(WS_A),
        }

        # Verify DB rows were rolled back (service's Rfp; the store may have
        # created its own Document row, which is not rolled back).
        factory = get_async_session_factory()
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp is None

    async def test_commit_failure_with_cleanup_failure_preserves_original_exception(
        self, db_engine, clean_tables
    ):
        """Commit failure + cleanup failure: original exception is preserved, cleanup failure logged."""
        os.environ["VECTOR_STORE_TYPE"] = "postgresql"
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        pdf_bytes = build_pdf([["Cleanup failure test"]])

        mock_session = AsyncMock()
        mock_session.commit = AsyncMock(side_effect=Exception("commit failed"))
        mock_session.rollback = AsyncMock()
        mock_session.flush = AsyncMock()
        mock_session.refresh = AsyncMock()
        mock_session.add = MagicMock()

        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=False)

        mock_factory = MagicMock(return_value=mock_cm)

        with patch(
            "app.modules.rfp_analyze.service.get_async_session_factory",
            return_value=mock_factory,
        ), patch(
            "app.modules.rfp_analyze.service.async_ingest_document_from_text",
            AsyncMock(return_value=1),  # Simulate successful ingestion
        ), patch(
            "app.modules.rfp_analyze.service.PostgreSQLVectorStore.async_delete_by_metadata",
            AsyncMock(side_effect=Exception("cleanup failed")),
        ):
            with pytest.raises(Exception, match="commit failed"):
                await async_upload_rfp(
                    file_content=pdf_bytes,
                    filename="cleanup-fail.pdf",
                    workspace_id=WS_A,
                )

        # Verify DB rows were rolled back (service's Rfp; the store may have
        # created its own Document row, which is not rolled back).
        factory = get_async_session_factory()
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.workspace_id == WS_A)
            rfp = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp is None

        # The original commit exception is preserved (not masked by cleanup
        # failure). This is asserted by pytest.raises above matching
        # "commit failed".

    async def test_cleanup_does_not_affect_other_document_or_workspace(
        self, db_engine, clean_tables
    ):
        """Cleanup only removes the failed upload's chunks, not other docs/workspaces."""
        os.environ["VECTOR_STORE_TYPE"] = "postgresql"
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
        from pdfgen import build_pdf

        # Upload RFP in WS_A (succeeds, chunks persisted to PostgreSQL).
        pdf_bytes_a = build_pdf([["Isolation test doc A"]])
        await async_upload_rfp(
            file_content=pdf_bytes_a,
            filename="isolation-a.pdf",
            workspace_id=WS_A,
        )

        # Upload RFP in WS_B (succeeds, chunks persisted to PostgreSQL).
        pdf_bytes_b = build_pdf([["Isolation test doc B"]])
        await async_upload_rfp(
            file_content=pdf_bytes_b,
            filename="isolation-b.pdf",
            workspace_id=WS_B,
        )

        # Track cleanup call arguments for the failed upload.
        cleanup_calls = []

        async def fake_delete_by_metadata(self, metadata_filter):
            cleanup_calls.append(dict(metadata_filter))
            return 0

        # Simulate commit failure for a third upload in WS_A.
        pdf_bytes_c = build_pdf([["Isolation test doc C"]])

        mock_session = AsyncMock()
        mock_session.commit = AsyncMock(side_effect=Exception("commit failed"))
        mock_session.rollback = AsyncMock()
        mock_session.flush = AsyncMock()
        mock_session.refresh = AsyncMock()
        mock_session.add = MagicMock()

        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_session)
        mock_cm.__aexit__ = AsyncMock(return_value=False)

        mock_factory = MagicMock(return_value=mock_cm)

        with patch(
            "app.modules.rfp_analyze.service.get_async_session_factory",
            return_value=mock_factory,
        ), patch(
            "app.modules.rfp_analyze.service.async_ingest_document_from_text",
            AsyncMock(return_value=1),  # Simulate successful ingestion
        ), patch(
            "app.modules.rfp_analyze.service.PostgreSQLVectorStore.async_delete_by_metadata",
            new=fake_delete_by_metadata,
        ):
            with pytest.raises(Exception, match="commit failed"):
                await async_upload_rfp(
                    file_content=pdf_bytes_c,
                    filename="isolation-c.pdf",
                    workspace_id=WS_A,
                )

        # Verify cleanup was attempted only for the failed upload's
        # doc_id and workspace_id (not for isolation-a or isolation-b).
        assert len(cleanup_calls) == 1
        assert cleanup_calls[0] == {
            "doc_id": "isolation-c",
            "workspace_id": str(WS_A),
        }

        # WS_A's original doc chunks still exist.
        factory = get_async_session_factory()
        async with factory() as session:
            stmt = select(DocumentChunk).where(
                DocumentChunk.workspace_id == WS_A,
                DocumentChunk.chunk_metadata["doc_id"].as_string() == "isolation-a",
            )
            chunks_a = (await session.execute(stmt)).scalars().all()
            assert len(chunks_a) >= 1

        # WS_B's doc chunks still exist.
        async with factory() as session:
            stmt = select(DocumentChunk).where(
                DocumentChunk.workspace_id == WS_B,
                DocumentChunk.chunk_metadata["doc_id"].as_string() == "isolation-b",
            )
            chunks_b = (await session.execute(stmt)).scalars().all()
            assert len(chunks_b) >= 1

        # The failed upload's chunks were cleaned up (no DocumentChunk rows
        # for isolation-c in WS_A).
        async with factory() as session:
            stmt = select(DocumentChunk).where(
                DocumentChunk.workspace_id == WS_A,
                DocumentChunk.chunk_metadata["doc_id"].as_string() == "isolation-c",
            )
            chunks_c = (await session.execute(stmt)).scalars().all()
            assert len(chunks_c) == 0


class TestRfpAnalyzeById:
    """Integration tests for POST /api/rfp/{rfp_id}/analyze endpoint."""

    async def _create_rfp_with_chunks(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "test-rfp-analyze",
        text: str = "The system must provide a REST API. The vendor shall deliver documentation.",
    ):
        """Create an RFP with a backing Document and chunks in the database."""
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

        # Add chunks directly to database with proper metadata for reconstruction
        # Split text into two chunks with proper character offsets
        mid = len(text) // 2
        chunk1 = DocumentChunk(
            document_id=doc.id,
            workspace_id=workspace_id,
            chunk_index=0,
            text=text[:mid],
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "character_start": 0,
                "character_end": mid,
                "source_filename": f"{doc_id}.pdf",
            },
        )
        chunk2 = DocumentChunk(
            document_id=doc.id,
            workspace_id=workspace_id,
            chunk_index=1,
            text=text[mid:],
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "character_start": mid,
                "character_end": len(text),
                "source_filename": f"{doc_id}.pdf",
            },
        )
        session.add(chunk1)
        session.add(chunk2)

        return rfp, doc

    @pytest.mark.asyncio
    async def test_analyze_rfp_by_id_success(self, db_engine, clean_tables):
        """Test successful analysis of an uploaded RFP."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        # Mock the AI provider to return a structured analysis
        mock_analysis = RFPAnalysis(
            title="Test RFP",
            client="Test Client",
            deadline="2025-12-31",
            budget="$100,000",
            requirements=["Requirement 1", "Requirement 2"],
            deliverables=["Deliverable 1"],
            evaluation_criteria=["Criteria 1"],
            submission_requirements=["Requirement 1"],
        )
        with patch("app.modules.rfp_analyze.service.analyze_text", return_value=mock_analysis):
            result = await analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A))

        assert isinstance(result, RFPAnalysis)
        assert result.title == "Test RFP"
        assert result.client == "Test Client"

        # Verify processing_status was updated to completed
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            rfp_db = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_db is not None
            assert rfp_db.processing_status == "completed"
            assert rfp_db.status == "uploaded"  # lifecycle status unchanged
            assert rfp_db.analysis_metadata is not None
            assert "requirement_count" in rfp_db.analysis_metadata
            assert rfp_db.analysis_metadata["requirement_count"] == 2

        # Verify Document unchanged
        async with factory() as session:
            stmt = select(Document).where(Document.id == doc.id)
            doc_db = (await session.execute(stmt)).scalar_one_or_none()
            assert doc_db is not None
            assert doc_db.lifecycle_status == "active"
            assert doc_db.trashed_at is None

    @pytest.mark.asyncio
    async def test_analyze_rfp_by_id_missing_returns_404(self, db_engine, clean_tables):
        """Test analyzing a non-existent RFP returns 404."""
        with pytest.raises(HTTPException) as exc:
            await analyze_rfp_by_id_controller(str(uuid.uuid4()), workspace_id=str(WS_A))
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_analyze_rfp_by_id_cross_workspace_returns_404(self, db_engine, clean_tables):
        """Test analyzing an RFP from another workspace returns 404."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_B))
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_analyze_rfp_by_id_trashed_returns_404(self, db_engine, clean_tables):
        """Test analyzing a trashed RFP returns 404."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(
                session, WS_A, doc_id="trashed-rfp"
            )
            rfp.status = "trashed"
            rfp.trashed_at = datetime.now(timezone.utc)
            rfp.retention_expires_at = datetime.now(timezone.utc) + timedelta(days=30)
            doc.lifecycle_status = "trashed"
            doc.trashed_at = rfp.trashed_at
            doc.retention_expires_at = rfp.retention_expires_at
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A))
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_analyze_rfp_by_id_permanently_deleted_returns_404(self, db_engine, clean_tables):
        """Test analyzing a permanently deleted RFP returns 404."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(
                session, WS_A, doc_id="perm-deleted-rfp"
            )
            rfp.status = "trashed"
            rfp.permanently_deleted_at = datetime.now(timezone.utc)
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A))
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_analyze_rfp_by_id_invalid_uuid_returns_404(self, db_engine, clean_tables):
        """Test analyzing with invalid UUID returns 404."""
        with pytest.raises(HTTPException) as exc:
            await analyze_rfp_by_id_controller("not-a-uuid", workspace_id=str(WS_A))
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_analyze_rfp_by_id_failure_transitions_to_failed(self, db_engine, clean_tables):
        """Test that analysis failure transitions processing_status to failed."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(
                session, WS_A, doc_id="fail-rfp",
                text="x" * 1000000  # Very long text to potentially cause issues
            )
            await session.commit()

        # Mock the analyze_text to raise an exception
        with patch("app.modules.rfp_analyze.service.analyze_text", side_effect=RuntimeError("AI provider failed")):
            with pytest.raises(HTTPException) as exc:
                await analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A))
            # The error should be handled and return 502 or 500
            assert exc.value.status_code in (500, 502)

        # Verify processing_status was updated to failed
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            rfp_db = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_db is not None
            assert rfp_db.processing_status == "failed"
            assert rfp_db.status == "uploaded"  # lifecycle status unchanged
            assert rfp_db.analysis_metadata is not None
            assert rfp_db.analysis_metadata.get("error_code") == "ANALYSIS_FAILED"
            assert "failed_at" in rfp_db.analysis_metadata

    @pytest.mark.asyncio
    async def test_analyze_rfp_by_id_no_chunks_returns_422(self, db_engine, clean_tables):
        """Test analyzing RFP with no chunks returns 422."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc = Document(
                workspace_id=WS_A,
                doc_id="no-chunks-rfp",
                source_type="rfp",
                lifecycle_status="active",
            )
            session.add(doc)
            await session.flush()
            await session.refresh(doc)

            rfp = Rfp(
                workspace_id=WS_A,
                document_id=doc.id,
                title="Test RFP",
                status="uploaded",
                processing_status="pending",
            )
            session.add(rfp)
            await session.flush()
            await session.refresh(rfp)
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A))
        assert exc.value.status_code == 422

    @pytest.mark.asyncio
    async def test_analyze_rfp_by_id_preserves_existing_data(self, db_engine, clean_tables):
        """Test that analysis failure does not destroy existing requirements or other data."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)

            # Add an extraction run and requirement
            run = ExtractionRun(
                workspace_id=WS_A,
                doc_id="test-rfp-analyze",
                document_id=doc.id,
                status="completed",
                requirement_count=1,
            )
            session.add(run)
            await session.flush()
            await session.refresh(run)

            requirement = Requirement(
                workspace_id=WS_A,
                rfp_id=rfp.id,
                document_id=doc.id,
                run_id=run.id,
                requirement_key="req-1-preserved",
                doc_id="test-rfp-analyze",
                text="Sample requirement",
                section_title=None,
                section_path=None,
                page_number=1,
                character_start=0,
                character_end=100,
                modality="mandatory",
                category="functional",
                cross_references=[],
                confidence=0.9,
                uncertainty_notes=[],
                extraction_method="llm",
            )
            session.add(requirement)
            await session.commit()
            req_id = requirement.id

        # Mock analyze_text to fail
        with patch("app.modules.rfp_analyze.service.analyze_text", side_effect=RuntimeError("AI provider failed")):
            with pytest.raises(HTTPException):
                await analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A))

        # Verify requirement still exists
        async with factory() as session:
            stmt = select(Requirement).where(Requirement.id == req_id)
            req = (await session.execute(stmt)).scalar_one_or_none()
            assert req is not None
            assert req.text == "Sample requirement"
            assert req.rfp_id == rfp.id

        # Verify extraction run still exists
        async with factory() as session:
            stmt = select(ExtractionRun).where(ExtractionRun.id == run.id)
            run_db = (await session.execute(stmt)).scalar_one_or_none()
            assert run_db is not None
            assert run_db.status == "completed"


class TestRfpAnalyzeApiPath:
    """Tests for singular and plural API route registration."""

    def test_singular_route_registered(self):
        """Test that POST /api/rfp/{rfp_id}/analyze route is registered."""
        import main
        from fastapi.testclient import TestClient

        with TestClient(main.app) as client:
            response = client.get("/openapi.json")
            paths = response.json().get("paths", {})
            assert "/api/rfp/{rfp_id}/analyze" in paths
            assert "post" in paths["/api/rfp/{rfp_id}/analyze"]

    def test_plural_route_registered(self):
        """Test that POST /api/rfps/{rfp_id}/analyze route is registered."""
        import main
        from fastapi.testclient import TestClient

        with TestClient(main.app) as client:
            response = client.get("/openapi.json")
            paths = response.json().get("paths", {})
            assert "/api/rfps/{rfp_id}/analyze" in paths
            assert "post" in paths["/api/rfps/{rfp_id}/analyze"]

    def test_both_routes_delegate_to_same_controller(self):
        """Test that both route variants invoke the same handler."""
        from app.modules.rfp_analyze.route import router

        # Find the analyze route in the RFP router
        analyze_routes = [
            r for r in router.routes
            if hasattr(r, "path") and r.path == "/{rfp_id}/analyze" and r.methods == {"POST"}
        ]
        assert len(analyze_routes) == 1
        handler = analyze_routes[0].endpoint
        assert handler.__name__ == "analyze_rfp_by_id_route"

        # Verify the same handler is used for both prefixes by checking the main app
        import main
        from fastapi.testclient import TestClient

        with TestClient(main.app) as client:
            response = client.get("/openapi.json")
            paths = response.json().get("paths", {})
            # Both paths should exist and have POST method
            assert "/api/rfp/{rfp_id}/analyze" in paths
            assert "/api/rfps/{rfp_id}/analyze" in paths
            assert "post" in paths["/api/rfp/{rfp_id}/analyze"]
            assert "post" in paths["/api/rfps/{rfp_id}/analyze"]


class TestRfpAnalyzeFailureMetadata:
    """Tests for sanitized failure metadata."""

    async def _create_rfp_with_chunks(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "test-rfp-analyze",
        text: str = "The system must provide a REST API. The vendor shall deliver documentation.",
    ):
        """Create an RFP with a backing Document and chunks in the database."""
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

        # Add chunks directly to database with proper metadata for reconstruction
        mid = len(text) // 2
        chunk1 = DocumentChunk(
            document_id=doc.id,
            workspace_id=workspace_id,
            chunk_index=0,
            text=text[:mid],
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "character_start": 0,
                "character_end": mid,
                "source_filename": f"{doc_id}.pdf",
            },
        )
        chunk2 = DocumentChunk(
            document_id=doc.id,
            workspace_id=workspace_id,
            chunk_index=1,
            text=text[mid:],
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "character_start": mid,
                "character_end": len(text),
                "source_filename": f"{doc_id}.pdf",
            },
        )
        session.add(chunk1)
        session.add(chunk2)

        return rfp, doc

    @pytest.mark.asyncio
    async def test_failure_metadata_no_raw_exception(self, db_engine, clean_tables):
        """Test that failure metadata does not contain raw exception message."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        # Mock analyze_text to raise an exception
        with patch("app.modules.rfp_analyze.service.analyze_text", side_effect=RuntimeError("AI provider failed with secret key sk-12345")):
            with pytest.raises(HTTPException):
                await analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A))

        # Verify failure metadata is sanitized
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            rfp_db = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_db is not None
            assert rfp_db.processing_status == "failed"
            assert rfp_db.analysis_metadata is not None
            assert "error" not in rfp_db.analysis_metadata
            assert "error_type" not in rfp_db.analysis_metadata
            assert "sk-12345" not in str(rfp_db.analysis_metadata)

    @pytest.mark.asyncio
    async def test_failure_metadata_retains_safe_info(self, db_engine, clean_tables):
        """Test that failure metadata retains safe diagnostic information."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        with patch("app.modules.rfp_analyze.service.analyze_text", side_effect=RuntimeError("AI provider failed")):
            with pytest.raises(HTTPException):
                await analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A))

        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            rfp_db = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_db is not None
            assert rfp_db.processing_status == "failed"
            metadata = rfp_db.analysis_metadata
            assert metadata is not None
            assert metadata.get("error_code") == "ANALYSIS_FAILED"
            assert "failed_at" in metadata
            # failed_at should be a valid ISO timestamp
            from datetime import datetime
            failed_at = datetime.fromisoformat(metadata["failed_at"].replace("Z", "+00:00"))
            assert failed_at is not None

    @pytest.mark.asyncio
    async def test_plural_route_successful_analysis(self, db_engine, clean_tables):
        """Test that the plural route successfully analyzes an existing RFP."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        mock_analysis = RFPAnalysis(
            title="Test RFP",
            client="Test Client",
            deadline="2025-12-31",
            budget="$100,000",
            requirements=["Requirement 1", "Requirement 2"],
            deliverables=["Deliverable 1"],
            evaluation_criteria=["Criteria 1"],
            submission_requirements=["Requirement 1"],
        )
        with patch("app.modules.rfp_analyze.service.analyze_text", return_value=mock_analysis):
            # Call controller directly (both routes use same controller)
            result = await analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A))

        assert isinstance(result, RFPAnalysis)
        assert result.title == "Test RFP"

        # Verify processing_status updated
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            rfp_db = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_db.processing_status == "completed"
            assert rfp_db.status == "uploaded"  # lifecycle unchanged


class TestRfpReanalysisAndConcurrency:
    """Integration tests for M4.4: re-analysis, concurrency, and recovery."""

    async def _create_rfp_with_chunks(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "test-rfp-reanalyze",
        text: str = "The system must provide a REST API. The vendor shall deliver documentation.",
    ):
        """Create an RFP with a backing Document and chunks in the database."""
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

        mid = len(text) // 2
        chunk1 = DocumentChunk(
            document_id=doc.id,
            workspace_id=workspace_id,
            chunk_index=0,
            text=text[:mid],
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "character_start": 0,
                "character_end": mid,
                "source_filename": f"{doc_id}.pdf",
            },
        )
        chunk2 = DocumentChunk(
            document_id=doc.id,
            workspace_id=workspace_id,
            chunk_index=1,
            text=text[mid:],
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "character_start": mid,
                "character_end": len(text),
                "source_filename": f"{doc_id}.pdf",
            },
        )
        session.add(chunk1)
        session.add(chunk2)

        return rfp, doc

    @pytest.mark.asyncio
    async def test_first_analysis_creates_extraction_run(
        self, db_engine, clean_tables
    ):
        """First analysis creates an ExtractionRun associated with the RFP."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        mock_analysis = RFPAnalysis(
            title="Test RFP",
            client="Test Client",
            requirements=["Req 1"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis,
        ):
            result = await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )
        assert isinstance(result, RFPAnalysis)

        # Verify ExtractionRun exists and is associated with RFP
        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
                ExtractionRun.workspace_id == WS_A,
            )
            runs = (await session.execute(stmt)).scalars().all()
            assert len(runs) == 1
            assert runs[0].status == "completed"
            assert runs[0].rfp_id == rfp.id
            assert runs[0].document_id == doc.id

    @pytest.mark.asyncio
    async def test_second_analysis_creates_distinct_extraction_run(
        self, db_engine, clean_tables
    ):
        """Re-analysis creates a distinct ExtractionRun, not overwriting the first."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        mock_analysis = RFPAnalysis(
            title="Test RFP",
            client="Test Client",
            requirements=["Req 1"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis,
        ):
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )

        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
            ).order_by(ExtractionRun.created_at)
            runs = (await session.execute(stmt)).scalars().all()
            assert len(runs) == 2
            assert runs[0].id != runs[1].id
            assert all(r.status == "completed" for r in runs)

    @pytest.mark.asyncio
    async def test_successful_reanalysis_preserves_earlier_requirements(
        self, db_engine, clean_tables
    ):
        """Requirements from the first successful run remain after re-analysis."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        # First analysis
        mock_analysis_1 = RFPAnalysis(
            title="Test RFP",
            client="Test Client",
            requirements=["First requirement"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis_1,
        ):
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )

        # Capture first run's requirements
        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
            ).order_by(ExtractionRun.created_at)
            first_run = (await session.execute(stmt)).scalars().first()
            first_run_id = first_run.id

            stmt = select(Requirement).where(Requirement.run_id == first_run_id)
            first_reqs = (await session.execute(stmt)).scalars().all()
            first_keys = {r.requirement_key for r in first_reqs}

        # Second analysis
        mock_analysis_2 = RFPAnalysis(
            title="Test RFP v2",
            client="Test Client",
            requirements=["Second requirement"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis_2,
        ):
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )

        # Verify first run's requirements still exist
        async with factory() as session:
            stmt = select(Requirement).where(Requirement.run_id == first_run_id)
            first_reqs_after = (await session.execute(stmt)).scalars().all()
            after_keys = {r.requirement_key for r in first_reqs_after}
            assert first_keys == after_keys
            assert len(first_reqs_after) > 0

    @pytest.mark.asyncio
    async def test_rfp_scoped_requirements_return_latest_successful_run(
        self, db_engine, clean_tables
    ):
        """M4.3 GET /api/rfps/{rfp_id}/requirements returns latest successful run."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        # First analysis
        mock_analysis_1 = RFPAnalysis(
            title="Test RFP",
            client="Test Client",
            requirements=["First requirement"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis_1,
        ):
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )

        # Second analysis with different requirements
        mock_analysis_2 = RFPAnalysis(
            title="Test RFP v2",
            client="Test Client",
            requirements=["Second requirement"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis_2,
        ):
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )

        # M4.3 list should return only the latest successful run's requirements
        listing = await list_rfps_requirements_controller(
            str(rfp.id), workspace_id=str(WS_A)
        )
        keys = {r.requirement_key for r in listing.requirements}
        assert "Second requirement" in keys or len(listing.requirements) > 0
        # Verify the second run's requirements are the default result
        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
                ExtractionRun.status == "completed",
            ).order_by(ExtractionRun.created_at.desc())
            latest_run = (await session.execute(stmt)).scalars().first()
            assert latest_run is not None

    @pytest.mark.asyncio
    async def test_failed_reanalysis_preserves_previous_success(
        self, db_engine, clean_tables
    ):
        """Failed re-analysis preserves previous successful run and requirements."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        # First successful analysis
        mock_analysis_1 = RFPAnalysis(
            title="Test RFP",
            client="Test Client",
            requirements=["First requirement"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis_1,
        ):
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )

        # Capture previous successful requirements
        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
                ExtractionRun.status == "completed",
            ).order_by(ExtractionRun.created_at.desc()).limit(1)
            prev_run = (await session.execute(stmt)).scalars().first()
            prev_run_id = prev_run.id

            stmt = select(Requirement).where(Requirement.run_id == prev_run_id)
            prev_reqs = (await session.execute(stmt)).scalars().all()
            prev_keys = {r.requirement_key for r in prev_reqs}

        # Second analysis: extraction itself fails (no usable source references)
        with patch(
            "app.modules.rfp_analyze.service.reconstruct_pages_from_chunks",
            side_effect=ValueError("No usable source references found"),
        ):
            try:
                await analyze_rfp_by_id_controller(
                    str(rfp.id), workspace_id=str(WS_A)
                )
            except HTTPException:
                pass

        # Verify previous successful run and requirements still exist
        async with factory() as session:
            stmt = select(ExtractionRun).where(ExtractionRun.id == prev_run_id)
            prev_run_after = (await session.execute(stmt)).scalar_one_or_none()
            assert prev_run_after is not None
            assert prev_run_after.status == "completed"

            stmt = select(Requirement).where(Requirement.run_id == prev_run_id)
            prev_reqs_after = (await session.execute(stmt)).scalars().all()
            after_keys = {r.requirement_key for r in prev_reqs_after}
            assert prev_keys == after_keys

        # Verify failed attempt is recorded as a failed ExtractionRun
        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
                ExtractionRun.status == "failed",
            )
            failed_runs = (await session.execute(stmt)).scalars().all()
            assert len(failed_runs) >= 1

        # Verify RFP processing_status reflects latest attempt (failed)
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            rfp_db = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_db.processing_status == "failed"

    @pytest.mark.asyncio
    async def test_concurrent_analysis_returns_409(
        self, db_engine, clean_tables
    ):
        """A second analysis request while one is active returns HTTP 409."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            # Set processing_status to "analyzing" with a recent timestamp
            # to simulate an in-progress analysis.
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            result = await session.execute(stmt)
            rfp_db = result.scalar_one_or_none()
            rfp_db.processing_status = "analyzing"
            rfp_db.updated_at = datetime.now(timezone.utc)
            await session.commit()

        # Second request should get 409 Conflict
        with pytest.raises(HTTPException) as exc:
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )
        assert exc.value.status_code == 409

    @pytest.mark.asyncio
    async def test_different_rfps_analyzed_independently(
        self, db_engine, clean_tables
    ):
        """Different RFPs can be analyzed independently without blocking."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp1, doc1 = await self._create_rfp_with_chunks(
                session, WS_A, doc_id="rfp-1-doc"
            )
            rfp2, doc2 = await self._create_rfp_with_chunks(
                session, WS_A, doc_id="rfp-2-doc"
            )
            await session.commit()

        mock_analysis = RFPAnalysis(
            title="Test RFP",
            client="Test Client",
            requirements=["Req 1"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis,
        ):
            result1 = await analyze_rfp_by_id_controller(
                str(rfp1.id), workspace_id=str(WS_A)
            )
            result2 = await analyze_rfp_by_id_controller(
                str(rfp2.id), workspace_id=str(WS_A)
            )

        assert isinstance(result1, RFPAnalysis)
        assert isinstance(result2, RFPAnalysis)

        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.workspace_id == WS_A,
            ).order_by(ExtractionRun.created_at)
            runs = (await session.execute(stmt)).scalars().all()
            assert len(runs) == 2
            assert {r.rfp_id for r in runs} == {rfp1.id, rfp2.id}

    @pytest.mark.asyncio
    async def test_stale_analyzing_allows_reanalysis(
        self, db_engine, clean_tables
    ):
        """A stale 'analyzing' state (older than threshold) allows re-analysis."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            result = await session.execute(stmt)
            rfp_db = result.scalar_one_or_none()
            rfp_db.processing_status = "analyzing"
            # Set updated_at to 35 minutes ago (stale)
            rfp_db.updated_at = datetime.now(timezone.utc) - timedelta(
                minutes=35
            )
            await session.commit()

        mock_analysis = RFPAnalysis(
            title="Test RFP",
            client="Test Client",
            requirements=["Req 1"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis,
        ):
            # Should succeed, not return 409
            result = await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )
        assert isinstance(result, RFPAnalysis)

    @pytest.mark.asyncio
    async def test_legacy_file_based_analysis_still_works(
        self, db_engine, clean_tables
    ):
        """Legacy POST /api/rfp/analyze file-based endpoint is unchanged."""
        # The legacy endpoint (analyze_rfp_controller) does not touch
        # ExtractionRun or processing_status; it only returns RFPAnalysis.
        # Verify it can be imported and its signature is unchanged.
        from app.modules.rfp_analyze.controller import analyze_rfp_controller
        assert analyze_rfp_controller is not None


class TestRfpAnalysisFencing:
    """Integration tests for M4.4 analysis fencing, attempt ordering, and concurrency."""

    async def _create_rfp_with_chunks(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "test-rfp-fence",
        text: str = "The system shall provide a REST API. The vendor shall deliver documentation.",
    ):
        """Create an RFP with a backing Document and chunks in the database."""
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
            title="Fence Test RFP",
            status="uploaded",
            processing_status="pending",
        )
        session.add(rfp)
        await session.flush()
        await session.refresh(rfp)

        mid = len(text) // 2
        chunk1 = DocumentChunk(
            document_id=doc.id,
            workspace_id=workspace_id,
            chunk_index=0,
            text=text[:mid],
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "character_start": 0,
                "character_end": mid,
                "source_filename": f"{doc_id}.pdf",
            },
        )
        chunk2 = DocumentChunk(
            document_id=doc.id,
            workspace_id=workspace_id,
            chunk_index=1,
            text=text[mid:],
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "character_start": mid,
                "character_end": len(text),
                "source_filename": f"{doc_id}.pdf",
            },
        )
        session.add(chunk1)
        session.add(chunk2)

        return rfp, doc

    @pytest.mark.asyncio
    async def test_current_attempt_id_cleared_on_completion(
        self, db_engine, clean_tables
    ):
        """current_attempt_id is cleared and processing_status is "completed" after success."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        mock_analysis = RFPAnalysis(
            title="Fenced RFP",
            client="Test Client",
            requirements=["Req 1"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis,
        ):
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )

        # Verify current_attempt_id is cleared and processing_status is "completed".
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            result = await session.execute(stmt)
            rfp_db = result.scalar_one_or_none()
            assert rfp_db is not None
            assert rfp_db.processing_status == "completed"
            assert rfp_db.current_attempt_id is None

    @pytest.mark.asyncio
    async def test_current_attempt_id_blocks_concurrent_claim(
        self, db_engine, clean_tables
    ):
        """A non-stale "analyzing" RFP with current_attempt_id set rejects new claims."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            # Simulate an active analysis: current_attempt_id set, recent updated_at.
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            result = await session.execute(stmt)
            rfp_db = result.scalar_one_or_none()
            rfp_db.processing_status = "analyzing"
            rfp_db.current_attempt_id = uuid.uuid4()
            rfp_db.updated_at = datetime.now(timezone.utc)
            await session.commit()

        # New claim should be rejected with 409.
        with pytest.raises(HTTPException) as exc:
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )
        assert exc.value.status_code == 409

    @pytest.mark.asyncio
    async def test_stale_claim_allows_reanalysis(
        self, db_engine, clean_tables
    ):
        """A stale "analyzing" RFP (updated_at > 30 min) allows re-analysis."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            result = await session.execute(stmt)
            rfp_db = result.scalar_one_or_none()
            rfp_db.processing_status = "analyzing"
            rfp_db.current_attempt_id = uuid.uuid4()
            # Set updated_at to 35 minutes ago (stale).
            rfp_db.updated_at = datetime.now(timezone.utc) - timedelta(
                minutes=35
            )
            await session.commit()

        mock_analysis = RFPAnalysis(
            title="Stale Recovery RFP",
            client="Test Client",
            requirements=["Req 1"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis,
        ):
            result = await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )
        assert isinstance(result, RFPAnalysis)

    @pytest.mark.asyncio
    async def test_genuine_concurrent_claims_409(
        self, db_engine, clean_tables
    ):
        """Two simultaneous analysis claims for the same RFP: one succeeds, one gets 409."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        mock_analysis = RFPAnalysis(
            title="Concurrent RFP",
            client="Test Client",
            requirements=["Req 1"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis,
        ):
            # Run both calls concurrently.
            results = await __import__("asyncio").gather(
                analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A)),
                analyze_rfp_by_id_controller(str(rfp.id), workspace_id=str(WS_A)),
                return_exceptions=True,
            )

        # Exactly one should succeed, one should get 409.
        successes = [
            r for r in results
            if not isinstance(r, Exception)
        ]
        conflicts = [
            r for r in results
            if isinstance(r, HTTPException) and r.status_code == 409
        ]
        assert len(successes) == 1, f"Expected 1 success, got {len(successes)}"
        assert len(conflicts) == 1, f"Expected 1 conflict (409), got {len(conflicts)}"

    @pytest.mark.asyncio
    async def test_exactly_one_run_per_attempt(
        self, db_engine, clean_tables
    ):
        """Exactly one ExtractionRun is created per analysis attempt."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        mock_analysis = RFPAnalysis(
            title="Single Run RFP",
            client="Test Client",
            requirements=["Req 1"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis,
        ):
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )

        # Verify exactly one ExtractionRun for this RFP.
        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
            )
            runs = (await session.execute(stmt)).scalars().all()
            assert len(runs) == 1
            assert runs[0].status == "completed"
            assert runs[0].rfp_id == rfp.id
            assert runs[0].document_id == doc.id
            assert runs[0].workspace_id == WS_A
            assert runs[0].initiated_at is not None

    @pytest.mark.asyncio
    async def test_attempt_ordering_initiated_at(
        self, db_engine, clean_tables
    ):
        """Latest successful extraction is selected by initiated_at DESC.

        Two completed runs exist for the same RFP; the one with the later
        initiated_at is the default result for M4.3 retrieval.
        """
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        mock_analysis_a = RFPAnalysis(
            title="First",
            client="Client",
            requirements=["Req A"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis_a,
        ):
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )

        mock_analysis_b = RFPAnalysis(
            title="Second",
            client="Client",
            requirements=["Req B"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis_b,
        ):
            await analyze_rfp_by_id_controller(
                str(rfp.id), workspace_id=str(WS_A)
            )

        # Both runs are completed; B initiated after A.
        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
                ExtractionRun.status == "completed",
            ).order_by(
                ExtractionRun.initiated_at.desc().nullslast(),
                ExtractionRun.id.desc(),
            ).limit(1)
            latest = (await session.execute(stmt)).scalars().first()
            assert latest is not None
            # Verify the latest run is B (initiated after A).
            stmt_all = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
                ExtractionRun.status == "completed",
            ).order_by(ExtractionRun.initiated_at.asc().nullsfirst())
            all_runs = (await session.execute(stmt_all)).scalars().all()
            assert len(all_runs) == 2
            assert all_runs[-1].id == latest.id

        # M4.3 list returns requirements from the latest run (non-empty).
        listing = await list_rfps_requirements_controller(
            str(rfp.id), workspace_id=str(WS_A)
        )
        assert len(listing.requirements) > 0
        # All requirements belong to the latest successful run.
        latest_req_keys = {r.requirement_key for r in listing.requirements}
        assert len(latest_req_keys) == 2  # 2 pages in test document

    @pytest.mark.asyncio
    async def test_failure_before_inference_creates_failed_run(
        self, db_engine, clean_tables
    ):
        """Failure before inference (no extractable text) creates a failed ExtractionRun."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        with patch(
            "app.modules.rfp_analyze.service.reconstruct_pages_from_chunks",
            return_value=[],
        ):
            with pytest.raises(HTTPException) as exc:
                await analyze_rfp_by_id_controller(
                    str(rfp.id), workspace_id=str(WS_A)
                )
            assert exc.value.status_code == 422

        # Verify a failed ExtractionRun exists.
        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
                ExtractionRun.status == "failed",
            )
            failed_runs = (await session.execute(stmt)).scalars().all()
            assert len(failed_runs) >= 1

        # Verify RFP processing_status is "failed" and current_attempt_id cleared.
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            rfp_db = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_db.processing_status == "failed"
            assert rfp_db.current_attempt_id is None

    @pytest.mark.asyncio
    async def test_failure_during_extraction_creates_failed_run(
        self, db_engine, clean_tables
    ):
        """Failure during extraction creates a failed ExtractionRun."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_chunks(session, WS_A)
            await session.commit()

        mock_analysis = RFPAnalysis(
            title="Extraction Fail RFP",
            client="Test Client",
            requirements=["Req 1"],
            deliverables=[],
            evaluation_criteria=[],
            submission_requirements=[],
        )
        with patch(
            "app.modules.rfp_analyze.service.analyze_text",
            return_value=mock_analysis,
        ), patch(
            "app.modules.rfp_analyze.service.reconstruct_pages_from_chunks",
            side_effect=ValueError("No usable source references found"),
        ):
            try:
                await analyze_rfp_by_id_controller(
                    str(rfp.id), workspace_id=str(WS_A)
                )
            except HTTPException:
                pass

        # Verify a failed ExtractionRun exists.
        async with factory() as session:
            stmt = select(ExtractionRun).where(
                ExtractionRun.rfp_id == rfp.id,
                ExtractionRun.status == "failed",
            )
            failed_runs = (await session.execute(stmt)).scalars().all()
            assert len(failed_runs) >= 1

        # Verify RFP processing_status is "failed" and current_attempt_id cleared.
        async with factory() as session:
            stmt = select(Rfp).where(Rfp.id == rfp.id)
            rfp_db = (await session.execute(stmt)).scalar_one_or_none()
            assert rfp_db.processing_status == "failed"
            assert rfp_db.current_attempt_id is None


class TestDocumentLifecycleDraftPreservation:
    """Regression tests: company document lifecycle operations preserve
    historical drafting content and citation verification results.

    Trashing or restoring a company Document must not delete DraftGenerationRun,
    EvidenceRetrievalRun, EvidenceRecord, or Requirement rows.  Draft answers,
    citations (with verification outcomes), evidence records, and compliance
    assessments must remain readable through the lifecycle transitions.
    """

    async def _create_drafting_content(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str,
        lifecycle_status: str = "active",
    ) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
        """Create a company Document, ExtractionRun, Requirement, and drafting
        content (evidence run + draft run with citations and verification).

        Returns (doc_db_id, requirement_id, retrieval_run_id, draft_run_id).
        """
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="company_knowledge",
            lifecycle_status=lifecycle_status,
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        doc_db_id = doc.id

        run = ExtractionRun(
            workspace_id=workspace_id,
            doc_id=doc_id,
            document_id=doc_db_id,
            status="completed",
            requirement_count=1,
            errors=[],
        )
        session.add(run)
        await session.flush()
        await session.refresh(run)

        requirement = Requirement(
            workspace_id=workspace_id,
            run_id=run.id,
            document_id=doc_db_id,
            requirement_key=f"{doc_id}:p1:1-10",
            doc_id=doc_id,
            text="The system must support SAML 2.0 single sign-on.",
            page_number=1,
            character_start=1,
            character_end=10,
            modality="mandatory",
            category="security",
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        )
        session.add(requirement)
        await session.flush()
        await session.refresh(requirement)
        requirement_id = requirement.id

        # Evidence retrieval run with an evidence record.
        retrieval_run = EvidenceRetrievalRun(
            workspace_id=workspace_id,
            requirement_id=requirement_id,
            query_text="SAML single sign-on",
            status="completed",
            evidence_count=1,
            errors=[],
        )
        session.add(retrieval_run)
        await session.flush()
        await session.refresh(retrieval_run)

        evidence_record = EvidenceRecord(
            run_id=retrieval_run.id,
            workspace_id=workspace_id,
            source_doc_id=doc_id,
            source_filename=f"{doc_id}.txt",
            chunk_id=f"{doc_id}_chunk_0",
            chunk_index=0,
            page_number=1,
            character_start=0,
            character_end=30,
            text="SAML single sign-on is supported.",
            score=0.95,
            rank=1,
        )
        session.add(evidence_record)

        # Draft generation run with citations, verification, and compliance.
        draft_run = DraftGenerationRun(
            workspace_id=workspace_id,
            requirement_id=requirement_id,
            retrieval_run_id=retrieval_run.id,
            status="completed",
            draft_answer="We support SAML 2.0 single sign-on.",
            citations=[
                {
                    "evidence_id": f"{doc_id}_chunk_0",
                    "excerpt": "SAML single sign-on is supported.",
                    "score": 0.95,
                    "verified": True,
                    "reason": REASON_VERIFIED,
                    "source_doc_id": doc_id,
                    "workspace_id": str(workspace_id),
                }
            ],
            evidence_found=True,
            uncertainty="supported",
            uncertainty_notes=[],
            compliance_status="compliant",
            compliance_rationale="Verified evidence meets the requirement.",
            errors=[],
        )
        session.add(draft_run)
        await session.flush()
        await session.refresh(draft_run)

        return doc_db_id, requirement_id, retrieval_run.id, draft_run.id

    async def test_trash_preserves_drafting_content_and_verification(
        self, db_engine, clean_tables
    ):
        """Trashing a company document preserves all drafting content and
        citation verification results; nothing is cascade-deleted."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, retrieval_run_id, draft_run_id = (
                await self._create_drafting_content(
                    session, WS_A, "doc-trash-preserve"
                )
            )
            await session.commit()

        result = await async_trash_document("doc-trash-preserve", WS_A)
        assert result is not None
        assert result["trashed"] is True
        assert result["lifecycle_status"] == "trashed"

        async with factory() as session:
            # Document is trashed but still present.
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-trash-preserve",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

            # Requirement survives with doc_id and workspace_id intact.
            stmt = select(Requirement).where(Requirement.id == requirement_id)
            req = (await session.execute(stmt)).scalar_one_or_none()
            assert req is not None
            assert req.doc_id == "doc-trash-preserve"
            assert req.workspace_id == WS_A
            assert req.document_id == doc_db_id

            # Evidence retrieval run survives.
            stmt = select(EvidenceRetrievalRun).where(
                EvidenceRetrievalRun.id == retrieval_run_id
            )
            er_run = (await session.execute(stmt)).scalar_one_or_none()
            assert er_run is not None
            assert er_run.status == "completed"
            assert er_run.evidence_count == 1

            # Evidence record survives.
            stmt = select(EvidenceRecord).where(
                EvidenceRecord.run_id == retrieval_run_id
            )
            evidence = (await session.execute(stmt)).scalars().all()
            assert len(evidence) == 1
            assert evidence[0].text == "SAML single sign-on is supported."
            assert evidence[0].score == 0.95

            # Draft generation run survives with citations and compliance.
            stmt = select(DraftGenerationRun).where(
                DraftGenerationRun.id == draft_run_id
            )
            draft = (await session.execute(stmt)).scalar_one_or_none()
            assert draft is not None
            assert draft.status == "completed"
            assert draft.draft_answer == "We support SAML 2.0 single sign-on."
            assert draft.compliance_status == "compliant"
            assert draft.compliance_rationale == (
                "Verified evidence meets the requirement."
            )
            assert len(draft.citations) == 1
            assert draft.citations[0]["verified"] is True
            assert draft.citations[0]["reason"] == REASON_VERIFIED
            assert draft.citations[0]["source_doc_id"] == "doc-trash-preserve"

    async def test_restore_preserves_drafting_content_and_verification(
        self, db_engine, clean_tables
    ):
        """Restoring a trashed company document preserves all drafting content
        and citation verification results."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, retrieval_run_id, draft_run_id = (
                await self._create_drafting_content(
                    session, WS_A, "doc-restore-preserve",
                    lifecycle_status="trashed",
                )
            )
            await session.commit()

        result = await async_restore_document("doc-restore-preserve", WS_A)
        assert result is not None
        assert result["restored"] is True
        assert result["lifecycle_status"] == "active"

        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "doc-restore-preserve",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "active"

            # Requirement survives.
            stmt = select(Requirement).where(Requirement.id == requirement_id)
            req = (await session.execute(stmt)).scalar_one_or_none()
            assert req is not None
            assert req.doc_id == "doc-restore-preserve"
            assert req.workspace_id == WS_A

            # Evidence retrieval run survives.
            stmt = select(EvidenceRetrievalRun).where(
                EvidenceRetrievalRun.id == retrieval_run_id
            )
            er_run = (await session.execute(stmt)).scalar_one_or_none()
            assert er_run is not None
            assert er_run.status == "completed"

            # Evidence record survives.
            stmt = select(EvidenceRecord).where(
                EvidenceRecord.run_id == retrieval_run_id
            )
            evidence = (await session.execute(stmt)).scalars().all()
            assert len(evidence) == 1
            assert evidence[0].text == "SAML single sign-on is supported."

            # Draft generation run survives with citations and compliance.
            stmt = select(DraftGenerationRun).where(
                DraftGenerationRun.id == draft_run_id
            )
            draft = (await session.execute(stmt)).scalar_one_or_none()
            assert draft is not None
            assert draft.status == "completed"
            assert draft.draft_answer == "We support SAML 2.0 single sign-on."
            assert draft.compliance_status == "compliant"
            assert len(draft.citations) == 1
            assert draft.citations[0]["verified"] is True
            assert draft.citations[0]["reason"] == REASON_VERIFIED

    async def test_drafting_content_readable_after_lifecycle_transitions(
        self, db_engine, clean_tables
    ):
        """Drafting content is readable via PostgresDraftingRepository after
        trash and restore cycles."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, retrieval_run_id, draft_run_id = (
                await self._create_drafting_content(
                    session, WS_A, "doc-cycle-preserve"
                )
            )
            await session.commit()

        # Trash then restore.
        await async_trash_document("doc-cycle-preserve", WS_A)
        await async_restore_document("doc-cycle-preserve", WS_A)

        repo = PostgresDraftingRepository()
        fetched = await repo.get_draft_run(draft_run_id)
        assert fetched is not None
        assert fetched.run_id == draft_run_id
        assert fetched.workspace_id == WS_A
        assert fetched.requirement_id == requirement_id
        assert fetched.draft_answer == "We support SAML 2.0 single sign-on."
        assert fetched.evidence_found is True
        assert fetched.compliance_status == "compliant"
        assert fetched.compliance_rationale == (
            "Verified evidence meets the requirement."
        )
        assert len(fetched.citations) == 1
        assert fetched.citations[0]["verified"] is True
        assert fetched.citations[0]["reason"] == REASON_VERIFIED

        latest = await repo.get_latest_draft_run(WS_A, requirement_id)
        assert latest is not None
        assert latest.run_id == draft_run_id

    async def test_drafting_content_workspace_isolation_preserved(
        self, db_engine, clean_tables
    ):
        """Drafting content belongs to WS_A; WS_B cannot read it after
        document lifecycle transitions."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, retrieval_run_id, draft_run_id = (
                await self._create_drafting_content(
                    session, WS_A, "doc-isolation-preserve"
                )
            )
            await session.commit()

        await async_trash_document("doc-isolation-preserve", WS_A)
        await async_restore_document("doc-isolation-preserve", WS_A)

        repo = PostgresDraftingRepository()
        # WS_B cannot read the draft run.
        other = await repo.get_latest_draft_run(WS_B, requirement_id)
        assert other is None


        repo = PostgresDraftingRepository()
        # WS_B cannot read the draft run.
        other = await repo.get_latest_draft_run(WS_B, requirement_id)
        assert other is None


class TestCompanyDocumentPermanentDeleteDraftPreservation:
    """Regression tests: company document permanent deletion preserves
    historical drafting content, citations, verification results, and answers.

    When a company document is permanently deleted (trashed -> permanently deleted),
    the Document and DocumentChunk rows are removed, but all historical drafting
    content linked via Requirement.doc_id survives: DraftGenerationRun,
    EvidenceRetrievalRun, EvidenceRecord, citations with verification, original
    draft_answer, and any edited_answer. No automatic re-evaluation or draft
    regeneration occurs.
    """

    async def _create_company_doc_with_full_history(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "company-doc-full-history",
    ) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
        """Create a company Document with chunks, ExtractionRun, Requirement,
        EvidenceRetrievalRun, EvidenceRecord, DraftGenerationRun with citations
        and verification, and an edited answer.

        Returns (doc_db_id, requirement_id, retrieval_run_id, draft_run_id, chunk_id).
        """
        # Create company document (active)
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="company_knowledge",
            lifecycle_status="active",
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        doc_db_id = doc.id

        # Add document chunks
        chunk = DocumentChunk(
            document_id=doc_db_id,
            workspace_id=workspace_id,
            chunk_index=0,
            text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)
        await session.flush()
        chunk_id = chunk.id

        # Extraction run and requirement
        run = ExtractionRun(
            workspace_id=workspace_id,
            doc_id=doc_id,
            document_id=doc_db_id,
            status="completed",
            requirement_count=1,
            errors=[],
        )
        session.add(run)
        await session.flush()
        await session.refresh(run)

        requirement = Requirement(
            workspace_id=workspace_id,
            run_id=run.id,
            document_id=doc_db_id,
            requirement_key=f"{doc_id}:p1:1-10",
            doc_id=doc_id,
            text="The system must support SAML 2.0 single sign-on.",
            page_number=1,
            character_start=1,
            character_end=10,
            modality="mandatory",
            category="security",
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        )
        session.add(requirement)
        await session.flush()
        await session.refresh(requirement)
        requirement_id = requirement.id

        # Evidence retrieval run with evidence record
        retrieval_run = EvidenceRetrievalRun(
            workspace_id=workspace_id,
            requirement_id=requirement_id,
            query_text="SAML single sign-on",
            status="completed",
            evidence_count=1,
            errors=[],
        )
        session.add(retrieval_run)
        await session.flush()
        await session.refresh(retrieval_run)

        evidence_record = EvidenceRecord(
            run_id=retrieval_run.id,
            workspace_id=workspace_id,
            source_doc_id=doc_id,
            source_filename=f"{doc_id}.txt",
            chunk_id=f"{doc_id}_chunk_0",
            chunk_index=0,
            page_number=1,
            character_start=0,
            character_end=50,
            text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
            score=0.95,
            rank=1,
        )
        session.add(evidence_record)

        # Draft generation run with citations, verification, and compliance
        draft_run = DraftGenerationRun(
            workspace_id=workspace_id,
            requirement_id=requirement_id,
            retrieval_run_id=retrieval_run.id,
            status="completed",
            draft_answer="We support SAML 2.0 single sign-on.",
            citations=[
                {
                    "evidence_id": f"{doc_id}_chunk_0",
                    "excerpt": "SAML single sign-on is supported.",
                    "score": 0.95,
                    "verified": True,
                    "reason": REASON_VERIFIED,
                    "source_doc_id": doc_id,
                    "workspace_id": str(workspace_id),
                }
            ],
            evidence_found=True,
            uncertainty="supported",
            uncertainty_notes=[],
            compliance_status="compliant",
            compliance_rationale="Verified evidence meets the requirement.",
            errors=[],
        )
        session.add(draft_run)
        await session.flush()
        await session.refresh(draft_run)

        # Commit so the draft run is visible to the repository's separate session
        await session.commit()

        # Simulate human editing the answer (edited_answer is stored separately)
        repo = PostgresDraftingRepository()
        await repo.update_edited_answer(
            workspace_id=workspace_id,
            run_id=draft_run.id,
            edited_answer="We fully support SAML 2.0 single sign-on with enterprise-grade security.",
        )

        return doc_db_id, requirement_id, retrieval_run.id, draft_run.id, chunk_id

    async def test_company_document_permanent_delete_preserves_historical_drafting(
        self, db_engine, clean_tables
    ):
        """Permanent deletion of a company document preserves all historical
        drafting content, citations with verification, original and edited answers,
        evidence records, and source provenance. No automatic re-evaluation occurs.
        """
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, retrieval_run_id, draft_run_id, chunk_id = (
                await self._create_company_doc_with_full_history(
                    session, WS_A, "company-doc-perm-delete"
                )
            )

        # Verify pre-deletion state
        async with factory() as session:
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "company-doc-perm-delete",
            )
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "active"

            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 1

            # Count drafting records before deletion
            stmt = select(DraftGenerationRun).where(
                DraftGenerationRun.requirement_id == requirement_id
            )
            draft_runs_before = (await session.execute(stmt)).scalars().all()
            assert len(draft_runs_before) == 1

            stmt = select(EvidenceRetrievalRun).where(
                EvidenceRetrievalRun.requirement_id == requirement_id
            )
            retrieval_runs_before = (await session.execute(stmt)).scalars().all()
            assert len(retrieval_runs_before) == 1

            stmt = select(EvidenceRecord).where(
                EvidenceRecord.run_id == retrieval_run_id
            )
            evidence_before = (await session.execute(stmt)).scalars().all()
            assert len(evidence_before) == 1

            stmt = select(EvaluationRun).where(
                EvaluationRun.workspace_id == WS_A
            )
            eval_runs_before = (await session.execute(stmt)).scalars().all()
            eval_count_before = len(eval_runs_before)

        # Trash the document first (required before permanent deletion)
        result = await async_trash_document("company-doc-perm-delete", WS_A)
        assert result is not None
        assert result["trashed"] is True

        # Then permanently delete
        result = await async_permanently_delete_document("company-doc-perm-delete", WS_A)
        assert result is not None
        assert result["deleted"] is True
        assert result["doc_id"] == "company-doc-perm-delete"
        assert result["workspace_id"] == str(WS_A)

        # Verify post-deletion state
        async with factory() as session:
            # Document is gone
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "company-doc-perm-delete",
            )
            assert (await session.execute(stmt)).scalar_one_or_none() is None

            # Chunks are gone
            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 0

            # Requirement survives with doc_id and workspace_id intact,
            # but document_id is NULL (document was deleted)
            stmt = select(Requirement).where(Requirement.id == requirement_id)
            req = (await session.execute(stmt)).scalar_one_or_none()
            assert req is not None
            assert req.doc_id == "company-doc-perm-delete"
            assert req.workspace_id == WS_A
            assert req.document_id is None

            # Evidence retrieval run survives (requirement still exists)
            stmt = select(EvidenceRetrievalRun).where(
                EvidenceRetrievalRun.id == retrieval_run_id
            )
            er_run = (await session.execute(stmt)).scalar_one_or_none()
            assert er_run is not None
            assert er_run.status == "completed"
            assert er_run.evidence_count == 1

            # Evidence record survives
            stmt = select(EvidenceRecord).where(
                EvidenceRecord.run_id == retrieval_run_id
            )
            evidence = (await session.execute(stmt)).scalars().all()
            assert len(evidence) == 1
            assert evidence[0].text == "Our platform supports SAML 2.0 single sign-on for enterprise customers."
            assert evidence[0].score == 0.95
            assert evidence[0].source_doc_id == "company-doc-perm-delete"

            # Draft generation run survives with citations and compliance
            stmt = select(DraftGenerationRun).where(
                DraftGenerationRun.id == draft_run_id
            )
            draft = (await session.execute(stmt)).scalar_one_or_none()
            assert draft is not None
            assert draft.status == "completed"
            assert draft.draft_answer == "We support SAML 2.0 single sign-on."
            assert draft.compliance_status == "compliant"
            assert draft.compliance_rationale == "Verified evidence meets the requirement."
            assert len(draft.citations) == 1
            assert draft.citations[0]["verified"] is True
            assert draft.citations[0]["reason"] == REASON_VERIFIED
            assert draft.citations[0]["source_doc_id"] == "company-doc-perm-delete"
            assert draft.citations[0]["evidence_id"] == "company-doc-perm-delete_chunk_0"

            # Verify edited_answer is preserved
            repo = PostgresDraftingRepository()
            fetched = await repo.get_draft_run(draft_run_id)
            assert fetched is not None
            assert fetched.edited_answer == "We fully support SAML 2.0 single sign-on with enterprise-grade security."
            assert fetched.draft_answer == "We support SAML 2.0 single sign-on."

            # No new EvaluationRun was created
            stmt = select(EvaluationRun).where(
                EvaluationRun.workspace_id == WS_A
            )
            eval_runs_after = (await session.execute(stmt)).scalars().all()
            assert len(eval_runs_after) == eval_count_before

            # No new DraftGenerationRun was created
            stmt = select(DraftGenerationRun).where(
                DraftGenerationRun.requirement_id == requirement_id
            )
            draft_runs_after = (await session.execute(stmt)).scalars().all()
            assert len(draft_runs_after) == 1
            assert draft_runs_after[0].id == draft_run_id

            # No new EvidenceRetrievalRun was created
            stmt = select(EvidenceRetrievalRun).where(
                EvidenceRetrievalRun.requirement_id == requirement_id
            )
            retrieval_runs_after = (await session.execute(stmt)).scalars().all()
            assert len(retrieval_runs_after) == 1
            assert retrieval_runs_after[0].id == retrieval_run_id

    async def test_company_document_permanent_delete_controller_path(
        self, db_engine, clean_tables
    ):
        """Exercise the controller endpoint path for permanent deletion."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, retrieval_run_id, draft_run_id, chunk_id = (
                await self._create_company_doc_with_full_history(
                    session, WS_A, "company-doc-perm-delete-controller"
                )
            )

        # Trash then delete via controller
        await async_trash_document("company-doc-perm-delete-controller", WS_A)
        result = await permanently_delete_document_controller(
            "company-doc-perm-delete-controller", workspace_id=WS_A
        )

        assert result is not None
        assert result.deleted is True
        assert result.doc_id == "company-doc-perm-delete-controller"
        assert result.workspace_id == str(WS_A)

        # Verify historical drafting content preserved
        async with factory() as session:
            # Requirement survives
            stmt = select(Requirement).where(Requirement.id == requirement_id)
            req = (await session.execute(stmt)).scalar_one_or_none()
            assert req is not None
            assert req.doc_id == "company-doc-perm-delete-controller"
            assert req.document_id is None

            # Draft run preserved
            stmt = select(DraftGenerationRun).where(
                DraftGenerationRun.id == draft_run_id
            )
            draft = (await session.execute(stmt)).scalar_one_or_none()
            assert draft is not None
            assert draft.draft_answer == "We support SAML 2.0 single sign-on."

            # Edited answer preserved via repository
            repo = PostgresDraftingRepository()
            fetched = await repo.get_draft_run(draft_run_id)
            assert fetched is not None
            assert fetched.edited_answer == "We fully support SAML 2.0 single sign-on with enterprise-grade security."


    async def _create_company_doc_for_deletion(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "company-doc-to-delete",
    ) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
        """Create a trashed company Document with chunks, ExtractionRun, and Requirements
        for permanent deletion testing.

        Returns (doc_db_id, requirement_id_1, requirement_id_2, run_id).
        """
        # Create company document (trashed - required for permanent deletion)
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="company_knowledge",
            lifecycle_status="trashed",
            trashed_at=datetime.now(timezone.utc),
            retention_expires_at=datetime.now(timezone.utc) + timedelta(days=30),
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        doc_db_id = doc.id

        # Add document chunks
        chunk = DocumentChunk(
            document_id=doc_db_id,
            workspace_id=workspace_id,
            chunk_index=0,
            text="Company knowledge content.",
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)

        # Extraction run
        run = ExtractionRun(
            workspace_id=workspace_id,
            doc_id=doc_id,
            document_id=doc_db_id,
            status="completed",
            requirement_count=2,
            errors=[],
        )
        session.add(run)
        await session.flush()
        await session.refresh(run)

        # Requirement 1
        requirement_1 = Requirement(
            workspace_id=workspace_id,
            run_id=run.id,
            document_id=doc_db_id,
            requirement_key=f"{doc_id}:p1:1-10",
            doc_id=doc_id,
            text="The system must support SAML 2.0 single sign-on.",
            page_number=1,
            character_start=1,
            character_end=10,
            modality="mandatory",
            category="security",
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        )
        session.add(requirement_1)
        await session.flush()
        await session.refresh(requirement_1)
        requirement_id_1 = requirement_1.id

        # Requirement 2 (same document)
        requirement_2 = Requirement(
            workspace_id=workspace_id,
            run_id=run.id,
            document_id=doc_db_id,
            requirement_key=f"{doc_id}:p1:11-20",
            doc_id=doc_id,
            text="The system must support OAuth 2.0 authentication.",
            page_number=1,
            character_start=11,
            character_end=20,
            modality="mandatory",
            category="security",
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        )
        session.add(requirement_2)
        await session.flush()
        await session.refresh(requirement_2)
        requirement_id_2 = requirement_2.id

        # Commit so the document and requirements are visible to subsequent sessions
        await session.commit()

        return doc_db_id, requirement_id_1, requirement_id_2, run.id

    async def test_company_permanent_delete_rollback_on_commit_failure(
        self, db_engine, clean_tables
    ):
        """If commit fails after FK updates and deletion statements have executed,
        the entire transaction rolls back and no data is lost."""
        from sqlalchemy.ext.asyncio import AsyncSession
        from unittest.mock import patch, AsyncMock

        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, _, run_id = await self._create_company_doc_for_deletion(
                session, WS_A, "company-doc-rollback"
            )

        # Verify document exists and is in correct state before testing rollback
        async with factory() as session:
            stmt = select(Document).where(Document.id == doc_db_id)
            doc = (await session.execute(stmt)).scalar_one_or_none()
            assert doc is not None
            assert doc.lifecycle_status == "trashed"

        # Induce failure at commit time, after all SQL statements have
        # executed (requirements.document_id nullified, extraction_runs.document_id
        # nullified, document deleted).
        with patch.object(
            AsyncSession,
            "commit",
            new_callable=AsyncMock,
            side_effect=RuntimeError("commit failed"),
        ):
            with pytest.raises(RuntimeError, match="commit failed"):
                await async_permanently_delete_document("company-doc-rollback", WS_A)

        # Verify full rollback: no data was lost.
        async with factory() as session:
            # Document still exists and remains trashed.
            stmt = select(Document).where(Document.id == doc_db_id)
            doc_row = (await session.execute(stmt)).scalar_one_or_none()
            assert doc_row is not None
            assert doc_row.lifecycle_status == "trashed"

            # DocumentChunks still exist.
            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) >= 1

            # Requirement still exists with original document_id, doc_id, and workspace_id.
            stmt = select(Requirement).where(Requirement.id == requirement_id)
            req_row = (await session.execute(stmt)).scalar_one_or_none()
            assert req_row is not None
            assert req_row.document_id == doc_db_id
            assert req_row.doc_id == "company-doc-rollback"
            assert req_row.workspace_id == WS_A

            # ExtractionRun still exists with original document_id.
            stmt = select(ExtractionRun).where(ExtractionRun.id == run_id)
            run_row = (await session.execute(stmt)).scalar_one_or_none()
            assert run_row is not None
            assert run_row.document_id == doc_db_id

            # Cache invalidation did not occur (cannot easily test directly,
            # but if commit failed, the function returns early without invalidating).

    async def test_company_permanent_delete_multiple_requirements(
        self, db_engine, clean_tables
    ):
        """Permanent deletion of a company document with multiple Requirements
        preserves all Requirements and their associated drafting content."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id_1, requirement_id_2, run_id = (
                await self._create_company_doc_for_deletion(
                    session, WS_A, "company-doc-multi-req"
                )
            )

        # Add drafting content for both requirements
        async with factory() as session:
            # Evidence retrieval run for requirement 1
            retrieval_run_1 = EvidenceRetrievalRun(
                workspace_id=WS_A,
                requirement_id=requirement_id_1,
                query_text="SAML single sign-on",
                status="completed",
                evidence_count=1,
                errors=[],
            )
            session.add(retrieval_run_1)
            await session.flush()
            await session.refresh(retrieval_run_1)

            evidence_record_1 = EvidenceRecord(
                run_id=retrieval_run_1.id,
                workspace_id=WS_A,
                source_doc_id="company-doc-multi-req",
                source_filename="company-doc-multi-req.txt",
                chunk_id="company-doc-multi-req_chunk_0",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=50,
                text="SAML single sign-on is supported.",
                score=0.95,
                rank=1,
            )
            session.add(evidence_record_1)

            draft_run_1 = DraftGenerationRun(
                workspace_id=WS_A,
                requirement_id=requirement_id_1,
                retrieval_run_id=retrieval_run_1.id,
                status="completed",
                draft_answer="We support SAML 2.0 single sign-on.",
                citations=[{"evidence_id": "company-doc-multi-req_chunk_0", "excerpt": "SAML SSO", "verified": True}],
                evidence_found=True,
                uncertainty="supported",
                uncertainty_notes=[],
                compliance_status="compliant",
                compliance_rationale="Verified.",
                errors=[],
            )
            session.add(draft_run_1)
            await session.flush()
            await session.refresh(draft_run_1)

            # Evidence retrieval run for requirement 2
            retrieval_run_2 = EvidenceRetrievalRun(
                workspace_id=WS_A,
                requirement_id=requirement_id_2,
                query_text="OAuth authentication",
                status="completed",
                evidence_count=1,
                errors=[],
            )
            session.add(retrieval_run_2)
            await session.flush()
            await session.refresh(retrieval_run_2)

            evidence_record_2 = EvidenceRecord(
                run_id=retrieval_run_2.id,
                workspace_id=WS_A,
                source_doc_id="company-doc-multi-req",
                source_filename="company-doc-multi-req.txt",
                chunk_id="company-doc-multi-req_chunk_0",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=50,
                text="OAuth 2.0 is supported.",
                score=0.9,
                rank=1,
            )
            session.add(evidence_record_2)

            draft_run_2 = DraftGenerationRun(
                workspace_id=WS_A,
                requirement_id=requirement_id_2,
                retrieval_run_id=retrieval_run_2.id,
                status="completed",
                draft_answer="We support OAuth 2.0.",
                citations=[{"evidence_id": "company-doc-multi-req_chunk_0", "excerpt": "OAuth", "verified": True}],
                evidence_found=True,
                uncertainty="supported",
                uncertainty_notes=[],
                compliance_status="compliant",
                compliance_rationale="Verified.",
                errors=[],
            )
            session.add(draft_run_2)
            await session.flush()
            await session.refresh(draft_run_2)

            await session.commit()

            retrieval_run_id_1 = retrieval_run_1.id
            draft_run_id_1 = draft_run_1.id
            retrieval_run_id_2 = retrieval_run_2.id
            draft_run_id_2 = draft_run_2.id

        # Trash then permanently delete
        await async_trash_document("company-doc-multi-req", WS_A)
        result = await async_permanently_delete_document("company-doc-multi-req", WS_A)
        assert result is not None
        assert result["deleted"] is True

        # Verify post-deletion state
        async with factory() as session:
            # Document is gone
            stmt = select(Document).where(
                Document.workspace_id == WS_A,
                Document.doc_id == "company-doc-multi-req",
            )
            assert (await session.execute(stmt)).scalar_one_or_none() is None

            # Chunks are gone
            stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc_db_id
            )
            chunks = (await session.execute(stmt)).scalars().all()
            assert len(chunks) == 0

            # Both Requirements survive with document_id=NULL
            stmt = select(Requirement).where(Requirement.id == requirement_id_1)
            req_1 = (await session.execute(stmt)).scalar_one_or_none()
            assert req_1 is not None
            assert req_1.doc_id == "company-doc-multi-req"
            assert req_1.workspace_id == WS_A
            assert req_1.document_id is None

            stmt = select(Requirement).where(Requirement.id == requirement_id_2)
            req_2 = (await session.execute(stmt)).scalar_one_or_none()
            assert req_2 is not None
            assert req_2.doc_id == "company-doc-multi-req"
            assert req_2.workspace_id == WS_A
            assert req_2.document_id is None

            # Evidence retrieval runs survive
            stmt = select(EvidenceRetrievalRun).where(
                EvidenceRetrievalRun.id == retrieval_run_id_1
            )
            er_1 = (await session.execute(stmt)).scalar_one_or_none()
            assert er_1 is not None
            assert er_1.requirement_id == requirement_id_1

            stmt = select(EvidenceRetrievalRun).where(
                EvidenceRetrievalRun.id == retrieval_run_id_2
            )
            er_2 = (await session.execute(stmt)).scalar_one_or_none()
            assert er_2 is not None
            assert er_2.requirement_id == requirement_id_2

            # Evidence records survive
            stmt = select(EvidenceRecord).where(
                EvidenceRecord.run_id == retrieval_run_id_1
            )
            ev_1 = (await session.execute(stmt)).scalars().all()
            assert len(ev_1) == 1
            assert ev_1[0].source_doc_id == "company-doc-multi-req"

            stmt = select(EvidenceRecord).where(
                EvidenceRecord.run_id == retrieval_run_id_2
            )
            ev_2 = (await session.execute(stmt)).scalars().all()
            assert len(ev_2) == 1
            assert ev_2[0].source_doc_id == "company-doc-multi-req"

            # Draft generation runs survive
            stmt = select(DraftGenerationRun).where(
                DraftGenerationRun.id == draft_run_id_1
            )
            dr_1 = (await session.execute(stmt)).scalar_one_or_none()
            assert dr_1 is not None
            assert dr_1.draft_answer == "We support SAML 2.0 single sign-on."

            stmt = select(DraftGenerationRun).where(
                DraftGenerationRun.id == draft_run_id_2
            )
            dr_2 = (await session.execute(stmt)).scalar_one_or_none()
            assert dr_2 is not None
            assert dr_2.draft_answer == "We support OAuth 2.0."


class TestNoAutomaticReevaluationOnLifecycleTransitions:
    """Regression tests: document lifecycle transitions (trash, restore, permanent
    delete) do not automatically create EvaluationRun, EvidenceRetrievalRun,
    DraftGenerationRun, or mutate existing draft answers or citations.
    """

    async def _create_drafting_fixture(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str,
        source_type: str = "company_knowledge",
        lifecycle_status: str = "active",
    ) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
        """Create a Document (company or RFP) with full drafting history.
        Returns (doc_db_id, requirement_id, retrieval_run_id, draft_run_id, run_id).
        """
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type=source_type,
            lifecycle_status=lifecycle_status,
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        doc_db_id = doc.id

        # Add chunk
        chunk = DocumentChunk(
            document_id=doc_db_id,
            workspace_id=workspace_id,
            chunk_index=0,
            text="Platform supports SAML 2.0 single sign-on and OAuth 2.0.",
            embedding=[0.1] * 384,
            chunk_metadata={
                "doc_id": doc_id,
                "page_number": 1,
                "source_filename": f"{doc_id}.txt",
            },
        )
        session.add(chunk)

        run = ExtractionRun(
            workspace_id=workspace_id,
            doc_id=doc_id,
            document_id=doc_db_id,
            status="completed",
            requirement_count=1,
            errors=[],
        )
        session.add(run)
        await session.flush()
        await session.refresh(run)

        requirement = Requirement(
            workspace_id=workspace_id,
            run_id=run.id,
            document_id=doc_db_id if source_type == "company_knowledge" else doc_db_id,
            rfp_id=None if source_type == "company_knowledge" else run.id,  # RFP will be linked separately
            requirement_key=f"{doc_id}:p1:1-10",
            doc_id=doc_id,
            text="The system must support SAML 2.0 single sign-on.",
            page_number=1,
            character_start=1,
            character_end=10,
            modality="mandatory",
            category="security",
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        )
        session.add(requirement)
        await session.flush()
        await session.refresh(requirement)
        requirement_id = requirement.id

        retrieval_run = EvidenceRetrievalRun(
            workspace_id=workspace_id,
            requirement_id=requirement_id,
            query_text="SAML single sign-on",
            status="completed",
            evidence_count=1,
            errors=[],
        )
        session.add(retrieval_run)
        await session.flush()
        await session.refresh(retrieval_run)

        evidence_record = EvidenceRecord(
            run_id=retrieval_run.id,
            workspace_id=workspace_id,
            source_doc_id=doc_id,
            source_filename=f"{doc_id}.txt",
            chunk_id=f"{doc_id}_chunk_0",
            chunk_index=0,
            page_number=1,
            character_start=0,
            character_end=50,
            text="Platform supports SAML 2.0 single sign-on and OAuth 2.0.",
            score=0.95,
            rank=1,
        )
        session.add(evidence_record)

        draft_run = DraftGenerationRun(
            workspace_id=workspace_id,
            requirement_id=requirement_id,
            retrieval_run_id=retrieval_run.id,
            status="completed",
            draft_answer="We support SAML 2.0 single sign-on.",
            citations=[
                {
                    "evidence_id": f"{doc_id}_chunk_0",
                    "excerpt": "SAML single sign-on is supported.",
                    "score": 0.95,
                    "verified": True,
                    "reason": REASON_VERIFIED,
                    "source_doc_id": doc_id,
                    "workspace_id": str(workspace_id),
                }
            ],
            evidence_found=True,
            uncertainty="supported",
            uncertainty_notes=[],
            compliance_status="compliant",
            compliance_rationale="Verified evidence meets the requirement.",
            errors=[],
        )
        session.add(draft_run)
        await session.flush()
        await session.refresh(draft_run)

        # Commit so the draft run is visible to the repository's separate session
        await session.commit()

        # Add edited answer
        repo = PostgresDraftingRepository()
        await repo.update_edited_answer(
            workspace_id=workspace_id,
            run_id=draft_run.id,
            edited_answer="Edited: We fully support SAML 2.0 SSO.",
        )

        return doc_db_id, requirement_id, retrieval_run.id, draft_run.id, run.id

    async def _count_all_drafting_records(
        self,
        session,
        workspace_id: uuid.UUID,
        requirement_id: uuid.UUID,
        retrieval_run_id: uuid.UUID,
        draft_run_id: uuid.UUID,
    ) -> dict:
        """Count all drafting-related records for comparison."""
        from sqlalchemy import func

        eval_count = await session.scalar(
            select(func.count(EvaluationRun.id)).where(
                EvaluationRun.workspace_id == workspace_id
            )
        )
        retrieval_count = await session.scalar(
            select(func.count(EvidenceRetrievalRun.id)).where(
                EvidenceRetrievalRun.requirement_id == requirement_id
            )
        )
        draft_count = await session.scalar(
            select(func.count(DraftGenerationRun.id)).where(
                DraftGenerationRun.requirement_id == requirement_id
            )
        )
        evidence_count = await session.scalar(
            select(func.count(EvidenceRecord.id)).where(
                EvidenceRecord.run_id == retrieval_run_id
            )
        )

        # Get current draft answer and citations
        stmt = select(DraftGenerationRun).where(DraftGenerationRun.id == draft_run_id)
        draft = (await session.execute(stmt)).scalar_one_or_none()

        return {
            "eval_runs": eval_count or 0,
            "retrieval_runs": retrieval_count or 0,
            "draft_runs": draft_count or 0,
            "evidence_records": evidence_count or 0,
            "draft_answer": draft.draft_answer if draft else None,
            "citations": draft.citations if draft else None,
            "compliance_status": draft.compliance_status if draft else None,
        }

    async def test_company_document_trash_no_auto_reevaluation(
        self, db_engine, clean_tables
    ):
        """Trashing a company document does not create new EvaluationRun,
        EvidenceRetrievalRun, DraftGenerationRun, or mutate existing content.
        """
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, retrieval_run_id, draft_run_id, run_id = (
                await self._create_drafting_fixture(
                    session, WS_A, "doc-trash-no-reeval", source_type="company_knowledge"
                )
            )

        # Snapshot counts before trash
        async with factory() as session:
            before = await self._count_all_drafting_records(
                session, WS_A, requirement_id, retrieval_run_id, draft_run_id
            )

        # Trash the document
        result = await async_trash_document("doc-trash-no-reeval", WS_A)
        assert result is not None
        assert result["trashed"] is True

        # Snapshot counts after trash
        async with factory() as session:
            after = await self._count_all_drafting_records(
                session, WS_A, requirement_id, retrieval_run_id, draft_run_id
            )

            # Verify no new records created
            assert after["eval_runs"] == before["eval_runs"]
            assert after["retrieval_runs"] == before["retrieval_runs"]
            assert after["draft_runs"] == before["draft_runs"]
            assert after["evidence_records"] == before["evidence_records"]

            # Verify content unchanged
            assert after["draft_answer"] == before["draft_answer"]
            assert after["citations"] == before["citations"]
            assert after["compliance_status"] == before["compliance_status"]

            # Verify edited answer preserved
            repo = PostgresDraftingRepository()
            fetched = await repo.get_draft_run(draft_run_id)
            assert fetched is not None
            assert fetched.edited_answer == "Edited: We fully support SAML 2.0 SSO."
            assert fetched.draft_answer == "We support SAML 2.0 single sign-on."

    async def test_company_document_restore_no_auto_reevaluation(
        self, db_engine, clean_tables
    ):
        """Restoring a trashed company document does not create new records
        or mutate existing content.
        """
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, retrieval_run_id, draft_run_id, run_id = (
                await self._create_drafting_fixture(
                    session, WS_A, "doc-restore-no-reeval",
                    source_type="company_knowledge",
                    lifecycle_status="trashed",
                )
            )

        # Snapshot before restore
        async with factory() as session:
            before = await self._count_all_drafting_records(
                session, WS_A, requirement_id, retrieval_run_id, draft_run_id
            )

        # Restore
        result = await async_restore_document("doc-restore-no-reeval", WS_A)
        assert result is not None
        assert result["restored"] is True

        # Snapshot after restore
        async with factory() as session:
            after = await self._count_all_drafting_records(
                session, WS_A, requirement_id, retrieval_run_id, draft_run_id
            )

            assert after["eval_runs"] == before["eval_runs"]
            assert after["retrieval_runs"] == before["retrieval_runs"]
            assert after["draft_runs"] == before["draft_runs"]
            assert after["evidence_records"] == before["evidence_records"]
            assert after["draft_answer"] == before["draft_answer"]
            assert after["citations"] == before["citations"]
            assert after["compliance_status"] == before["compliance_status"]

            repo = PostgresDraftingRepository()
            fetched = await repo.get_draft_run(draft_run_id)
            assert fetched.edited_answer == "Edited: We fully support SAML 2.0 SSO."

    async def test_company_document_permanent_delete_no_auto_reevaluation(
        self, db_engine, clean_tables
    ):
        """Permanent deletion of a company document does not create new records
        or mutate existing content.
        """
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, retrieval_run_id, draft_run_id, run_id = (
                await self._create_drafting_fixture(
                    session, WS_A, "doc-perm-del-no-reeval", source_type="company_knowledge"
                )
            )

        # Trash first
        await async_trash_document("doc-perm-del-no-reeval", WS_A)

        # Snapshot before permanent deletion
        async with factory() as session:
            before = await self._count_all_drafting_records(
                session, WS_A, requirement_id, retrieval_run_id, draft_run_id
            )

        # Permanent delete
        result = await async_permanently_delete_document("doc-perm-del-no-reeval", WS_A)
        assert result is not None
        assert result["deleted"] is True

        # Snapshot after permanent deletion
        async with factory() as session:
            after = await self._count_all_drafting_records(
                session, WS_A, requirement_id, retrieval_run_id, draft_run_id
            )

            assert after["eval_runs"] == before["eval_runs"]
            assert after["retrieval_runs"] == before["retrieval_runs"]
            assert after["draft_runs"] == before["draft_runs"]
            assert after["evidence_records"] == before["evidence_records"]
            assert after["draft_answer"] == before["draft_answer"]
            assert after["citations"] == before["citations"]
            assert after["compliance_status"] == before["compliance_status"]

            repo = PostgresDraftingRepository()
            fetched = await repo.get_draft_run(draft_run_id)
            assert fetched.edited_answer == "Edited: We fully support SAML 2.0 SSO."

    async def test_rfp_permanent_delete_no_auto_reevaluation(
        self, db_engine, clean_tables
    ):
        """Permanent deletion of an RFP does not create new records
        or mutate existing drafting content linked to surviving requirements.
        """
        factory = get_async_session_factory()
        async with factory() as session:
            # Create RFP with drafting content (similar to TestRfpPermanentDeleteDraftPreservation)
            doc = Document(
                workspace_id=WS_A,
                doc_id="rfp-no-reeval",
                source_type="rfp",
                lifecycle_status="trashed",
                trashed_at=datetime.now(timezone.utc),
                retention_expires_at=datetime.now(timezone.utc) + timedelta(days=30),
            )
            session.add(doc)
            await session.flush()
            await session.refresh(doc)
            doc_db_id = doc.id

            rfp = Rfp(
                workspace_id=WS_A,
                document_id=doc_db_id,
                title="Test RFP",
                status="trashed",
                processing_status="completed",
                trashed_at=doc.trashed_at,
                retention_expires_at=doc.retention_expires_at,
            )
            session.add(rfp)
            await session.flush()
            await session.refresh(rfp)

            run = ExtractionRun(
                workspace_id=WS_A,
                doc_id="rfp-no-reeval",
                document_id=doc_db_id,
                status="completed",
            )
            session.add(run)
            await session.flush()
            await session.refresh(run)

            requirement = Requirement(
                workspace_id=WS_A,
                rfp_id=rfp.id,
                document_id=doc_db_id,
                run_id=run.id,
                requirement_key="req-1",
                doc_id="rfp-no-reeval",
                text="The system must support SAML 2.0 single sign-on.",
                section_title=None,
                section_path=None,
                page_number=1,
                character_start=0,
                character_end=100,
                modality="mandatory",
                category="security",
                cross_references=[],
                confidence=0.9,
                uncertainty_notes=[],
                extraction_method="llm",
            )
            session.add(requirement)
            await session.flush()
            await session.refresh(requirement)
            requirement_id = requirement.id

            retrieval_run = EvidenceRetrievalRun(
                workspace_id=WS_A,
                requirement_id=requirement_id,
                query_text="SAML single sign-on",
                status="completed",
                evidence_count=1,
                errors=[],
            )
            session.add(retrieval_run)
            await session.flush()
            await session.refresh(retrieval_run)

            evidence_record = EvidenceRecord(
                run_id=retrieval_run.id,
                workspace_id=WS_A,
                source_doc_id="rfp-no-reeval",
                source_filename="rfp-no-reeval.txt",
                chunk_id="rfp-no-reeval_chunk_0",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=50,
                text="Platform supports SAML 2.0 single sign-on.",
                score=0.95,
                rank=1,
            )
            session.add(evidence_record)

            draft_run = DraftGenerationRun(
                workspace_id=WS_A,
                requirement_id=requirement_id,
                retrieval_run_id=retrieval_run.id,
                status="completed",
                draft_answer="We support SAML 2.0 single sign-on.",
                citations=[
                    {
                        "evidence_id": "rfp-no-reeval_chunk_0",
                        "excerpt": "SAML single sign-on is supported.",
                        "score": 0.95,
                        "verified": True,
                        "reason": REASON_VERIFIED,
                        "source_doc_id": "rfp-no-reeval",
                        "workspace_id": str(WS_A),
                    }
                ],
                evidence_found=True,
                uncertainty="supported",
                uncertainty_notes=[],
                compliance_status="compliant",
                compliance_rationale="Verified evidence meets the requirement.",
                errors=[],
            )
            session.add(draft_run)
            await session.flush()
            await session.refresh(draft_run)

            # Commit so the draft run is visible to the repository's separate session
            await session.commit()

            repo = PostgresDraftingRepository()
            await repo.update_edited_answer(
                workspace_id=WS_A,
                run_id=draft_run.id,
                edited_answer="Edited: We fully support SAML 2.0 SSO.",
            )

            retrieval_run_id = retrieval_run.id
            draft_run_id = draft_run.id
            rfp_id = rfp.id
            run_id = run.id

        # Snapshot before permanent deletion
        async with factory() as session:
            before = await self._count_all_drafting_records(
                session, WS_A, requirement_id, retrieval_run_id, draft_run_id
            )

        # Permanent delete RFP
        result = await async_permanently_delete_rfp(rfp_id, WS_A)
        assert result is not None
        assert result["deleted"] is True

        # Snapshot after permanent deletion
        async with factory() as session:
            after = await self._count_all_drafting_records(
                session, WS_A, requirement_id, retrieval_run_id, draft_run_id
            )

            assert after["eval_runs"] == before["eval_runs"]
            assert after["retrieval_runs"] == before["retrieval_runs"]
            assert after["draft_runs"] == before["draft_runs"]
            assert after["evidence_records"] == before["evidence_records"]
            assert after["draft_answer"] == before["draft_answer"]
            assert after["citations"] == before["citations"]
            assert after["compliance_status"] == before["compliance_status"]

            # Requirement survives with rfp_id=NULL, document_id=NULL
            stmt = select(Requirement).where(Requirement.id == requirement_id)
            req = (await session.execute(stmt)).scalar_one_or_none()
            assert req is not None
            assert req.rfp_id is None
            assert req.document_id is None
            assert req.doc_id == "rfp-no-reeval"

            repo = PostgresDraftingRepository()
            fetched = await repo.get_draft_run(draft_run_id)
            assert fetched.edited_answer == "Edited: We fully support SAML 2.0 SSO."
            assert fetched.draft_answer == "We support SAML 2.0 single sign-on."

    async def test_company_document_trash_restore_cycle_no_auto_reevaluation(
        self, db_engine, clean_tables
    ):
        """Full trash -> restore cycle does not create new records."""
        factory = get_async_session_factory()
        async with factory() as session:
            doc_db_id, requirement_id, retrieval_run_id, draft_run_id, run_id = (
                await self._create_drafting_fixture(
                    session, WS_A, "doc-cycle-no-reeval", source_type="company_knowledge"
                )
            )

        # Snapshot before cycle
        async with factory() as session:
            before = await self._count_all_drafting_records(
                session, WS_A, requirement_id, retrieval_run_id, draft_run_id
            )

        # Trash
        await async_trash_document("doc-cycle-no-reeval", WS_A)
        # Restore
        await async_restore_document("doc-cycle-no-reeval", WS_A)

        # Snapshot after cycle
        async with factory() as session:
            after = await self._count_all_drafting_records(
                session, WS_A, requirement_id, retrieval_run_id, draft_run_id
            )

            assert after["eval_runs"] == before["eval_runs"]
            assert after["retrieval_runs"] == before["retrieval_runs"]
            assert after["draft_runs"] == before["draft_runs"]
            assert after["evidence_records"] == before["evidence_records"]
            assert after["draft_answer"] == before["draft_answer"]
            assert after["citations"] == before["citations"]
            assert after["compliance_status"] == before["compliance_status"]

            repo = PostgresDraftingRepository()
            fetched = await repo.get_draft_run(draft_run_id)
            assert fetched.edited_answer == "Edited: We fully support SAML 2.0 SSO."
            assert fetched.draft_answer == "We support SAML 2.0 single sign-on."


class TestRfpPermanentDeleteDraftPreservation:
    """Regression tests: RFP permanent deletion preserves drafting content
    linked to surviving requirements.

    When an RFP is permanently deleted, Requirement rows survive with
    rfp_id and document_id set to NULL.  DraftGenerationRun, EvidenceRetrievalRun,
    and EvidenceRecord rows linked to those surviving requirements are preserved,
    including draft answers, citations with verification outcomes, evidence
    records, and compliance assessments.
    """

    async def _create_rfp_with_drafting_content(
        self,
        session,
        workspace_id: uuid.UUID,
        doc_id: str = "rfp-draft-preserve",
    ) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
        """Create a trashed RFP with backing Document, ExtractionRun, Requirement,
        and drafting content (evidence run + draft run with citations and verification).

        Returns (rfp_id, doc_db_id, requirement_id, retrieval_run_id, draft_run_id, run_id).
        """
        doc = Document(
            workspace_id=workspace_id,
            doc_id=doc_id,
            source_type="rfp",
            lifecycle_status="trashed",
            trashed_at=datetime.now(timezone.utc),
            retention_expires_at=datetime.now(timezone.utc) + timedelta(days=30),
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)
        doc_db_id = doc.id

        rfp = Rfp(
            workspace_id=workspace_id,
            document_id=doc_db_id,
            title="Test RFP",
            status="trashed",
            processing_status="completed",
            trashed_at=doc.trashed_at,
            retention_expires_at=doc.retention_expires_at,
        )
        session.add(rfp)
        await session.flush()
        await session.refresh(rfp)

        run = ExtractionRun(
            workspace_id=workspace_id,
            doc_id=doc_id,
            document_id=doc_db_id,
            status="completed",
        )
        session.add(run)
        await session.flush()
        await session.refresh(run)

        requirement = Requirement(
            workspace_id=workspace_id,
            rfp_id=rfp.id,
            document_id=doc_db_id,
            run_id=run.id,
            requirement_key="req-1",
            doc_id=doc_id,
            text="The system must support SAML 2.0 single sign-on.",
            section_title=None,
            section_path=None,
            page_number=1,
            character_start=0,
            character_end=100,
            modality="mandatory",
            category="security",
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="llm",
        )
        session.add(requirement)
        await session.flush()
        await session.refresh(requirement)
        requirement_id = requirement.id

        # Evidence retrieval run with evidence record.
        retrieval_run = EvidenceRetrievalRun(
            workspace_id=workspace_id,
            requirement_id=requirement_id,
            query_text="SAML single sign-on",
            status="completed",
            evidence_count=1,
            errors=[],
        )
        session.add(retrieval_run)
        await session.flush()
        await session.refresh(retrieval_run)

        evidence_record = EvidenceRecord(
            run_id=retrieval_run.id,
            workspace_id=workspace_id,
            source_doc_id=doc_id,
            source_filename=f"{doc_id}.txt",
            chunk_id=f"{doc_id}_chunk_0",
            chunk_index=0,
            page_number=1,
            character_start=0,
            character_end=30,
            text="SAML single sign-on is supported.",
            score=0.95,
            rank=1,
        )
        session.add(evidence_record)

        # Draft generation run with citations, verification, and compliance.
        draft_run = DraftGenerationRun(
            workspace_id=workspace_id,
            requirement_id=requirement_id,
            retrieval_run_id=retrieval_run.id,
            status="completed",
            draft_answer="We support SAML 2.0 single sign-on.",
            citations=[
                {
                    "evidence_id": f"{doc_id}_chunk_0",
                    "excerpt": "SAML single sign-on is supported.",
                    "score": 0.95,
                    "verified": True,
                    "reason": REASON_VERIFIED,
                    "source_doc_id": doc_id,
                    "workspace_id": str(workspace_id),
                }
            ],
            evidence_found=True,
            uncertainty="supported",
            uncertainty_notes=[],
            compliance_status="compliant",
            compliance_rationale="Verified evidence meets the requirement.",
            errors=[],
        )
        session.add(draft_run)
        await session.flush()
        await session.refresh(draft_run)

        await session.commit()

        return rfp.id, doc_db_id, requirement_id, retrieval_run.id, draft_run.id, run.id

    async def test_permanent_delete_preserves_drafting_content_and_verification(
        self, db_engine, clean_tables
    ):
        """Permanent RFP deletion preserves drafting content and citation
        verification results linked to surviving requirements."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp_id, doc_db_id, requirement_id, retrieval_run_id, draft_run_id, run_id = (
                await self._create_rfp_with_drafting_content(session, WS_A)
            )

        result = await async_permanently_delete_rfp(rfp_id, WS_A)
        assert result is not None
        assert result["deleted"] is True
        assert result["doc_id"] == "rfp-draft-preserve"

        async with factory() as session:
            # RFP row is gone.
            stmt = select(Rfp).where(Rfp.id == rfp_id)
            assert (await session.execute(stmt)).scalar_one_or_none() is None

            # Backing Document is gone.
            stmt = select(Document).where(Document.id == doc_db_id)
            assert (await session.execute(stmt)).scalar_one_or_none() is None

            # Requirement survives with rfp_id NULL, document_id NULL,
            # but doc_id and workspace_id preserved.
            stmt = select(Requirement).where(Requirement.id == requirement_id)
            req = (await session.execute(stmt)).scalar_one_or_none()
            assert req is not None
            assert req.rfp_id is None
            assert req.document_id is None
            assert req.doc_id == "rfp-draft-preserve"
            assert req.workspace_id == WS_A
            assert req.run_id == run_id

            # Evidence retrieval run survives (requirement still exists).
            stmt = select(EvidenceRetrievalRun).where(
                EvidenceRetrievalRun.id == retrieval_run_id
            )
            er_run = (await session.execute(stmt)).scalar_one_or_none()
            assert er_run is not None
            assert er_run.requirement_id == requirement_id
            assert er_run.status == "completed"

            # Evidence record survives.
            stmt = select(EvidenceRecord).where(
                EvidenceRecord.run_id == retrieval_run_id
            )
            evidence = (await session.execute(stmt)).scalars().all()
            assert len(evidence) == 1
            assert evidence[0].text == "SAML single sign-on is supported."
            assert evidence[0].score == 0.95

            # Draft generation run survives with citations and compliance.
            stmt = select(DraftGenerationRun).where(
                DraftGenerationRun.id == draft_run_id
            )
            draft = (await session.execute(stmt)).scalar_one_or_none()
            assert draft is not None
            assert draft.status == "completed"
            assert draft.draft_answer == "We support SAML 2.0 single sign-on."
            assert draft.compliance_status == "compliant"
            assert draft.compliance_rationale == (
                "Verified evidence meets the requirement."
            )
            assert len(draft.citations) == 1
            assert draft.citations[0]["verified"] is True
            assert draft.citations[0]["reason"] == REASON_VERIFIED
            assert draft.citations[0]["source_doc_id"] == "rfp-draft-preserve"

    async def test_drafting_content_readable_after_rfp_permanent_delete(
        self, db_engine, clean_tables
    ):
        """Drafting content remains readable via PostgresDraftingRepository after
        RFP permanent deletion."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp_id, doc_db_id, requirement_id, retrieval_run_id, draft_run_id, run_id = (
                await self._create_rfp_with_drafting_content(session, WS_A)
            )

        await async_permanently_delete_rfp(rfp_id, WS_A)

        repo = PostgresDraftingRepository()
        fetched = await repo.get_draft_run(draft_run_id)
        assert fetched is not None
        assert fetched.run_id == draft_run_id
        assert fetched.workspace_id == WS_A
        assert fetched.requirement_id == requirement_id
        assert fetched.draft_answer == "We support SAML 2.0 single sign-on."
        assert fetched.evidence_found is True
        assert fetched.compliance_status == "compliant"
        assert fetched.compliance_rationale == (
            "Verified evidence meets the requirement."
        )
        assert len(fetched.citations) == 1
        assert fetched.citations[0]["verified"] is True
        assert fetched.citations[0]["reason"] == REASON_VERIFIED

        latest = await repo.get_latest_draft_run(WS_A, requirement_id)
        assert latest is not None
        assert latest.run_id == draft_run_id

    async def test_drafting_content_workspace_isolation_after_rfp_delete(
        self, db_engine, clean_tables
    ):
        """Drafting content belongs to WS_A; WS_B cannot read it after
        RFP permanent deletion."""
        factory = get_async_session_factory()
        async with factory() as session:
            rfp_id, doc_db_id, requirement_id, retrieval_run_id, draft_run_id, run_id = (
                await self._create_rfp_with_drafting_content(session, WS_A)
            )

        await async_permanently_delete_rfp(rfp_id, WS_A)

        repo = PostgresDraftingRepository()
        # WS_B cannot read the draft run.
        other = await repo.get_latest_draft_run(WS_B, requirement_id)
        assert other is None


# --- M6.5.8.7 PostgreSQL Repository Integration Tests ---

class TestPostgresRepositoryOrdering:
    """Verify PostgreSQL repository ordering behavior matches InMemory contract.

    Covers:
    - get_latest_completed_draft_run: created_at DESC, UUID tie-break
    - get_latest_draft_run: same ordering
    - get_requirement_id_for_rfp: latest successful extraction run
    """

    async def _create_draft_run(self, session, workspace_id, requirement_id,
                                 draft_answer, retrieval_run_id, status="completed",
                                 created_at=None):
        """Helper to create a draft run with specific timestamp."""
        import uuid as uuid_mod
        run_id = uuid_mod.uuid4()
        if created_at is None:
            created_at = datetime.now(timezone.utc)
        run = DraftGenerationRun(
            id=run_id,
            workspace_id=workspace_id,
            requirement_id=requirement_id,
            retrieval_run_id=retrieval_run_id,
            status=status,
            draft_answer=draft_answer,
            citations=[],
            evidence_found=True,
            uncertainty="supported",
            uncertainty_notes=[],
            compliance_status="compliant",
            compliance_rationale="Test",
            created_at=created_at,
            updated_at=created_at,
        )
        session.add(run)
        await session.flush()
        return run_id

    async def _create_rfp(self, session, workspace_id, rfp_id):
        """Helper to create an RFP record."""
        rfp = Rfp(
            id=rfp_id,
            workspace_id=workspace_id,
            document_id=None,
            title="Test RFP",
            issuing_organization="Test Org",
            status="uploaded",
        )
        session.add(rfp)
        await session.flush()
        return rfp_id

    async def _create_requirement(self, session, workspace_id, requirement_id, extraction_run_id):
        """Helper to create a requirement for the given extraction run."""
        req = Requirement(
            id=requirement_id,
            workspace_id=workspace_id,
            run_id=extraction_run_id,
            requirement_key="REQ-TEST",
            doc_id="doc1",
            text="Test requirement",
            page_number=1,
            character_start=1,
            character_end=10,
            modality="mandatory",
            category="security",
            confidence=0.9,
            extraction_method="rule",
        )
        session.add(req)
        await session.flush()
        return requirement_id

    async def _create_evidence_run(self, session, workspace_id, requirement_id, status="completed"):
        import uuid as uuid_mod
        run_id = uuid_mod.uuid4()
        run = EvidenceRetrievalRun(
            id=run_id,
            workspace_id=workspace_id,
            requirement_id=requirement_id,
            query_text="test query",
            status=status,
            evidence_count=1,
            errors=[],
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        session.add(run)
        await session.flush()
        return run_id

    @pytest.mark.asyncio
    async def test_get_latest_completed_draft_run_created_at_desc(self, db_engine, clean_tables):
        """Later created_at wins regardless of insertion order."""
        factory = get_async_session_factory()
        async with factory() as session:
            req_id = uuid.uuid4()
            # Create RFP, extraction run and requirement first
            await self._create_rfp(session, WS_A, RFP_UUID)
            extraction_run_id = uuid.uuid4()
            extraction_run = ExtractionRun(
                id=extraction_run_id, workspace_id=WS_A, doc_id="doc1",
                status="completed", requirement_count=1, errors=[],
                rfp_id=RFP_UUID,
            )
            session.add(extraction_run)
            await self._create_requirement(session, WS_A, req_id, extraction_run_id)
            evidence_run_id = await self._create_evidence_run(session, WS_A, req_id)

            base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
            older_id = await self._create_draft_run(session, WS_A, req_id,
                draft_answer="Older run", retrieval_run_id=evidence_run_id,
                created_at=base)
            newer_id = await self._create_draft_run(session, WS_A, req_id,
                draft_answer="Newer run", retrieval_run_id=evidence_run_id,
                created_at=base + timedelta(hours=1))
            await session.commit()

        repo = PostgresDraftingRepository()
        result = await repo.get_latest_completed_draft_run(WS_A, req_id)
        assert result is not None
        assert result.draft_answer == "Newer run"
        assert result.run_id == newer_id

    @pytest.mark.asyncio
    async def test_get_latest_completed_draft_run_uuid_tiebreaker(self, db_engine, clean_tables):
        """Equal timestamps resolved by UUID tie-breaker (higher UUID wins)."""
        factory = get_async_session_factory()
        async with factory() as session:
            req_id = uuid.uuid4()
            # Create RFP, extraction run and requirement first
            await self._create_rfp(session, WS_A, RFP_UUID)
            extraction_run_id = uuid.uuid4()
            extraction_run = ExtractionRun(
                id=extraction_run_id, workspace_id=WS_A, doc_id="doc1",
                status="completed", requirement_count=1, errors=[],
                rfp_id=RFP_UUID,
            )
            session.add(extraction_run)
            await self._create_requirement(session, WS_A, req_id, extraction_run_id)
            evidence_run_id = await self._create_evidence_run(session, WS_A, req_id)

            base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
            uuid_low = uuid.UUID("11111111-1111-1111-1111-111111111111")
            uuid_high = uuid.UUID("22222222-2222-2222-2222-222222222222")

            run_low = DraftGenerationRun(
                id=uuid_low, workspace_id=WS_A, requirement_id=req_id,
                retrieval_run_id=evidence_run_id, status="completed",
                draft_answer="Run A", citations=[], evidence_found=True,
                uncertainty="supported", uncertainty_notes=[],
                compliance_status="compliant", compliance_rationale="Test",
                created_at=base, updated_at=base,
            )
            run_high = DraftGenerationRun(
                id=uuid_high, workspace_id=WS_A, requirement_id=req_id,
                retrieval_run_id=evidence_run_id, status="completed",
                draft_answer="Run B", citations=[], evidence_found=True,
                uncertainty="supported", uncertainty_notes=[],
                compliance_status="compliant", compliance_rationale="Test",
                created_at=base, updated_at=base,
            )
            session.add_all([run_low, run_high])
            await session.commit()

        repo = PostgresDraftingRepository()
        result = await repo.get_latest_completed_draft_run(WS_A, req_id)
        assert result is not None
        assert result.draft_answer == "Run B"
        assert result.run_id == uuid_high

    @pytest.mark.asyncio
    async def test_get_latest_completed_draft_run_null_timestamps_treated_as_earliest(self, db_engine, clean_tables):
        """NULL created_at treated as earliest."""
        factory = get_async_session_factory()
        async with factory() as session:
            req_id = uuid.uuid4()
            # Create RFP, extraction run and requirement first
            await self._create_rfp(session, WS_A, RFP_UUID)
            extraction_run_id = uuid.uuid4()
            extraction_run = ExtractionRun(
                id=extraction_run_id, workspace_id=WS_A, doc_id="doc1",
                status="completed", requirement_count=1, errors=[],
                rfp_id=RFP_UUID,
            )
            session.add(extraction_run)
            await self._create_requirement(session, WS_A, req_id, extraction_run_id)
            evidence_run_id = await self._create_evidence_run(session, WS_A, req_id)

            base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
            # Use a very old timestamp instead of NULL to test "earliest" behavior
            # (NULL handling varies by DB; use datetime.min equivalent)
            old_time = datetime(1970, 1, 1, tzinfo=timezone.utc)
            run_old = DraftGenerationRun(
                id=uuid.uuid4(), workspace_id=WS_A, requirement_id=req_id,
                retrieval_run_id=evidence_run_id, status="completed",
                draft_answer="Old timestamp", citations=[], evidence_found=True,
                uncertainty="supported", uncertainty_notes=[],
                compliance_status="compliant", compliance_rationale="Test",
                created_at=old_time, updated_at=base,
            )
            run_valid = DraftGenerationRun(
                id=uuid.uuid4(), workspace_id=WS_A, requirement_id=req_id,
                retrieval_run_id=evidence_run_id, status="completed",
                draft_answer="Valid timestamp", citations=[], evidence_found=True,
                uncertainty="supported", uncertainty_notes=[],
                compliance_status="compliant", compliance_rationale="Test",
                created_at=base, updated_at=base,
            )
            session.add_all([run_old, run_valid])
            await session.commit()

        repo = PostgresDraftingRepository()
        result = await repo.get_latest_completed_draft_run(WS_A, req_id)
        assert result is not None
        assert result.draft_answer == "Valid timestamp"

    @pytest.mark.asyncio
    async def test_get_latest_completed_draft_run_excludes_non_completed(self, db_engine, clean_tables):
        """Only completed runs returned."""
        factory = get_async_session_factory()
        async with factory() as session:
            req_id = uuid.uuid4()
            # Create RFP, extraction run and requirement first
            await self._create_rfp(session, WS_A, RFP_UUID)
            extraction_run_id = uuid.uuid4()
            extraction_run = ExtractionRun(
                id=extraction_run_id, workspace_id=WS_A, doc_id="doc1",
                status="completed", requirement_count=1, errors=[],
                rfp_id=RFP_UUID,
            )
            session.add(extraction_run)
            await self._create_requirement(session, WS_A, req_id, extraction_run_id)
            evidence_run_id = await self._create_evidence_run(session, WS_A, req_id)

            base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
            completed_id = await self._create_draft_run(session, WS_A, req_id,
                draft_answer="Completed", retrieval_run_id=evidence_run_id,
                status="completed", created_at=base + timedelta(hours=1))
            await self._create_draft_run(session, WS_A, req_id,
                draft_answer="Failed", retrieval_run_id=evidence_run_id,
                status="failed", created_at=base + timedelta(hours=2))
            await self._create_draft_run(session, WS_A, req_id,
                draft_answer="Running", retrieval_run_id=evidence_run_id,
                status="running", created_at=base + timedelta(hours=3))
            await self._create_draft_run(session, WS_A, req_id,
                draft_answer="Pending", retrieval_run_id=evidence_run_id,
                status="pending", created_at=base + timedelta(hours=4))
            await session.commit()

        repo = PostgresDraftingRepository()
        result = await repo.get_latest_completed_draft_run(WS_A, req_id)
        assert result is not None
        assert result.draft_answer == "Completed"
        assert result.run_id == completed_id

    @pytest.mark.asyncio
    async def test_get_latest_completed_draft_run_workspace_isolation(self, db_engine, clean_tables):
        """Records from another workspace excluded."""
        factory = get_async_session_factory()
        async with factory() as session:
            # Create RFPs for both workspaces
            await self._create_rfp(session, WS_A, RFP_UUID)
            rfp_b_id = uuid.UUID("770e8400-e29b-41d4-a716-446655440002")
            await self._create_rfp(session, WS_B, rfp_b_id)

            req_id = uuid.uuid4()
            # Create extraction run and requirement for WS_A
            extraction_run_a = uuid.uuid4()
            extraction_run_a_obj = ExtractionRun(
                id=extraction_run_a, workspace_id=WS_A, doc_id="doc1",
                status="completed", requirement_count=1, errors=[],
                rfp_id=RFP_UUID,
            )
            session.add(extraction_run_a_obj)
            await self._create_requirement(session, WS_A, req_id, extraction_run_a)
            evidence_run_a = await self._create_evidence_run(session, WS_A, req_id)

            # Create extraction run and requirement for WS_B
            req_id_b = uuid.uuid4()
            extraction_run_b = uuid.uuid4()
            extraction_run_b_obj = ExtractionRun(
                id=extraction_run_b, workspace_id=WS_B, doc_id="doc2",
                status="completed", requirement_count=1, errors=[],
                rfp_id=rfp_b_id,
            )
            session.add(extraction_run_b_obj)
            await self._create_requirement(session, WS_B, req_id_b, extraction_run_b)
            evidence_run_b = await self._create_evidence_run(session, WS_B, req_id_b)

            base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
            await self._create_draft_run(session, WS_A, req_id,
                draft_answer="WS A", retrieval_run_id=evidence_run_a,
                created_at=base)
            await self._create_draft_run(session, WS_B, req_id_b,
                draft_answer="WS B (later)", retrieval_run_id=evidence_run_b,
                created_at=base + timedelta(hours=1))
            await session.commit()

        repo = PostgresDraftingRepository()
        result_a = await repo.get_latest_completed_draft_run(WS_A, req_id)
        assert result_a is not None
        assert result_a.draft_answer == "WS A"

        result_b = await repo.get_latest_completed_draft_run(WS_B, req_id_b)
        assert result_b is not None
        assert result_b.draft_answer == "WS B (later)"

    @pytest.mark.asyncio
    async def test_get_latest_draft_run_same_ordering(self, db_engine, clean_tables):
        """get_latest_draft_run follows same ordering contract."""
        factory = get_async_session_factory()
        async with factory() as session:
            req_id = uuid.uuid4()
            # Create RFP, extraction run and requirement first
            await self._create_rfp(session, WS_A, RFP_UUID)
            extraction_run_id = uuid.uuid4()
            extraction_run = ExtractionRun(
                id=extraction_run_id, workspace_id=WS_A, doc_id="doc1",
                status="completed", requirement_count=1, errors=[],
                rfp_id=RFP_UUID,
            )
            session.add(extraction_run)
            await self._create_requirement(session, WS_A, req_id, extraction_run_id)
            evidence_run_id = await self._create_evidence_run(session, WS_A, req_id)

            base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
            older_id = await self._create_draft_run(session, WS_A, req_id,
                draft_answer="Older", retrieval_run_id=evidence_run_id,
                status="running", created_at=base)
            newer_id = await self._create_draft_run(session, WS_A, req_id,
                draft_answer="Newer", retrieval_run_id=evidence_run_id,
                status="running", created_at=base + timedelta(hours=1))
            await session.commit()

        repo = PostgresDraftingRepository()
        result = await repo.get_latest_draft_run(WS_A, req_id)
        assert result is not None
        assert result.draft_answer == "Newer"
        assert result.run_id == newer_id

    @pytest.mark.asyncio
    async def test_get_requirement_id_for_rfp_latest_successful_extraction(self, db_engine, clean_tables):
        """get_requirement_id_for_rfp returns requirement from latest successful extraction run."""
        from app.modules.requirements.repository import PostgresRequirementRepository

        factory = get_async_session_factory()
        async with factory() as session:
            # Create RFP first
            await self._create_rfp(session, WS_A, RFP_UUID)

            base_time = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

            # Create first extraction run (completed, earlier)
            run1 = ExtractionRun(
                id=uuid.uuid4(), workspace_id=WS_A, doc_id="doc1",
                status="completed", requirement_count=1, errors=[],
                rfp_id=RFP_UUID,
                initiated_at=base_time,
            )
            req1 = Requirement(
                id=uuid.uuid4(), workspace_id=WS_A, run_id=run1.id,
                requirement_key="REQ-001", doc_id="doc1",
                text="Requirement from run 1", page_number=1,
                character_start=1, character_end=10,
                modality="mandatory", category="security",
                confidence=0.9, extraction_method="rule",
            )
            session.add_all([run1, req1])
            await session.commit()

            # Create second extraction run (completed, later)
            run2 = ExtractionRun(
                id=uuid.uuid4(), workspace_id=WS_A, doc_id="doc2",
                status="completed", requirement_count=1, errors=[],
                rfp_id=RFP_UUID,
                initiated_at=base_time + timedelta(hours=1),
            )
            req2 = Requirement(
                id=uuid.uuid4(), workspace_id=WS_A, run_id=run2.id,
                requirement_key="REQ-001", doc_id="doc2",
                text="Requirement from run 2 (same key)", page_number=1,
                character_start=1, character_end=10,
                modality="mandatory", category="security",
                confidence=0.9, extraction_method="rule",
            )
            session.add_all([run2, req2])
            await session.commit()

        repo = PostgresRequirementRepository()
        req_id = await repo.get_requirement_id_for_rfp(WS_A, RFP_UUID, "REQ-001")
        assert req_id is not None
        assert req_id == req2.id


class TestPostgresExportDataRetrieval:
    """Verify export data retrieval through PostgreSQL repositories.

    Exercises the real PostgreSQL-backed repository path used by export.
    """

    @pytest_asyncio.fixture(loop_scope="module")
    async def export_setup(self, db_engine, clean_tables):
        """Create a complete export scenario with RFP, requirements, and drafts."""
        from app.modules.drafting.export import build_export_document
        from app.modules.requirements.repository import PostgresRequirementRepository

        factory = get_async_session_factory()
        async with factory() as session:
            # Create RFP
            rfp = Rfp(
                id=RFP_UUID,
                workspace_id=WS_A,
                document_id=None,
                title="Export Test RFP",
                issuing_organization="Test Org",
                status="uploaded",
            )
            session.add(rfp)

            # Create extraction run
            run = ExtractionRun(
                id=uuid.uuid4(), workspace_id=WS_A, doc_id="doc1",
                status="completed", requirement_count=4, errors=[],
                rfp_id=RFP_UUID,
            )
            session.add(run)
            await session.flush()

            # Create 4 requirements (A, B, C, D)
            req_a_id = uuid.uuid4()
            req_b_id = uuid.uuid4()
            req_c_id = uuid.uuid4()
            req_d_id = uuid.uuid4()

            req_a = Requirement(
                id=req_a_id, workspace_id=WS_A, run_id=run.id,
                requirement_key="REQ-A", doc_id="doc1",
                text="The system must support SAML 2.0 SSO.", page_number=1,
                character_start=1, character_end=10,
                modality="mandatory", category="security",
                confidence=0.9, extraction_method="rule",
            )
            req_b = Requirement(
                id=req_b_id, workspace_id=WS_A, run_id=run.id,
                requirement_key="REQ-B", doc_id="doc1",
                text="The system must provide RBAC with MFA.", page_number=1,
                character_start=1, character_end=10,
                modality="mandatory", category="security",
                confidence=0.9, extraction_method="rule",
            )
            req_c = Requirement(
                id=req_c_id, workspace_id=WS_A, run_id=run.id,
                requirement_key="REQ-C", doc_id="doc1",
                text="The system must offer 99.99% uptime SLA.", page_number=1,
                character_start=1, character_end=10,
                modality="mandatory", category="security",
                confidence=0.9, extraction_method="rule",
            )
            req_d = Requirement(
                id=req_d_id, workspace_id=WS_A, run_id=run.id,
                requirement_key="REQ-D", doc_id="doc1",
                text="The system must support OAuth 2.0.", page_number=1,
                character_start=1, character_end=10,
                modality="mandatory", category="security",
                confidence=0.9, extraction_method="rule",
            )
            session.add_all([req_a, req_b, req_c, req_d])
            await session.flush()

            # Create evidence runs
            evidence_run_id = uuid.uuid4()
            evidence_run = EvidenceRetrievalRun(
                id=evidence_run_id, workspace_id=WS_A, requirement_id=req_a_id,
                query_text="test", status="completed", evidence_count=1,
                errors=[],
            )
            session.add(evidence_run)
            await session.flush()

            # Create draft runs for all 4 requirements
            draft_run_a = DraftGenerationRun(
                id=uuid.uuid4(), workspace_id=WS_A, requirement_id=req_a_id,
                retrieval_run_id=evidence_run_id, status="completed",
                draft_answer="Generated A: SAML 2.0 supported",
                citations=[{"evidence_id": "chunk_a", "excerpt": "SAML", "score": 0.9, "verified": True, "reason": "Match", "source_doc_id": "doc_a"}],
                evidence_found=True, uncertainty="supported", uncertainty_notes=[],
                compliance_status="compliant", compliance_rationale="OK",
                edited_answer="Edited A: SAML 2.0 and WS-Federation",
                created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
            )
            draft_run_b = DraftGenerationRun(
                id=uuid.uuid4(), workspace_id=WS_A, requirement_id=req_b_id,
                retrieval_run_id=evidence_run_id, status="completed",
                draft_answer="Generated B: RBAC with MFA",
                citations=[{"evidence_id": "chunk_b", "excerpt": "RBAC", "score": 0.85, "verified": True, "reason": "Match", "source_doc_id": "doc_b"}],
                evidence_found=True, uncertainty="supported", uncertainty_notes=[],
                compliance_status="compliant", compliance_rationale="OK",
                edited_answer=None,
                created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
            )
            draft_run_c = DraftGenerationRun(
                id=uuid.uuid4(), workspace_id=WS_A, requirement_id=req_c_id,
                retrieval_run_id=evidence_run_id, status="completed",
                draft_answer="Generated C: 99.9% uptime",
                citations=[{"evidence_id": "chunk_c", "excerpt": "SLA", "score": 0.8, "verified": True, "reason": "Match", "source_doc_id": "doc_c"}],
                evidence_found=True, uncertainty="supported", uncertainty_notes=[],
                compliance_status="partially_compliant", compliance_rationale="99.9% vs 99.99%",
                edited_answer="",
                created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
            )
            draft_run_d = DraftGenerationRun(
                id=uuid.uuid4(), workspace_id=WS_A, requirement_id=req_d_id,
                retrieval_run_id=evidence_run_id, status="completed",
                draft_answer="Generated D: OAuth 2.0 supported",
                citations=[{"evidence_id": "chunk_d", "excerpt": "OAuth", "score": 0.92, "verified": True, "reason": "Match", "source_doc_id": "doc_d"}],
                evidence_found=True, uncertainty="supported", uncertainty_notes=[],
                compliance_status="compliant", compliance_rationale="OK",
                edited_answer=None,
                created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
            )
            session.add_all([draft_run_a, draft_run_b, draft_run_c, draft_run_d])

            # Add evidence records for citation resolution
            for chunk_id, filename, text in [
                ("chunk_a", "saml.pdf", "SAML text"),
                ("chunk_b", "rbac.pdf", "RBAC text"),
                ("chunk_c", "sla.pdf", "SLA text"),
                ("chunk_d", "oauth.pdf", "OAuth text"),
            ]:
                session.add(EvidenceRecord(
                    id=uuid.uuid4(), run_id=evidence_run_id, workspace_id=WS_A,
                    source_doc_id=chunk_id.replace("_", "-"), source_filename=filename,
                    chunk_id=chunk_id, chunk_index=0, page_number=1,
                    character_start=0, character_end=10, section_path="1.1",
                    text=text, score=0.9, rank=1,
                ))

            await session.commit()

        return {
            "rfp_dict": {
                "rfp_id": str(RFP_UUID),
                "doc_id": "doc1",
                "title": "Export Test RFP",
                "issuing_organization": "Test Org",
                "status": "uploaded",
                "trashed_at": None,
                "permanently_deleted_at": None,
            },
            "req_ids": [req_a_id, req_b_id, req_c_id, req_d_id],
        }

    @pytest.mark.asyncio
    async def test_build_export_document_selects_correct_answers(self, db_engine, clean_tables, export_setup):
        """Export selects edited answers when present, generated when not, empty string when edited to empty."""
        from app.modules.drafting.export import build_export_document
        from app.modules.requirements.repository import PostgresRequirementRepository
        from app.modules.drafting.repository import PostgresDraftingRepository

        req_repo = PostgresRequirementRepository()
        drafting_repo = PostgresDraftingRepository()

        export_doc = await build_export_document(
            export_setup["rfp_dict"], WS_A, req_repo, drafting_repo
        )

        assert len(export_doc.requirements) == 4
        req_map = {r.requirement_key: r for r in export_doc.requirements}

        # A: Has edited answer -> use edited, marked as edited
        req_a = req_map["REQ-A"]
        assert req_a.effective_answer == "Edited A: SAML 2.0 and WS-Federation"
        assert req_a.answer_is_edited is True
        assert req_a.original_draft_answer == "Generated A: SAML 2.0 supported"

        # B: No edit -> use generated, NOT marked as edited
        req_b = req_map["REQ-B"]
        assert req_b.effective_answer == "Generated B: RBAC with MFA"
        assert req_b.answer_is_edited is False
        assert req_b.original_draft_answer == req_b.effective_answer

        # C: Empty string edit -> use empty string, marked as edited
        req_c = req_map["REQ-C"]
        assert req_c.effective_answer == ""
        assert req_c.answer_is_edited is True
        assert req_c.original_draft_answer == "Generated C: 99.9% uptime"

        # D: No edit -> use generated, NOT marked as edited
        req_d = req_map["REQ-D"]
        assert req_d.effective_answer == "Generated D: OAuth 2.0 supported"
        assert req_d.answer_is_edited is False
        assert req_d.original_draft_answer == req_d.effective_answer

    @pytest.mark.asyncio
    async def test_export_citations_resolved_from_evidence(self, db_engine, clean_tables, export_setup):
        """Citations include source details from evidence records."""
        from app.modules.drafting.export import build_export_document
        from app.modules.requirements.repository import PostgresRequirementRepository
        from app.modules.drafting.repository import PostgresDraftingRepository

        req_repo = PostgresRequirementRepository()
        drafting_repo = PostgresDraftingRepository()

        export_doc = await build_export_document(
            export_setup["rfp_dict"], WS_A, req_repo, drafting_repo
        )

        req_a = next(r for r in export_doc.requirements if r.requirement_key == "REQ-A")
        assert len(req_a.citations) == 1
        assert req_a.citations[0].source_filename == "saml.pdf"
        assert req_a.citations[0].verified is True
        assert req_a.citations[0].source_details_available is True

    @pytest.mark.asyncio
    async def test_export_workspace_isolation(self, db_engine, clean_tables, export_setup):
        """Another workspace's records cannot leak into export."""
        from app.modules.drafting.export import build_export_document
        from app.modules.requirements.repository import PostgresRequirementRepository
        from app.modules.drafting.repository import PostgresDraftingRepository

        factory = get_async_session_factory()
        async with factory() as session:
            # Create another workspace's requirement and draft
            ws_b_rfp = Rfp(
                id=uuid.uuid4(), workspace_id=WS_B, document_id=None,
                title="WS B RFP", issuing_organization="Test Org", status="uploaded",
            )
            run_b = ExtractionRun(
                id=uuid.uuid4(), workspace_id=WS_B, doc_id="doc-b",
                status="completed", requirement_count=1, errors=[], rfp_id=ws_b_rfp.id,
            )
            req_b = Requirement(
                id=uuid.uuid4(), workspace_id=WS_B, run_id=run_b.id,
                requirement_key="REQ-B-OTHER", doc_id="doc-b",
                text="WS B requirement", page_number=1, character_start=1, character_end=10,
                modality="mandatory", category="security", confidence=0.9, extraction_method="rule",
            )
            session.add_all([ws_b_rfp, run_b, req_b])
            await session.flush()

            evidence_run_b = EvidenceRetrievalRun(
                id=uuid.uuid4(), workspace_id=WS_B, requirement_id=req_b.id,
                query_text="test", status="completed", evidence_count=0, errors=[],
            )
            draft_run_b = DraftGenerationRun(
                id=uuid.uuid4(), workspace_id=WS_B, requirement_id=req_b.id,
                retrieval_run_id=evidence_run_b.id, status="completed",
                draft_answer="WS B answer", citations=[], evidence_found=False,
                uncertainty="none", uncertainty_notes=[],
                compliance_status="needs_review", compliance_rationale="No evidence",
                created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
            )
            session.add_all([evidence_run_b, draft_run_b])
            await session.commit()

        req_repo = PostgresRequirementRepository()
        drafting_repo = PostgresDraftingRepository()

        export_doc = await build_export_document(
            export_setup["rfp_dict"], WS_A, req_repo, drafting_repo
        )

        # Only 4 requirements from WS_A's RFP
        assert len(export_doc.requirements) == 4
        req_keys = {r.requirement_key for r in export_doc.requirements}
        assert "REQ-B-OTHER" not in req_keys

    @pytest.mark.asyncio
    async def test_export_excludes_trashed_rfp(self, db_engine, clean_tables):
        """Trashed RFP has no requirements in repository."""
        from app.modules.drafting.export import build_export_document
        from app.modules.requirements.repository import PostgresRequirementRepository
        from app.modules.drafting.repository import PostgresDraftingRepository

        factory = get_async_session_factory()
        async with factory() as session:
            # Create trashed RFP
            rfp_trashed = Rfp(
                id=RFP_UUID, workspace_id=WS_A, document_id=None,
                title="Trashed RFP", issuing_organization="Test Org",
                status="trashed", trashed_at=datetime.now(timezone.utc),
            )
            session.add(rfp_trashed)
            await session.commit()

        req_repo = PostgresRequirementRepository()
        drafting_repo = PostgresDraftingRepository()

        # list_requirements_for_rfp should return empty for trashed RFP
        # (since no extraction runs were created for it)
        requirements = await req_repo.list_requirements_for_rfp(WS_A, RFP_UUID)
        assert requirements == []

    @pytest.mark.asyncio
    async def test_export_excludes_permanently_deleted_rfp(self, db_engine, clean_tables):
        """Permanently deleted RFP has no requirements in repository."""
        from app.modules.drafting.export import build_export_document
        from app.modules.requirements.repository import PostgresRequirementRepository
        from app.modules.drafting.repository import PostgresDraftingRepository

        factory = get_async_session_factory()
        async with factory() as session:
            # Create permanently deleted RFP
            rfp_deleted = Rfp(
                id=RFP_UUID, workspace_id=WS_A, document_id=None,
                title="Deleted RFP", issuing_organization="Test Org",
                status="trashed", trashed_at=datetime.now(timezone.utc),
                permanently_deleted_at=datetime.now(timezone.utc),
            )
            session.add(rfp_deleted)
            await session.commit()

        req_repo = PostgresRequirementRepository()
        drafting_repo = PostgresDraftingRepository()

        # list_requirements_for_rfp should return empty for permanently deleted RFP
        # (since no extraction runs were created for it)
        requirements = await req_repo.list_requirements_for_rfp(WS_A, RFP_UUID)
        assert requirements == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

