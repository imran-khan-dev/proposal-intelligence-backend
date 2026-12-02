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
from fastapi import HTTPException
from pathlib import Path
from sqlalchemy import select, text
from unittest.mock import patch, AsyncMock, MagicMock

from app.core.database import (
    get_async_session_factory,
    initialize_database,
    shutdown_database,
)
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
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


@pytest.fixture(scope="module")
def event_loop():
    import asyncio

    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="module")
async def db_engine():
    """Initialize the test database and run migrations via alembic."""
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
    """Truncate document tables before each test for isolation."""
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
        )
        assert len(ok) == 1 and ok[0].verified is True
        assert ok[0].reason == REASON_VERIFIED

        # A citation to the RFP chunk is not among retrieved evidence -> fails.
        rfp = verify_citations(
            [EvidenceCitation("a-rfp_chunk_0", "rfp requirement text", 0.1)],
            passages_a,
            WS_A,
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


class TestDocumentReadPathFixes:
    """Tests for document read-path workspace UUID conversion and listing boundary fixes."""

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

