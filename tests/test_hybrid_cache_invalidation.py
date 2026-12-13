"""Regression tests for hybrid retrieval cache invalidation.

These tests verify that BM25 indexes are properly invalidated after
document ingestion, deletion, and updates.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid

import pytest
from sqlalchemy import text

from app.ai.embeddings import EmbeddingProvider
from app.core.database import (
    get_async_session_factory,
    initialize_database,
    shutdown_database,
)
from app.models.document import Document
from app.models.rfp import Rfp
from app.rag.hybrid_retrieval import HybridRetrievalService, get_or_create_hybrid_service, invalidate_hybrid_cache, _service_cache
from app.rag.ingest import ingest_document
from app.rag.hybrid_retrieval import retrieve
from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
from app.modules.documents.service import (
    trash_document,
    restore_document,
    permanently_delete_document,
)

pytestmark = pytest.mark.integration

TEST_DATABASE_URL = os.environ.get(
    "DATABASE_TEST_URL",
    "postgresql+asyncpg://postgres:45.86.86.86@localhost:5432/proposal_intelligence_test",
)

WS_A = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
WS_B = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")


@pytest.fixture(scope="session")
def db_engine():
    """Initialize the test database and run migrations via alembic."""
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
    os.environ["DATABASE_USE_NULL_POOL"] = "true"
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
    # Don't call shutdown_database() here - let process exit handle cleanup
    # shutdown_database() closes the event loop which breaks subsequent tests


@pytest.fixture
async def clean_tables(db_engine):
    """Truncate document tables before each test for isolation."""
    factory = get_async_session_factory()
    async with factory() as session:
        await session.execute(text("DELETE FROM document_chunks"))
        await session.execute(text("DELETE FROM documents"))
        await session.commit()
    yield
    async with factory() as session:
        await session.execute(text("DELETE FROM document_chunks"))
        await session.execute(text("DELETE FROM documents"))
        await session.commit()


class FakeEmbedder(EmbeddingProvider):
    """Deterministic embedding provider for tests."""

    dimension = 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for t in texts:
            h = hash(t)
            vec = [(h >> (i * 8)) & 0xFF for i in range(384)]
            norm = sum(v * v for v in vec) ** 0.5
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


async def _add_doc(store: PostgreSQLVectorStore, doc_id: str, text: str, source_type: str = "company_knowledge"):
    """Helper to ingest a document."""
    embedder = FakeEmbedder()
    await ingest_document(
        text=text,
        doc_id=doc_id,
        store=store,
        embedder=embedder,
        source_type=source_type,
    )


class TestHybridCacheInvalidation:
    """Tests for BM25 cache invalidation after document changes."""

    async def test_ingest_invalidates_cache(self, db_engine, clean_tables):
        """After ingesting a new document, hybrid search finds it without manual cache invalidation."""
        store_a = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Initial search - empty index
        results = await retrieve(
            query="policy",
            embedder=embedder,
            store=store_a,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 0

        # Ingest a new company-knowledge document
        await _add_doc(store_a, "doc-1", "Company policy document about refunds")

        # Search again - should find the new document without manual invalidation
        results = await retrieve(
            query="policy",
            embedder=embedder,
            store=store_a,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 1
        assert "refunds" in results[0].record.text

    async def test_ingest_invalidates_cache_for_all_store_instances(self, db_engine, clean_tables):
        """Ingestion invalidates the BM25 cache for the source type across
        store instances (single-company deployment: no per-workspace cache)."""
        store_a = PostgreSQLVectorStore()
        store_b = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add initial docs to both workspaces
        await _add_doc(store_a, "doc-a", "Workspace A policy document")
        await _add_doc(store_b, "doc-b", "Workspace B policy document")

        # Search both - both should have results
        results_a = await retrieve(
            query="policy",
            embedder=embedder,
            store=store_a,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        results_b = await retrieve(
            query="policy",
            embedder=embedder,
            store=store_b,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results_a) == 2
        assert len(results_b) == 2

        # Ingest new doc via store A only
        await _add_doc(store_a, "doc-a-2", "Another policy document")

        # Search again - ingestion invalidated the cache, so both store
        # instances now see all three documents.
        results_a = await retrieve(
            query="policy",
            embedder=embedder,
            store=store_a,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        results_b = await retrieve(
            query="policy",
            embedder=embedder,
            store=store_b,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results_a) == 3
        assert len(results_b) == 3
        assert "workspace_id" not in results_b[0].record.metadata

    async def test_ingest_invalidates_only_affected_source_type(self, db_engine, clean_tables):
        """Ingesting company_knowledge does not affect RFP source type cache."""
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add both company_knowledge and RFP docs
        await _add_doc(store, "comp-1", "Company knowledge about refunds", source_type="company_knowledge")
        await _add_doc(store, "rfp-1", "RFP requirement for refunds", source_type="rfp")

        # Search company_knowledge
        results_ck = await retrieve(
            query="refunds",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        # Search RFP
        results_rfp = await retrieve(
            query="refunds",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="rfp",
            use_hybrid=True,
        )
        assert len(results_ck) == 1
        assert len(results_rfp) == 1

        # Add new company_knowledge doc
        await _add_doc(store, "comp-2", "Company knowledge about exchanges", source_type="company_knowledge")

        # Search for "exchanges" - should find the new company_knowledge doc
        # Hybrid search may return multiple results (BM25 + dense fusion), so verify
        # the new document is present rather than asserting exact count
        results_ck = await retrieve(
            query="exchanges",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results_ck) >= 1
        assert any("exchanges" in r.record.text for r in results_ck)

        # RFP search for "refunds" should still return the RFP doc (cache not invalidated)
        results_rfp = await retrieve(
            query="refunds",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="rfp",
            use_hybrid=True,
        )
        assert len(results_rfp) == 1
        assert "refunds" in results_rfp[0].record.text

    async def test_empty_ingest_deletes_and_invalidates(self, db_engine, clean_tables):
        """Ingesting empty text deletes existing doc and invalidates cache."""
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add a document
        await _add_doc(store, "doc-1", "Policy document about refunds")

        # Search - should find it
        results = await retrieve(
            query="refunds",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 1

        # Ingest empty text for same doc_id (deletes the document)
        count = await ingest_document(
            text="",
            doc_id="doc-1",
            store=store,
            embedder=embedder,
            source_type="company_knowledge",
        )
        assert count == 0

        # Search again - should find nothing
        results = await retrieve(
            query="refunds",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 0

    async def test_rfp_docs_not_in_company_knowledge_results(self, db_engine, clean_tables):
        """RFP source passages are never returned in company_knowledge searches."""
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add RFP document (source_type="rfp")
        await _add_doc(store, "rfp-1", "The system must support SAML 2.0 SSO", source_type="rfp")
        # Add company_knowledge document
        await _add_doc(store, "comp-1", "Our platform supports SAML 2.0 SSO for enterprise", source_type="company_knowledge")

        # Search company_knowledge - should only get company_knowledge result
        results = await retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 1
        assert results[0].record.metadata.get("source_type") == "company_knowledge"
        assert results[0].record.metadata.get("doc_id") == "comp-1"

        # Search without source_type filter - should get both
        results = await retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type=None,
            use_hybrid=True,
        )
        assert len(results) == 2
        source_types = {r.record.metadata.get("source_type") for r in results}
        assert source_types == {"company_knowledge", "rfp"}

    async def test_failed_ingestion_does_not_corrupt_cache(self, db_engine, clean_tables):
        """Failed ingestion (e.g., dimension mismatch) does not affect existing cache."""
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add initial document
        await _add_doc(store, "doc-1", "Valid policy document")

        # Search - works
        results = await retrieve(
            query="policy",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 1

        # Try to ingest with a different embedder that produces wrong dimensions
        class BadEmbedder(EmbeddingProvider):
            dimension = 128  # Wrong dimension

            def embed(self, texts):
                return [[0.1] * 128 for _ in texts]

        bad_embedder = BadEmbedder()

        # This should fail
        with pytest.raises(ValueError, match="dimension mismatch"):
            await ingest_document(
                text="Another policy",
                doc_id="doc-2",
                store=store,
                embedder=bad_embedder,
                source_type="company_knowledge",
            )

        # Original search should still work (cache not corrupted)
        results = await retrieve(
            query="policy",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 1
        assert "Valid policy document" in results[0].record.text

    async def test_cache_invalidation_function_directly(self, db_engine, clean_tables):
        """Test the invalidate_hybrid_cache function directly."""
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Create a service and populate cache
        service = get_or_create_hybrid_service(embedder, store, "company_knowledge", False)
        assert service is not None

        # Verify cache has entry - check internal cache
        # Cache key format: (store_id, source_type, enable_reranking)
        store_id = id(store)
        cache_key = (store_id, "company_knowledge", False)
        assert cache_key in _service_cache

        # Invalidate
        invalidate_hybrid_cache(source_type="company_knowledge")

        # Cache entry should be removed
        assert cache_key not in _service_cache

        # Next search should rebuild index (verified by other tests above)
        assert True


class TestBm25RfpExclusion:
    """Regression tests for BM25 index RFP document exclusion.

    These tests verify that the BM25 index building (both sync and async paths)
    excludes documents associated with an Rfp entity, matching the dense
    retrieval path semantics.
    """

    async def _create_rfp_with_doc(
        self, session, doc_id: str, source_type: str = "rfp"
    ) -> tuple[Rfp, Document]:
        """Create an Rfp row with a backing Document."""
        doc = Document(
            doc_id=doc_id,
            source_type=source_type,
            lifecycle_status="active",
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)

        rfp = Rfp(
            document_id=doc.id,
            title="Test RFP",
            status="uploaded",
            processing_status="pending",
        )
        session.add(rfp)
        await session.flush()
        await session.refresh(rfp)
        return rfp, doc

    async def test_bm25_excludes_legacy_rfp_document(self, db_engine, clean_tables):
        """Case A: Legacy RFP document (source_type=rfp, no Rfp row) is excluded.

        A document with source_type="rfp" but no corresponding Rfp row
        should not appear in company_knowledge BM25 index.
        """
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add legacy RFP document (source_type="rfp", no Rfp row)
        await _add_doc(store, "legacy-rfp", "Legacy RFP content about SAML", source_type="rfp")
        # Add company_knowledge document
        await _add_doc(store, "comp-1", "Company knowledge about SAML", source_type="company_knowledge")

        # Search company_knowledge with hybrid (uses BM25)
        results = await retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )

        # Should only get company_knowledge document, not legacy RFP
        assert len(results) == 1
        assert results[0].record.metadata.get("doc_id") == "comp-1"
        assert results[0].record.metadata.get("source_type") == "company_knowledge"

    async def test_bm25_excludes_first_class_rfp_backing_document(self, db_engine, clean_tables):
        """Case B: First-class RFP backing document (source_type=rfp, Rfp exists) is excluded.

        A document with source_type="rfp" AND a corresponding Rfp row
        should not appear in company_knowledge BM25 index.
        """
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Create RFP with backing document via direct DB insert
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_doc(session, "rfp-backed", source_type="rfp")
            await session.commit()

        # Add company_knowledge document
        await _add_doc(store, "comp-1", "Company knowledge about SAML", source_type="company_knowledge")

        # Search company_knowledge with hybrid
        results = await retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )

        # Should only get company_knowledge document, not RFP backing doc
        assert len(results) == 1
        assert results[0].record.metadata.get("doc_id") == "comp-1"
        assert results[0].record.metadata.get("source_type") == "company_knowledge"

    async def test_bm25_includes_ordinary_company_document(self, db_engine, clean_tables):
        """Case C: Ordinary company document (source_type=company_knowledge, no Rfp) is included.

        A document with source_type="company_knowledge" and no Rfp association
        should appear in company_knowledge BM25 index.
        """
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add ordinary company_knowledge document
        await _add_doc(store, "comp-1", "Company knowledge about SAML", source_type="company_knowledge")

        # Search company_knowledge with hybrid
        results = await retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )

        # Should get the company_knowledge document
        assert len(results) == 1
        assert results[0].record.metadata.get("doc_id") == "comp-1"
        assert results[0].record.metadata.get("source_type") == "company_knowledge"

    async def test_bm25_excludes_defensive_inconsistent_record(self, db_engine, clean_tables):
        """Case D: Defensive inconsistent record (source_type=company_knowledge, Rfp exists) is excluded.

        A document with source_type="company_knowledge" BUT with an Rfp row
        should be excluded from company_knowledge BM25 index as a safety measure.
        """
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Create document with source_type="company_knowledge" but link to Rfp
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_doc(session, "inconsistent", source_type="company_knowledge")
            await session.commit()

        # Add normal company_knowledge document
        await _add_doc(store, "comp-1", "Normal company knowledge", source_type="company_knowledge")

        # Search company_knowledge with hybrid
        results = await retrieve(
            query="company",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )

        # Should only get the normal company_knowledge document
        assert len(results) == 1
        assert results[0].record.metadata.get("doc_id") == "comp-1"

    async def test_bm25_includes_all_company_documents(self, db_engine, clean_tables):
        """Case E: Single-company deployment - every active company_knowledge
        document in the database is included in the BM25 index, regardless
        of which store instance ingested it.
        """
        store_a = PostgreSQLVectorStore()
        store_b = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add company_knowledge documents via both store instances
        await _add_doc(store_b, "comp-b", "Company knowledge B about SAML", source_type="company_knowledge")
        await _add_doc(store_a, "comp-a", "Company knowledge A about SAML", source_type="company_knowledge")

        # Search with hybrid
        results = await retrieve(
            query="company",
            embedder=embedder,
            store=store_a,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )

        # Both documents are returned; no workspace scoping exists anymore.
        assert {r.record.metadata.get("doc_id") for r in results} == {"comp-a", "comp-b"}
        assert all("workspace_id" not in r.record.metadata for r in results)

    async def test_bm25_path_excludes_rfp_associated(self, db_engine, clean_tables):
        """Verify BM25 index building excludes Rfp-associated documents
        on the async retrieval path."""
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Create RFP with backing document
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_doc(session, "sync-rfp", source_type="rfp")
            await session.commit()

        # Add company_knowledge document
        await _add_doc(store, "comp-1", "Company knowledge about SAML", source_type="company_knowledge")

        # Search via hybrid retrieval (async path)
        from app.rag.hybrid_retrieval import retrieve
        results = await retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )

        # Should only get company_knowledge document
        assert len(results) == 1
        assert results[0].record.metadata.get("doc_id") == "comp-1"
        assert results[0].record.metadata.get("source_type") == "company_knowledge"


class TestBm25LifecycleFilter:
    """Tests for BM25 index lifecycle_status filter and cache invalidation.

    These tests verify that:
    1. BM25 index building only includes documents with lifecycle_status='active'
    2. Trashing a document removes it from BM25 search results (via cache invalidation)
    3. Restoring a document adds it back to BM25 search results (via cache invalidation)
    4. Permanently deleting a document removes it from BM25 search results (via cache invalidation)
    """

    async def test_bm25_excludes_trashed_documents(self, db_engine, clean_tables):
        """Trashed documents should not appear in BM25 search results."""
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add active company_knowledge document
        await _add_doc(store, "doc-1", "Active policy document about refunds")
        await _add_doc(store, "doc-2", "Another active policy")

        # Search - should find both
        results = await retrieve(
            query="policy",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 2

        # Trash doc-1
        trash_result = await trash_document("doc-1")
        assert trash_result is not None
        assert trash_result["trashed"] is True

        # Search again - should only find doc-2 (trashed doc excluded via lifecycle filter)
        results = await retrieve(
            query="policy",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 1
        assert results[0].record.metadata.get("doc_id") == "doc-2"

    async def test_bm25_includes_restored_documents(self, db_engine, clean_tables):
        """Restored documents should appear in BM25 search results again."""
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add document and trash it
        await _add_doc(store, "doc-1", "Policy document about refunds")
        await trash_document("doc-1")

        # Search - should find nothing (trashed)
        results = await retrieve(
            query="refunds",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 0

        # Restore the document
        restore_result = await restore_document("doc-1")
        assert restore_result is not None
        assert restore_result["restored"] is True

        # Search again - should find the restored document
        results = await retrieve(
            query="refunds",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 1
        assert results[0].record.metadata.get("doc_id") == "doc-1"

    async def test_bm25_excludes_permanently_deleted_documents(self, db_engine, clean_tables):
        """Permanently deleted documents should not appear in BM25 search results."""
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add document, trash it, then permanently delete
        await _add_doc(store, "doc-1", "Policy document about refunds")
        await trash_document("doc-1")
        delete_result = await permanently_delete_document("doc-1")
        assert delete_result is not None
        assert delete_result["deleted"] is True

        # Search - should find nothing
        results = await retrieve(
            query="refunds",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )
        assert len(results) == 0

    async def test_bm25_lifecycle_filter_async_path(self, db_engine, clean_tables):
        """Verify async BM25 index building (_async_ensure_bm25_index) excludes trashed documents."""
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add document and trash it via direct DB
        factory = get_async_session_factory()
        async with factory() as session:
            from app.models.document import Document
            doc = Document(
                doc_id="trashed-doc",
                source_type="company_knowledge",
                lifecycle_status="trashed",
            )
            session.add(doc)
            await session.flush()
            await session.refresh(doc)
            # Add chunks for the trashed document
            from app.models.document_chunk import DocumentChunk
            chunk = DocumentChunk(
                document_id=doc.id,
                chunk_index=0,
                text="Trashed document content about SAML",
                embedding=[0.1] * 384,
            )
            session.add(chunk)
            await session.commit()

        # Add active document
        await _add_doc(store, "active-doc", "Active document about SAML")

        # Use async hybrid search (async path)
        results = await retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
        )

        # Should only get active document, not trashed
        assert len(results) == 1
        assert results[0].record.metadata.get("doc_id") == "active-doc"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestRerankerRfpExclusion:
    """Tests for reranker RFP exclusion (M6.3).

    These tests verify that RFP-associated documents are excluded before
    reaching the reranker, even when mislabeled as company_knowledge.
    """

    async def test_reranker_never_receives_rfp_associated_document(self, db_engine, clean_tables):
        """Reranker should never receive RFP-associated documents.

        An inconsistent record (source_type=company_knowledge, Rfp exists)
        should be excluded during retrieval (both dense and BM25), so the
        reranker never sees it.
        """
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Create RFP with backing document that has source_type="company_knowledge"
        factory = get_async_session_factory()
        async with factory() as session:
            rfp, doc = await self._create_rfp_with_doc(session, "rerank-rfp", source_type="company_knowledge")
            await session.commit()
            rfp_doc_id = doc.id

        # Add normal company_knowledge document
        await _add_doc(store, "comp-1", "Normal company knowledge about SAML authentication", source_type="company_knowledge")

        # Search with hybrid + reranking enabled
        # This tests that the reranker only receives the normal company_knowledge document
        results = await retrieve(
            query="SAML authentication",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
            enable_reranking=True,
        )

        # Should only get the normal company_knowledge document
        # The RFP-associated document should be excluded before reranking
        assert len(results) == 1
        assert results[0].record.metadata.get("doc_id") == "comp-1"
        assert results[0].record.metadata.get("source_type") == "company_knowledge"

        # Verify the RFP-associated document is not in results at all
        doc_ids = {r.record.metadata.get("doc_id") for r in results}
        assert str(rfp_doc_id) not in doc_ids

    async def test_reranker_excludes_rfp_source_type_document(self, db_engine, clean_tables):
        """Reranker should never receive documents with source_type='rfp'.

        This is a sanity check that the existing source_type filter works
        with reranking enabled.
        """
        store = PostgreSQLVectorStore()
        embedder = FakeEmbedder()

        # Add RFP document (source_type="rfp")
        await _add_doc(store, "rfp-doc", "RFP document about SAML requirements", source_type="rfp")

        # Add normal company_knowledge document
        await _add_doc(store, "comp-1", "Company knowledge about SAML implementation", source_type="company_knowledge")

        # Search with hybrid + reranking enabled
        results = await retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
            enable_reranking=True,
        )

        # Should only get the company_knowledge document
        assert len(results) == 1
        assert results[0].record.metadata.get("doc_id") == "comp-1"
        assert results[0].record.metadata.get("source_type") == "company_knowledge"

    # Helper method from TestBm25RfpExclusion
    async def _create_rfp_with_doc(self, session, doc_id, source_type="rfp"):
        from app.models.rfp import Rfp
        from app.models.document import Document
        import uuid

        doc = Document(
            doc_id=doc_id,
            source_type=source_type,
            lifecycle_status="active",
        )
        session.add(doc)
        await session.flush()
        await session.refresh(doc)

        rfp = Rfp(
            document_id=doc.id,
            status="uploaded",
        )
        session.add(rfp)
        await session.flush()

        # Add chunks
        from app.models.document_chunk import DocumentChunk
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            text=f"Content for {doc_id} about SAML authentication",
            embedding=[0.1] * 384,
        )
        session.add(chunk)

        return rfp, doc
