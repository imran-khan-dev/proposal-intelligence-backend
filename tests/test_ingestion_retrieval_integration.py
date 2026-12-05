import os
import uuid
import pytest

pytestmark = pytest.mark.integration

TEST_DATABASE_URL = os.environ.get(
    "DATABASE_TEST_URL",
    "postgresql+asyncpg://postgres:45.86.86.86@localhost:5432/proposal_intelligence_test",
)

WS_A = uuid.UUID("00000000-0000-0000-0000-000000000001")
WS_B = uuid.UUID("00000000-0000-0000-0000-000000000002")


class FakeEmbedder:
    def embed(self, texts):
        return [[0.1] * 384 for _ in texts]


@pytest.fixture(scope="module")
async def db_engine():
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
    os.environ["DATABASE_USE_NULL_POOL"] = "true"
    from app.core.database import initialize_database, shutdown_database

    initialize_database()
    engine = None
    try:
        from app.core.database import _async_engine

        engine = _async_engine
    except Exception:
        pass
    yield engine
    await shutdown_database()


@pytest.fixture(autouse=True)
async def clean_tables(db_engine):
    from app.core.database import get_async_session
    from sqlalchemy import text

    async with get_async_session() as session:
        for tbl in ("document_chunks", "documents"):
            await session.execute(text(f"DELETE FROM {tbl}"))
        await session.commit()
    yield
    async with get_async_session() as session:
        for tbl in ("document_chunks", "documents"):
            await session.execute(text(f"DELETE FROM {tbl}"))
        await session.commit()


@pytest.mark.asyncio
async def test_ingestion_persists_retrievable_company_content(db_engine):
    from app.rag.ingest import async_ingest_document
    from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
    from app.rag.hybrid_retrieval import async_retrieve

    store = PostgreSQLVectorStore(workspace_id=WS_A)
    embedder = FakeEmbedder()
    text = "Acme Corp provides secure cloud infrastructure and SOC2 compliance services."
    doc_id = "acme-knowledge"
    count = await async_ingest_document(
        text=text,
        doc_id=doc_id,
        store=store,
        embedder=embedder,
        workspace_id=WS_A,
        source_type="company_knowledge",
        source_filename="acme.txt",
    )
    assert count > 0

    results = await async_retrieve(
        query="cloud infrastructure",
        embedder=embedder,
        store=store,
        top_k=5,
        source_type="company_knowledge",
    )
    assert len(results) > 0
    assert any("Acme" in r.record.text or "cloud" in r.record.text for r in results)


@pytest.mark.asyncio
async def test_retrieved_results_preserve_source_metadata(db_engine):
    from app.rag.ingest import async_ingest_document
    from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
    from app.rag.hybrid_retrieval import async_retrieve

    store = PostgreSQLVectorStore(workspace_id=WS_A)
    embedder = FakeEmbedder()
    await async_ingest_document(
        text="Company knowledge about security controls.",
        doc_id="meta-doc",
        store=store,
        embedder=embedder,
        workspace_id=WS_A,
        source_type="company_knowledge",
        source_filename="meta.txt",
    )

    results = await async_retrieve(
        query="security controls",
        embedder=embedder,
        store=store,
        top_k=5,
        source_type="company_knowledge",
    )
    assert results
    r = results[0]
    md = r.record.metadata
    assert md.get("document_id") is not None or md.get("doc_id") is not None
    assert md.get("workspace_id") == str(WS_A)
    assert md.get("source_type") == "company_knowledge"


@pytest.mark.asyncio
async def test_workspace_isolation(db_engine):
    from app.rag.ingest import async_ingest_document
    from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
    from app.rag.hybrid_retrieval import async_retrieve

    store_a = PostgreSQLVectorStore(workspace_id=WS_A)
    store_b = PostgreSQLVectorStore(workspace_id=WS_B)
    embedder = FakeEmbedder()
    await async_ingest_document(
        text="Workspace A secret knowledge.",
        doc_id="ws-a-doc",
        store=store_a,
        embedder=embedder,
        workspace_id=WS_A,
        source_type="company_knowledge",
    )

    res_a = await async_retrieve(
        query="secret knowledge",
        embedder=embedder,
        store=store_a,
        top_k=5,
        source_type="company_knowledge",
    )
    res_b = await async_retrieve(
        query="secret knowledge",
        embedder=embedder,
        store=store_b,
        top_k=5,
        source_type="company_knowledge",
    )
    assert len(res_a) > 0
    assert len(res_b) == 0


@pytest.mark.asyncio
async def test_rfp_source_excluded(db_engine):
    from app.rag.ingest import async_ingest_document
    from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
    from app.rag.hybrid_retrieval import async_retrieve

    store = PostgreSQLVectorStore(workspace_id=WS_A)
    embedder = FakeEmbedder()
    await async_ingest_document(
        text="Company knowledge passage.",
        doc_id="company-doc",
        store=store,
        embedder=embedder,
        workspace_id=WS_A,
        source_type="company_knowledge",
    )
    await async_ingest_document(
        text="RFP requirement passage.",
        doc_id="rfp-doc",
        store=store,
        embedder=embedder,
        workspace_id=WS_A,
        source_type="rfp",
    )

    results = await async_retrieve(
        query="passage",
        embedder=embedder,
        store=store,
        top_k=5,
        source_type="company_knowledge",
    )
    assert all(r.record.metadata.get("source_type") == "company_knowledge" for r in results)


@pytest.mark.asyncio
async def test_trashed_document_excluded(db_engine):
    from app.rag.ingest import async_ingest_document
    from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
    from app.rag.hybrid_retrieval import async_retrieve
    from app.modules.documents.service import async_trash_document

    store = PostgreSQLVectorStore(workspace_id=WS_A)
    embedder = FakeEmbedder()
    await async_ingest_document(
        text="Trashed company knowledge.",
        doc_id="trash-doc",
        store=store,
        embedder=embedder,
        workspace_id=WS_A,
        source_type="company_knowledge",
    )

    await async_trash_document("trash-doc", WS_A)

    results = await async_retrieve(
        query="trashed company",
        embedder=embedder,
        store=store,
        top_k=5,
        source_type="company_knowledge",
    )
    assert len(results) == 0
