"""Regression test for drafting coroutine iteration fix.

This test verifies that retrieve_evidence_for_requirement is properly async
and awaited, preventing the 'coroutine object is not iterable' TypeError.
"""

import os
os.environ['DATABASE_URL'] = 'postgresql+asyncpg://postgres:45.86.86.86@localhost:5432/proposal_intelligence_test'
os.environ['DATABASE_USE_NULL_POOL'] = 'true'

import pytest
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

from app.modules.drafting.retrieval import retrieve_evidence_for_requirement
from app.ai.embeddings import EmbeddingProvider
from app.rag.store import VectorStore
from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore
from app.rag.hybrid_retrieval import SearchResult, VectorRecord


class MockEmbeddingProvider(EmbeddingProvider):
    dimension = 384
    
    def embed(self, texts):
        return [[0.1] * 384 for _ in texts]
    
    async def async_embed(self, texts):
        return [[0.1] * 384 for _ in texts]


@pytest.fixture
def mock_store():
    store = MagicMock(spec=PostgreSQLVectorStore)
    store._workspace_id_str = str(uuid.uuid4())
    return store


@pytest.fixture
def mock_embedder():
    return MockEmbeddingProvider()


@pytest.mark.asyncio
async def test_retrieve_evidence_for_requirement_is_async_and_returns_list(mock_store, mock_embedder):
    """Test that retrieve_evidence_for_requirement is async and returns a list (not a coroutine)."""
    ws_id = uuid.uuid4()
    
    # Mock the hybrid retrieval to return a list of SearchResult
    mock_results = [
        SearchResult(
            record=VectorRecord(
                id="chunk_1",
                text="Evidence passage 1",
                embedding=[0.1] * 384,
                metadata={"doc_id": "doc_1", "source_type": "company_knowledge", "chunk_index": 0}
            ),
            score=0.9
        ),
        SearchResult(
            record=VectorRecord(
                id="chunk_2",
                text="Evidence passage 2",
                embedding=[0.1] * 384,
                metadata={"doc_id": "doc_2", "source_type": "company_knowledge", "chunk_index": 1}
            ),
            score=0.8
        ),
    ]
    
    with patch('app.modules.drafting.retrieval.retrieve', new_callable=AsyncMock) as mock_retrieve:
        mock_retrieve.return_value = mock_results
        
        # Call the async function
        passages = await retrieve_evidence_for_requirement(
            requirement_text="The system shall provide authentication",
            workspace_id=ws_id,
            embedder=mock_embedder,
            store=mock_store,
            section_title="Authentication",
            section_path="3.1",
            category="security",
            top_k=5,
        )
        
        # Verify it returns a list, not a coroutine
        assert isinstance(passages, list), f"Expected list, got {type(passages)}"
        assert len(passages) == 2
        assert passages[0].text == "Evidence passage 1"
        assert passages[1].text == "Evidence passage 2"
        
        # Verify the underlying retrieve was called with correct args
        mock_retrieve.assert_called_once()
        call_args = mock_retrieve.call_args
        assert call_args.kwargs['source_type'] == 'company_knowledge'
        assert call_args.kwargs['top_k'] == 5


@pytest.mark.asyncio
async def test_retrieve_evidence_for_requirement_empty_result(mock_store, mock_embedder):
    """Test that empty retrieval results are handled correctly."""
    ws_id = uuid.uuid4()
    
    with patch('app.modules.drafting.retrieval.retrieve', new_callable=AsyncMock) as mock_retrieve:
        mock_retrieve.return_value = []
        
        passages = await retrieve_evidence_for_requirement(
            requirement_text="The system shall provide authentication",
            workspace_id=ws_id,
            embedder=mock_embedder,
            store=mock_store,
            top_k=5,
        )
        
        assert isinstance(passages, list)
        assert len(passages) == 0


@pytest.mark.asyncio
async def test_retrieve_evidence_for_requirement_propagates_error(mock_store, mock_embedder):
    """Test that retrieval errors are propagated."""
    ws_id = uuid.uuid4()
    
    with patch('app.modules.drafting.retrieval.retrieve', new_callable=AsyncMock) as mock_retrieve:
        mock_retrieve.side_effect = RuntimeError("Vector store unavailable")
        
        with pytest.raises(RuntimeError, match="Vector store unavailable"):
            await retrieve_evidence_for_requirement(
                requirement_text="The system shall provide authentication",
                workspace_id=ws_id,
                embedder=mock_embedder,
                store=mock_store,
                top_k=5,
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
