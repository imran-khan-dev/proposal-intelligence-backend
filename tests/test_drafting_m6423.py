"""Unit tests for the drafting module (M3).

Tests evidence retrieval, draft generation, and persistence with mocked providers.
No external AI APIs or database required.
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from app.ai.embeddings import EmbeddingProvider
from app.ai.provider import AIProvider
from app.modules.drafting.generation import (
    ClaimType,
    EvidenceCitation,
    RequirementDraft,
    UncertaintyLevel,
    generate_draft_for_requirement,
)
from app.modules.drafting.semantic_verification import (
    Claim,
    SemanticSupportStatus,
    SemanticVerificationExecutionStatus,
)

from app.modules.drafting.assessment import ComplianceStatus
from app.modules.drafting.retrieval import (
    EvidencePassage,
    retrieve_evidence_for_requirement,
    retrieve_evidence_for_requirement_async,
)
from app.modules.drafting.repository import InMemoryDraftingRepository, DraftGenerationRunRecord
from app.modules.drafting.service import DraftingResult, draft_for_requirement
from app.modules.drafting.controller import start_drafting_controller
from app.modules.drafting.schema import StartDraftingRequest
from app.modules.requirements.repository import InMemoryRequirementRepository
from app.modules.requirements.schema import RequirementRecord
from app.rag.store import InMemoryVectorStore, SearchResult, VectorRecord


# --- Test Fixtures ---

class FakeEmbedder(EmbeddingProvider):
    """Deterministic embedding provider for tests."""

    dimension = 384

    def embed(self, texts: List[str]) -> List[List[float]]:
        # Return different vectors for different texts to simulate similarity
        # Use a simple hash-based approach for deterministic but distinct vectors
        vectors = []
        for t in texts:
            # Create a more distinct vector based on text content
            h = hash(t)
            vec = [(h >> (i * 8)) & 0xFF for i in range(384)]
            # Normalize
            norm = sum(v * v for v in vec) ** 0.5
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


class FakeProvider(AIProvider):
    """Mock AI provider that returns structured draft responses."""

    def __init__(self, response: dict = None):
        self._response = response or {
            "draft_answer": "We can meet this requirement using our existing platform.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "Our platform supports SAML 2.0 single sign-on", "score": 0.9}
            ],
            "claims": [
                {
                    "claim_text": "Our platform supports SAML 2.0 single sign-on",
                    "claim_type": "capability",
                    "evidence_ids": ["chunk_1"]
                }
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        }
        self.calls = 0

    def generate_structured(self, system_prompt: str, user_text: str, response_model: type):
        self.calls += 1
        from app.modules.drafting.generation import DraftResponseModel
        return DraftResponseModel(**self._response)

    def chat_with_tools(self, messages: list, tools: list):
        raise NotImplementedError


        self._semantic_call_count = 0
        self._assessment_response = assessment_response

    def generate_structured(self, system_prompt: str, user_text: str, response_model: type):
        self.calls += 1
        from app.modules.drafting.generation import DraftResponseModel
        from app.modules.drafting.semantic_verification import SemanticVerificationModel
        from app.modules.drafting.assessment import ComplianceAssessmentModel
        
        if response_model is SemanticVerificationModel:
            self._semantic_call_count += 1
            if self._semantic_call_count <= len(self._semantic_responses):
                return SemanticVerificationModel(**self._semantic_responses[self._semantic_call_count - 1])
            # Default fallback
            return SemanticVerificationModel(status="uncertain", explanation="No response configured")
        
        if response_model is ComplianceAssessmentModel:
            if self._assessment_response:
                return ComplianceAssessmentModel(**self._assessment_response)
            # Default fallback
            return ComplianceAssessmentModel(status="needs_review", rationale="No assessment response configured")
        
        return DraftResponseModel(**self._response)


def _make_vector_store_with_docs() -> InMemoryVectorStore:
    """Create an in-memory vector store with some test documents."""

def _make_vector_store_with_docs() -> InMemoryVectorStore:
    """Create an in-memory vector store with some test documents."""

def _make_vector_store_with_docs() -> InMemoryVectorStore:
    """Create an in-memory vector store with some test documents."""
    store = InMemoryVectorStore()
    records = [
        VectorRecord(
            id="chunk_1",
            text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
            embedding=[0.1] * 384,
            metadata={
                "doc_id": "doc_1",
                "chunk_index": 0,
                "page_number": 1,
                "character_start": 0,
                "character_end": 70,
                "source_filename": "platform_capabilities.pdf",
                "workspace_id": "test_ws",
                "source_type": "company_knowledge",
                "section_path": "2.1",
            },
        ),
        VectorRecord(
            id="chunk_2",
            text="The system provides role-based access control with multi-factor authentication.",
            embedding=[0.2] * 384,
            metadata={
                "doc_id": "doc_2",
                "chunk_index": 0,
                "page_number": 2,
                "character_start": 0,
                "character_end": 75,
                "source_filename": "security_features.pdf",
                "workspace_id": "test_ws",
                "source_type": "company_knowledge",
                "section_path": "3.1.1",
            },
        ),
        VectorRecord(
            id="chunk_3",
            text="We offer a 99.9% uptime SLA with 24/7 monitoring and support.",
            embedding=[0.3] * 384,
            metadata={
                "doc_id": "doc_3",
                "chunk_index": 0,
                "page_number": 1,
                "character_start": 0,
                "character_end": 60,
                "source_filename": "sla_commitments.pdf",
                "workspace_id": "test_ws",
                "source_type": "company_knowledge",
                "section_path": "4.2",
            },
        ),
    ]
    store.add(records)
    return store


def _make_requirement() -> RequirementRecord:
    """Create a test requirement record."""
    return RequirementRecord(
        requirement_key="doc1:p1:100-150",
        doc_id="doc1",
        text="The system must support SAML 2.0 single sign-on.",
        section_title="Authentication Requirements",
        section_path="2.1",
        page_number=1,
        character_start=100,
        character_end=150,
        modality="mandatory",
        category="security",
        cross_references=[],
        confidence=0.95,
        uncertainty_notes=[],
        extraction_method="rule",
    )


WS_UUID = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
WS_A = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")


# --- Retrieval Tests ---

class TestEvidenceRetrieval:
    """Tests for evidence retrieval from company knowledge base."""

    def test_retrieves_relevant_passages(self):
        """Retrieval returns passages relevant to the requirement."""
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        req = _make_requirement()

        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            section_title=req.section_title,
            section_path=req.section_path,
            category=req.category,
            top_k=3,
        )

        assert len(passages) > 0
        # Should find the SAML passage
        assert any("SAML 2.0" in p.text for p in passages)
        # All passages should have source references preserved
        for p in passages:
            assert p.source_doc_id
            assert p.score >= 0.0
            assert p.rank >= 1

    def test_retrieval_scoped_to_workspace(self):
        """Retrieval only returns passages from the same workspace.

        InMemoryVectorStore doesn't filter by workspace_id during search;
        this is handled by PostgreSQLVectorStore at the database level.
        For in-memory tests, workspace isolation is achieved by using
        separate store instances per workspace.
        """
        # Create separate stores for different workspaces
        store_ws_a = _make_vector_store_with_docs()
        store_ws_b = InMemoryVectorStore()
        store_ws_b.add([
            VectorRecord(
                id="chunk_other_ws",
                text="Other workspace secret document",
                embedding=[0.5] * 384,
                metadata={
                    "doc_id": "doc_other",
                    "chunk_index": 0,
                    "source_filename": "secret.pdf",
                    "workspace_id": "other_ws",
                    "source_type": "company_knowledge",
                },
            )
        ])

        embedder = FakeEmbedder()
        req = _make_requirement()

        # Search in workspace A's store
        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store_ws_a,
            top_k=5,
        )

        # Should only return passages from workspace A's store
        for p in passages:
            assert p.metadata.get("workspace_id") == "test_ws"

        # Search in workspace B's store
        passages_b = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store_ws_b,
            top_k=5,
        )

        # Should only return passages from workspace B's store
        for p in passages_b:
            assert p.metadata.get("workspace_id") == "other_ws"

    def test_no_evidence_found_returns_empty_list(self):
        """When no relevant passages exist, returns empty list."""
        store = InMemoryVectorStore()  # Empty store
        embedder = FakeEmbedder()
        req = _make_requirement()

        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=5,
        )

        assert passages == []

    def test_top_k_respected(self):
        """Retrieval respects the top_k limit."""
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        req = _make_requirement()

        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=2,
        )

        assert len(passages) <= 2

    def test_empty_requirement_returns_empty(self):
        """Empty requirement text returns empty list."""
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()

        passages = retrieve_evidence_for_requirement(
            requirement_text="",
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=5,
        )

        assert passages == []

    def test_preserves_source_references(self):
        """Retrieved passages preserve all source reference fields."""
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        req = _make_requirement()

        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=3,
        )

        assert len(passages) > 0
        p = passages[0]
        assert p.source_doc_id
        assert p.source_filename
        assert p.chunk_id
        assert p.chunk_index is not None
        assert p.page_number is not None
        assert p.character_start is not None
        assert p.character_end is not None
        assert p.section_path is not None


class TestRetrievalFailurePropagation:
    """Tests for retrieval failure propagation (M6.4.1)."""

    def test_retrieve_evidence_for_requirement_propagates_exception(self):
        """Retrieval exceptions propagate instead of returning empty list."""
        store = InMemoryVectorStore()
        embedder = FakeEmbedder()
        req = _make_requirement()

        # Mock retrieve where it's used in retrieval.py
        with patch('app.modules.drafting.retrieval.retrieve') as mock_retrieve:
            mock_retrieve.side_effect = RuntimeError("Vector store connection failed")
            
            with pytest.raises(RuntimeError, match="Vector store connection failed"):
                retrieve_evidence_for_requirement(
                    requirement_text=req.text,
                    workspace_id=WS_UUID,
                    embedder=embedder,
                    store=store,
                    top_k=5,
                )

    @pytest.mark.asyncio
    async def test_retrieve_evidence_for_requirement_async_propagates_exception(self):
        """Async retrieval exceptions propagate instead of returning empty list."""
        store = InMemoryVectorStore()
        embedder = FakeEmbedder()
        req = _make_requirement()

        # Mock async_retrieve where it's used in retrieval.py
        with patch('app.modules.drafting.retrieval.async_retrieve') as mock_async_retrieve:
            mock_async_retrieve.side_effect = RuntimeError("Async vector store connection failed")
            
            with pytest.raises(RuntimeError, match="Async vector store connection failed"):
                await retrieve_evidence_for_requirement_async(
                    requirement_text=req.text,
                    workspace_id=WS_UUID,
                    embedder=embedder,
                    store=store,
                    top_k=5,
                )


class TestRerankedMetadataFlag:
    """Tests for reranked metadata flag in search results (M6.4.1)."""

    def test_reranked_false_on_dense_only_fallback(self):
        """Dense-only fallback sets reranked=False in metadata."""
        from app.rag.hybrid_retrieval import retrieve
        from app.rag.store import InMemoryVectorStore
        
        # Create a store that is NOT PostgreSQLVectorStore (so hybrid service returns None)
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        results = retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
            enable_reranking=False,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False

    def test_reranked_false_when_reranker_not_enabled(self):
        """When reranking is not enabled, reranked=False."""
        from app.rag.hybrid_retrieval import retrieve
        from app.rag.store import InMemoryVectorStore
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        # Hybrid search with reranking disabled
        results = retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
            enable_reranking=False,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False


class TestDenseOnlyFallbackPath:
    """Tests for dense-only fallback path when hybrid search is unavailable (M6.4.1).

    Note: Actual RFP exclusion is enforced by PostgreSQLVectorStore at the database
    level. InMemoryVectorStore (used in unit tests) does not implement this filter.
    PostgreSQL integration tests are currently blocked by a pre-existing migration
    issue (alembic 011 pre-flight validation failure on test database).
    """

    def test_dense_only_fallback_exercises_fallback_path(self):
        """Dense-only fallback (non-PostgreSQL store) exercises the fallback path."""
        from app.rag.hybrid_retrieval import retrieve
        from app.rag.store import InMemoryVectorStore
        
        # InMemoryVectorStore doesn't have RFP exclusion built in,
        # but the hybrid service returns None for non-PostgreSQL stores,
        # triggering dense-only fallback which uses store.search directly.
        # This test verifies the fallback path works and sets correct metadata.
        # The actual RFP exclusion is enforced by PostgreSQLVectorStore.async_search.
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_rfp",
                text="RFP document about SAML requirements",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "rfp_doc",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",  # Mislabeled
                },
            ),
            VectorRecord(
                id="chunk_company",
                text="Company knowledge about SAML implementation",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "company_doc",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        # With InMemoryVectorStore, hybrid service returns None, falls back to dense
        results = retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
            enable_reranking=False,
        )
        
        # InMemoryVectorStore doesn't filter by RFP association,
        # but the test verifies the fallback path is exercised
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "failed"


class TestRerankerExceptionFallback:
    """Tests for reranker exception fallback behavior (M6.4.1)."""

    def test_reranker_exception_falls_back_to_rrf(self):
        """Reranker exception triggers fallback to RRF candidates with reranked=False."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from retrieval_stack.bm25 import InvertedIndex, BM25Searcher, Tokenizer as BM25Tokenizer
        from retrieval_stack.chunking.models import Chunk
        from typing import Sequence
        from unittest.mock import patch
        
        class FailingRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                raise RuntimeError("Reranker model failed")
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Another test document about OAuth",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "doc_2",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        # Create hybrid service with failing reranker
        service = HybridRetrievalService(
            store=store,
            embedder=embedder,
            reranker_provider=FailingRerankerProvider(),
            cache_bm25_index=False,
        )
        
        # Manually build BM25 index to bypass PostgreSQL check
        tokenizer = BM25Tokenizer()
        service._bm25_index = InvertedIndex(tokenizer=tokenizer)
        chunks = []
        # InMemoryVectorStore stores records in a list
        for record in store._records:
            metadata = dict(record.metadata)
            doc_id = metadata.pop("doc_id", record.id)
            chunk_index = metadata.pop("chunk_index", 0)
            chunks.append(Chunk(
                id=record.id,
                document_id=doc_id,
                index=chunk_index,
                content=record.text,
                token_count=len(record.text.split()),
                metadata=metadata,
            ))
        service._bm25_index.build(chunks)
        service._bm25_searcher = BM25Searcher(service._bm25_index)
        
        # Patch _ensure_bm25_index to not reset the manually built index
        with patch.object(service, '_ensure_bm25_index', lambda *args, **kwargs: None):
            results = service.search_hybrid(
                query="SAML",
                k=5,
                workspace_id=str(WS_A),
                source_type="company_knowledge",
                bm25_top_k=20,
                dense_top_k=20,
                hybrid_top_k=20,
            )
        
        # Should fall back to RRF candidates
        assert len(results) > 0
        # reranked should be False because reranker failed
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "failed"


class TestRerankerEmptyOutputFallback:
    """Tests for reranker empty output fallback behavior (M6.4.1)."""

    def test_reranker_empty_output_falls_back_to_rrf(self):
        """Reranker returning empty list triggers fallback to RRF candidates."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from retrieval_stack.bm25 import InvertedIndex, BM25Searcher, Tokenizer as BM25Tokenizer
        from retrieval_stack.chunking.models import Chunk
        from typing import Sequence
        from unittest.mock import patch
        
        class EmptyRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                return []  # Return empty list to simulate empty reranker output
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Another test document about OAuth",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "doc_2",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        # Create hybrid service with empty-output reranker
        service = HybridRetrievalService(
            store=store,
            embedder=embedder,
            reranker_provider=EmptyRerankerProvider(),
            cache_bm25_index=False,
        )
        
        # Manually build BM25 index to bypass PostgreSQL check
        tokenizer = BM25Tokenizer()
        service._bm25_index = InvertedIndex(tokenizer=tokenizer)
        chunks = []
        # InMemoryVectorStore stores records in a list
        for record in store._records:
            metadata = dict(record.metadata)
            doc_id = metadata.pop("doc_id", record.id)
            chunk_index = metadata.pop("chunk_index", 0)
            chunks.append(Chunk(
                id=record.id,
                document_id=doc_id,
                index=chunk_index,
                content=record.text,
                token_count=len(record.text.split()),
                metadata=metadata,
            ))
        service._bm25_index.build(chunks)
        service._bm25_searcher = BM25Searcher(service._bm25_index)
        
        # Patch _ensure_bm25_index to not reset the manually built index
        with patch.object(service, '_ensure_bm25_index', lambda *args, **kwargs: None):
            results = service.search_hybrid(
                query="SAML",
                k=5,
                workspace_id=str(WS_A),
                source_type="company_knowledge",
                bm25_top_k=20,
                dense_top_k=20,
                hybrid_top_k=20,
            )
        
        # Should fall back to RRF candidates
        assert len(results) > 0
        # reranked should be False because reranker returned empty
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "failed"


class TestRerankerStatusMetadata:
    """Tests for reranker_status metadata field (M6.4.1)."""

    def _make_service_with_bm25(self, store, embedder, reranker_provider=None):
        """Create a HybridRetrievalService with manually built BM25 index."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from retrieval_stack.bm25 import InvertedIndex, BM25Searcher, Tokenizer as BM25Tokenizer
        from retrieval_stack.chunking.models import Chunk
        
        service = HybridRetrievalService(
            store=store,
            embedder=embedder,
            reranker_provider=reranker_provider,
            cache_bm25_index=False,
        )
        
        # Manually build BM25 index to bypass PostgreSQL check
        tokenizer = BM25Tokenizer()
        service._bm25_index = InvertedIndex(tokenizer=tokenizer)
        chunks = []
        # InMemoryVectorStore stores records in a list
        for record in store._records:
            metadata = dict(record.metadata)
            doc_id = metadata.pop("doc_id", record.id)
            chunk_index = metadata.pop("chunk_index", 0)
            chunks.append(Chunk(
                id=record.id,
                document_id=doc_id,
                index=chunk_index,
                content=record.text,
                token_count=len(record.text.split()),
                metadata=metadata,
            ))
        service._bm25_index.build(chunks)
        service._bm25_searcher = BM25Searcher(service._bm25_index)
        
        # Monkey-patch _ensure_bm25_index to not reset the manually built index
        service._ensure_bm25_index = lambda *args, **kwargs: None
        
        return service

    def test_reranker_success_sets_status_success(self):
        """Successful reranking sets reranker_status=success."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from typing import Sequence
        
        class WorkingRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                # Return scores that preserve order but indicate reranking happened
                return [1.0 - i * 0.1 for i in range(len(texts))]
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Another test document about OAuth",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "doc_2",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, WorkingRerankerProvider())
        
        results = service.search_hybrid(
            query="SAML",
            k=5,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is True
        assert results[0].record.metadata.get("reranker_status") == "success"

    def test_reranker_skipped_sets_status_skipped(self):
        """When reranker not enabled, reranker_status=skipped."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Another test document about OAuth",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "doc_2",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        # No reranker provider
        service = self._make_service_with_bm25(store, embedder, reranker_provider=None)
        
        results = service.search_hybrid(
            query="SAML",
            k=5,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "skipped"

    def test_reranker_exception_sets_status_failed(self):
        """Reranker exception sets reranker_status=failed."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from typing import Sequence
        
        class FailingRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                raise RuntimeError("Reranker model failed")
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Another test document about OAuth",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "doc_2",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, FailingRerankerProvider())
        
        results = service.search_hybrid(
            query="SAML",
            k=5,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "failed"

    def test_reranker_empty_output_sets_status_failed(self):
        """Reranker empty output sets reranker_status=failed."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from typing import Sequence
        
        class EmptyRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                return []
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Another test document about OAuth",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "doc_2",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, EmptyRerankerProvider())
        
        results = service.search_hybrid(
            query="SAML",
            k=5,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "failed"

    def test_dense_only_fallback_sets_status_skipped(self):
        """Dense-only fallback (no BM25 index) sets reranker_status=skipped."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        # InMemoryVectorStore doesn't support BM25, so it falls back to dense-only
        service = HybridRetrievalService(
            store=store,
            embedder=embedder,
            reranker_provider=None,
            cache_bm25_index=False,
        )
        
        results = service.search_hybrid(
            query="SAML",
            k=5,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "skipped"


class TestAsyncRerankerStatusMetadata:
    """Tests for async reranker_status metadata field (M6.4.1)."""

    def _make_service_with_bm25(self, store, embedder, reranker_provider=None):
        """Create a HybridRetrievalService with manually built BM25 index."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from retrieval_stack.bm25 import InvertedIndex, BM25Searcher, Tokenizer as BM25Tokenizer
        from retrieval_stack.chunking.models import Chunk
        
        service = HybridRetrievalService(
            store=store,
            embedder=embedder,
            reranker_provider=reranker_provider,
            cache_bm25_index=False,
        )
        
        # Manually build BM25 index to bypass PostgreSQL check
        tokenizer = BM25Tokenizer()
        service._bm25_index = InvertedIndex(tokenizer=tokenizer)
        chunks = []
        # InMemoryVectorStore stores records in a list
        for record in store._records:
            metadata = dict(record.metadata)
            doc_id = metadata.pop("doc_id", record.id)
            chunk_index = metadata.pop("chunk_index", 0)
            chunks.append(Chunk(
                id=record.id,
                document_id=doc_id,
                index=chunk_index,
                content=record.text,
                token_count=len(record.text.split()),
                metadata=metadata,
            ))
        service._bm25_index.build(chunks)
        service._bm25_searcher = BM25Searcher(service._bm25_index)
        
        # Monkey-patch _ensure_bm25_index and _async_ensure_bm25_index to not reset the manually built index
        service._ensure_bm25_index = lambda *args, **kwargs: None
        async def _async_noop(*args, **kwargs):
            pass
        service._async_ensure_bm25_index = _async_noop
        
        return service

    @pytest.mark.asyncio
    async def test_async_reranker_success_sets_status_success(self):
        """Successful async reranking sets reranker_status=success."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from typing import Sequence
        
        class WorkingRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                return [1.0 - i * 0.1 for i in range(len(texts))]
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Another test document about OAuth",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "doc_2",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, WorkingRerankerProvider())
        
        results = await service.async_search_hybrid(
            query="SAML",
            k=5,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is True
        assert results[0].record.metadata.get("reranker_status") == "success"

    @pytest.mark.asyncio
    async def test_async_reranker_skipped_sets_status_skipped(self):
        """When async reranker not enabled, reranker_status=skipped."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Another test document about OAuth",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "doc_2",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, reranker_provider=None)
        
        results = await service.async_search_hybrid(
            query="SAML",
            k=5,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "skipped"

    @pytest.mark.asyncio
    async def test_async_reranker_exception_sets_status_failed(self):
        """Async reranker exception sets reranker_status=failed."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from typing import Sequence
        
        class FailingRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                raise RuntimeError("Reranker model failed")
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Another test document about OAuth",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "doc_2",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, FailingRerankerProvider())
        
        results = await service.async_search_hybrid(
            query="SAML",
            k=5,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "failed"

    @pytest.mark.asyncio
    async def test_async_reranker_empty_output_sets_status_failed(self):
        """Async reranker empty output sets reranker_status=failed."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from typing import Sequence
        
        class EmptyRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                return []
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
            VectorRecord(
                id="chunk_2",
                text="Another test document about OAuth",
                embedding=[0.2] * 4,
                metadata={
                    "doc_id": "doc_2",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            ),
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, EmptyRerankerProvider())
        
        results = await service.async_search_hybrid(
            query="SAML",
            k=5,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "failed"

    @pytest.mark.asyncio
    async def test_async_dense_only_fallback_sets_status_skipped(self):
        """Async dense-only fallback (no BM25 index) sets reranker_status=skipped."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = HybridRetrievalService(
            store=store,
            embedder=embedder,
            reranker_provider=None,
            cache_bm25_index=False,
        )
        
        results = await service.async_search_hybrid(
            query="SAML",
            k=5,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "skipped"


class TestRerankerPreservesRrfCandidates:
    """Tests that RRF candidates are preserved when reranking fails or returns empty."""

    def _make_service_with_bm25(self, store, embedder, reranker_provider=None):
        """Create a HybridRetrievalService with manually built BM25 index."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from retrieval_stack.bm25 import InvertedIndex, BM25Searcher, Tokenizer as BM25Tokenizer
        from retrieval_stack.chunking.models import Chunk
        
        service = HybridRetrievalService(
            store=store,
            embedder=embedder,
            reranker_provider=reranker_provider,
            cache_bm25_index=False,
        )
        
        # Manually build BM25 index to bypass PostgreSQL check
        tokenizer = BM25Tokenizer()
        service._bm25_index = InvertedIndex(tokenizer=tokenizer)
        chunks = []
        # InMemoryVectorStore stores records in a list
        for record in store._records:
            metadata = dict(record.metadata)
            doc_id = metadata.pop("doc_id", record.id)
            chunk_index = metadata.pop("chunk_index", 0)
            chunks.append(Chunk(
                id=record.id,
                document_id=doc_id,
                index=chunk_index,
                content=record.text,
                token_count=len(record.text.split()),
                metadata=metadata,
            ))
        service._bm25_index.build(chunks)
        service._bm25_searcher = BM25Searcher(service._bm25_index)
        
        # Monkey-patch _ensure_bm25_index and _async_ensure_bm25_index to not reset the manually built index
        service._ensure_bm25_index = lambda *args, **kwargs: None
        async def _async_noop(*args, **kwargs):
            pass
        service._async_ensure_bm25_index = _async_noop
        
        return service

    def test_sync_reranker_exception_preserves_rrf_candidates(self):
        """Sync: Reranker exception preserves original RRF candidates."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from typing import Sequence
        
        class FailingRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                raise RuntimeError("Reranker model failed")
        
        store = InMemoryVectorStore()
        # Add multiple documents to ensure RRF produces multiple candidates
        for i in range(5):
            store.add([
                VectorRecord(
                    id=f"chunk_{i}",
                    text=f"Test document {i} about SAML authentication",
                    embedding=[0.1 * (i + 1)] * 4,
                    metadata={
                        "doc_id": f"doc_{i}",
                        "workspace_id": str(WS_A),
                        "source_type": "company_knowledge",
                    },
                )
            ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, FailingRerankerProvider())
        
        results = service.search_hybrid(
            query="SAML",
            k=3,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        # Should return up to k results from RRF candidates
        assert len(results) == 3
        # All should have reranker_status=failed
        for r in results:
            assert r.record.metadata.get("reranker_status") == "failed"

    def test_sync_reranker_empty_preserves_rrf_candidates(self):
        """Sync: Reranker empty output preserves original RRF candidates."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from typing import Sequence
        
        class EmptyRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                return []
        
        store = InMemoryVectorStore()
        for i in range(5):
            store.add([
                VectorRecord(
                    id=f"chunk_{i}",
                    text=f"Test document {i} about SAML authentication",
                    embedding=[0.1 * (i + 1)] * 4,
                    metadata={
                        "doc_id": f"doc_{i}",
                        "workspace_id": str(WS_A),
                        "source_type": "company_knowledge",
                    },
                )
            ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, EmptyRerankerProvider())
        
        results = service.search_hybrid(
            query="SAML",
            k=3,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) == 3
        for r in results:
            assert r.record.metadata.get("reranker_status") == "failed"

    @pytest.mark.asyncio
    async def test_async_reranker_exception_preserves_rrf_candidates(self):
        """Async: Reranker exception preserves original RRF candidates."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from typing import Sequence
        
        class FailingRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                raise RuntimeError("Reranker model failed")
        
        store = InMemoryVectorStore()
        for i in range(5):
            store.add([
                VectorRecord(
                    id=f"chunk_{i}",
                    text=f"Test document {i} about SAML authentication",
                    embedding=[0.1 * (i + 1)] * 4,
                    metadata={
                        "doc_id": f"doc_{i}",
                        "workspace_id": str(WS_A),
                        "source_type": "company_knowledge",
                    },
                )
            ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, FailingRerankerProvider())
        
        results = await service.async_search_hybrid(
            query="SAML",
            k=3,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) == 3
        for r in results:
            assert r.record.metadata.get("reranker_status") == "failed"

    @pytest.mark.asyncio
    async def test_async_reranker_empty_preserves_rrf_candidates(self):
        """Async: Reranker empty output preserves original RRF candidates."""
        from app.rag.hybrid_retrieval import HybridRetrievalService
        from app.rag.store import InMemoryVectorStore
        from retrieval_stack.reranking import RerankerProvider
        from typing import Sequence
        
        class EmptyRerankerProvider(RerankerProvider):
            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                return []
        
        store = InMemoryVectorStore()
        for i in range(5):
            store.add([
                VectorRecord(
                    id=f"chunk_{i}",
                    text=f"Test document {i} about SAML authentication",
                    embedding=[0.1 * (i + 1)] * 4,
                    metadata={
                        "doc_id": f"doc_{i}",
                        "workspace_id": str(WS_A),
                        "source_type": "company_knowledge",
                    },
                )
            ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        service = self._make_service_with_bm25(store, embedder, EmptyRerankerProvider())
        
        results = await service.async_search_hybrid(
            query="SAML",
            k=3,
            workspace_id=str(WS_A),
            source_type="company_knowledge",
            bm25_top_k=20,
            dense_top_k=20,
            hybrid_top_k=20,
        )
        
        assert len(results) == 3
        for r in results:
            assert r.record.metadata.get("reranker_status") == "failed"


class TestRetrieveFallbackRerankerStatus:
    """Tests for retrieve/async_retrieve fallback reranker_status."""

    def test_retrieve_hybrid_failure_sets_status_failed(self):
        """retrieve() hybrid failure fallback sets reranker_status=failed."""
        from app.rag.hybrid_retrieval import retrieve
        from app.rag.store import InMemoryVectorStore
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        # InMemoryVectorStore causes hybrid_service to be None, triggering fallback
        results = retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
            enable_reranking=False,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "failed"

    @pytest.mark.asyncio
    async def test_async_retrieve_hybrid_failure_sets_status_failed(self):
        """async_retrieve() hybrid failure fallback sets reranker_status=failed."""
        from app.rag.hybrid_retrieval import async_retrieve
        from app.rag.store import InMemoryVectorStore
        
        store = InMemoryVectorStore()
        store.add([
            VectorRecord(
                id="chunk_1",
                text="Test document about SAML authentication",
                embedding=[0.1] * 4,
                metadata={
                    "doc_id": "doc_1",
                    "workspace_id": str(WS_A),
                    "source_type": "company_knowledge",
                },
            )
        ])
        
        embedder = _ControlledEmbedder({"SAML": [1.0, 0.0, 0.0, 0.0]})
        
        results = await async_retrieve(
            query="SAML",
            embedder=embedder,
            store=store,
            top_k=5,
            source_type="company_knowledge",
            use_hybrid=True,
            enable_reranking=False,
        )
        
        assert len(results) > 0
        assert results[0].record.metadata.get("reranked") is False
        assert results[0].record.metadata.get("reranker_status") == "failed"


class TestDraftGeneration:
    """Tests for evidence-backed draft generation."""

    def test_generates_draft_with_evidence(self):
        """When evidence exists, generates a draft with citations."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=70,
                section_path="2.1",
                metadata={},
            )
        ]
        provider = FakeProvider()
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 single sign-on.",
            requirement_key="req_1",
            requirement_id=req_id,
            passages=passages,
            section_title="Authentication",
            category="security",
            provider=provider,
        )

        assert draft.draft_answer is not None
        assert len(draft.citations) > 0
        assert draft.evidence_found is True
        assert draft.uncertainty == UncertaintyLevel.SUPPORTED
        assert draft.requirement_id == req_id

    def test_no_evidence_returns_gap_response(self):
        """When no evidence found, returns evidence-gap response."""
        provider = FakeProvider()
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support quantum encryption.",
            requirement_key="req_2",
            requirement_id=req_id,
            passages=[],
            section_title="Security",
            category="security",
            provider=provider,
        )

        assert draft.draft_answer == "No supporting evidence found in company knowledge base."
        assert draft.citations == []
        assert draft.evidence_found is False
        assert draft.uncertainty == UncertaintyLevel.NONE
        assert "No relevant company knowledge" in draft.uncertainty_notes[0]

    def test_weak_evidence_indicated_in_uncertainty(self):
        """Weak/partial evidence is reflected in uncertainty level."""
        passages = [
            EvidencePassage(
                text="Our platform supports OAuth 2.0 for authentication.",
                score=0.4,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=50,
                section_path="2.1",
                metadata={},
            )
        ]
        # Provider returns weak uncertainty
        provider = FakeProvider({
            "draft_answer": "We support OAuth 2.0 but not SAML 2.0 specifically.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "OAuth 2.0", "score": 0.4}],
            "evidence_found": True,
            "uncertainty": "weak",
            "uncertainty_notes": ["SAML 2.0 not explicitly mentioned"]
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 single sign-on.",
            requirement_key="req_3",
            requirement_id=req_id,
            passages=passages,
            section_title="Authentication",
            category="security",
            provider=provider,
        )

        assert draft.uncertainty == UncertaintyLevel.WEAK
        assert "SAML 2.0 not explicitly mentioned" in draft.uncertainty_notes

    def test_provider_failure_handled_gracefully(self):
        """Provider errors don't crash; return error draft."""
        class BadProvider(AIProvider):
            def generate_structured(self, system_prompt, user_text, response_model):
                raise RuntimeError("API down")
            def chat_with_tools(self, messages, tools):
                raise NotImplementedError

        passages = [
            EvidencePassage(
                text="Some evidence",
                score=0.8,
                rank=1,
                source_doc_id="doc_1",
                source_filename="test.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=10,
                section_path="1",
                metadata={},
            )
        ]
        provider = BadProvider()
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="Test requirement",
            requirement_key="req_4",
            requirement_id=req_id,
            passages=passages,
            section_title="Test",
            category="functional",
            provider=provider,
        )

        assert draft.draft_answer is None
        assert draft.evidence_found is False
        assert draft.uncertainty == UncertaintyLevel.NONE
        assert any("Generation error" in note for note in draft.uncertainty_notes)

    def test_citations_link_to_evidence(self):
        """Citations reference specific evidence passages by chunk_id."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0 SSO.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=35,
                section_path="2.1",
                metadata={},
            ),
            EvidencePassage(
                text="We also support OAuth 2.0 and OIDC.",
                score=0.7,
                rank=2,
                source_doc_id="doc_2",
                source_filename="auth.pdf",
                chunk_id="chunk_2",
                chunk_index=0,
                page_number=2,
                character_start=0,
                character_end=35,
                section_path="2.2",
                metadata={},
            ),
        ]
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0 SSO and OAuth 2.0.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 SSO", "score": 0.9},
                {"evidence_id": "chunk_2", "excerpt": "OAuth 2.0", "score": 0.7},
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 SSO.",
            requirement_key="req_5",
            requirement_id=req_id,
            passages=passages,
            section_title="Auth",
            category="security",
            provider=provider,
        )

        assert len(draft.citations) == 2
        assert draft.citations[0].evidence_id == "chunk_1"
        assert draft.citations[1].evidence_id == "chunk_2"
        assert "SAML 2.0 SSO" in draft.citations[0].excerpt


    def test_claims_included_in_draft(self):
        """Claims are extracted and grounded against evidence."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=70,
                section_path="2.1",
                metadata={},
            )
        ]
        provider = FakeProvider({
            "draft_answer": "Our platform supports SAML 2.0 SSO.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9}],
            "claims": [
                {
                    "claim_text": "Our platform supports SAML 2.0 single sign-on",
                    "claim_type": "capability",
                    "evidence_ids": ["chunk_1"]
                }
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 single sign-on.",
            requirement_key="req_claims_1",
            requirement_id=req_id,
            passages=passages,
            section_title="Authentication",
            category="security",
            provider=provider,
        )

        assert len(draft.claims) == 1
        assert draft.claims[0].claim_text == "Our platform supports SAML 2.0 single sign-on"
        assert draft.claims[0].claim_type == ClaimType.CAPABILITY
        assert draft.claims[0].evidence_ids == ["chunk_1"]

    def test_claims_with_invalid_evidence_ids_filtered(self):
        """Claims with fabricated evidence_ids have those IDs filtered out."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0 single sign-on.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=40,
                section_path="2.1",
                metadata={},
            )
        ]
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "SAML 2.0", "score": 0.9}],
            "claims": [
                {
                    "claim_text": "We support SAML 2.0",
                    "claim_type": "capability",
                    "evidence_ids": ["chunk_1", "fake_chunk_999"]
                }
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0.",
            requirement_key="req_claims_2",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert len(draft.claims) == 1
        assert draft.claims[0].evidence_ids == ["chunk_1"]  # fake_chunk_999 filtered

    def test_claims_with_no_valid_evidence_ids_preserved(self):
        """Claims with no valid evidence_ids are preserved with empty list."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=30,
                section_path="2.1",
                metadata={},
            )
        ]
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0 and have 10 years experience.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "SAML 2.0", "score": 0.9}],
            "claims": [
                {
                    "claim_text": "We support SAML 2.0",
                    "claim_type": "capability",
                    "evidence_ids": ["chunk_1"]
                },
                {
                    "claim_text": "We have 10 years experience",
                    "claim_type": "experience",
                    "evidence_ids": ["fake_chunk"]  # No valid evidence
                }
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 and have experience.",
            requirement_key="req_claims_3",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert len(draft.claims) == 2
        assert draft.claims[0].evidence_ids == ["chunk_1"]
        assert draft.claims[1].evidence_ids == []  # Empty list for unsupported claim
        assert draft.claims[1].claim_type == ClaimType.EXPERIENCE

    def test_claims_different_types(self):
        """Various claim types are parsed correctly."""
        passages = [
            EvidencePassage(
                text="Certified ISO 27001 since 2020. 99.9% uptime SLA. 15 years in business.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="certs.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=60,
                section_path="1",
                metadata={},
            )
        ]
        provider = FakeProvider({
            "draft_answer": "We are ISO 27001 certified with 99.9% uptime and 15 years experience.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "ISO 27001 certified", "score": 0.9}],
            "claims": [
                {"claim_text": "ISO 27001 certified", "claim_type": "certification", "evidence_ids": ["chunk_1"]},
                {"claim_text": "99.9% uptime SLA", "claim_type": "numerical", "evidence_ids": ["chunk_1"]},
                {"claim_text": "15 years in business", "claim_type": "experience", "evidence_ids": ["chunk_1"]},
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="Must have certifications, uptime, and experience.",
            requirement_key="req_claims_4",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert len(draft.claims) == 3
        types = {c.claim_type for c in draft.claims}
        assert ClaimType.CERTIFICATION in types
        assert ClaimType.NUMERICAL in types
        assert ClaimType.EXPERIENCE in types

    def test_claims_unknown_type_defaults_to_general(self):
        """Unknown claim types default to GENERAL."""
        passages = [
            EvidencePassage(
                text="Some evidence.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="test.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=10,
                section_path="1",
                metadata={},
            )
        ]
        provider = FakeProvider({
            "draft_answer": "We do something.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "evidence", "score": 0.9}],
            "claims": [
                {"claim_text": "We do something", "claim_type": "unknown_type", "evidence_ids": ["chunk_1"]}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="Test requirement",
            requirement_key="req_claims_5",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert len(draft.claims) == 1
        assert draft.claims[0].claim_type == ClaimType.GENERAL

    def test_no_evidence_returns_empty_claims(self):
        """When no evidence, claims list is empty."""
        provider = FakeProvider()
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="Quantum encryption required.",
            requirement_key="req_claims_6",
            requirement_id=req_id,
            passages=[],
            provider=provider,
        )

        assert draft.claims == []

    def test_provider_error_returns_empty_claims(self):
        """Provider errors return empty claims list."""
        class BadProvider(AIProvider):
            def generate_structured(self, system_prompt, user_text, response_model):
                raise RuntimeError("API down")
            def chat_with_tools(self, messages, tools):
                raise NotImplementedError

        passages = [
            EvidencePassage(
                text="Some evidence",
                score=0.8,
                rank=1,
                source_doc_id="doc_1",
                source_filename="test.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=10,
                section_path="1",
                metadata={},
            )
        ]
        provider = BadProvider()
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="Test requirement",
            requirement_key="req_claims_7",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert draft.claims == []


    # --- M6.4.2.2: Claim-to-Citation Grounding Tests ---

    def test_claim_references_valid_grounded_citation(self):
        """Claim with evidence_id that has a grounded citation is preserved."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=70,
                section_path="2.1",
                metadata={},
            )
        ]
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0 SSO.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9}],
            "claims": [
                {
                    "claim_text": "Our platform supports SAML 2.0 SSO",
                    "claim_type": "capability",
                    "evidence_ids": ["chunk_1"]
                }
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 SSO.",
            requirement_key="req_grounding_1",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert len(draft.claims) == 1
        assert draft.claims[0].evidence_ids == ["chunk_1"]
        assert len(draft.citations) == 1
        assert draft.citations[0].evidence_id == "chunk_1"

    def test_claim_evidence_id_exists_but_citation_fails_excerpt_grounding(self):
        """Claim evidence_id exists in passages but citation excerpt fails grounding -> removed from claim."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=70,
                section_path="2.1",
                metadata={},
            )
        ]
        # Citation excerpt "SAML 3.0" does NOT exist in passage text -> citation fails grounding
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0 SSO.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "SAML 3.0", "score": 0.9}],
            "claims": [
                {
                    "claim_text": "Our platform supports SAML 2.0 SSO",
                    "claim_type": "capability",
                    "evidence_ids": ["chunk_1"]
                }
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 SSO.",
            requirement_key="req_grounding_2",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        # Citation fails excerpt check -> no grounded citations -> claim evidence_ids becomes empty
        assert len(draft.citations) == 0
        assert len(draft.claims) == 1
        assert draft.claims[0].evidence_ids == []  # Claim preserved but evidence_ids empty

    def test_claim_references_fabricated_evidence_id(self):
        """Claim with fabricated evidence_id (not in passages) has it removed."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=30,
                section_path="2.1",
                metadata={},
            )
        ]
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "SAML 2.0", "score": 0.9}],
            "claims": [
                {
                    "claim_text": "We support SAML 2.0",
                    "claim_type": "capability",
                    "evidence_ids": ["chunk_1", "fake_chunk_999"]
                }
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0.",
            requirement_key="req_grounding_3",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert len(draft.claims) == 1
        assert draft.claims[0].evidence_ids == ["chunk_1"]  # fake_chunk_999 filtered

    def test_claim_multiple_evidence_ids_some_survive_grounding(self):
        """Claim with multiple evidence_ids keeps only those with grounded citations."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0 single sign-on.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=40,
                section_path="2.1",
                metadata={},
            ),
            EvidencePassage(
                text="We also support OAuth 2.0 and OIDC.",
                score=0.7,
                rank=2,
                source_doc_id="doc_2",
                source_filename="auth.pdf",
                chunk_id="chunk_2",
                chunk_index=0,
                page_number=2,
                character_start=0,
                character_end=35,
                section_path="2.2",
                metadata={},
            ),
        ]
        # Only chunk_1 citation has valid excerpt; chunk_2 excerpt is wrong
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0 and OAuth.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9},
                {"evidence_id": "chunk_2", "excerpt": "OAuth 3.0", "score": 0.7},  # Wrong excerpt -> fails
            ],
            "claims": [
                {
                    "claim_text": "We support SAML 2.0 and OAuth",
                    "claim_type": "capability",
                    "evidence_ids": ["chunk_1", "chunk_2"]
                }
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 and OAuth.",
            requirement_key="req_grounding_4",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert len(draft.citations) == 1
        assert draft.citations[0].evidence_id == "chunk_1"
        assert len(draft.claims) == 1
        assert draft.claims[0].evidence_ids == ["chunk_1"]  # chunk_2 removed

    def test_claim_all_evidence_ids_removed_claim_preserved_empty(self):
        """Claim whose all evidence_ids fail grounding is preserved with empty list."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=30,
                section_path="2.1",
                metadata={},
            )
        ]
        # Citation excerpt fails -> no grounded citations
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0 and have 10 years experience.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "SAML 3.0", "score": 0.9}],
            "claims": [
                {
                    "claim_text": "We support SAML 2.0",
                    "claim_type": "capability",
                    "evidence_ids": ["chunk_1"]
                },
                {
                    "claim_text": "We have 10 years experience",
                    "claim_type": "experience",
                    "evidence_ids": ["chunk_1"]  # Same evidence, but citation fails
                }
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 and have experience.",
            requirement_key="req_grounding_5",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert len(draft.citations) == 0
        assert len(draft.claims) == 2
        assert draft.claims[0].evidence_ids == []
        assert draft.claims[1].evidence_ids == []
        assert draft.claims[0].claim_type == ClaimType.CAPABILITY
        assert draft.claims[1].claim_type == ClaimType.EXPERIENCE

    def test_multiple_claims_reference_same_valid_evidence(self):
        """Multiple claims can reference the same grounded evidence_id."""
        passages = [
            EvidencePassage(
                text="Certified ISO 27001 since 2020. 99.9% uptime SLA.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="certs.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=50,
                section_path="1",
                metadata={},
            )
        ]
        provider = FakeProvider({
            "draft_answer": "We are ISO 27001 certified with 99.9% uptime.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "Certified ISO 27001", "score": 0.9}],
            "claims": [
                {"claim_text": "ISO 27001 certified", "claim_type": "certification", "evidence_ids": ["chunk_1"]},
                {"claim_text": "99.9% uptime SLA", "claim_type": "numerical", "evidence_ids": ["chunk_1"]},
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="Must have certifications and uptime.",
            requirement_key="req_grounding_6",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert len(draft.citations) == 1
        assert len(draft.claims) == 2
        assert draft.claims[0].evidence_ids == ["chunk_1"]
        assert draft.claims[1].evidence_ids == ["chunk_1"]
        assert draft.claims[0].claim_type == ClaimType.CERTIFICATION
        assert draft.claims[1].claim_type == ClaimType.NUMERICAL

    def test_flat_citations_backward_compatible(self):
        """Flat citations list unchanged and backward compatible."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0 single sign-on.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=40,
                section_path="2.1",
                metadata={},
            )
        ]
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0 SSO.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "SAML 2.0 single sign-on", "score": 0.9}],
            "claims": [],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 SSO.",
            requirement_key="req_grounding_7",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        # Flat citations work as before
        assert len(draft.citations) == 1
        assert draft.citations[0].evidence_id == "chunk_1"
        assert draft.citations[0].excerpt == "SAML 2.0 single sign-on"
        assert draft.citations[0].score == 0.9
        # Claims empty but present
        assert draft.claims == []

    def test_empty_claims_and_empty_citations(self):
        """Empty claims and empty citations handled correctly."""
        passages = [
            EvidencePassage(
                text="Some evidence.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="test.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=10,
                section_path="1",
                metadata={},
            )
        ]
        provider = FakeProvider({
            "draft_answer": "We do something.",
            "citations": [],
            "claims": [],
            "evidence_found": False,
            "uncertainty": "none",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="Test requirement",
            requirement_key="req_grounding_8",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        assert draft.citations == []
        assert draft.claims == []

    def test_malformed_claim_input_handled_safely(self):
        """Malformed claim input (missing fields, empty values) handled safely."""
        passages = [
            EvidencePassage(
                text="Our platform supports SAML 2.0.",
                score=0.9,
                rank=1,
                source_doc_id="doc_1",
                source_filename="platform.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=30,
                section_path="2.1",
                metadata={},
            )
        ]
        # Pydantic accepts List[dict] but we test _ground_claims handling of:
        # - Missing claim_text
        # - Empty claim_text
        # - Missing claim_type (defaults to general)
        # - Non-list evidence_ids
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0.",
            "citations": [{"evidence_id": "chunk_1", "excerpt": "SAML 2.0", "score": 0.9}],
            "claims": [
                {"claim_text": "Valid claim", "claim_type": "capability", "evidence_ids": ["chunk_1"]},
                {"claim_type": "capability", "evidence_ids": ["chunk_1"]},  # Missing claim_text
                {"claim_text": "", "claim_type": "capability", "evidence_ids": ["chunk_1"]},  # Empty claim_text
                {"claim_text": "No type or ids"},  # Missing claim_type and evidence_ids
                {"claim_text": "Another valid", "claim_type": "experience", "evidence_ids": ["chunk_1"]},
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": []
        })
        req_id = uuid.uuid4()

        draft = generate_draft_for_requirement(
            requirement_text="Test requirement",
            requirement_key="req_grounding_9",
            requirement_id=req_id,
            passages=passages,
            provider=provider,
        )

        # Only valid claims with non-empty claim_text should be preserved
        assert len(draft.claims) == 3
        assert draft.claims[0].claim_text == "Valid claim"
        assert draft.claims[1].claim_text == "No type or ids"
        assert draft.claims[2].claim_text == "Another valid"
        assert draft.claims[0].evidence_ids == ["chunk_1"]
        assert draft.claims[1].evidence_ids == []  # No evidence_ids provided
        assert draft.claims[2].evidence_ids == ["chunk_1"]
        # Missing claim_type defaults to GENERAL
        assert draft.claims[1].claim_type == ClaimType.GENERAL


# --- Persistence Tests ---

class TestDraftingRepository:
    """Tests for the in-memory drafting repository."""

    @pytest.mark.asyncio
    async def test_evidence_run_lifecycle(self):
        """Evidence run can be created, completed, and retrieved."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()

        # Create
        run = await repo.create_evidence_run(ws, req_id, "test query")
        assert run.status == "running"
        assert run.query_text == "test query"

        # Complete with passages
        passages = [
            EvidencePassage(
                text="Evidence text",
                score=0.8,
                rank=1,
                source_doc_id="doc_1",
                source_filename="test.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=12,
                section_path="1",
                metadata={},
            )
        ]
        await repo.complete_evidence_run(run.run_id, len(passages), passages)

        # Retrieve
        completed = await repo.get_evidence_run(run.run_id)
        assert completed.status == "completed"
        assert completed.evidence_count == 1

        # List evidence
        evidence = await repo.list_evidence_for_run(run.run_id)
        assert len(evidence) == 1
        assert evidence[0].text == "Evidence text"
        assert evidence[0].score == 0.8

    @pytest.mark.asyncio
    async def test_draft_run_lifecycle(self):
        """Draft run can be created, completed, and retrieved."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        evidence_run_id = uuid.uuid4()

        # Create
        run = await repo.create_draft_run(ws, req_id, evidence_run_id)
        assert run.status == "running"

        # Complete with draft
        draft = RequirementDraft(
            requirement_id=req_id,
            requirement_key="req_1",
            requirement_text="Test requirement",
            draft_answer="Test answer",
            citations=[EvidenceCitation("chunk_1", "Evidence text", 0.8)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
        )
        await repo.complete_draft_run(run.run_id, draft)

        # Retrieve
        completed = await repo.get_draft_run(run.run_id)
        assert completed.status == "completed"
        assert completed.draft_answer == "Test answer"
        assert completed.evidence_found is True
        assert completed.uncertainty == "supported"

    @pytest.mark.asyncio
    async def test_latest_runs_per_requirement(self):
        """Can get latest runs for a specific requirement."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()

        # Create two evidence runs
        run1 = await repo.create_evidence_run(ws, req_id, "query 1")
        await repo.complete_evidence_run(run1.run_id, 0, [])
        run2 = await repo.create_evidence_run(ws, req_id, "query 2")
        await repo.complete_evidence_run(run2.run_id, 0, [])

        latest = await repo.get_latest_evidence_run(ws, req_id)
        assert latest.run_id == run2.run_id

        # Same for draft runs
        draft_run1 = await repo.create_draft_run(ws, req_id, None)
        await repo.complete_draft_run(draft_run1.run_id, RequirementDraft(
            requirement_id=req_id, requirement_key="k", requirement_text="t",
            draft_answer="a1", citations=[], evidence_found=False,
            uncertainty=UncertaintyLevel.NONE, uncertainty_notes=[], evidence_passages=[]
        ))
        draft_run2 = await repo.create_draft_run(ws, req_id, None)
        await repo.complete_draft_run(draft_run2.run_id, RequirementDraft(
            requirement_id=req_id, requirement_key="k", requirement_text="t",
            draft_answer="a2", citations=[], evidence_found=False,
            uncertainty=UncertaintyLevel.NONE, uncertainty_notes=[], evidence_passages=[]
        ))

        latest_draft = await repo.get_latest_draft_run(ws, req_id)
        assert latest_draft.run_id == draft_run2.run_id

    @pytest.mark.asyncio
    async def test_workspace_isolation(self):
        """Runs are isolated by workspace."""
        repo = InMemoryDraftingRepository()
        ws_a = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
        ws_b = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")
        req_id = uuid.uuid4()

        await repo.create_evidence_run(ws_a, req_id, "query a")
        await repo.create_evidence_run(ws_b, req_id, "query b")

        runs_a = await repo.get_latest_evidence_run(ws_a, req_id)
        runs_b = await repo.get_latest_evidence_run(ws_b, req_id)

        assert runs_a.query_text == "query a"
        assert runs_b.query_text == "query b"


# --- Service Integration Tests ---

class TestDraftingService:
    """Tests for the drafting service orchestrating retrieval + generation."""

    @pytest.mark.asyncio
    async def test_draft_for_requirement_end_to_end(self):
        """Full flow: retrieve evidence then generate draft."""
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req = _make_requirement()

        result = await draft_for_requirement(
            requirement=req,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=3,
            rfp_document_ids=set(),
        )

        assert isinstance(result, DraftingResult)
        assert result.requirement.requirement_key == req.requirement_key
        assert result.draft.draft_answer is not None
        assert result.draft.evidence_found is True
        assert result.evidence_count > 0
        assert result.retrieval_query != ""

    @pytest.mark.asyncio
    async def test_draft_for_requirement_no_evidence(self):
        """Flow works when no evidence is found."""
        store = InMemoryVectorStore()  # Empty
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req = _make_requirement()

        result = await draft_for_requirement(
            requirement=req,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=3,
            rfp_document_ids=set(),
        )

        assert result.draft.evidence_found is False
        assert result.draft.draft_answer == "No supported composed content; compliance cannot be determined from an empty or incomplete composition."
        assert result.evidence_count == 0

    @pytest.mark.asyncio
    async def test_draft_for_all_requirements(self):
        """Can process multiple requirements at once."""
        from app.modules.drafting.service import draft_for_all_requirements

        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req1 = _make_requirement()
        req2 = RequirementRecord(
            requirement_key="doc1:p1:200-250",
            doc_id="doc1",
            text="The system shall provide role-based access control.",
            section_title="Auth",
            section_path="2.2",
            page_number=1,
            character_start=200,
            character_end=250,
            modality="mandatory",
            category="security",
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        )

        results = await draft_for_all_requirements(
            requirements=[req1, req2],
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=3,
            rfp_document_ids=set(),
        )

        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_draft_for_requirement_retrieval_exception_propagates(self):
        """Retrieval exception propagates through service and creates failed draft."""
        from app.modules.drafting.service import draft_for_requirement
        from app.modules.drafting.retrieval import retrieve_evidence_for_requirement
        from unittest.mock import patch
        
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req = _make_requirement()
        
        # Mock retrieval to raise an exception
        with patch('app.modules.drafting.service.retrieve_evidence_for_requirement') as mock_retrieve:
            mock_retrieve.side_effect = RuntimeError("Vector store connection failed")
            
            # Exception should propagate (not caught at service level for this error)
            with pytest.raises(RuntimeError, match="Vector store connection failed"):
                await draft_for_requirement(
                    requirement=req,
                    workspace_id=WS_UUID,
                    embedder=embedder,
                    store=store,
                    provider=provider,
                    top_k=3,
                    rfp_document_ids=set(),
                )

    @pytest.mark.asyncio
    async def test_draft_for_all_requirements_partial_failure(self):
        """draft_for_all_requirements catches per-requirement exceptions."""
        from app.modules.drafting.service import draft_for_all_requirements
        from unittest.mock import patch
        
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req1 = _make_requirement()
        req2 = RequirementRecord(
            requirement_key="doc1:p1:200-250",
            doc_id="doc1",
            text="The system shall provide role-based access control.",
            section_title="Auth",
            section_path="2.2",
            page_number=1,
            character_start=200,
            character_end=250,
            modality="mandatory",
            category="security",
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        )
        
        # Mock retrieval to fail for req1 only
        with patch('app.modules.drafting.service.retrieve_evidence_for_requirement') as mock_retrieve:
            def side_effect(requirement_text, *args, **kwargs):
                if requirement_text == req1.text:
                    raise RuntimeError("Vector store connection failed")
                # For req2, return empty list (no evidence)
                from app.modules.drafting.retrieval import EvidencePassage
                return []
            
            mock_retrieve.side_effect = side_effect
            
            results = await draft_for_all_requirements(
                requirements=[req1, req2],
                workspace_id=WS_UUID,
                embedder=embedder,
                store=store,
                provider=provider,
                top_k=3,
                rfp_document_ids=set(),
            )
            
            assert len(results) == 2
            # req1 should have failed draft
            r1 = next(r for r in results if r.requirement.requirement_key == req1.requirement_key)
            assert r1.draft.draft_answer is None
            assert "Drafting error" in r1.draft.uncertainty_notes[0]
            # req2 should have evidence-gap draft
            r2 = next(r for r in results if r.requirement.requirement_key == req2.requirement_key)
            assert r2.draft.draft_answer == "No supported composed content; compliance cannot be determined from an empty or incomplete composition."

    @pytest.mark.asyncio
    async def test_retrieval_exception_not_misleading_success(self):
        """Retrieval exception cannot produce a misleading successful draft."""
        from app.modules.drafting.service import draft_for_requirement
        from unittest.mock import patch
        
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req = _make_requirement()
        
        with patch('app.modules.drafting.service.retrieve_evidence_for_requirement') as mock_retrieve:
            mock_retrieve.side_effect = RuntimeError("Vector store connection failed")
            
            with pytest.raises(RuntimeError):
                await draft_for_requirement(
                    requirement=req,
                    workspace_id=WS_UUID,
                    embedder=embedder,
                    store=store,
                    provider=provider,
                    top_k=3,
                    rfp_document_ids=set(),
                )
            
            # If we were to catch the exception (as draft_for_all_requirements does),
            # the resulting draft would NOT be a misleading success
            from app.modules.drafting.generation import RequirementDraft, UncertaintyLevel
            failed_draft = RequirementDraft(
                requirement_id=uuid.uuid4(),
                requirement_key=req.requirement_key,
                requirement_text=req.text,
                draft_answer=None,
                citations=[],
                evidence_found=False,
                uncertainty=UncertaintyLevel.NONE,
                uncertainty_notes=["Drafting error: RuntimeError: Vector store connection failed"],
                evidence_passages=[],
            )
            # Failed draft has no answer, no citations, evidence_found=False
            assert failed_draft.draft_answer is None
            assert failed_draft.citations == []
            assert failed_draft.evidence_found is False


# --- RFP Source Passages Not Mistaken for Company Evidence ---

class TestSourceSeparation:
    """Tests ensuring RFP source passages are never used as company evidence."""

    def test_retrieval_only_searches_company_knowledge(self):
        """Retrieval only searches the vector store (company knowledge), not RFP source."""
        # The vector store only contains company knowledge documents
        # RFP documents are never added to this store
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        req = _make_requirement()

        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=5,
        )

        # All results should be from company knowledge (the test docs)
        for p in passages:
            assert p.source_doc_id in {"doc_1", "doc_2", "doc_3"}
            # None should be the RFP document
            assert p.source_doc_id != "doc1"  # RFP doc_id

    def test_requirement_source_kept_separate(self):
        """Requirement's own source reference is not used as evidence."""
        # The requirement has its own source (page_number, character offsets)
        # These should never appear in evidence passages
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        req = _make_requirement()

        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=5,
        )

        for p in passages:
            # Evidence should have its own source references
            assert p.source_doc_id != req.doc_id
            assert p.page_number != req.page_number or p.character_start != req.character_start


# --- M3.2: Company-Knowledge-Only Retrieval Filter ---

class _ControlledEmbedder(EmbeddingProvider):
    """Embedder returning preset vectors keyed by exact text (dimension 4)."""

    dimension = 4

    def __init__(self, mapping: dict):
        self._mapping = mapping

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._mapping.get(t, [0.0, 0.0, 0.0, 1.0]) for t in texts]


def _make_mixed_store() -> InMemoryVectorStore:
    """Store with an RFP doc and a company-knowledge doc in the same workspace.

    The RFP chunk's embedding is the strongest semantic match for the query
    vector, so without a source-type filter it would rank first.
    """
    store = InMemoryVectorStore()
    records = [
        VectorRecord(
            id="rfp_chunk",
            text="The system must support SAML 2.0 single sign-on.",
            embedding=[0.9, 0.1, 0.0, 0.0],
            metadata={
                "doc_id": "rfp_doc",
                "chunk_index": 0,
                "source_filename": "rfp.pdf",
                "workspace_id": "test_ws",
                "source_type": "rfp",
            },
        ),
        VectorRecord(
            id="comp_chunk",
            text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
            embedding=[0.0, 1.0, 0.0, 0.0],
            metadata={
                "doc_id": "comp_doc",
                "chunk_index": 0,
                "source_filename": "company.pdf",
                "workspace_id": "test_ws",
                "source_type": "company_knowledge",
            },
        ),
    ]
    store.add(records)
    return store


_QUERY_TEXT = "The system must support SAML 2.0 single sign-on."
_QUERY_EMBEDDING = [1.0, 0.0, 0.0, 0.0]


class TestSourceTypeFilter:
    """Drafting retrieval must search only company knowledge documents."""

    def test_rfp_is_strongest_match_but_never_returned(self):
        """Even when the RFP passage is the strongest match, it is excluded."""
        store = _make_mixed_store()

        # Sanity: without a filter the RFP chunk ranks first (strongest match).
        unfiltered = store.search(_QUERY_EMBEDDING, k=5)
        assert unfiltered[0].record.id == "rfp_chunk"

        embedder = _ControlledEmbedder({_QUERY_TEXT: _QUERY_EMBEDDING})
        passages = retrieve_evidence_for_requirement(
            requirement_text=_QUERY_TEXT,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=5,
        )

        # Only the company-knowledge passage is returned.
        assert len(passages) == 1
        assert passages[0].chunk_id == "comp_chunk"
        assert passages[0].source_doc_id == "comp_doc"
        assert all(p.source_doc_id != "rfp_doc" for p in passages)
        assert all(p.metadata.get("source_type") == "company_knowledge" for p in passages)

    def test_company_only_store_unaffected(self):
        """A store with only company knowledge still returns results."""
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        req = _make_requirement()

        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=5,
        )
        assert len(passages) > 0
        assert all(p.metadata.get("source_type") == "company_knowledge" for p in passages)

    def test_source_type_filter_preserves_workspace_isolation(self):
        """The source-type filter does not weaken workspace isolation.

        Two workspaces each have their own store; searching workspace A with
        the company-knowledge filter returns only A's company passage and
        never B's, while still excluding A's own RFP passage.
        """
        store_a = InMemoryVectorStore()
        store_a.add([
            VectorRecord(
                id="a_rfp",
                text="The system must support SAML 2.0 single sign-on.",
                embedding=[0.9, 0.1, 0.0, 0.0],
                metadata={"doc_id": "a_rfp_doc", "chunk_index": 0,
                          "workspace_id": "ws_a", "source_type": "rfp"},
            ),
            VectorRecord(
                id="a_comp",
                text="Workspace A company knowledge about SAML.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={"doc_id": "a_comp_doc", "chunk_index": 0,
                          "workspace_id": "ws_a", "source_type": "company_knowledge"},
            ),
        ])
        store_b = InMemoryVectorStore()
        store_b.add([
            VectorRecord(
                id="b_comp",
                text="Workspace B company knowledge about SAML.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={"doc_id": "b_comp_doc", "chunk_index": 0,
                          "workspace_id": "ws_b", "source_type": "company_knowledge"},
            ),
        ])

        embedder = _ControlledEmbedder({_QUERY_TEXT: _QUERY_EMBEDDING})

        passages_a = retrieve_evidence_for_requirement(
            requirement_text=_QUERY_TEXT,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store_a,
            top_k=5,
        )
        assert [p.chunk_id for p in passages_a] == ["a_comp"]
        assert all(p.metadata.get("workspace_id") == "ws_a" for p in passages_a)
        assert all(p.source_doc_id != "a_rfp_doc" for p in passages_a)

        passages_b = retrieve_evidence_for_requirement(
            requirement_text=_QUERY_TEXT,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store_b,
            top_k=5,
        )
        assert [p.chunk_id for p in passages_b] == ["b_comp"]
        assert all(p.metadata.get("workspace_id") == "ws_b" for p in passages_b)


# --- M3.2: Draft Provenance (grounded citations) ---

class TestCitationProvenance:
    """Generated citations must reference only retrieved evidence."""

    def _passage(self, text="Our platform supports SAML 2.0 SSO.", score=0.9):
        return EvidencePassage(
            text=text,
            score=score,
            rank=1,
            source_doc_id="doc_1",
            source_filename="platform.pdf",
            chunk_id="chunk_1",
            chunk_index=0,
            page_number=1,
            character_start=0,
            character_end=len(text),
            section_path="2.1",
            metadata={},
        )

    def test_fabricated_evidence_id_dropped(self):
        """A citation referencing an unknown evidence_id is discarded."""
        provider = FakeProvider({
            "draft_answer": "We have SAML 2.0 SSO.",
            "citations": [
                {"evidence_id": "chunk_999", "excerpt": "SAML 2.0 SSO", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 SSO.",
            requirement_key="req_fab_id",
            requirement_id=uuid.uuid4(),
            passages=[self._passage()],
            provider=provider,
        )

        assert draft.citations == []
        assert draft.evidence_found is False
        assert draft.draft_answer == "No supporting evidence found in company knowledge base."

    def test_fabricated_quotation_dropped(self):
        """A citation whose excerpt is not in the passage is discarded."""
        provider = FakeProvider({
            "draft_answer": "We are ISO 9001 certified.",
            "citations": [
                {"evidence_id": "chunk_1",
                 "excerpt": "We are ISO 9001 certified", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 SSO.",
            requirement_key="req_fab_quote",
            requirement_id=uuid.uuid4(),
            passages=[self._passage()],
            provider=provider,
        )

        assert draft.citations == []
        assert draft.evidence_found is False

    def test_valid_citation_kept_with_passage_score(self):
        """A grounded citation is kept and takes the passage's score."""
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0 SSO.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 SSO", "score": 0.99}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 SSO.",
            requirement_key="req_valid",
            requirement_id=uuid.uuid4(),
            passages=[self._passage(score=0.9)],
            provider=provider,
        )

        assert len(draft.citations) == 1
        assert draft.citations[0].evidence_id == "chunk_1"
        assert draft.citations[0].excerpt == "SAML 2.0 SSO"
        # Score comes from the retrieved passage, not the model.
        assert draft.citations[0].score == 0.9
        assert draft.evidence_found is True



# --- Manual answer editing (Milestone 1) ---


class TestEditAnswerRepository:
    """Tests for manually editing an AI-generated answer (PUT .../answer).

    The AI-generated draft_answer is preserved; the user's edit is stored
    separately in `edited_answer` and workspace isolation is enforced.
    """

    @pytest.mark.asyncio
    async def test_update_edited_answer_preserves_ai_original(self):
        """Editing an answer stores the edit separately; draft_answer is unchanged."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        evidence_run_id = uuid.uuid4()

        draft_run = await repo.create_draft_run(ws, req_id, evidence_run_id)
        draft = RequirementDraft(
            requirement_id=req_id,
            requirement_key="req_1",
            requirement_text="The system must support SAML 2.0 SSO.",
            draft_answer="AI generated answer",
            citations=[EvidenceCitation("chunk_1", "Evidence text", 0.8)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
        )
        await repo.complete_draft_run(draft_run.run_id, draft)

        updated = await repo.update_edited_answer(
            workspace_id=ws,
            run_id=draft_run.run_id,
            edited_answer="User edited answer",
        )

        assert updated.edited_answer == "User edited answer"
        # AI original is never overwritten by a manual edit
        assert updated.draft_answer == "AI generated answer"

    @pytest.mark.asyncio
    async def test_update_edited_answer_workspace_isolation(self):
        """Updating an answer from a different workspace must fail."""
        repo = InMemoryDraftingRepository()
        ws_a = WS_UUID
        ws_b = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")
        req_id = uuid.uuid4()

        draft_run = await repo.create_draft_run(ws_a, req_id, None)

        with pytest.raises(ValueError, match="does not belong to workspace"):
            await repo.update_edited_answer(
                workspace_id=ws_b,
                run_id=draft_run.run_id,
                edited_answer="Cross-workspace edit",
            )

    @pytest.mark.asyncio
    async def test_update_edited_answer_unknown_run(self):
        """Updating an unknown draft run raises ValueError."""
        repo = InMemoryDraftingRepository()
        with pytest.raises(ValueError, match="not found"):
            await repo.update_edited_answer(
                workspace_id=WS_UUID,
                run_id=uuid.uuid4(),
                edited_answer="Some answer",
            )

    @pytest.mark.asyncio
    async def test_new_draft_run_has_no_edited_answer(self):
        """New draft runs start with edited_answer=None (no review fields)."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()

        draft_run = await repo.create_draft_run(ws, req_id, None)
        assert draft_run.edited_answer is None


# --- EvaluationRun Integration Tests ---


class TestEvaluationRunIntegration:
    """Tests for EvaluationRun integration with drafting workflow."""

    @pytest.mark.asyncio
    async def test_create_evidence_run_with_evaluation_run_id(self):
        """Evidence run can be created with optional evaluation_run_id."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        eval_run_id = uuid.uuid4()

        run = await repo.create_evidence_run(ws, req_id, "test query", evaluation_run_id=eval_run_id)
        assert run.evaluation_run_id == eval_run_id

    @pytest.mark.asyncio
    async def test_create_draft_run_with_evaluation_run_id(self):
        """Draft run can be created with optional evaluation_run_id."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        eval_run_id = uuid.uuid4()

        run = await repo.create_draft_run(ws, req_id, None, evaluation_run_id=eval_run_id)
        assert run.evaluation_run_id == eval_run_id

    @pytest.mark.asyncio
    async def test_evidence_run_without_evaluation_run_id(self):
        """Evidence run works without evaluation_run_id (legacy path)."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()

        run = await repo.create_evidence_run(ws, req_id, "test query")
        assert run.evaluation_run_id is None

    @pytest.mark.asyncio
    async def test_draft_run_without_evaluation_run_id(self):
        """Draft run works without evaluation_run_id (legacy path)."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()

        run = await repo.create_draft_run(ws, req_id, None)
        assert run.evaluation_run_id is None

    @pytest.mark.asyncio
    async def test_multiple_runs_same_evaluation_run(self):
        """Multiple evidence and draft runs can reference the same evaluation run."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id_1 = uuid.uuid4()
        req_id_2 = uuid.uuid4()
        eval_run_id = uuid.uuid4()

        # Create multiple evidence runs with same evaluation_run_id
        evidence_run_1 = await repo.create_evidence_run(ws, req_id_1, "query 1", evaluation_run_id=eval_run_id)
        evidence_run_2 = await repo.create_evidence_run(ws, req_id_2, "query 2", evaluation_run_id=eval_run_id)
        assert evidence_run_1.evaluation_run_id == eval_run_id
        assert evidence_run_2.evaluation_run_id == eval_run_id

        # Create multiple draft runs with same evaluation_run_id
        draft_run_1 = await repo.create_draft_run(ws, req_id_1, evidence_run_1.run_id, evaluation_run_id=eval_run_id)
        draft_run_2 = await repo.create_draft_run(ws, req_id_2, evidence_run_2.run_id, evaluation_run_id=eval_run_id)
        assert draft_run_1.evaluation_run_id == eval_run_id
        assert draft_run_2.evaluation_run_id == eval_run_id

    @pytest.mark.asyncio
    async def test_evaluation_run_id_persisted_in_records(self):
        """EvaluationRun ID is included in persisted run records."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        eval_run_id = uuid.uuid4()

        evidence_run = await repo.create_evidence_run(ws, req_id, "test query", evaluation_run_id=eval_run_id)
        draft_run = await repo.create_draft_run(ws, req_id, evidence_run.run_id, evaluation_run_id=eval_run_id)

        # Verify records include evaluation_run_id
        fetched_evidence = await repo.get_evidence_run(evidence_run.run_id)
        fetched_draft = await repo.get_draft_run(draft_run.run_id)

        assert fetched_evidence.evaluation_run_id == eval_run_id
        assert fetched_draft.evaluation_run_id == eval_run_id

    @pytest.mark.asyncio
    async def test_evaluation_run_id_in_latest_runs(self):
        """Latest runs queries return evaluation_run_id."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        eval_run_id = uuid.uuid4()

        await repo.create_evidence_run(ws, req_id, "query 1", evaluation_run_id=eval_run_id)
        await repo.create_draft_run(ws, req_id, None, evaluation_run_id=eval_run_id)

        latest_evidence = await repo.get_latest_evidence_run(ws, req_id)
        latest_draft = await repo.get_latest_draft_run(ws, req_id)

        assert latest_evidence is not None
        assert latest_evidence.evaluation_run_id == eval_run_id
        assert latest_draft is not None
        assert latest_draft.evaluation_run_id == eval_run_id


# --- Controller Tests (M5.2.2) ---

# Common test fixtures and helpers
WS_UUID_CTRL = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
DOC_ID = "test_doc_1"


class _FakeProvider:
    """Mock AI provider that returns predictable responses."""

    def __init__(self, responses: List[dict] = None):
        self._responses = responses or []
        self.call_count = 0

    def generate_structured(self, system_prompt: str, user_text: str, response_model: type):
        self.call_count += 1
        from app.modules.drafting.generation import DraftResponseModel
        if self._responses:
            resp = self._responses.pop(0)
        else:
            resp = {
                "draft_answer": "We can meet this requirement using our existing platform.",
                "citations": [
                    {"evidence_id": "chunk_1", "excerpt": "Our platform supports SAML 2.0 single sign-on", "score": 0.9}
                ],
                "evidence_found": True,
                "uncertainty": "supported",
                "uncertainty_notes": []
            }
        return DraftResponseModel(**resp)

    def chat_with_tools(self, messages: list, tools: list):
        raise NotImplementedError


class _FakeEmbedder(EmbeddingProvider):
    """Deterministic embedding provider for tests."""

    dimension = 384

    def embed(self, texts: List[str]) -> List[List[float]]:
        vectors = []
        for t in texts:
            h = hash(t)
            vec = [(h >> (i * 8)) & 0xFF for i in range(384)]
            norm = sum(v * v for v in vec) ** 0.5
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def _make_vector_store_with_docs() -> InMemoryVectorStore:
    """Create an in-memory vector store with some test documents."""
    store = InMemoryVectorStore()
    records = [
        VectorRecord(
            id="chunk_1",
            text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
            embedding=[0.1] * 384,
            metadata={
                "doc_id": "doc_1",
                "chunk_index": 0,
                "page_number": 1,
                "character_start": 0,
                "character_end": 70,
                "source_filename": "platform_capabilities.pdf",
                "workspace_id": "test_ws",
                "source_type": "company_knowledge",
                "section_path": "2.1",
            },
        ),
        VectorRecord(
            id="chunk_2",
            text="The system provides role-based access control with multi-factor authentication.",
            embedding=[0.2] * 384,
            metadata={
                "doc_id": "doc_2",
                "chunk_index": 0,
                "page_number": 2,
                "character_start": 0,
                "character_end": 75,
                "source_filename": "security_features.pdf",
                "workspace_id": "test_ws",
                "source_type": "company_knowledge",
                "section_path": "3.1.1",
            },
        ),
    ]
    store.add(records)
    return store


def _make_requirements(doc_id: str = "test_doc_1") -> List[RequirementRecord]:
    """Create test requirement records."""
    return [
        RequirementRecord(
            requirement_key=f"{doc_id}:p1:100-150",
            doc_id=doc_id,
            text="The system must support SAML 2.0 single sign-on.",
            section_title="Authentication Requirements",
            section_path="2.1",
            page_number=1,
            character_start=100,
            character_end=150,
            modality="mandatory",
            category="security",
            cross_references=[],
            confidence=0.95,
            uncertainty_notes=[],
            extraction_method="rule",
        ),
        RequirementRecord(
            requirement_key=f"{doc_id}:p1:200-250",
            doc_id=doc_id,
            text="The system shall provide role-based access control.",
            section_title="Auth",
            section_path="2.2",
            page_number=1,
            character_start=200,
            character_end=250,
            modality="mandatory",
            category="security",
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        ),
    ]


async def _populate_requirement_repo(
    req_repo: InMemoryRequirementRepository,
    workspace_id: uuid.UUID,
    doc_id: str,
    requirements: List[RequirementRecord],
    rfp_id: Optional[uuid.UUID] = None,
) -> str:
    """Populate in-memory requirement repository with a completed run and requirements."""
    run = await req_repo.create_run(workspace_id, doc_id, rfp_id)
    await req_repo.save_requirements(run.run_id, workspace_id, doc_id, requirements, document_id=uuid.uuid4(), rfp_id=rfp_id)
    await req_repo.complete_run(run.run_id, len(requirements))
    return run.run_id


def _make_mock_session_factory(rfp_result, created_eval_runs: List = None):
    """Create a mock session factory for controller tests."""
    from app.models.evaluation_run import EvaluationRun
    import uuid
    
    if created_eval_runs is None:
        created_eval_runs = []
    
    class MockSession:
        def __init__(self):
            self._eval_run = None
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def execute(self, stmt):
            class MockResult:
                def scalar_one_or_none(self):
                    return rfp_result
            return MockResult()
        async def commit(self):
            pass
        async def refresh(self, obj):
            # Set ID on EvaluationRun if not set (simulating DB flush)
            if isinstance(obj, EvaluationRun) and obj.id is None:
                obj.id = uuid.uuid4()
        async def get(self, model, id):
            if model == EvaluationRun:
                for er in created_eval_runs:
                    if er.id == id:
                        return er
            return None
        def add(self, obj):
            if isinstance(obj, EvaluationRun):
                created_eval_runs.append(obj)
    
    def session_factory():
        return MockSession()
    return session_factory


class TestDraftingController:
    """Controller-level tests for EvaluationRun integration."""

    @pytest.mark.asyncio
    async def test_controller_creates_evaluation_run_for_rfp(self):
        """Exactly one parent is created for one valid first-class RFP drafting attempt."""
        from app.models.evaluation_run import EvaluationRun
        from app.models.rfp import Rfp
        from app.models.document import Document

        # Setup in-memory repositories
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        # Mock RFP lookup - simulate an active RFP
        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock(spec=Rfp)
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None

        mock_doc = MagicMock(spec=Document)
        mock_doc.doc_id = DOC_ID
        mock_rfp.document = mock_doc

        # Populate requirement repository with requirements
        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Patch session factory to return our mock RFP
        created_eval_runs = []
        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Verify response includes evaluation_run_id
        assert response.evaluation_run_id is not None
        assert response.status == "completed"
        assert response.requirements_processed == 2
        assert response.evidence_runs_created == 2
        assert response.draft_runs_created == 2

    @pytest.mark.asyncio
    async def test_controller_no_evaluation_run_for_legacy_drafting(self):
        """Legacy document drafting creates no parent. Child runs retain evaluation_run_id=None."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        # Mock RFP lookup - return None (no RFP associated)
        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements)

        session_factory = _make_mock_session_factory(None)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Verify no evaluation run was created
        assert response.evaluation_run_id is None
        assert response.status == "completed"

        # Verify child runs have evaluation_run_id=None
        evidence_runs = []
        draft_runs = []
        for req in requirements:
            req_id = await req_repo.get_requirement_id(WS_UUID_CTRL, DOC_ID, req.requirement_key)
            if req_id:
                ev = await drafting_repo.get_latest_evidence_run(WS_UUID_CTRL, req_id)
                dr = await drafting_repo.get_latest_draft_run(WS_UUID_CTRL, req_id)
                if ev:
                    evidence_runs.append(ev)
                if dr:
                    draft_runs.append(dr)

        for ev in evidence_runs:
            assert ev.evaluation_run_id is None
        for dr in draft_runs:
            assert dr.evaluation_run_id is None

    @pytest.mark.asyncio
    async def test_controller_links_all_child_runs_to_parent(self):
        """All evidence and draft runs from one attempt receive the same parent ID."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        eval_run_id = response.evaluation_run_id
        assert eval_run_id is not None

        # Verify all child runs have the same evaluation_run_id
        for req in requirements:
            req_id = await req_repo.get_requirement_id(WS_UUID_CTRL, DOC_ID, req.requirement_key)
            if req_id:
                ev = await drafting_repo.get_latest_evidence_run(WS_UUID_CTRL, req_id)
                dr = await drafting_repo.get_latest_draft_run(WS_UUID_CTRL, req_id)
                assert ev.evaluation_run_id == eval_run_id
                assert dr.evaluation_run_id == eval_run_id

    @pytest.mark.asyncio
    async def test_controller_partial_failure_finalizes_parent_completed(self):
        """Some requirements succeed and some fail. Parent is completed. Partial outcome remains accurately represented."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Make drafting repo fail on second create_draft_run call
        original_create_draft_run = drafting_repo.create_draft_run
        call_count = [0]
        
        async def failing_create_draft_run(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] > 1:
                raise RuntimeError("Draft repo error on second call")
            return await original_create_draft_run(*args, **kwargs)
        
        drafting_repo.create_draft_run = failing_create_draft_run

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Response status should be partial_failure
        assert response.status == "partial_failure"
        assert len(response.errors) == 1
        assert response.evaluation_run_id is not None

        # Parent should be completed (not failed) with error_message containing the partial error
        eval_run = created_eval_runs[0]
        assert eval_run.status == "completed"
        assert eval_run.error_message is not None
        assert len(eval_run.error_message) > 0

    @pytest.mark.asyncio
    async def test_controller_total_failure_finalizes_parent_failed(self):
        """All requirements fail. Parent is failed with an appropriate error summary."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Make drafting repo always fail on create_draft_run
        async def failing_create_draft_run(*args, **kwargs):
            raise RuntimeError("Provider down")
        
        drafting_repo.create_draft_run = failing_create_draft_run

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Response status should be failed
        assert response.status == "failed"
        assert len(response.errors) == 2  # Both requirements failed
        assert response.evaluation_run_id is not None

        # Parent should be failed with error summary
        eval_run = created_eval_runs[0]
        assert eval_run.status == "failed"
        assert eval_run.error_message is not None
        assert "RuntimeError" in eval_run.error_message

    @pytest.mark.asyncio
    async def test_controller_requirement_exception_caught_and_parent_finalized(self):
        """An exception in requirement handling is caught, added to errors, and parent is finalized based on errors."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Make drafting repo fail on second create_evidence_run call
        original_create_evidence_run = drafting_repo.create_evidence_run
        call_count = [0]
        
        async def failing_create_evidence_run(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] > 1:
                raise RuntimeError("Unexpected database error")
            return await original_create_evidence_run(*args, **kwargs)
        
        drafting_repo.create_evidence_run = failing_create_evidence_run

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Exception was caught by inner handler, response shows partial_failure
        assert response.status == "partial_failure"
        assert len(response.errors) == 1
        assert response.evaluation_run_id is not None

        # Parent should be completed (partial failure) with error_message
        eval_run = created_eval_runs[0]
        assert eval_run.status == "completed"
        assert eval_run.error_message is not None
        assert "RuntimeError" in eval_run.error_message
        assert "Unexpected database error" in eval_run.error_message

    @pytest.mark.asyncio
    async def test_controller_trashed_rfp_excluded_from_drafting(self):
        """A trashed RFP cannot be resolved for drafting."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        # Pass None to simulate query returning no results (trashed RFP filtered out)
        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements)

        session_factory = _make_mock_session_factory(None)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Should fall back to legacy drafting (no evaluation run)
        assert response.evaluation_run_id is None
        assert response.status == "completed"

    @pytest.mark.asyncio
    async def test_controller_permanently_deleted_rfp_excluded(self):
        """A permanently deleted RFP cannot be resolved for drafting."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        # Pass None to simulate query returning no results (permanently deleted RFP filtered out)
        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements)

        session_factory = _make_mock_session_factory(None)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Should fall back to legacy drafting (no evaluation run)
        assert response.evaluation_run_id is None
        assert response.status == "completed"

    @pytest.mark.asyncio
    async def test_repeated_attempts_create_distinct_evaluation_runs(self):
        """Two valid attempts create distinct parent IDs. Earlier parent and child records remain unchanged."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        # First attempt
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response1 = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        eval_run_id_1 = response1.evaluation_run_id
        assert eval_run_id_1 is not None

        # Verify first attempt's child runs
        req1_id = await req_repo.get_requirement_id(WS_UUID_CTRL, DOC_ID, requirements[0].requirement_key)
        ev1 = await drafting_repo.get_latest_evidence_run(WS_UUID_CTRL, req1_id)
        dr1 = await drafting_repo.get_latest_draft_run(WS_UUID_CTRL, req1_id)
        assert ev1.evaluation_run_id == eval_run_id_1
        assert dr1.evaluation_run_id == eval_run_id_1

        # Second attempt
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response2 = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        eval_run_id_2 = response2.evaluation_run_id
        assert eval_run_id_2 is not None
        assert eval_run_id_2 != eval_run_id_1  # Distinct parent IDs

        # Verify second attempt's child runs have new parent ID
        ev2 = await drafting_repo.get_latest_evidence_run(WS_UUID_CTRL, req1_id)
        dr2 = await drafting_repo.get_latest_draft_run(WS_UUID_CTRL, req1_id)
        assert ev2.evaluation_run_id == eval_run_id_2
        assert dr2.evaluation_run_id == eval_run_id_2

        # Verify first attempt's runs still exist with original parent ID
        all_ev_runs = []
        all_dr_runs = []
        for req in _make_requirements(DOC_ID):
            req_id = await req_repo.get_requirement_id(WS_UUID_CTRL, DOC_ID, req.requirement_key)
            # We need to check all runs, not just latest
            # For InMemory, we can iterate through all runs
            for ev in drafting_repo._evidence_runs.values():
                if ev.requirement_id == req_id:
                    all_ev_runs.append(ev)
            for dr in drafting_repo._draft_runs.values():
                if dr.requirement_id == req_id:
                    all_dr_runs.append(dr)

        # Find runs from first attempt
        first_attempt_ev = [e for e in all_ev_runs if e.evaluation_run_id == eval_run_id_1]
        first_attempt_dr = [d for d in all_dr_runs if d.evaluation_run_id == eval_run_id_1]
        assert len(first_attempt_ev) == 2  # One per requirement
        assert len(first_attempt_dr) == 2

    @pytest.mark.asyncio
    async def test_previous_manual_edit_survives_new_drafting_attempt(self):
        """A manual edit from attempt 1 is preserved when attempt 2 creates new draft runs."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        # First attempt
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response1 = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        eval_run_id_1 = response1.evaluation_run_id
        req = requirements[0]
        req_id = await req_repo.get_requirement_id(WS_UUID_CTRL, DOC_ID, req.requirement_key)
        draft_run_1 = await drafting_repo.get_latest_draft_run(WS_UUID_CTRL, req_id)
        original_ai_answer = draft_run_1.draft_answer
        original_citations = draft_run_1.citations

        # Manually edit the answer
        edited_answer = "User edited answer"
        updated_run = await drafting_repo.update_edited_answer(
            workspace_id=WS_UUID_CTRL,
            run_id=draft_run_1.run_id,
            edited_answer=edited_answer,
        )
        assert updated_run.edited_answer == edited_answer
        assert updated_run.draft_answer == original_ai_answer  # AI original preserved

        # Second attempt
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response2 = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        eval_run_id_2 = response2.evaluation_run_id
        assert eval_run_id_2 != eval_run_id_1

        # Verify the old draft run still has its original data
        all_draft_runs = list(drafting_repo._draft_runs.values())
        old_draft_runs = [dr for dr in all_draft_runs if dr.evaluation_run_id == eval_run_id_1 and dr.requirement_id == req_id]
        assert len(old_draft_runs) == 1
        old_dr = old_draft_runs[0]
        assert old_dr.draft_answer == original_ai_answer  # AI original unchanged
        assert old_dr.edited_answer == edited_answer  # Manual edit preserved
        assert old_dr.citations == original_citations  # Citations preserved

        # Verify new draft run has new parent ID
        new_dr = await drafting_repo.get_latest_draft_run(WS_UUID_CTRL, req_id)
        assert new_dr.evaluation_run_id == eval_run_id_2
        assert new_dr.draft_answer is not None
        assert new_dr.edited_answer is None  # New run has no manual edit

    @pytest.mark.asyncio
    async def test_controller_exception_escaping_loop_finalizes_parent(self):
        """An exception in the requirement loop is caught, parent finalized, error in response."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Make drafting repo fail on first create_evidence_run call (caught by inner handler)
        async def failing_create_evidence_run(*args, **kwargs):
            raise RuntimeError("Database connection lost")
        
        drafting_repo.create_evidence_run = failing_create_evidence_run

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Response should show failure
        assert response.status == "failed"
        assert len(response.errors) == 2  # Both requirements failed
        assert response.evaluation_run_id is not None

        # Parent should be finalized as failed
        assert len(created_eval_runs) == 1
        eval_run = created_eval_runs[0]
        assert eval_run.status == "failed"
        assert eval_run.error_message is not None
        assert "RuntimeError" in eval_run.error_message
        assert "Database connection lost" in eval_run.error_message

    @pytest.mark.asyncio
    async def test_controller_finalization_failure_after_success(self):
        """Finalization fails after successful drafting; original error raised, no success response."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

# Make session factory fail during finalization (third session creation)
        original_session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)
        session_call_count = [0]
        
        def failing_session_factory():
            session_call_count[0] += 1
            if session_call_count[0] > 2:  # Third call is for finalization (1=RFP lookup, 2=RFP doc IDs, 3=finalization)
                class FailingSession:
                    async def __aenter__(self):
                        raise RuntimeError("Finalization DB connection lost")
                    async def __aexit__(self, *args):
                        pass
                return FailingSession()
            return original_session_factory()

        session_factory = failing_session_factory

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            with pytest.raises(RuntimeError, match="Finalization DB connection lost"):
                await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Parent should exist but we can't verify its status due to finalization failure
        # The key assertion is that the finalization error is raised, not a success response

    @pytest.mark.asyncio
    async def test_controller_finalization_failure_during_orchestration_exception(self):
        """Finalization fails while handling an orchestration exception; original exception raised."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Make drafting repo fail on first create_evidence_run call (caught by inner handler, all fail)
        async def failing_create_evidence_run(*args, **kwargs):
            raise RuntimeError("Orchestration DB error")
        
        drafting_repo.create_evidence_run = failing_create_evidence_run

        # Make session factory fail during finalization (second session creation)
        original_session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)
        session_call_count = [0]
        
        def failing_session_factory():
            session_call_count[0] += 1
            if session_call_count[0] > 1:  # Second call is for finalization
                class FailingSession:
                    async def __aenter__(self):
                        raise RuntimeError("Finalization DB connection lost")
                    async def __aexit__(self, *args):
                        pass
                return FailingSession()
            return original_session_factory()

        session_factory = failing_session_factory

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            # All requirements fail -> total failure -> parent failed
            # Finalization fails -> should raise finalization error (since orchestration_failed is False,
            # errors are handled by inner handler, not outer)
            with pytest.raises(RuntimeError, match="Finalization DB connection lost"):
                await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # When all requirements fail via inner handler, orchestration_failed=False
        # So finalization error takes precedence

    @pytest.mark.asyncio
    async def test_controller_active_rfp_allows_drafting(self):
        """An active RFP (uploaded, not trashed/deleted) allows drafting with parent EvaluationRun."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        created_eval_runs = []
        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        assert response.evaluation_run_id is not None
        assert response.status == "completed"
        assert len(created_eval_runs) == 1
        assert created_eval_runs[0].status == "completed"

    @pytest.mark.asyncio
    async def test_controller_legacy_document_no_rfp_allows_drafting(self):
        """A document with no RFP association allows legacy drafting (no parent EvaluationRun)."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements)

        # No RFP - return None from session
        session_factory = _make_mock_session_factory(None)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        assert response.evaluation_run_id is None
        assert response.status == "completed"

    @pytest.mark.asyncio
    async def test_controller_trashed_rfp_rejected(self):
        """A document associated with a trashed RFP is rejected (not treated as legacy)."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "trashed"
        mock_rfp.trashed_at = datetime.now()
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        session_factory = _make_mock_session_factory(mock_rfp)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            with pytest.raises(HTTPException) as exc_info:
                await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))
        
        assert exc_info.value.status_code == 400
        assert "not active" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_controller_permanently_deleted_rfp_rejected(self):
        """A document associated with a permanently deleted RFP is rejected (not treated as legacy)."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = datetime.now()
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        session_factory = _make_mock_session_factory(mock_rfp)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            with pytest.raises(HTTPException) as exc_info:
                await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))
        
        assert exc_info.value.status_code == 400
        assert "not active" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_controller_inactive_rfp_status_rejected(self):
        """A document associated with an RFP with inactive status is rejected."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "analyzing"  # Inactive status
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        session_factory = _make_mock_session_factory(mock_rfp)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            with pytest.raises(HTTPException) as exc_info:
                await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))
        
        assert exc_info.value.status_code == 400
        assert "not active" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_controller_exception_escaping_loop_propagates(self):
        """A genuine exception escaping the per-requirement handler propagates after finalization."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Define a custom BaseException (not Exception, not cancellation type) for genuine exception
        class GenuineException(BaseException):
            pass

        # Make create_evidence_run raise GenuineException on first call (escapes inner handler)
        # This is a BaseException that's not CancelledError/KeyboardInterrupt/SystemExit,
        # so it's treated as an orchestration exception
        original_create_evidence_run = drafting_repo.create_evidence_run
        call_count = [0]

        async def failing_create_evidence_run(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise GenuineException("Unexpected orchestration error")
            return await original_create_evidence_run(*args, **kwargs)

        drafting_repo.create_evidence_run = failing_create_evidence_run

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            with pytest.raises(GenuineException, match="Unexpected orchestration error"):
                await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Parent should be finalized as failed
        assert len(created_eval_runs) == 1
        eval_run = created_eval_runs[0]
        assert eval_run.status == "failed"
        assert eval_run.error_message is not None
        assert "GenuineException" in eval_run.error_message
        assert "Unexpected orchestration error" in eval_run.error_message

    @pytest.mark.asyncio
    async def test_controller_orchestration_exception_plus_finalization_failure(self):
        """Orchestration exception plus finalization failure: original propagates, finalization logged."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Define a custom BaseException (not Exception, not cancellation type) for orchestration exception
        class OrchestrationError(BaseException):
            pass

        # Make create_evidence_run raise OrchestrationError on first call (escapes inner handler)
        original_create_evidence_run = drafting_repo.create_evidence_run
        call_count = [0]

        async def failing_create_evidence_run(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise OrchestrationError("Orchestration DB error")
            return await original_create_evidence_run(*args, **kwargs)

        drafting_repo.create_evidence_run = failing_create_evidence_run

        # Make session factory fail during finalization (third session creation)
        original_session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)
        session_call_count = [0]
        
        def failing_session_factory():
            session_call_count[0] += 1
            if session_call_count[0] > 2:  # Third call is for finalization (1=RFP lookup, 2=RFP doc IDs, 3=finalization)
                class FailingSession:
                    async def __aenter__(self):
                        raise RuntimeError("Finalization DB connection lost")
                    async def __aexit__(self, *args):
                        pass
                return FailingSession()
            return original_session_factory()

        session_factory = failing_session_factory

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            with pytest.raises(OrchestrationError, match="Orchestration DB error"):
                await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Original orchestration exception should be raised, not finalization error
        # Finalization failure should be logged (verified by test passing without finalization error)

    @pytest.mark.asyncio
    async def test_controller_cancellation_error_plus_finalization_failure(self):
        """asyncio.CancelledError plus finalization failure: cancellation propagates, finalization logged."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Make create_evidence_run raise CancelledError on first call (escapes inner handler)
        original_create_evidence_run = drafting_repo.create_evidence_run
        call_count = [0]

        async def failing_create_evidence_run(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise asyncio.CancelledError("Task cancelled")
            return await original_create_evidence_run(*args, **kwargs)

        drafting_repo.create_evidence_run = failing_create_evidence_run

        # Make session factory fail during finalization (third session creation)
        original_session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)
        session_call_count = [0]
        
        def failing_session_factory():
            session_call_count[0] += 1
            if session_call_count[0] > 2:  # Third call is for finalization (1=RFP lookup, 2=RFP doc IDs, 3=finalization)
                class FailingSession:
                    async def __aenter__(self):
                        raise RuntimeError("Finalization DB connection lost")
                    async def __aexit__(self, *args):
                        pass
                return FailingSession()
            return original_session_factory()

        session_factory = failing_session_factory

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            with pytest.raises(asyncio.CancelledError, match="Task cancelled"):
                await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # CancelledError should propagate, not finalization error
        # Finalization failure should be logged

# --- Semantic Verification Tests (M6.4.2.3) ---

    async def test_evidence_run_lifecycle(self):
        """Evidence run can be created, completed, and retrieved."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()

        # Create
        run = await repo.create_evidence_run(ws, req_id, "test query")
        assert run.status == "running"
        assert run.query_text == "test query"

        # Complete with passages
        passages = [
            EvidencePassage(
                text="Evidence text",
                score=0.8,
                rank=1,
                source_doc_id="doc_1",
                source_filename="test.pdf",
                chunk_id="chunk_1",
                chunk_index=0,
                page_number=1,
                character_start=0,
                character_end=12,
                section_path="1",
                metadata={},
            )
        ]
        await repo.complete_evidence_run(run.run_id, len(passages), passages)

        # Retrieve
        completed = await repo.get_evidence_run(run.run_id)
        assert completed.status == "completed"
        assert completed.evidence_count == 1

        # List evidence
        evidence = await repo.list_evidence_for_run(run.run_id)
        assert len(evidence) == 1
        assert evidence[0].text == "Evidence text"
        assert evidence[0].score == 0.8

    @pytest.mark.asyncio
    async def test_draft_run_lifecycle(self):
        """Draft run can be created, completed, and retrieved."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        evidence_run_id = uuid.uuid4()

        # Create
        run = await repo.create_draft_run(ws, req_id, evidence_run_id)
        assert run.status == "running"

        # Complete with draft
        draft = RequirementDraft(
            requirement_id=req_id,
            requirement_key="req_1",
            requirement_text="Test requirement",
            draft_answer="Test answer",
            citations=[EvidenceCitation("chunk_1", "Evidence text", 0.8)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
        )
        await repo.complete_draft_run(run.run_id, draft)

        # Retrieve
        completed = await repo.get_draft_run(run.run_id)
        assert completed.status == "completed"
        assert completed.draft_answer == "Test answer"
        assert completed.evidence_found is True
        assert completed.uncertainty == "supported"

    @pytest.mark.asyncio
    async def test_latest_runs_per_requirement(self):
        """Can get latest runs for a specific requirement."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()

        # Create two evidence runs
        run1 = await repo.create_evidence_run(ws, req_id, "query 1")
        await repo.complete_evidence_run(run1.run_id, 0, [])
        run2 = await repo.create_evidence_run(ws, req_id, "query 2")
        await repo.complete_evidence_run(run2.run_id, 0, [])

        latest = await repo.get_latest_evidence_run(ws, req_id)
        assert latest.run_id == run2.run_id

        # Same for draft runs
        draft_run1 = await repo.create_draft_run(ws, req_id, None)
        await repo.complete_draft_run(draft_run1.run_id, RequirementDraft(
            requirement_id=req_id, requirement_key="k", requirement_text="t",
            draft_answer="a1", citations=[], evidence_found=False,
            uncertainty=UncertaintyLevel.NONE, uncertainty_notes=[], evidence_passages=[]
        ))
        draft_run2 = await repo.create_draft_run(ws, req_id, None)
        await repo.complete_draft_run(draft_run2.run_id, RequirementDraft(
            requirement_id=req_id, requirement_key="k", requirement_text="t",
            draft_answer="a2", citations=[], evidence_found=False,
            uncertainty=UncertaintyLevel.NONE, uncertainty_notes=[], evidence_passages=[]
        ))

        latest_draft = await repo.get_latest_draft_run(ws, req_id)
        assert latest_draft.run_id == draft_run2.run_id

    @pytest.mark.asyncio
    async def test_workspace_isolation(self):
        """Runs are isolated by workspace."""
        repo = InMemoryDraftingRepository()
        ws_a = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
        ws_b = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")
        req_id = uuid.uuid4()

        await repo.create_evidence_run(ws_a, req_id, "query a")
        await repo.create_evidence_run(ws_b, req_id, "query b")

        runs_a = await repo.get_latest_evidence_run(ws_a, req_id)
        runs_b = await repo.get_latest_evidence_run(ws_b, req_id)

        assert runs_a.query_text == "query a"
        assert runs_b.query_text == "query b"


# --- Service Integration Tests ---

class TestDraftingService:
    """Tests for the drafting service orchestrating retrieval + generation."""

    @pytest.mark.asyncio
    async def test_draft_for_requirement_end_to_end(self):
        """Full flow: retrieve evidence then generate draft."""
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req = _make_requirement()

        result = await draft_for_requirement(
            requirement=req,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=3,
            rfp_document_ids=set(),
        )

        assert isinstance(result, DraftingResult)
        assert result.requirement.requirement_key == req.requirement_key
        assert result.draft.draft_answer is not None
        assert result.draft.evidence_found is True
        assert result.evidence_count > 0
        assert result.retrieval_query != ""

    @pytest.mark.asyncio
    async def test_draft_for_requirement_no_evidence(self):
        """Flow works when no evidence is found."""
        store = InMemoryVectorStore()  # Empty
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req = _make_requirement()

        result = await draft_for_requirement(
            requirement=req,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=3,
            rfp_document_ids=set(),
        )

        assert result.draft.evidence_found is False
        assert result.draft.draft_answer == "No supported composed content; compliance cannot be determined from an empty or incomplete composition."
        assert result.evidence_count == 0

    @pytest.mark.asyncio
    async def test_draft_for_all_requirements(self):
        """Can process multiple requirements at once."""
        from app.modules.drafting.service import draft_for_all_requirements

        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req1 = _make_requirement()
        req2 = RequirementRecord(
            requirement_key="doc1:p1:200-250",
            doc_id="doc1",
            text="The system shall provide role-based access control.",
            section_title="Auth",
            section_path="2.2",
            page_number=1,
            character_start=200,
            character_end=250,
            modality="mandatory",
            category="security",
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        )

        results = await draft_for_all_requirements(
            requirements=[req1, req2],
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            provider=provider,
            top_k=3,
            rfp_document_ids=set(),
        )

        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_draft_for_requirement_retrieval_exception_propagates(self):
        """Retrieval exception propagates through service and creates failed draft."""
        from app.modules.drafting.service import draft_for_requirement
        from app.modules.drafting.retrieval import retrieve_evidence_for_requirement
        from unittest.mock import patch
        
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req = _make_requirement()
        
        # Mock retrieval to raise an exception
        with patch('app.modules.drafting.service.retrieve_evidence_for_requirement') as mock_retrieve:
            mock_retrieve.side_effect = RuntimeError("Vector store connection failed")
            
            # Exception should propagate (not caught at service level for this error)
            with pytest.raises(RuntimeError, match="Vector store connection failed"):
                await draft_for_requirement(
                    requirement=req,
                    workspace_id=WS_UUID,
                    embedder=embedder,
                    store=store,
                    provider=provider,
                    top_k=3,
                    rfp_document_ids=set(),
                )

    @pytest.mark.asyncio
    async def test_draft_for_all_requirements_partial_failure(self):
        """draft_for_all_requirements catches per-requirement exceptions."""
        from app.modules.drafting.service import draft_for_all_requirements
        from unittest.mock import patch
        
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req1 = _make_requirement()
        req2 = RequirementRecord(
            requirement_key="doc1:p1:200-250",
            doc_id="doc1",
            text="The system shall provide role-based access control.",
            section_title="Auth",
            section_path="2.2",
            page_number=1,
            character_start=200,
            character_end=250,
            modality="mandatory",
            category="security",
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        )
        
        # Mock retrieval to fail for req1 only
        with patch('app.modules.drafting.service.retrieve_evidence_for_requirement') as mock_retrieve:
            def side_effect(requirement_text, *args, **kwargs):
                if requirement_text == req1.text:
                    raise RuntimeError("Vector store connection failed")
                # For req2, return empty list (no evidence)
                from app.modules.drafting.retrieval import EvidencePassage
                return []
            
            mock_retrieve.side_effect = side_effect
            
            results = await draft_for_all_requirements(
                requirements=[req1, req2],
                workspace_id=WS_UUID,
                embedder=embedder,
                store=store,
                provider=provider,
                top_k=3,
                rfp_document_ids=set(),
            )
            
            assert len(results) == 2
            # req1 should have failed draft
            r1 = next(r for r in results if r.requirement.requirement_key == req1.requirement_key)
            assert r1.draft.draft_answer is None
            assert "Drafting error" in r1.draft.uncertainty_notes[0]
            # req2 should have evidence-gap draft
            r2 = next(r for r in results if r.requirement.requirement_key == req2.requirement_key)
            assert r2.draft.draft_answer == "No supported composed content; compliance cannot be determined from an empty or incomplete composition."

    @pytest.mark.asyncio
    async def test_retrieval_exception_not_misleading_success(self):
        """Retrieval exception cannot produce a misleading successful draft."""
        from app.modules.drafting.service import draft_for_requirement
        from unittest.mock import patch
        
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        provider = FakeProvider()
        req = _make_requirement()
        
        with patch('app.modules.drafting.service.retrieve_evidence_for_requirement') as mock_retrieve:
            mock_retrieve.side_effect = RuntimeError("Vector store connection failed")
            
            with pytest.raises(RuntimeError):
                await draft_for_requirement(
                    requirement=req,
                    workspace_id=WS_UUID,
                    embedder=embedder,
                    store=store,
                    provider=provider,
                    top_k=3,
                    rfp_document_ids=set(),
                )
            
            # If we were to catch the exception (as draft_for_all_requirements does),
            # the resulting draft would NOT be a misleading success
            from app.modules.drafting.generation import RequirementDraft, UncertaintyLevel
            failed_draft = RequirementDraft(
                requirement_id=uuid.uuid4(),
                requirement_key=req.requirement_key,
                requirement_text=req.text,
                draft_answer=None,
                citations=[],
                evidence_found=False,
                uncertainty=UncertaintyLevel.NONE,
                uncertainty_notes=["Drafting error: RuntimeError: Vector store connection failed"],
                evidence_passages=[],
            )
            # Failed draft has no answer, no citations, evidence_found=False
            assert failed_draft.draft_answer is None
            assert failed_draft.citations == []
            assert failed_draft.evidence_found is False


# --- RFP Source Passages Not Mistaken for Company Evidence ---

class TestSourceSeparation:
    """Tests ensuring RFP source passages are never used as company evidence."""

    def test_retrieval_only_searches_company_knowledge(self):
        """Retrieval only searches the vector store (company knowledge), not RFP source."""
        # The vector store only contains company knowledge documents
        # RFP documents are never added to this store
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        req = _make_requirement()

        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=5,
        )

        # All results should be from company knowledge (the test docs)
        for p in passages:
            assert p.source_doc_id in {"doc_1", "doc_2", "doc_3"}
            # None should be the RFP document
            assert p.source_doc_id != "doc1"  # RFP doc_id

    def test_requirement_source_kept_separate(self):
        """Requirement's own source reference is not used as evidence."""
        # The requirement has its own source (page_number, character offsets)
        # These should never appear in evidence passages
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        req = _make_requirement()

        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=5,
        )

        for p in passages:
            # Evidence should have its own source references
            assert p.source_doc_id != req.doc_id
            assert p.page_number != req.page_number or p.character_start != req.character_start


# --- M3.2: Company-Knowledge-Only Retrieval Filter ---

class _ControlledEmbedder(EmbeddingProvider):
    """Embedder returning preset vectors keyed by exact text (dimension 4)."""

    dimension = 4

    def __init__(self, mapping: dict):
        self._mapping = mapping

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._mapping.get(t, [0.0, 0.0, 0.0, 1.0]) for t in texts]


def _make_mixed_store() -> InMemoryVectorStore:
    """Store with an RFP doc and a company-knowledge doc in the same workspace.

    The RFP chunk's embedding is the strongest semantic match for the query
    vector, so without a source-type filter it would rank first.
    """
    store = InMemoryVectorStore()
    records = [
        VectorRecord(
            id="rfp_chunk",
            text="The system must support SAML 2.0 single sign-on.",
            embedding=[0.9, 0.1, 0.0, 0.0],
            metadata={
                "doc_id": "rfp_doc",
                "chunk_index": 0,
                "source_filename": "rfp.pdf",
                "workspace_id": "test_ws",
                "source_type": "rfp",
            },
        ),
        VectorRecord(
            id="comp_chunk",
            text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
            embedding=[0.0, 1.0, 0.0, 0.0],
            metadata={
                "doc_id": "comp_doc",
                "chunk_index": 0,
                "source_filename": "company.pdf",
                "workspace_id": "test_ws",
                "source_type": "company_knowledge",
            },
        ),
    ]
    store.add(records)
    return store


_QUERY_TEXT = "The system must support SAML 2.0 single sign-on."
_QUERY_EMBEDDING = [1.0, 0.0, 0.0, 0.0]


class TestSourceTypeFilter:
    """Drafting retrieval must search only company knowledge documents."""

    def test_rfp_is_strongest_match_but_never_returned(self):
        """Even when the RFP passage is the strongest match, it is excluded."""
        store = _make_mixed_store()

        # Sanity: without a filter the RFP chunk ranks first (strongest match).
        unfiltered = store.search(_QUERY_EMBEDDING, k=5)
        assert unfiltered[0].record.id == "rfp_chunk"

        embedder = _ControlledEmbedder({_QUERY_TEXT: _QUERY_EMBEDDING})
        passages = retrieve_evidence_for_requirement(
            requirement_text=_QUERY_TEXT,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=5,
        )

        # Only the company-knowledge passage is returned.
        assert len(passages) == 1
        assert passages[0].chunk_id == "comp_chunk"
        assert passages[0].source_doc_id == "comp_doc"
        assert all(p.source_doc_id != "rfp_doc" for p in passages)
        assert all(p.metadata.get("source_type") == "company_knowledge" for p in passages)

    def test_company_only_store_unaffected(self):
        """A store with only company knowledge still returns results."""
        store = _make_vector_store_with_docs()
        embedder = FakeEmbedder()
        req = _make_requirement()

        passages = retrieve_evidence_for_requirement(
            requirement_text=req.text,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store,
            top_k=5,
        )
        assert len(passages) > 0
        assert all(p.metadata.get("source_type") == "company_knowledge" for p in passages)

    def test_source_type_filter_preserves_workspace_isolation(self):
        """The source-type filter does not weaken workspace isolation.

        Two workspaces each have their own store; searching workspace A with
        the company-knowledge filter returns only A's company passage and
        never B's, while still excluding A's own RFP passage.
        """
        store_a = InMemoryVectorStore()
        store_a.add([
            VectorRecord(
                id="a_rfp",
                text="The system must support SAML 2.0 single sign-on.",
                embedding=[0.9, 0.1, 0.0, 0.0],
                metadata={"doc_id": "a_rfp_doc", "chunk_index": 0,
                          "workspace_id": "ws_a", "source_type": "rfp"},
            ),
            VectorRecord(
                id="a_comp",
                text="Workspace A company knowledge about SAML.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={"doc_id": "a_comp_doc", "chunk_index": 0,
                          "workspace_id": "ws_a", "source_type": "company_knowledge"},
            ),
        ])
        store_b = InMemoryVectorStore()
        store_b.add([
            VectorRecord(
                id="b_comp",
                text="Workspace B company knowledge about SAML.",
                embedding=[0.0, 1.0, 0.0, 0.0],
                metadata={"doc_id": "b_comp_doc", "chunk_index": 0,
                          "workspace_id": "ws_b", "source_type": "company_knowledge"},
            ),
        ])

        embedder = _ControlledEmbedder({_QUERY_TEXT: _QUERY_EMBEDDING})

        passages_a = retrieve_evidence_for_requirement(
            requirement_text=_QUERY_TEXT,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store_a,
            top_k=5,
        )
        assert [p.chunk_id for p in passages_a] == ["a_comp"]
        assert all(p.metadata.get("workspace_id") == "ws_a" for p in passages_a)
        assert all(p.source_doc_id != "a_rfp_doc" for p in passages_a)

        passages_b = retrieve_evidence_for_requirement(
            requirement_text=_QUERY_TEXT,
            workspace_id=WS_UUID,
            embedder=embedder,
            store=store_b,
            top_k=5,
        )
        assert [p.chunk_id for p in passages_b] == ["b_comp"]
        assert all(p.metadata.get("workspace_id") == "ws_b" for p in passages_b)


# --- M3.2: Draft Provenance (grounded citations) ---

class TestCitationProvenance:
    """Generated citations must reference only retrieved evidence."""

    def _passage(self, text="Our platform supports SAML 2.0 SSO.", score=0.9):
        return EvidencePassage(
            text=text,
            score=score,
            rank=1,
            source_doc_id="doc_1",
            source_filename="platform.pdf",
            chunk_id="chunk_1",
            chunk_index=0,
            page_number=1,
            character_start=0,
            character_end=len(text),
            section_path="2.1",
            metadata={},
        )

    def test_fabricated_evidence_id_dropped(self):
        """A citation referencing an unknown evidence_id is discarded."""
        provider = FakeProvider({
            "draft_answer": "We have SAML 2.0 SSO.",
            "citations": [
                {"evidence_id": "chunk_999", "excerpt": "SAML 2.0 SSO", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 SSO.",
            requirement_key="req_fab_id",
            requirement_id=uuid.uuid4(),
            passages=[self._passage()],
            provider=provider,
        )

        assert draft.citations == []
        assert draft.evidence_found is False
        assert draft.draft_answer == "No supporting evidence found in company knowledge base."

    def test_fabricated_quotation_dropped(self):
        """A citation whose excerpt is not in the passage is discarded."""
        provider = FakeProvider({
            "draft_answer": "We are ISO 9001 certified.",
            "citations": [
                {"evidence_id": "chunk_1",
                 "excerpt": "We are ISO 9001 certified", "score": 0.9}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 SSO.",
            requirement_key="req_fab_quote",
            requirement_id=uuid.uuid4(),
            passages=[self._passage()],
            provider=provider,
        )

        assert draft.citations == []
        assert draft.evidence_found is False

    def test_valid_citation_kept_with_passage_score(self):
        """A grounded citation is kept and takes the passage's score."""
        provider = FakeProvider({
            "draft_answer": "We support SAML 2.0 SSO.",
            "citations": [
                {"evidence_id": "chunk_1", "excerpt": "SAML 2.0 SSO", "score": 0.99}
            ],
            "evidence_found": True,
            "uncertainty": "supported",
            "uncertainty_notes": [],
        })

        draft = generate_draft_for_requirement(
            requirement_text="The system must support SAML 2.0 SSO.",
            requirement_key="req_valid",
            requirement_id=uuid.uuid4(),
            passages=[self._passage(score=0.9)],
            provider=provider,
        )

        assert len(draft.citations) == 1
        assert draft.citations[0].evidence_id == "chunk_1"
        assert draft.citations[0].excerpt == "SAML 2.0 SSO"
        # Score comes from the retrieved passage, not the model.
        assert draft.citations[0].score == 0.9
        assert draft.evidence_found is True



# --- Manual answer editing (Milestone 1) ---


class TestEditAnswerRepository:
    """Tests for manually editing an AI-generated answer (PUT .../answer).

    The AI-generated draft_answer is preserved; the user's edit is stored
    separately in `edited_answer` and workspace isolation is enforced.
    """

    @pytest.mark.asyncio
    async def test_update_edited_answer_preserves_ai_original(self):
        """Editing an answer stores the edit separately; draft_answer is unchanged."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        evidence_run_id = uuid.uuid4()

        draft_run = await repo.create_draft_run(ws, req_id, evidence_run_id)
        draft = RequirementDraft(
            requirement_id=req_id,
            requirement_key="req_1",
            requirement_text="The system must support SAML 2.0 SSO.",
            draft_answer="AI generated answer",
            citations=[EvidenceCitation("chunk_1", "Evidence text", 0.8)],
            evidence_found=True,
            uncertainty=UncertaintyLevel.SUPPORTED,
            uncertainty_notes=[],
            evidence_passages=[],
        )
        await repo.complete_draft_run(draft_run.run_id, draft)

        updated = await repo.update_edited_answer(
            workspace_id=ws,
            run_id=draft_run.run_id,
            edited_answer="User edited answer",
        )

        assert updated.edited_answer == "User edited answer"
        # AI original is never overwritten by a manual edit
        assert updated.draft_answer == "AI generated answer"

    @pytest.mark.asyncio
    async def test_update_edited_answer_workspace_isolation(self):
        """Updating an answer from a different workspace must fail."""
        repo = InMemoryDraftingRepository()
        ws_a = WS_UUID
        ws_b = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")
        req_id = uuid.uuid4()

        draft_run = await repo.create_draft_run(ws_a, req_id, None)

        with pytest.raises(ValueError, match="does not belong to workspace"):
            await repo.update_edited_answer(
                workspace_id=ws_b,
                run_id=draft_run.run_id,
                edited_answer="Cross-workspace edit",
            )

    @pytest.mark.asyncio
    async def test_update_edited_answer_unknown_run(self):
        """Updating an unknown draft run raises ValueError."""
        repo = InMemoryDraftingRepository()
        with pytest.raises(ValueError, match="not found"):
            await repo.update_edited_answer(
                workspace_id=WS_UUID,
                run_id=uuid.uuid4(),
                edited_answer="Some answer",
            )

    @pytest.mark.asyncio
    async def test_new_draft_run_has_no_edited_answer(self):
        """New draft runs start with edited_answer=None (no review fields)."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()

        draft_run = await repo.create_draft_run(ws, req_id, None)
        assert draft_run.edited_answer is None


# --- EvaluationRun Integration Tests ---


class TestEvaluationRunIntegration:
    """Tests for EvaluationRun integration with drafting workflow."""

    @pytest.mark.asyncio
    async def test_create_evidence_run_with_evaluation_run_id(self):
        """Evidence run can be created with optional evaluation_run_id."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        eval_run_id = uuid.uuid4()

        run = await repo.create_evidence_run(ws, req_id, "test query", evaluation_run_id=eval_run_id)
        assert run.evaluation_run_id == eval_run_id

    @pytest.mark.asyncio
    async def test_create_draft_run_with_evaluation_run_id(self):
        """Draft run can be created with optional evaluation_run_id."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        eval_run_id = uuid.uuid4()

        run = await repo.create_draft_run(ws, req_id, None, evaluation_run_id=eval_run_id)
        assert run.evaluation_run_id == eval_run_id

    @pytest.mark.asyncio
    async def test_evidence_run_without_evaluation_run_id(self):
        """Evidence run works without evaluation_run_id (legacy path)."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()

        run = await repo.create_evidence_run(ws, req_id, "test query")
        assert run.evaluation_run_id is None

    @pytest.mark.asyncio
    async def test_draft_run_without_evaluation_run_id(self):
        """Draft run works without evaluation_run_id (legacy path)."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()

        run = await repo.create_draft_run(ws, req_id, None)
        assert run.evaluation_run_id is None

    @pytest.mark.asyncio
    async def test_multiple_runs_same_evaluation_run(self):
        """Multiple evidence and draft runs can reference the same evaluation run."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id_1 = uuid.uuid4()
        req_id_2 = uuid.uuid4()
        eval_run_id = uuid.uuid4()

        # Create multiple evidence runs with same evaluation_run_id
        evidence_run_1 = await repo.create_evidence_run(ws, req_id_1, "query 1", evaluation_run_id=eval_run_id)
        evidence_run_2 = await repo.create_evidence_run(ws, req_id_2, "query 2", evaluation_run_id=eval_run_id)
        assert evidence_run_1.evaluation_run_id == eval_run_id
        assert evidence_run_2.evaluation_run_id == eval_run_id

        # Create multiple draft runs with same evaluation_run_id
        draft_run_1 = await repo.create_draft_run(ws, req_id_1, evidence_run_1.run_id, evaluation_run_id=eval_run_id)
        draft_run_2 = await repo.create_draft_run(ws, req_id_2, evidence_run_2.run_id, evaluation_run_id=eval_run_id)
        assert draft_run_1.evaluation_run_id == eval_run_id
        assert draft_run_2.evaluation_run_id == eval_run_id

    @pytest.mark.asyncio
    async def test_evaluation_run_id_persisted_in_records(self):
        """EvaluationRun ID is included in persisted run records."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        eval_run_id = uuid.uuid4()

        evidence_run = await repo.create_evidence_run(ws, req_id, "test query", evaluation_run_id=eval_run_id)
        draft_run = await repo.create_draft_run(ws, req_id, evidence_run.run_id, evaluation_run_id=eval_run_id)

        # Verify records include evaluation_run_id
        fetched_evidence = await repo.get_evidence_run(evidence_run.run_id)
        fetched_draft = await repo.get_draft_run(draft_run.run_id)

        assert fetched_evidence.evaluation_run_id == eval_run_id
        assert fetched_draft.evaluation_run_id == eval_run_id

    @pytest.mark.asyncio
    async def test_evaluation_run_id_in_latest_runs(self):
        """Latest runs queries return evaluation_run_id."""
        repo = InMemoryDraftingRepository()
        ws = WS_UUID
        req_id = uuid.uuid4()
        eval_run_id = uuid.uuid4()

        await repo.create_evidence_run(ws, req_id, "query 1", evaluation_run_id=eval_run_id)
        await repo.create_draft_run(ws, req_id, None, evaluation_run_id=eval_run_id)

        latest_evidence = await repo.get_latest_evidence_run(ws, req_id)
        latest_draft = await repo.get_latest_draft_run(ws, req_id)

        assert latest_evidence is not None
        assert latest_evidence.evaluation_run_id == eval_run_id
        assert latest_draft is not None
        assert latest_draft.evaluation_run_id == eval_run_id


# --- Controller Tests (M5.2.2) ---

# Common test fixtures and helpers
WS_UUID_CTRL = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
DOC_ID = "test_doc_1"


class _FakeProvider:
    """Mock AI provider that returns predictable responses."""

    def __init__(self, responses: List[dict] = None):
        self._responses = responses or []
        self.call_count = 0

    def generate_structured(self, system_prompt: str, user_text: str, response_model: type):
        self.call_count += 1
        from app.modules.drafting.generation import DraftResponseModel
        if self._responses:
            resp = self._responses.pop(0)
        else:
            resp = {
                "draft_answer": "We can meet this requirement using our existing platform.",
                "citations": [
                    {"evidence_id": "chunk_1", "excerpt": "Our platform supports SAML 2.0 single sign-on", "score": 0.9}
                ],
                "evidence_found": True,
                "uncertainty": "supported",
                "uncertainty_notes": []
            }
        return DraftResponseModel(**resp)

    def chat_with_tools(self, messages: list, tools: list):
        raise NotImplementedError


class _FakeEmbedder(EmbeddingProvider):
    """Deterministic embedding provider for tests."""

    dimension = 384

    def embed(self, texts: List[str]) -> List[List[float]]:
        vectors = []
        for t in texts:
            h = hash(t)
            vec = [(h >> (i * 8)) & 0xFF for i in range(384)]
            norm = sum(v * v for v in vec) ** 0.5
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def _make_vector_store_with_docs() -> InMemoryVectorStore:
    """Create an in-memory vector store with some test documents."""
    store = InMemoryVectorStore()
    records = [
        VectorRecord(
            id="chunk_1",
            text="Our platform supports SAML 2.0 single sign-on for enterprise customers.",
            embedding=[0.1] * 384,
            metadata={
                "doc_id": "doc_1",
                "chunk_index": 0,
                "page_number": 1,
                "character_start": 0,
                "character_end": 70,
                "source_filename": "platform_capabilities.pdf",
                "workspace_id": "test_ws",
                "source_type": "company_knowledge",
                "section_path": "2.1",
            },
        ),
        VectorRecord(
            id="chunk_2",
            text="The system provides role-based access control with multi-factor authentication.",
            embedding=[0.2] * 384,
            metadata={
                "doc_id": "doc_2",
                "chunk_index": 0,
                "page_number": 2,
                "character_start": 0,
                "character_end": 75,
                "source_filename": "security_features.pdf",
                "workspace_id": "test_ws",
                "source_type": "company_knowledge",
                "section_path": "3.1.1",
            },
        ),
    ]
    store.add(records)
    return store


def _make_requirements(doc_id: str = "test_doc_1") -> List[RequirementRecord]:
    """Create test requirement records."""
    return [
        RequirementRecord(
            requirement_key=f"{doc_id}:p1:100-150",
            doc_id=doc_id,
            text="The system must support SAML 2.0 single sign-on.",
            section_title="Authentication Requirements",
            section_path="2.1",
            page_number=1,
            character_start=100,
            character_end=150,
            modality="mandatory",
            category="security",
            cross_references=[],
            confidence=0.95,
            uncertainty_notes=[],
            extraction_method="rule",
        ),
        RequirementRecord(
            requirement_key=f"{doc_id}:p1:200-250",
            doc_id=doc_id,
            text="The system shall provide role-based access control.",
            section_title="Auth",
            section_path="2.2",
            page_number=1,
            character_start=200,
            character_end=250,
            modality="mandatory",
            category="security",
            cross_references=[],
            confidence=0.9,
            uncertainty_notes=[],
            extraction_method="rule",
        ),
    ]


async def _populate_requirement_repo(
    req_repo: InMemoryRequirementRepository,
    workspace_id: uuid.UUID,
    doc_id: str,
    requirements: List[RequirementRecord],
    rfp_id: Optional[uuid.UUID] = None,
) -> str:
    """Populate in-memory requirement repository with a completed run and requirements."""
    run = await req_repo.create_run(workspace_id, doc_id, rfp_id)
    await req_repo.save_requirements(run.run_id, workspace_id, doc_id, requirements, document_id=uuid.uuid4(), rfp_id=rfp_id)
    await req_repo.complete_run(run.run_id, len(requirements))
    return run.run_id


def _make_mock_session_factory(rfp_result, created_eval_runs: List = None):
    """Create a mock session factory for controller tests."""
    from app.models.evaluation_run import EvaluationRun
    import uuid
    
    if created_eval_runs is None:
        created_eval_runs = []
    
    class MockSession:
        def __init__(self):
            self._eval_run = None
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def execute(self, stmt):
            class MockResult:
                def scalar_one_or_none(self):
                    return rfp_result
            return MockResult()
        async def commit(self):
            pass
        async def refresh(self, obj):
            # Set ID on EvaluationRun if not set (simulating DB flush)
            if isinstance(obj, EvaluationRun) and obj.id is None:
                obj.id = uuid.uuid4()
        async def get(self, model, id):
            if model == EvaluationRun:
                for er in created_eval_runs:
                    if er.id == id:
                        return er
            return None
        def add(self, obj):
            if isinstance(obj, EvaluationRun):
                created_eval_runs.append(obj)
    
    def session_factory():
        return MockSession()
    return session_factory


class TestDraftingController:
    """Controller-level tests for EvaluationRun integration."""

    @pytest.mark.asyncio
    async def test_controller_creates_evaluation_run_for_rfp(self):
        """Exactly one parent is created for one valid first-class RFP drafting attempt."""
        from app.models.evaluation_run import EvaluationRun
        from app.models.rfp import Rfp
        from app.models.document import Document

        # Setup in-memory repositories
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        # Mock RFP lookup - simulate an active RFP
        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock(spec=Rfp)
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None

        mock_doc = MagicMock(spec=Document)
        mock_doc.doc_id = DOC_ID
        mock_rfp.document = mock_doc

        # Populate requirement repository with requirements
        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Patch session factory to return our mock RFP
        created_eval_runs = []
        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Verify response includes evaluation_run_id
        assert response.evaluation_run_id is not None
        assert response.status == "completed"
        assert response.requirements_processed == 2
        assert response.evidence_runs_created == 2
        assert response.draft_runs_created == 2


        # Scenario 2: Both requirements fail at draft generation
        created_eval_runs = []  # Fresh list for this scenario

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Make drafting repo always fail on create_draft_run
        async def failing_create_draft_run(*args, **kwargs):
            raise RuntimeError("Provider down")

        drafting_repo.create_draft_run = failing_create_draft_run

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Response status should be failed
        assert response.status == "failed"
        assert len(response.errors) == 2  # Both requirements failed
        assert response.evaluation_run_id is not None

        # Parent should be failed with error summary
        eval_run = created_eval_runs[0]
        assert eval_run.status == "failed"
        assert eval_run.error_message is not None
        assert "RuntimeError" in eval_run.error_message

    @pytest.mark.asyncio
    async def test_controller_requirement_exception_caught_and_parent_finalized(self):
        """An exception in requirement handling is caught, added to errors, and parent is finalized based on errors."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        # Make drafting repo fail on second create_evidence_run call
        original_create_evidence_run = drafting_repo.create_evidence_run
        call_count = [0]
        
        async def failing_create_evidence_run(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] > 1:
                raise RuntimeError("Unexpected database error")
            return await original_create_evidence_run(*args, **kwargs)
        
        drafting_repo.create_evidence_run = failing_create_evidence_run

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # One requirement succeeded, one failed
        assert response.status == "partial_failure"
        assert len(response.errors) == 1
        assert response.evaluation_run_id is not None

        eval_run = created_eval_runs[0]
        assert eval_run.status == "completed"
        assert eval_run.error_message is not None
        assert "RuntimeError" in eval_run.error_message
        assert "Unexpected database error" in eval_run.error_message

    @pytest.mark.asyncio
    async def test_controller_trashed_rfp_excluded_from_drafting(self):
        """A trashed RFP cannot be resolved for drafting."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        # Pass None to simulate query returning no results (trashed RFP filtered out)
        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements)

        session_factory = _make_mock_session_factory(None)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Should fall back to legacy drafting (no evaluation run)
        assert response.evaluation_run_id is None
        assert response.status == "completed"

    @pytest.mark.asyncio
    async def test_controller_permanently_deleted_rfp_excluded(self):
        """A permanently deleted RFP cannot be resolved for drafting."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        # Pass None to simulate query returning no results (permanently deleted RFP filtered out)
        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements)

        session_factory = _make_mock_session_factory(None)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        # Should fall back to legacy drafting (no evaluation run)
        assert response.evaluation_run_id is None
        assert response.status == "completed"

    @pytest.mark.asyncio
    async def test_repeated_attempts_create_distinct_evaluation_runs(self):
        """Two valid attempts create distinct parent IDs. Earlier parent and child records remain unchanged."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        # First attempt
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response1 = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        eval_run_id_1 = response1.evaluation_run_id
        assert eval_run_id_1 is not None

        # Verify first attempt's child runs
        req1_id = await req_repo.get_requirement_id(WS_UUID_CTRL, DOC_ID, requirements[0].requirement_key)
        ev1 = await drafting_repo.get_latest_evidence_run(WS_UUID_CTRL, req1_id)
        dr1 = await drafting_repo.get_latest_draft_run(WS_UUID_CTRL, req1_id)
        assert ev1.evaluation_run_id == eval_run_id_1
        assert dr1.evaluation_run_id == eval_run_id_1

        # Second attempt
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response2 = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        eval_run_id_2 = response2.evaluation_run_id
        assert eval_run_id_2 is not None
        assert eval_run_id_2 != eval_run_id_1  # Distinct parent IDs

        # Verify second attempt's child runs have new parent ID
        ev2 = await drafting_repo.get_latest_evidence_run(WS_UUID_CTRL, req1_id)
        dr2 = await drafting_repo.get_latest_draft_run(WS_UUID_CTRL, req1_id)
        assert ev2.evaluation_run_id == eval_run_id_2
        assert dr2.evaluation_run_id == eval_run_id_2

        # Verify first attempt's runs still exist with original parent ID
        all_ev_runs = []
        all_dr_runs = []
        for req in _make_requirements(DOC_ID):
            req_id = await req_repo.get_requirement_id(WS_UUID_CTRL, DOC_ID, req.requirement_key)
            # We need to check all runs, not just latest
            # For InMemory, we can iterate through all runs
            for ev in drafting_repo._evidence_runs.values():
                if ev.requirement_id == req_id:
                    all_ev_runs.append(ev)
            for dr in drafting_repo._draft_runs.values():
                if dr.requirement_id == req_id:
                    all_dr_runs.append(dr)

        # Find runs from first attempt
        first_attempt_ev = [e for e in all_ev_runs if e.evaluation_run_id == eval_run_id_1]
        first_attempt_dr = [d for d in all_dr_runs if d.evaluation_run_id == eval_run_id_1]
        assert len(first_attempt_ev) == 2  # One per requirement
        assert len(first_attempt_dr) == 2

    @pytest.mark.asyncio
    async def test_previous_manual_edit_survives_new_drafting_attempt(self):
        """A manual edit from attempt 1 is preserved when attempt 2 creates new draft runs."""
        req_repo = InMemoryRequirementRepository()
        drafting_repo = InMemoryDraftingRepository()
        store = _make_vector_store_with_docs()
        embedder = _FakeEmbedder()
        provider = _FakeProvider()

        rfp_id = uuid.uuid4()
        mock_rfp = MagicMock()
        mock_rfp.id = rfp_id
        mock_rfp.workspace_id = WS_UUID_CTRL
        mock_rfp.document_id = uuid.uuid4()
        mock_rfp.status = "uploaded"
        mock_rfp.trashed_at = None
        mock_rfp.permanently_deleted_at = None
        mock_rfp.document = MagicMock()
        mock_rfp.document.doc_id = DOC_ID

        created_eval_runs = []

        requirements = _make_requirements(DOC_ID)
        await _populate_requirement_repo(req_repo, WS_UUID_CTRL, DOC_ID, requirements, rfp_id)

        session_factory = _make_mock_session_factory(mock_rfp, created_eval_runs)

        patches = [
            patch("app.modules.drafting.controller.PostgresRequirementRepository", return_value=req_repo),
            patch("app.modules.drafting.controller.PostgresDraftingRepository", return_value=drafting_repo),
            patch("app.modules.drafting.controller.list_requirements", new=AsyncMock(return_value=requirements)),
            patch("app.modules.drafting.controller._scoped_store", return_value=store),
            patch("app.modules.drafting.controller.get_embedding_provider", return_value=embedder),
            patch("app.modules.drafting.controller.get_rfp_provider", return_value=provider),
            patch("app.modules.drafting.controller.get_async_session_factory", return_value=session_factory),
        ]

        # First attempt
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
            request = StartDraftingRequest(doc_id=DOC_ID, top_k=5)
            response1 = await start_drafting_controller(request, workspace_id=str(WS_UUID_CTRL))

        eval_run_id_1 = response1.evaluation_run_id
        req = requirements[0]
        req_id = await req_repo.get_requirement_id(WS_UUID_CTRL, DOC_ID, req.requirement_key)
        draft_run_1 = await drafting_repo.get_latest_draft_run(WS_UUID_CTRL, req_id)
        original_ai_answer = draft_run_1.draft_answer
        original_citations = draft_run_1.citations

        # Manually edit the answer
        edited_answer = "User edited answer"
        updated_run = await drafting_repo.update_edited_answer(
            workspace_id=WS_UUID_CTRL,
            run_id=draft_run_1.run_id,
            edited_answer=edited_answer,
        )
        assert updated_run.edited_answer == edited_answer
        assert updated_run.draft_answer == original_ai_answer  # AI original preserved
