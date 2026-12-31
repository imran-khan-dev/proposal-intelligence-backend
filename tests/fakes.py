"""Test doubles shared by unit tests.

``InMemoryVectorStore`` was removed from production code when PostgreSQL
became the sole vector store (commit ff9d831); unit tests that exercise
service/retrieval logic without a database use this local fake instead.
Its methods return objects that work both synchronously and with
``await`` so legacy sync setup calls and production async calls both work.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional

from app.rag.store import SearchResult, VectorRecord, VectorStore


class _Awaitable:
    """Wrap a value so it can be used with or without ``await``."""

    def __init__(self, value):
        self._value = value

    def __await__(self):
        yield
        return self._value


class _AwaitableList(list):
    """A list result that can also be awaited (async retrieve path)."""

    def __await__(self):
        yield
        return self


class InMemoryVectorStore(VectorStore):
    """In-memory fake vector store using cosine similarity."""

    def __init__(self):
        self._records: List[VectorRecord] = []
        self._dimension: Optional[int] = None

    # -- writes -------------------------------------------------------
    def add(self, records: List[VectorRecord]):
        if not records:
            return _Awaitable(None)
        for record in records:
            if record.embedding is None or len(record.embedding) == 0:
                raise ValueError(f"Record {record.id} has empty embedding")
        new_dim = len(records[0].embedding)
        for record in records[1:]:
            if len(record.embedding) != new_dim:
                raise ValueError("All records must have the same embedding dimension")
        if self._dimension is None:
            self._dimension = new_dim
        elif new_dim != self._dimension:
            raise ValueError(
                f"Embedding dimension mismatch: store has {self._dimension}, "
                f"new records have {new_dim}"
            )
        self._records.extend(records)
        return _Awaitable(None)

    def delete_by_metadata(self, metadata_filter: dict[str, Any]):
        if not metadata_filter:
            return _Awaitable(0)
        original = len(self._records)
        self._records = [
            r for r in self._records
            if not all(r.metadata.get(k) == v for k, v in metadata_filter.items())
        ]
        deleted = original - len(self._records)
        if not self._records:
            self._dimension = None
        return _Awaitable(deleted)

    def clear(self):
        self._records.clear()
        self._dimension = None
        return _Awaitable(None)

    def count(self):
        return _Awaitable(len(self._records))

    # -- reads --------------------------------------------------------
    def search(
        self, query_embedding: List[float], k: int = 5,
        source_type: Optional[str] = None,
    ):
        if k <= 0 or not self._records or self._dimension is None:
            return _AwaitableList()
        if len(query_embedding) != self._dimension:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self._dimension}, "
                f"got {len(query_embedding)}"
            )
        if source_type is None:
            records = self._records
        else:
            records = [
                r for r in self._records
                if r.metadata.get("source_type") == source_type
            ]
        q_norm = math.sqrt(sum(x * x for x in query_embedding))
        if q_norm == 0:
            return _AwaitableList()
        scored = []
        for r in records:
            r_norm = math.sqrt(sum(x * x for x in r.embedding))
            if r_norm == 0:
                continue
            dot = sum(a * b for a, b in zip(r.embedding, query_embedding))
            scored.append((dot / (r_norm * q_norm), r))
        scored.sort(key=lambda item: item[0], reverse=True)
        return _AwaitableList(
            SearchResult(record=r, score=float(s)) for s, r in scored[:k]
        )

    @property
    def dimension(self) -> Optional[int]:
        return self._dimension

    # -- document queries (mirror PostgreSQLVectorStore surface) ----
    def list_documents(self) -> List[dict]:
        return self._summaries()

    def get_document(self, doc_id: str) -> Optional[dict]:
        for summary in self._summaries():
            if summary["doc_id"] == doc_id:
                return summary
        return None

    def get_document_chunks(self, doc_id: str) -> List[dict]:
        return [
            {
                "chunk_id": r.id,
                "document_id": r.metadata.get("doc_id"),
                "doc_id": r.metadata.get("doc_id"),
                "chunk_index": r.metadata.get("chunk_index"),
                "text": r.text,
                "page_number": r.metadata.get("page_number"),
                "character_start": r.metadata.get("character_start"),
                "character_end": r.metadata.get("character_end"),
                "section_path": r.metadata.get("section_path"),
                "source_filename": r.metadata.get("source_filename"),
                "metadata": r.metadata,
            }
            for r in self._records
            if r.metadata.get("doc_id") == doc_id
        ]

    def _summaries(self) -> List[dict]:
        from collections import OrderedDict

        docs: "OrderedDict[str, dict]" = OrderedDict()
        for record in self._records:
            doc_id = record.metadata.get("doc_id")
            if doc_id is None:
                continue
            if doc_id not in docs:
                docs[doc_id] = {
                    "doc_id": doc_id,
                    "source_filename": record.metadata.get("source_filename"),
                    "source_type": record.metadata.get("source_type"),
                    "title": record.metadata.get("title")
                    or record.metadata.get("source_filename"),
                    "chunk_count": 0,
                    "pages": set(),
                }
            entry = docs[doc_id]
            entry["chunk_count"] += 1
            page_number = record.metadata.get("page_number")
            if page_number is not None:
                entry["pages"].add(page_number)
        result = []
        for entry in docs.values():
            entry["pages"] = sorted(entry["pages"])
            result.append(entry)
        return result
