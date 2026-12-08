"""Vector store abstraction for RAG."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Optional


@dataclass
class VectorRecord:
    """A stored vector record with text, embedding, and metadata."""

    id: str
    text: str
    embedding: List[float]
    metadata: dict[str, Any]


@dataclass
class SearchResult:
    """A search result with record and similarity score."""

    record: VectorRecord
    score: float


class VectorStore(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    async def async_add(self, records: List[VectorRecord]) -> None:
        """Asynchronously add records to the store."""
        ...

    @abstractmethod
    async def async_search(
        self, query_embedding: List[float], k: int = 5,
        source_type: Optional[str] = None,
    ) -> List[SearchResult]:
        """Asynchronously search for the top-k most similar records."""
        ...

    @abstractmethod
    async def async_delete_by_metadata(self, metadata_filter: dict[str, Any]) -> int:
        """Asynchronously delete records matching a metadata filter."""
        ...

    @abstractmethod
    async def async_clear(self) -> None:
        """Asynchronously remove all records from the store."""
        ...

    @abstractmethod
    async def async_count(self) -> int:
        """Asynchronously return the number of records in the store."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> Optional[int]:
        """Return the embedding dimension of stored vectors, or None if empty."""
        ...


def _document_summaries_from_records(
    records: List[VectorRecord], workspace_id: Optional[str] = None
) -> List[dict]:
    """Aggregate VectorRecords into per-document summaries.

    Groups records by ``doc_id`` and optionally filters by workspace id stored
    in chunk metadata.
    """
    from collections import OrderedDict

    docs: "OrderedDict[str, dict]" = OrderedDict()
    for record in records:
        doc_id = record.metadata.get("doc_id")
        if doc_id is None:
            continue
        if workspace_id is not None and record.metadata.get("workspace_id") != workspace_id:
            continue
        if doc_id not in docs:
            docs[doc_id] = {
                "doc_id": doc_id,
                "source_filename": record.metadata.get("source_filename"),
                "title": record.metadata.get("title")
                or record.metadata.get("source_filename"),
                "chunk_count": 0,
                "workspace_id": record.metadata.get("workspace_id"),
                "pages": set(),
            }
        entry = docs[doc_id]
        entry["chunk_count"] += 1
        page_number = record.metadata.get("page_number")
        if page_number is not None:
            entry["pages"].add(page_number)

    result: List[dict] = []
    for entry in docs.values():
        entry["pages"] = sorted(entry["pages"])
        result.append(entry)
    return result


def _chunk_records_to_dicts(
    records: List[VectorRecord], workspace_id: Optional[str] = None
) -> List[dict]:
    """Convert VectorRecords to source-reference chunk dicts.

    Optionally filters by workspace id stored in chunk metadata.
    """
    result: List[dict] = []
    for record in records:
        if workspace_id is not None and record.metadata.get("workspace_id") != workspace_id:
            continue
        result.append(
            {
                "chunk_id": record.id,
                "document_id": record.metadata.get("doc_id"),
                "doc_id": record.metadata.get("doc_id"),
                "chunk_index": record.metadata.get("chunk_index"),
                "text": record.text,
                "page_number": record.metadata.get("page_number"),
                "character_start": record.metadata.get("character_start"),
                "character_end": record.metadata.get("character_end"),
                "section_path": record.metadata.get("section_path"),
                "source_filename": record.metadata.get("source_filename"),
                "workspace_id": record.metadata.get("workspace_id"),
                "metadata": record.metadata,
            }
        )
    return result
