"""Unit tests for the document ingestion controller.

The service layer and store are mocked so no database, network, or API key is
required. Covers format validation, PDF/TXT/MD ingestion, empty/invalid
documents, and workspace scoping at the controller boundary.
"""

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, UploadFile

TEST_WS = uuid.UUID("550e8400-e29b-41d4-a716-446655440001")
TEST_WS_STR = str(TEST_WS)
TEST_WS_B = uuid.UUID("550e8400-e29b-41d4-a716-446655440002")
TEST_WS_B_STR = str(TEST_WS_B)


def is_valid_uuid(val: str) -> bool:
    """Check if a string is a valid UUID."""
    try:
        uuid.UUID(val)
        return True
    except ValueError:
        return False


from app.modules.documents.controller import (
    get_document_chunks_controller,
    get_document_controller,
    ingest_document_controller,
    ingest_documents_controller,
    list_documents_controller,
    permanently_delete_document_controller,
    restore_document_controller,
    trash_document_controller,
)


class TestBulkIngestDocumentsController:
    def _run(self, coro):
        return asyncio.run(coro)

    def test_multiple_successful_files(self):
        store = MagicMock()
        embedder = MagicMock()
        f1 = _make_upload_file("a.txt", b"alpha content", "text/plain")
        f2 = _make_upload_file("b.txt", b"beta content", "text/plain")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ), patch(
            "app.modules.documents.controller.ingest_document_from_text",
            new=AsyncMock(return_value=2),
        ):
            resp = self._run(ingest_documents_controller([f1, f2]))

        assert len(resp.results) == 2
        assert [r.status for r in resp.results] == ["completed", "completed"]
        assert resp.results[0].filename == "a.txt"
        assert resp.results[1].filename == "b.txt"
        assert is_valid_uuid(resp.results[0].doc_id)
        assert is_valid_uuid(resp.results[1].doc_id)
        assert resp.results[0].doc_id != resp.results[1].doc_id
        assert [r.chunk_count for r in resp.results] == [2, 2]

    def test_failure_does_not_block_subsequent_files(self):
        store = MagicMock()
        embedder = MagicMock()
        f1 = _make_upload_file("bad.txt", b"bad content", "text/plain")
        f2 = _make_upload_file("good.txt", b"good content", "text/plain")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ), patch(
            "app.modules.documents.controller.ingest_document_from_text",
            new=AsyncMock(side_effect=[RuntimeError("boom"), 3]),
        ):
            resp = self._run(ingest_documents_controller([f1, f2]))

        assert resp.results[0].status == "failed"
        assert resp.results[0].error is not None
        assert resp.results[1].status == "completed"
        assert resp.results[1].chunk_count == 3

    def test_invalid_extension_and_empty_file_reported(self):
        store = MagicMock()
        embedder = MagicMock()
        f1 = _make_upload_file("image.png", b"\x89PNG", "image/png")
        f2 = _make_upload_file("empty.txt", b"", "text/plain")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ):
            resp = self._run(ingest_documents_controller([f1, f2]))

        assert resp.results[0].status == "failed"
        assert resp.results[0].doc_id is None
        assert resp.results[1].status == "failed"
        assert resp.results[1].doc_id is None

    def test_all_files_closed_on_success_and_failure(self):
        store = MagicMock()
        embedder = MagicMock()
        f1 = _make_upload_file("a.txt", b"alpha", "text/plain")
        f2 = _make_upload_file("b.txt", b"beta", "text/plain")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ), patch(
            "app.modules.documents.controller.ingest_document_from_text",
            new=AsyncMock(side_effect=[RuntimeError("boom"), 1]),
        ):
            self._run(ingest_documents_controller([f1, f2]))

        assert f1.close.await_count == 1
        assert f2.close.await_count == 1

    def test_single_file_mode_still_works(self):
        store = MagicMock()
        embedder = MagicMock()
        file = _make_upload_file("notes.txt", b"hello notes content", "text/plain")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ), patch(
            "app.modules.documents.controller.ingest_document_from_text",
            new=AsyncMock(return_value=3),
        ):
            resp = self._run(ingest_document_controller(file))

        assert is_valid_uuid(resp.doc_id)
        assert resp.chunk_count == 3


class TestIngestRouteValidation:
    def _run(self, coro):
        return asyncio.run(coro)

    def test_neither_parameter(self):
        from app.modules.documents.route import ingest_document_route

        with pytest.raises(HTTPException) as exc_info:
            self._run(ingest_document_route(file=None, files=None))
        assert exc_info.value.status_code == 400

    def test_both_parameters(self):
        from app.modules.documents.route import ingest_document_route

        f1 = _make_upload_file("a.txt", b"a", "text/plain")
        f2 = _make_upload_file("b.txt", b"b", "text/plain")
        with pytest.raises(HTTPException) as exc_info:
            self._run(ingest_document_route(file=f1, files=[f2]))
        assert exc_info.value.status_code == 400

    def test_empty_files_list(self):
        from app.modules.documents.route import ingest_document_route

        with pytest.raises(HTTPException) as exc_info:
            self._run(ingest_document_route(file=None, files=[]))
        assert exc_info.value.status_code == 400


def _make_upload_file(filename: str, content: bytes, content_type: str):
    mock = MagicMock(spec=UploadFile)
    mock.filename = filename
    mock.content_type = content_type
    mock.read = AsyncMock(return_value=content)
    mock.close = AsyncMock()
    return mock


class TestIngestDocumentController:
    def _run(self, coro):
        return asyncio.run(coro)

    def test_ingest_txt(self):
        store = MagicMock()
        embedder = MagicMock()
        file = _make_upload_file("notes.txt", b"hello notes content", "text/plain")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ), patch(
            "app.modules.documents.controller.ingest_document_from_text",
            new=AsyncMock(return_value=3),
        ) as ingest_mock:
            resp = self._run(
                ingest_document_controller(file, )
            )

        assert is_valid_uuid(resp.doc_id)
        assert resp.chunk_count == 3
        kwargs = ingest_mock.call_args.kwargs
        assert kwargs["text"] == "hello notes content"
        assert is_valid_uuid(kwargs["doc_id"])
        assert kwargs["source_filename"] == "notes.txt"
        assert kwargs["pages"] is None

    def test_ingest_md(self):
        store = MagicMock()
        embedder = MagicMock()
        file = _make_upload_file("policy.md", b"# Policy\n\nBe safe.", "text/markdown")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ), patch(
            "app.modules.documents.controller.ingest_document_from_text",
            new=AsyncMock(return_value=2),
        ) as ingest_mock:
            resp = self._run(ingest_document_controller(file))

        assert is_valid_uuid(resp.doc_id)
        kwargs = ingest_mock.call_args.kwargs
        assert kwargs["text"] == "# Policy\n\nBe safe."
        assert is_valid_uuid(kwargs["doc_id"])
        assert kwargs["pages"] is None

    def test_ingest_pdf_passes_pages_through(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from fixtures.pdfgen import build_pdf

        store = MagicMock()
        embedder = MagicMock()
        pdf_bytes = build_pdf([["page one text"], ["page two text"]])
        file = _make_upload_file("r.pdf", pdf_bytes, "application/pdf")

        def fake_resolve():
            return (store, embedder)

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            side_effect=fake_resolve,
        ), patch(
            "app.modules.documents.controller.ingest_document_from_text",
            new=AsyncMock(return_value=2),
        ) as ingest_mock:
            resp = self._run(ingest_document_controller(file, ))

        assert is_valid_uuid(resp.doc_id)
        kwargs = ingest_mock.call_args.kwargs
        assert kwargs["pages"] is not None
        assert len(kwargs["pages"]) == 2
        assert kwargs["pages"][0]["page_number"] == 1
        assert "page one text" in kwargs["pages"][0]["text"]
        assert kwargs["source_filename"] == "r.pdf"

    def test_ingest_unsupported_type_rejected(self):
        store = MagicMock()
        embedder = MagicMock()
        file = _make_upload_file("image.png", b"\x89PNG", "image/png")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ):
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(ingest_document_controller(file))
        assert exc_info.value.status_code == 415

    def test_ingest_empty_pdf_rejected(self):
        store = MagicMock()
        embedder = MagicMock()
        file = _make_upload_file("empty.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ):
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(ingest_document_controller(file))
        assert exc_info.value.status_code == 422

    def test_ingest_empty_file_rejected(self):
        store = MagicMock()
        embedder = MagicMock()
        file = _make_upload_file("empty.txt", b"", "text/plain")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ):
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(ingest_document_controller(file))
        assert exc_info.value.status_code == 400


class TestListDocumentsController:
    def test_list_documents(self):
        store = MagicMock()
        expected = [
            {"doc_id": "doc-a", "source_filename": "a.txt", "source_type": "company_knowledge", "chunk_count": 2, "pages": [1]}
        ]
        with patch(
            "app.modules.documents.controller.get_vector_store", return_value=store
        ), patch(
            "app.modules.documents.controller.list_documents",
            new=AsyncMock(return_value=expected),
        ):
            resp = asyncio.run(list_documents_controller())

        assert len(resp.documents) == 1
        assert resp.documents[0].doc_id == "doc-a"
        assert resp.documents[0].source_type == "company_knowledge"


class TestGetDocumentController:
    def test_get_document_found(self):
        store = MagicMock()
        expected = {"doc_id": "doc-a", "source_filename": "a.txt", "chunk_count": 2}
        with patch(
            "app.modules.documents.controller.get_vector_store", return_value=store
        ), patch(
            "app.modules.documents.controller.get_document",
            new=AsyncMock(return_value=expected),
        ):
            doc = asyncio.run(get_document_controller("doc-a", ))
        assert doc["doc_id"] == "doc-a"

    def test_get_document_not_found(self):
        store = MagicMock()
        with patch(
            "app.modules.documents.controller.get_vector_store", return_value=store
        ), patch(
            "app.modules.documents.controller.get_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(get_document_controller("missing"))
        assert exc_info.value.status_code == 404


class TestGetDocumentChunksController:
    def test_get_chunks(self):
        store = MagicMock()
        expected = [
            {
                "chunk_id": "doc-a_chunk_0",
                "document_id": "doc-a",
                "doc_id": "doc-a",
                "chunk_index": 0,
                "text": "chunk one",
                "page_number": 1,
                "character_start": 0,
                "character_end": 7,
                "source_filename": "a.txt",
                "metadata": {},
            }
        ]
        with patch(
            "app.modules.documents.controller.get_vector_store", return_value=store
        ), patch(
            "app.modules.documents.controller.get_document_chunks",
            new=AsyncMock(return_value=expected),
        ):
            resp = asyncio.run(get_document_chunks_controller("doc-a"))
        assert len(resp.chunks) == 1
        assert resp.chunks[0].chunk_id == "doc-a_chunk_0"
        assert resp.chunks[0].page_number == 1


class TestTrashDocumentController:
    def _run(self, coro):
        return asyncio.run(coro)

    def test_trash_success(self):
        expected = {
            "doc_id": "doc-a",
            "trashed": True,
            "lifecycle_status": "trashed",
            "trashed_at": "2026-01-01T00:00:00+00:00",
            "retention_expires_at": "2026-01-31T00:00:00+00:00",
            }
        with patch(
            "app.modules.documents.controller.trash_document",
            new=AsyncMock(return_value=expected),
        ):
            resp = self._run(
                trash_document_controller("doc-a", )
            )

        assert resp.doc_id == "doc-a"
        assert resp.trashed is True
        assert resp.lifecycle_status == "trashed"

    def test_trash_not_found(self):
        with patch(
            "app.modules.documents.controller.trash_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(trash_document_controller("missing", ))
        assert exc_info.value.status_code == 404

    def test_trash_rfp_backed_company_document(self):
        # A company_knowledge document backed by an Rfp row causes the service
        # to return None (ineligible). The endpoint returns 404 without
        # exposing *why* the document was rejected.
        with patch(
            "app.modules.documents.controller.trash_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(trash_document_controller("doc-a", ))
        assert exc_info.value.status_code == 404
        detail = str(exc_info.value.detail).lower()
        assert "rfp" not in detail
        assert "ineligible" not in detail
        assert "not eligible" not in detail

    def test_trash_cross_workspace(self):
        # Service returns None for wrong workspace (ineligible), same as not found.
        with patch(
            "app.modules.documents.controller.trash_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(trash_document_controller("doc-a", ))
        assert exc_info.value.status_code == 404

    def test_trash_already_trashed(self):
        expected = {
            "doc_id": "doc-a",
            "trashed": False,
            "lifecycle_status": "trashed",
            "trashed_at": "2026-01-01T00:00:00+00:00",
            "retention_expires_at": "2026-01-31T00:00:00+00:00",
            }
        with patch(
            "app.modules.documents.controller.trash_document",
            new=AsyncMock(return_value=expected),
        ):
            resp = self._run(
                trash_document_controller("doc-a", )
            )

        assert resp.doc_id == "doc-a"
        assert resp.trashed is False
        assert resp.lifecycle_status == "trashed"

    def test_trash_service_error(self):
        with patch(
            "app.modules.documents.controller.trash_document",
            new=AsyncMock(side_effect=RuntimeError("db down")),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(trash_document_controller("doc-a", ))
        assert exc_info.value.status_code == 500


class TestRestoreDocumentController:
    def _run(self, coro):
        return asyncio.run(coro)

    def test_restore_success(self):
        expected = {
            "doc_id": "doc-a",
            "restored": True,
            "lifecycle_status": "active",
            "trashed_at": None,
            "retention_expires_at": None,
            "permanently_deleted_at": None,
            }
        with patch(
            "app.modules.documents.controller.restore_document",
            new=AsyncMock(return_value=expected),
        ):
            resp = self._run(
                restore_document_controller("doc-a", )
            )

        assert resp.doc_id == "doc-a"
        assert resp.restored is True
        assert resp.lifecycle_status == "active"

    def test_restore_already_active(self):
        expected = {
            "doc_id": "doc-a",
            "restored": False,
            "lifecycle_status": "active",
            "trashed_at": None,
            "retention_expires_at": None,
            "permanently_deleted_at": None,
            }
        with patch(
            "app.modules.documents.controller.restore_document",
            new=AsyncMock(return_value=expected),
        ):
            resp = self._run(
                restore_document_controller("doc-a", )
            )

        assert resp.doc_id == "doc-a"
        assert resp.restored is False
        assert resp.lifecycle_status == "active"

    def test_restore_not_found(self):
        with patch(
            "app.modules.documents.controller.restore_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(
                    restore_document_controller("missing", )
                )
        assert exc_info.value.status_code == 404

    def test_restore_cross_workspace(self):
        with patch(
            "app.modules.documents.controller.restore_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(
                    restore_document_controller(
                        "doc-a", 
                    )
                )
        assert exc_info.value.status_code == 404

    def test_restore_rfp_backed_company_document(self):
        with patch(
            "app.modules.documents.controller.restore_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(
                    restore_document_controller(
                        "doc-a", 
                    )
                )
        assert exc_info.value.status_code == 404
        detail = str(exc_info.value.detail).lower()
        assert "rfp" not in detail
        assert "ineligible" not in detail

    def test_restore_permanently_deleted_document(self):
        with patch(
            "app.modules.documents.controller.restore_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(
                    restore_document_controller(
                        "doc-permanently-deleted", 
                    )
                )
        assert exc_info.value.status_code == 404

    def test_restore_service_error(self):
        with patch(
            "app.modules.documents.controller.restore_document",
            new=AsyncMock(side_effect=RuntimeError("db down")),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(
                    restore_document_controller("doc-a", )
                )
        assert exc_info.value.status_code == 500


class TestPermanentlyDeleteDocumentController:
    def _run(self, coro):
        return asyncio.run(coro)

    def test_permanent_delete_success(self):
        expected = {
            "doc_id": "doc-a",
            "deleted": True,
            }
        with patch(
            "app.modules.documents.controller.permanently_delete_document",
            new=AsyncMock(return_value=expected),
        ):
            resp = self._run(
                permanently_delete_document_controller(
                    "doc-a", 
                )
            )

        assert resp.doc_id == "doc-a"
        assert resp.deleted is True

    def test_permanent_delete_not_found(self):
        with patch(
            "app.modules.documents.controller.permanently_delete_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(
                    permanently_delete_document_controller(
                        "missing", 
                    )
                )
        assert exc_info.value.status_code == 404

    def test_permanent_delete_cross_workspace(self):
        with patch(
            "app.modules.documents.controller.permanently_delete_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(
                    permanently_delete_document_controller(
                        "doc-a", 
                    )
                )
        assert exc_info.value.status_code == 404

    def test_permanent_delete_rfp_backed_document(self):
        with patch(
            "app.modules.documents.controller.permanently_delete_document",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(
                    permanently_delete_document_controller(
                        "doc-a", 
                    )
                )
        assert exc_info.value.status_code == 404
        detail = str(exc_info.value.detail).lower()
        assert "rfp" not in detail

    def test_permanent_delete_service_error(self):
        with patch(
            "app.modules.documents.controller.permanently_delete_document",
            new=AsyncMock(side_effect=RuntimeError("db down")),
        ):
            with pytest.raises(HTTPException) as exc_info:
                self._run(
                    permanently_delete_document_controller(
                        "doc-a", 
                    )
                )
        assert exc_info.value.status_code == 500


class TestIngestSourceTypeClassification:
    """Regression tests for document upload source_type classification.

    Ordinary company-document uploads must create documents with
    source_type="company_knowledge". First-class RFP uploads must continue
    creating source_type="rfp" backing documents.
    """

    def _run(self, coro):
        return asyncio.run(coro)

    def test_ordinary_upload_creates_company_knowledge_document(self):
        """Ordinary document upload via controller creates company_knowledge document."""
        store = MagicMock()
        embedder = MagicMock()
        file = _make_upload_file("policy.txt", b"Company policy content", "text/plain")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ), patch(
            "app.modules.documents.controller.ingest_document_from_text",
            new=AsyncMock(return_value=3),
        ) as ingest_mock:
            resp = self._run(
                ingest_document_controller(file, )
            )

        assert is_valid_uuid(resp.doc_id)
        kwargs = ingest_mock.call_args.kwargs
        assert kwargs["source_type"] == "company_knowledge", (
            f"Expected source_type='company_knowledge', got {kwargs['source_type']}"
        )

    def test_ordinary_upload_md_creates_company_knowledge_document(self):
        """Ordinary MD upload creates company_knowledge document."""
        store = MagicMock()
        embedder = MagicMock()
        file = _make_upload_file("guide.md", b"# Guide\n\nContent here.", "text/markdown")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ), patch(
            "app.modules.documents.controller.ingest_document_from_text",
            new=AsyncMock(return_value=2),
        ) as ingest_mock:
            resp = self._run(ingest_document_controller(file))

        assert is_valid_uuid(resp.doc_id)
        kwargs = ingest_mock.call_args.kwargs
        assert kwargs["source_type"] == "company_knowledge"

    def test_ordinary_upload_pdf_creates_company_knowledge_document(self):
        """Ordinary PDF upload creates company_knowledge document."""
        store = MagicMock()
        embedder = MagicMock()
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from fixtures.pdfgen import build_pdf

        pdf_bytes = build_pdf([["page one text"], ["page two text"]])
        file = _make_upload_file("manual.pdf", pdf_bytes, "application/pdf")

        with patch(
            "app.modules.documents.controller._resolve_store_and_embedder",
            return_value=(store, embedder),
        ), patch(
            "app.modules.documents.controller.ingest_document_from_text",
            new=AsyncMock(return_value=2),
        ) as ingest_mock:
            resp = self._run(ingest_document_controller(file, ))

        assert is_valid_uuid(resp.doc_id)
        kwargs = ingest_mock.call_args.kwargs
        assert kwargs["source_type"] == "company_knowledge"
        assert kwargs["pages"] is not None


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
