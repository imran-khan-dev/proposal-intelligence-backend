"""Architecture regression tests for the single-company deployment model.

The multi-workspace abstraction was removed: each installation serves one
company with its own database. These tests pin the invariants of that
model (no ``workspace_id`` anywhere in the ORM schema, API surface,
verification reasons, or vector-store API; ``doc_id`` globally unique).
"""

from __future__ import annotations

import importlib.util
import inspect
import pathlib

import pytest

from app.models.base import Base
from app.models.document import Document

BACKEND_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_no_model_has_workspace_id_column():
    offenders = [
        table.name for table in Base.metadata.sorted_tables
        if "workspace_id" in table.columns
    ]
    assert offenders == []


def test_document_doc_id_is_globally_unique():
    uniques = [
        (c.name, tuple(col.name for col in c.columns))
        for c in Document.__table__.constraints
        if c.__class__.__name__ == "UniqueConstraint"
    ]
    assert ("uq_documents_doc_id", ("doc_id",)) in uniques
    assert all(cols != ("workspace_id", "doc_id") for _name, cols in uniques)


def test_workspace_module_removed():
    assert importlib.util.find_spec("app.core.workspace") is None


def test_openapi_has_no_workspace_id():
    import main

    hits: list[str] = []

    def walk(node, where):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "workspace_id":
                    hits.append(where)
                walk(value, where)
        elif isinstance(node, list):
            for value in node:
                walk(value, where)

    for path, operations in main.app.openapi()["paths"].items():
        walk(operations, path)
    assert hits == []


def test_verification_has_no_workspace_reasons():
    from app.modules.drafting import verification

    assert not hasattr(verification, "REASON_WORKSPACE_UNKNOWN")
    assert not hasattr(verification, "REASON_WRONG_WORKSPACE")


def test_vector_store_api_has_no_workspace_parameters():
    from app.rag.stores.postgres_vector_store import PostgreSQLVectorStore

    for method_name in (
        "__init__", "add", "search", "delete_by_metadata", "clear", "count",
        "list_documents", "get_document", "get_document_chunks",
    ):
        params = inspect.signature(getattr(PostgreSQLVectorStore, method_name)).parameters
        assert "workspace_id" not in params, method_name


def test_migration_018_exists_with_duplicate_preflight():
    migration = BACKEND_ROOT / "alembic" / "versions" / "018_remove_workspace_id.py"
    assert migration.is_file()
    source = migration.read_text(encoding="utf-8")
    assert 'down_revision = "017"' in source
    assert "GROUP BY doc_id HAVING COUNT(*) > 1" in source
    assert "uq_documents_doc_id" in source


def test_no_workspace_env_configuration_in_app_code():
    """Production code must not reference the removed WORKSPACE_ID setting."""
    offenders = []
    for path in (BACKEND_ROOT / "app").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "WORKSPACE_ID" in text or "resolve_workspace_id" in text:
            offenders.append(str(path.relative_to(BACKEND_ROOT)))
    assert offenders == []
