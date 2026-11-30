"""Document lifecycle schema tests.

These tests verify the Document ORM model and Alembic migration 013 are
consistent without connecting to a database.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

from sqlalchemy import inspect as sa_inspect

from app.models.document import Document

LIFECYCLE_COLUMNS = [
    "lifecycle_status",
    "trashed_at",
    "retention_expires_at",
    "permanently_deleted_at",
]


def _document_columns():
    return {c.name: c for c in sa_inspect(Document).columns}


class TestDocumentLifecycleMapping:
    """The Document ORM model maps all four lifecycle fields."""

    def test_all_four_lifecycle_columns_are_mapped(self):
        cols = _document_columns()
        for name in LIFECYCLE_COLUMNS:
            assert name in cols, f"Document is missing mapped column {name}"

    def test_lifecycle_status_is_non_nullable_with_active_default(self):
        col = _document_columns()["lifecycle_status"]
        assert col.nullable is False
        assert col.default is not None
        assert col.server_default is not None

    def test_lifecycle_timestamps_are_nullable(self):
        for name in ("trashed_at", "retention_expires_at", "permanently_deleted_at"):
            col = _document_columns()[name]
            assert col.nullable is True, f"{name} should be nullable"
            assert col.default is None
            assert col.server_default is None

    def test_async_list_documents_predicate_resolves_to_mapped_attribute(self):
        """async_list_documents() filters on Document.lifecycle_status; it must
        be a mapped attribute or it raises AttributeError at query-build time."""
        assert hasattr(Document, "lifecycle_status")
        # The referenced column must be part of the mapped columns.
        assert "lifecycle_status" in _document_columns()


class TestMigration013Structure:
    """Migration 013 revision chain and operation structure."""

    def _load_migration(self):
        migrations_dir = Path(__file__).resolve().parents[1] / "alembic" / "versions"
        migration_path = migrations_dir / "013_add_document_lifecycle.py"
        spec = importlib.util.spec_from_file_location(
            "alembic_versions_013_add_document_lifecycle", migration_path
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_revision_chain_links_to_012(self):
        mod = self._load_migration()
        assert mod.revision == "013"
        assert mod.down_revision == "012"

    def test_upgrade_adds_columns_to_documents(self):
        mod = self._load_migration()
        source = inspect.getsource(mod.upgrade)
        for name in LIFECYCLE_COLUMNS:
            assert f'"{name}"' in source or f"'{name}'" in source, (
                f"upgrade() does not reference column {name}"
            )
        assert '"documents"' in source or "'documents'" in source
        # server_default active for existing rows.
        assert "server_default" in source
        assert "active" in source

    def test_downgrade_removes_only_new_columns(self):
        mod = self._load_migration()
        source = inspect.getsource(mod.downgrade)
        for name in LIFECYCLE_COLUMNS:
            assert "drop_column" in source
            assert name in source
        # Downgrade removes the index too.
        assert "drop_index" in source
        assert "ix_documents_lifecycle_status" in source
        # Downgrade must not touch the rfps table.
        assert "rfps" not in source
