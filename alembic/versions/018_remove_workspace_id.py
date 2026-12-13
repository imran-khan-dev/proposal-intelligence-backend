"""Remove workspace_id columns for the single-company deployment model.

Each installation serves exactly one company with its own database, so the
multi-workspace isolation column is obsolete.  This revision:

- Fails fast if ``documents.doc_id`` contains duplicates (the new uniqueness
  constraint on ``doc_id`` alone would otherwise fail opaquely, and silently
  merging distinct documents would lose data).
- Drops ``uq_documents_workspace_doc_id`` where present (present only on
  databases created from ORM metadata; migration-history databases may not
  have it).
- Drops all ``workspace_id`` indexes and columns on the nine affected
  tables.
- Adds ``uq_documents_doc_id`` so ``doc_id`` is globally unique, matching
  the SQLAlchemy model.

Downgrade re-adds ``workspace_id`` populated with the historical default
workspace UUID (per-row legacy values were dropped by the upgrade and
cannot be restored), recreates the per-table indexes, and restores the
``(workspace_id, doc_id)`` unique constraint.

Revision ID: 018
Revises: 017
Create Date: 2026-12-12
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = "018"
down_revision = "017"
branch_labels = None
depends_on = None

# Historical default workspace UUID (previously app.core.workspace fallback).
_LEGACY_DEFAULT_WORKSPACE_ID = "550e8400-e29b-41d4-a716-446655440000"

# (table, index_name, nullable) for every workspace_id column/index.
_WORKSPACE_COLUMNS = (
    ("documents", "ix_documents_workspace_id", False),
    ("document_chunks", "ix_document_chunks_workspace_id", True),
    ("extraction_runs", "ix_extraction_runs_workspace_id", False),
    ("requirements", "ix_requirements_workspace_id", False),
    ("evidence_retrieval_runs", "ix_evidence_retrieval_runs_workspace_id", False),
    ("evidence_records", "ix_evidence_records_workspace_id", False),
    ("draft_generation_runs", "ix_draft_generation_runs_workspace_id", False),
    ("rfps", "ix_rfps_workspace_id", False),
    ("evaluation_runs", "ix_evaluation_runs_workspace_id", False),
)

_OLD_UNIQUE = "uq_documents_workspace_doc_id"
_NEW_UNIQUE = "uq_documents_doc_id"


def _inspector():
    return sa.inspect(op.get_bind())


def _column_names(inspector, table):
    return {col["name"] for col in inspector.get_columns(table)}


def _index_names(inspector, table):
    return {idx["name"] for idx in inspector.get_indexes(table)}


def _unique_names(inspector, table):
    return {con["name"] for con in inspector.get_unique_constraints(table)}


def _preflight_duplicate_doc_ids(bind) -> None:
    """Fail before any DDL if doc_id alone is not unique."""
    rows = bind.execute(
        sa.text(
            "SELECT doc_id, COUNT(*) AS n FROM documents "
            "GROUP BY doc_id HAVING COUNT(*) > 1 ORDER BY doc_id LIMIT 20"
        )
    ).all()
    if rows:
        preview = ", ".join(f"{doc_id} (x{n})" for doc_id, n in rows)
        raise RuntimeError(
            "Migration 018 aborted: duplicate documents.doc_id values exist "
            f"and would violate the new unique constraint: {preview}. "
            "Resolve duplicates manually before upgrading; no changes were made."
        )


def upgrade() -> None:
    bind = op.get_bind()
    inspector = _inspector()

    if "workspace_id" not in _column_names(inspector, "documents"):
        raise RuntimeError(
            "Migration 018 aborted: documents.workspace_id not found; "
            "run migrations from revision 017 first."
        )

    _preflight_duplicate_doc_ids(bind)

    inspector = _inspector()
    if _OLD_UNIQUE in _unique_names(inspector, "documents"):
        op.drop_constraint(_OLD_UNIQUE, "documents", type_="unique")

    for table, index_name, _nullable in _WORKSPACE_COLUMNS:
        inspector = _inspector()
        if index_name in _index_names(inspector, table):
            op.drop_index(index_name, table_name=table)
        if "workspace_id" in _column_names(inspector, table):
            op.drop_column(table, "workspace_id")

    if _NEW_UNIQUE not in _unique_names(_inspector(), "documents"):
        op.create_unique_constraint(_NEW_UNIQUE, "documents", ["doc_id"])


def downgrade() -> None:
    inspector = _inspector()
    if _NEW_UNIQUE in _unique_names(inspector, "documents"):
        op.drop_constraint(_NEW_UNIQUE, "documents", type_="unique")

    for table, index_name, nullable in reversed(_WORKSPACE_COLUMNS):
        inspector = _inspector()
        if "workspace_id" in _column_names(inspector, table):
            continue
        op.add_column(
            table,
            sa.Column(
                "workspace_id",
                postgresql.UUID(as_uuid=True),
                nullable=True,
                server_default=sa.text(f"'{_LEGACY_DEFAULT_WORKSPACE_ID}'::uuid"),
            ),
        )
        if not nullable:
            op.alter_column(
                table,
                "workspace_id",
                existing_type=postgresql.UUID(as_uuid=True),
                nullable=False,
                server_default=sa.text(f"'{_LEGACY_DEFAULT_WORKSPACE_ID}'::uuid"),
            )
        op.create_index(index_name, table, ["workspace_id"], unique=False)

    if _OLD_UNIQUE not in _unique_names(_inspector(), "documents"):
        op.create_unique_constraint(
            _OLD_UNIQUE, "documents", ["workspace_id", "doc_id"]
        )
