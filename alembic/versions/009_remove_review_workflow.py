"""Remove the human review workflow from drafting.

Renames draft_generation_runs.reviewer_edited_answer -> edited_answer
(preserving any values already stored there, e.g. manually edited answers),
drops the remaining M4.1 review columns, and drops the M4.2
review_audit_events table.

This migration is safe to run whether or not migrations 007 and 008 have
been applied: every change is guarded by an existence check, so the
upgrade (and its reverse, the downgrade) is idempotent. Previously applied
migrations 007 and 008 are intentionally left untouched.

Revision ID: 009
Revises: 008
Create Date: 2026-11-28
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '009'
down_revision = '008'
branch_labels = None
depends_on = None

_REVIEW_COLUMNS = (
    "review_status",
    "reviewer_compliance_status",
    "reviewer_compliance_rationale",
    "reviewer_comment",
    "citation_reviews",
    "reviewed_at",
    "reviewer_workspace_id",
)

_AUDIT_INDEXES = (
    "ix_review_audit_events_draft_run_id",
    "ix_review_audit_events_requirement_id",
    "ix_review_audit_events_workspace_id",
)


def _table_columns(table: str) -> set[str]:
    bind = op.get_bind()
    inspector = inspect(bind)
    return {column["name"] for column in inspector.get_columns(table)}


def _has_table(table: str) -> bool:
    bind = op.get_bind()
    inspector = inspect(bind)
    return inspector.has_table(table)


def upgrade() -> None:
    existing = _table_columns("draft_generation_runs")

    # Rename reviewer_edited_answer -> edited_answer, preserving any values
    # already stored (manually edited answers written before this migration).
    if "reviewer_edited_answer" in existing:
        op.alter_column(
            "draft_generation_runs",
            "reviewer_edited_answer",
            new_column_name="edited_answer",
        )
    elif "edited_answer" not in existing:
        op.add_column(
            "draft_generation_runs",
            sa.Column("edited_answer", sa.Text(), nullable=True),
        )

    # Drop the remaining M4.1 review columns (no-ops if already absent).
    for column in _REVIEW_COLUMNS:
        if column in existing:
            op.drop_column("draft_generation_runs", column)

    # Drop the M4.2 review audit table if it exists.
    if _has_table("review_audit_events"):
        for index in _AUDIT_INDEXES:
            try:
                op.drop_index(index, table_name="review_audit_events")
            except Exception:
                # Index may already be absent; continue dropping the table.
                pass
        op.drop_table("review_audit_events")


def downgrade() -> None:
    existing = _table_columns("draft_generation_runs")

    # Reverse the column rename: edited_answer -> reviewer_edited_answer.
    if "edited_answer" in existing:
        op.alter_column(
            "draft_generation_runs",
            "edited_answer",
            new_column_name="reviewer_edited_answer",
        )

    # Re-add the M4.1 review columns (nullable, matching 007) when absent.
    for column_def in (
        sa.Column("review_status", sa.String(length=32), nullable=True),
        sa.Column("reviewer_compliance_status", sa.String(length=32), nullable=True),
        sa.Column("reviewer_compliance_rationale", sa.Text(), nullable=True),
        sa.Column("reviewer_comment", sa.Text(), nullable=True),
        sa.Column(
            "citation_reviews",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "reviewer_workspace_id", postgresql.UUID(as_uuid=True), nullable=True
        ),
    ):
        if column_def.name not in existing:
            op.add_column("draft_generation_runs", column_def)

    # Recreate the M4.2 review audit table if it does not exist (matching 008).
    if not _has_table("review_audit_events"):
        op.create_table(
            "review_audit_events",
            sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
            sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
            sa.Column("requirement_id", postgresql.UUID(as_uuid=True), nullable=False),
            sa.Column("draft_run_id", postgresql.UUID(as_uuid=True), nullable=False),
            sa.Column("previous_review_status", sa.String(length=32), nullable=True),
            sa.Column("review_status", sa.String(length=32), nullable=False),
            sa.Column("decision", sa.String(length=32), nullable=False),
            sa.Column("reviewer_edited_answer", sa.Text(), nullable=True),
            sa.Column("reviewer_compliance_status", sa.String(length=32), nullable=True),
            sa.Column("reviewer_compliance_rationale", sa.Text(), nullable=True),
            sa.Column("reviewer_comment", sa.Text(), nullable=False),
            sa.Column(
                "citation_reviews",
                postgresql.JSONB(astext_type=sa.Text()),
                nullable=False,
                server_default="[]",
            ),
            sa.Column(
                "reviewed_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
            sa.Column(
                "reviewer_workspace_id", postgresql.UUID(as_uuid=True), nullable=False
            ),
            sa.ForeignKeyConstraint(
                ["draft_run_id"], ["draft_generation_runs.id"], ondelete="RESTRICT"
            ),
            sa.ForeignKeyConstraint(
                ["requirement_id"], ["requirements.id"], ondelete="RESTRICT"
            ),
            sa.PrimaryKeyConstraint("id"),
        )
        for index_name, columns in (
            ("ix_review_audit_events_workspace_id", ["workspace_id"]),
            ("ix_review_audit_events_requirement_id", ["requirement_id"]),
            ("ix_review_audit_events_draft_run_id", ["draft_run_id"]),
        ):
            op.create_index(index_name, "review_audit_events", columns, unique=False)
