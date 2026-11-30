"""Add RFP and evaluation run foundational models.

Revision ID: 012
Revises: 011
"""

import uuid

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "012"
down_revision = "011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "rfps",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column("title", sa.String(500), nullable=True),
        sa.Column("issuing_organization", sa.String(500), nullable=True),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=True, unique=True, index=True),
        sa.Column("status", sa.String(32), nullable=False, server_default="uploaded"),
        sa.Column("processing_status", sa.String(32), nullable=False, server_default="pending"),
        sa.Column("analysis_metadata", postgresql.JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("trashed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("retention_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("permanently_deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "evaluation_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False, index=True),
        sa.Column("rfp_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("rfps.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("status", sa.String(32), nullable=False, server_default="pending"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("model_metadata", postgresql.JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.add_column("requirements", sa.Column("rfp_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("rfps.id", ondelete="SET NULL"), nullable=True))
    op.create_index("ix_requirements_rfp_id", "requirements", ["rfp_id"])
    op.add_column("evidence_retrieval_runs", sa.Column("evaluation_run_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("evaluation_runs.id", ondelete="SET NULL"), nullable=True))
    op.create_index("ix_evidence_retrieval_runs_evaluation_run_id", "evidence_retrieval_runs", ["evaluation_run_id"])
    op.add_column("draft_generation_runs", sa.Column("evaluation_run_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("evaluation_runs.id", ondelete="SET NULL"), nullable=True))
    op.create_index("ix_draft_generation_runs_evaluation_run_id", "draft_generation_runs", ["evaluation_run_id"])


def downgrade() -> None:
    op.drop_index("ix_draft_generation_runs_evaluation_run_id", table_name="draft_generation_runs")
    op.drop_column("draft_generation_runs", "evaluation_run_id")
    op.drop_index("ix_evidence_retrieval_runs_evaluation_run_id", table_name="evidence_retrieval_runs")
    op.drop_column("evidence_retrieval_runs", "evaluation_run_id")
    op.drop_index("ix_requirements_rfp_id", table_name="requirements")
    op.drop_column("requirements", "rfp_id")
    op.drop_table("evaluation_runs")
    op.drop_table("rfps")
