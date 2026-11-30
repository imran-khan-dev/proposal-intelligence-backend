"""Add document lifecycle status and soft-delete timestamps.

Revision ID: 013
Revises: 012
"""

from alembic import op
import sqlalchemy as sa

revision = "013"
down_revision = "012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column(
            "lifecycle_status",
            sa.String(32),
            nullable=False,
            server_default="active",
        ),
    )
    op.add_column(
        "documents",
        sa.Column("trashed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("retention_expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("permanently_deleted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_documents_lifecycle_status", "documents", ["lifecycle_status"])


def downgrade() -> None:
    op.drop_index("ix_documents_lifecycle_status", table_name="documents")
    op.drop_column("documents", "permanently_deleted_at")
    op.drop_column("documents", "retention_expires_at")
    op.drop_column("documents", "trashed_at")
    op.drop_column("documents", "lifecycle_status")
