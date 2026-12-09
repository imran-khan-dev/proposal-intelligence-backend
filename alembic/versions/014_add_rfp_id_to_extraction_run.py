"""Add rfp_id to extraction_runs table.

Revision ID: 014
Revises: 013
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "014"
down_revision = "013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "extraction_runs",
        sa.Column(
            "rfp_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("rfps.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.create_index("ix_extraction_runs_rfp_id", "extraction_runs", ["rfp_id"])


def downgrade() -> None:
    op.drop_index("ix_extraction_runs_rfp_id", table_name="extraction_runs")
    op.drop_column("extraction_runs", "rfp_id")
