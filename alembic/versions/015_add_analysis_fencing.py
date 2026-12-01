"""Add analysis fencing and attempt ordering fields.

Revision ID: 015
Revises: 014
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "015"
down_revision = "014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "rfps",
        sa.Column(
            "current_attempt_id",
            postgresql.UUID(as_uuid=True),
            nullable=True,
        ),
    )
    op.add_column(
        "extraction_runs",
        sa.Column(
            "initiated_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("extraction_runs", "initiated_at")
    op.drop_column("rfps", "current_attempt_id")
