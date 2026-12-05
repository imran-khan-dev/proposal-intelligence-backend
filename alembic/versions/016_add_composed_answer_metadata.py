"""Add composed answer metadata to draft generation runs.

Revision ID: 016
Revises: 015
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "016"
down_revision = "015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("draft_generation_runs", sa.Column("composed_answer", sa.Text(), nullable=True))
    op.add_column("draft_generation_runs", sa.Column("composed_segments", postgresql.JSONB(), nullable=True))
    op.add_column("draft_generation_runs", sa.Column("integrity", sa.String(32), nullable=True))
    op.add_column("draft_generation_runs", sa.Column("excluded_claims", postgresql.JSONB(), nullable=True))
    op.add_column("draft_generation_runs", sa.Column("review_notes", postgresql.JSONB(), nullable=True))
    op.add_column("draft_generation_runs", sa.Column("claim_semantic_results", postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("draft_generation_runs", "claim_semantic_results")
    op.drop_column("draft_generation_runs", "review_notes")
    op.drop_column("draft_generation_runs", "excluded_claims")
    op.drop_column("draft_generation_runs", "integrity")
    op.drop_column("draft_generation_runs", "composed_segments")
    op.drop_column("draft_generation_runs", "composed_answer")
