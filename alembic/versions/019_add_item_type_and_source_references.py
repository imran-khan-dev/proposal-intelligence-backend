"""Add item_type and source_references columns to requirements table.

Revision ID: 019
Revises: 018
Create Date: 2026-12-17
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '019'
down_revision = '018'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        'requirements',
        sa.Column('item_type', sa.String(length=64), nullable=True),
    )
    op.add_column(
        'requirements',
        sa.Column(
            'source_references',
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default='[]',
        ),
    )


def downgrade() -> None:
    op.drop_column('requirements', 'source_references')
    op.drop_column('requirements', 'item_type')
