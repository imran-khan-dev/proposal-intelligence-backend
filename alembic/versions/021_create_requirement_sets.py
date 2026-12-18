"""Create requirement_sets and requirement_set_items tables.

Revision ID: 021
Revises: 020
Create Date: 2026-12-18
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '021'
down_revision = '020'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "requirement_sets",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "rfp_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("rfps.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("version", sa.Integer, nullable=False),
        sa.Column(
            "is_active",
            sa.Boolean,
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "source_extraction_run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("extraction_runs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "item_count",
            sa.Integer,
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "backfilled_by_migration",
            sa.Boolean,
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "rfp_id",
            "version",
            name="uq_requirement_set_rfp_version",
        ),
    )
    op.create_index("ix_requirement_sets_rfp_id", "requirement_sets", ["rfp_id"])

    # Partial unique index: exactly one active RequirementSet per RFP.
    op.execute(
        """
        CREATE UNIQUE INDEX uq_rfp_active_requirement_set
        ON requirement_sets (rfp_id)
        WHERE is_active = true;
        """
    )

    op.create_table(
        "requirement_set_items",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "requirement_set_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("requirement_sets.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("requirement_key", sa.String(255), nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("modality", sa.String(32), nullable=False),
        sa.Column("category", sa.String(64), nullable=False),
        sa.Column("item_type", sa.String(64), nullable=True),
        sa.Column(
            "source_references",
            postgresql.JSONB,
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column("origin", sa.String(16), nullable=False),
        sa.Column(
            "source_requirement_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("requirements.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
        sa.Column(
            "position",
            sa.Integer,
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "is_deleted",
            sa.Boolean,
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "requirement_set_id",
            "requirement_key",
            name="uq_requirement_set_item_set_key",
        ),
        sa.CheckConstraint(
            "origin IN ('ai_extracted', 'user_added')",
            name="ck_requirement_set_item_origin",
        ),
    )
    op.create_index(
        "ix_requirement_set_items_set_id",
        "requirement_set_items",
        ["requirement_set_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_requirement_set_items_set_id", table_name="requirement_set_items"
    )
    op.drop_table("requirement_set_items")
    op.execute("DROP INDEX IF EXISTS uq_rfp_active_requirement_set")
    op.drop_index("ix_requirement_sets_rfp_id", table_name="requirement_sets")
    op.drop_table("requirement_sets")
