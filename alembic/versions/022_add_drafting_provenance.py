"""Add requirement-set provenance fields to drafting tables.

Revision ID: 022
Revises: 021
Create Date: 2026-12-18
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '022'
down_revision = '021'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # DraftGenerationRun provenance fields
    op.add_column(
        "draft_generation_runs",
        sa.Column(
            "requirement_set_item_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("requirement_set_items.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column(
        "draft_generation_runs",
        sa.Column("requirement_text_snapshot", sa.Text, nullable=True),
    )
    op.add_column(
        "draft_generation_runs",
        sa.Column(
            "requirement_set_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("requirement_sets.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column(
        "draft_generation_runs",
        sa.Column("requirement_set_version", sa.Integer, nullable=True),
    )
    op.create_index(
        "ix_draft_runs_req_set_item_id",
        "draft_generation_runs",
        ["requirement_set_item_id"],
    )
    op.create_index(
        "ix_draft_runs_req_set_id",
        "draft_generation_runs",
        ["requirement_set_id"],
    )

    # Make requirement_id nullable so user-added requirements (no Requirement
    # row) can produce draft runs.
    op.alter_column(
        "draft_generation_runs",
        "requirement_id",
        existing_type=postgresql.UUID(as_uuid=True),
        nullable=True,
    )

    # EvidenceRetrievalRun provenance fields
    op.add_column(
        "evidence_retrieval_runs",
        sa.Column(
            "requirement_set_item_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("requirement_set_items.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column(
        "evidence_retrieval_runs",
        sa.Column("requirement_text_snapshot", sa.Text, nullable=True),
    )
    op.create_index(
        "ix_evidence_runs_req_set_item_id",
        "evidence_retrieval_runs",
        ["requirement_set_item_id"],
    )

    op.alter_column(
        "evidence_retrieval_runs",
        "requirement_id",
        existing_type=postgresql.UUID(as_uuid=True),
        nullable=True,
    )

    # EvaluationRun set provenance fields
    op.add_column(
        "evaluation_runs",
        sa.Column(
            "requirement_set_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("requirement_sets.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column(
        "evaluation_runs",
        sa.Column("requirement_set_version", sa.Integer, nullable=True),
    )
    op.create_index(
        "ix_eval_runs_req_set_id",
        "evaluation_runs",
        ["requirement_set_id"],
    )


def downgrade() -> None:
    # Reverse in opposite order.

    op.drop_index("ix_eval_runs_req_set_id", table_name="evaluation_runs")
    op.drop_column("evaluation_runs", "requirement_set_version")
    op.drop_column("evaluation_runs", "requirement_set_id")

    op.drop_index("ix_evidence_runs_req_set_item_id", table_name="evidence_retrieval_runs")
    # Before restoring NOT NULL on requirement_id, verify no manual
    # requirements exist (NULL requirement_id).  Restoring NOT NULL would
    # fail if application-created manual requirement records exist.
    conn = op.get_bind()
    null_draft_rows = conn.execute(
        sa.text(
            "SELECT COUNT(*) FROM draft_generation_runs WHERE requirement_id IS NULL"
        )
    ).scalar()
    null_evidence_rows = conn.execute(
        sa.text(
            "SELECT COUNT(*) FROM evidence_retrieval_runs WHERE requirement_id IS NULL"
        )
    ).scalar()
    if null_draft_rows or null_evidence_rows:
        raise RuntimeError(
            "Cannot restore NOT NULL on requirement_id: "
            f"{null_draft_rows} draft run(s) and {null_evidence_rows} evidence run(s) "
            "have NULL requirement_id (user-added requirements with no Requirement row). "
            "Downgrade is unsupported once application-created manual requirement "
            "records exist. Do not delete user data to force a downgrade."
        )
    op.alter_column(
        "evidence_retrieval_runs",
        "requirement_id",
        existing_type=postgresql.UUID(as_uuid=True),
        nullable=False,
    )
    op.drop_column("evidence_retrieval_runs", "requirement_text_snapshot")
    op.drop_column("evidence_retrieval_runs", "requirement_set_item_id")

    op.drop_index("ix_draft_runs_req_set_id", table_name="draft_generation_runs")
    op.drop_index("ix_draft_runs_req_set_item_id", table_name="draft_generation_runs")
    op.alter_column(
        "draft_generation_runs",
        "requirement_id",
        existing_type=postgresql.UUID(as_uuid=True),
        nullable=False,
    )
    op.drop_column("draft_generation_runs", "requirement_set_version")
    op.drop_column("draft_generation_runs", "requirement_set_id")
    op.drop_column("draft_generation_runs", "requirement_text_snapshot")
    op.drop_column("draft_generation_runs", "requirement_set_item_id")
