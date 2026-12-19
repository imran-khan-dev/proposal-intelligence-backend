"""Make requirement page_number and character offsets nullable.

Revision ID: 020
Revises: 019
Create Date: 2026-12-17
"""

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = '020'
down_revision = '019'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Allow NULL page numbers and character offsets so requirements with
    # unknown source attribution can be persisted.
    op.alter_column(
        'requirements',
        'page_number',
        existing_type=sa.Integer(),
        nullable=True,
    )
    op.alter_column(
        'requirements',
        'character_start',
        existing_type=sa.Integer(),
        nullable=True,
    )
    op.alter_column(
        'requirements',
        'character_end',
        existing_type=sa.Integer(),
        nullable=True,
    )


def downgrade() -> None:
    # Restore NOT NULL.  Must fail clearly if any existing rows have NULL
    # page numbers, because we cannot safely invent page numbers for them.
    conn = op.get_bind()

    # Check for NULL page_number rows.
    null_page_rows = conn.execute(
        sa.text("SELECT COUNT(*) FROM requirements WHERE page_number IS NULL")
    ).scalar()
    if null_page_rows:
        raise RuntimeError(
            f"Cannot restore NOT NULL on requirements.page_number: "
            f"{null_page_rows} row(s) have NULL page_number. "
            "Cannot safely invent page numbers for existing rows."
        )

    # Check for NULL character_start rows.
    null_start_rows = conn.execute(
        sa.text("SELECT COUNT(*) FROM requirements WHERE character_start IS NULL")
    ).scalar()
    if null_start_rows:
        raise RuntimeError(
            f"Cannot restore NOT NULL on requirements.character_start: "
            f"{null_start_rows} row(s) have NULL character_start. "
            "Cannot safely invent character offsets for existing rows."
        )

    # Check for NULL character_end rows.
    null_end_rows = conn.execute(
        sa.text("SELECT COUNT(*) FROM requirements WHERE character_end IS NULL")
    ).scalar()
    if null_end_rows:
        raise RuntimeError(
            f"Cannot restore NOT NULL on requirements.character_end: "
            f"{null_end_rows} row(s) have NULL character_end. "
            "Cannot safely invent character offsets for existing rows."
        )

    op.alter_column(
        'requirements',
        'page_number',
        existing_type=sa.Integer(),
        nullable=False,
    )
    op.alter_column(
        'requirements',
        'character_start',
        existing_type=sa.Integer(),
        nullable=False,
    )
    op.alter_column(
        'requirements',
        'character_end',
        existing_type=sa.Integer(),
        nullable=False,
    )
