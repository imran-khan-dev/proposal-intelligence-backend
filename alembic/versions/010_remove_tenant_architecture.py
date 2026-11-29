"""Remove the obsolete multi-tenant schema from the database.

Removes the tenants table, documents.tenant_id column, its foreign key,
index, and unique constraint. Migrates existing tenant_id values to
workspace_id before dropping the column to preserve data.

Revision ID: 010
Revises: 009
Create Date: 2026-11-29
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '010'
down_revision = '009'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Migrate existing tenant_id values to workspace_id for documents that
    # were created under migration 001 (workspace_id is NULL after 002 adds
    # it as nullable).
    op.execute(
        "UPDATE documents SET workspace_id = tenant_id WHERE workspace_id IS NULL"
    )

    # Make workspace_id NOT NULL now that every document has a value.
    op.alter_column(
        'documents',
        'workspace_id',
        existing_type=postgresql.UUID(as_uuid=True),
        nullable=False,
    )

    # Drop foreign key: documents.tenant_id -> tenants.id
    op.drop_constraint('documents_tenant_id_fkey', 'documents', type_='foreignkey')

    # Drop index on tenant_id
    op.drop_index('ix_documents_tenant_id', table_name='documents')

    # Drop unique constraint on (tenant_id, doc_id)
    op.drop_constraint('uq_documents_tenant_doc_id', 'documents', type_='unique')

    # Drop tenant_id column
    op.drop_column('documents', 'tenant_id')

    # Drop tenants table
    op.drop_table('tenants')


def downgrade() -> None:
    # Recreate tenants table (matching migration 001)
    op.create_table(
        'tenants',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('name', sa.String(length=255), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True),
                  server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True),
                  server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('name', name='uq_tenants_name'),
    )
    op.create_index('ix_tenants_name', 'tenants', ['name'], unique=True)

    # Re-add tenant_id column to documents (nullable first for data migration)
    op.add_column(
        'documents',
        sa.Column('tenant_id', postgresql.UUID(as_uuid=True), nullable=True),
    )

    # Restore tenant_id values from workspace_id
    op.execute(
        "UPDATE documents SET tenant_id = workspace_id WHERE tenant_id IS NULL"
    )

    # Make tenant_id NOT NULL again
    op.alter_column(
        'documents',
        'tenant_id',
        existing_type=postgresql.UUID(as_uuid=True),
        nullable=False,
    )

    # Re-create foreign key
    op.create_foreign_key(
        'documents_tenant_id_fkey',
        'documents',
        'tenants',
        ['tenant_id'],
        ['id'],
        ondelete='CASCADE',
    )

    # Re-create index
    op.create_index('ix_documents_tenant_id', 'documents', ['tenant_id'], unique=False)

    # Re-create unique constraint
    op.create_unique_constraint(
        'uq_documents_tenant_doc_id', 'documents', ['tenant_id', 'doc_id']
    )

    # Make workspace_id nullable again
    op.alter_column(
        'documents',
        'workspace_id',
        existing_type=postgresql.UUID(as_uuid=True),
        nullable=True,
    )
