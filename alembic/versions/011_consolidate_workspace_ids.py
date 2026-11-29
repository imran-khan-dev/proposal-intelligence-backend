"""Consolidate all workspace_id values to a single workspace.

Consolidates workspace_id across all workspace-scoped tables to the
configured WORKSPACE_ID (or the documented default when unset).

Migration chain: 011 follows 010.  Migration 010 is intentionally left
untouched.

Revision ID: 011
Revises: 010
Create Date: 2026-11-29
"""

import os
import uuid
import json

from alembic import op
from alembic import context
import sqlalchemy as sa
from sqlalchemy import inspect
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '011'
down_revision = '010'
branch_labels = None
depends_on = None

# Documented deterministic default workspace UUID (matches
# app.core.workspace.resolve_workspace_id() fallback).
_DEFAULT_WORKSPACE_ID = '550e8400-e29b-41d4-a716-446655440000'

# Tables that carry a workspace_id column and are in scope for consolidation.
_TARGET_TABLES = (
    'documents',
    'document_chunks',
    'extraction_runs',
    'requirements',
    'evidence_retrieval_runs',
    'evidence_records',
    'draft_generation_runs',
)

# Tables where workspace_id is nullable.
_NULLABLE_WORKSPACE_ID_TABLES = {'document_chunks'}

# Migration-owned tables.
_META_TABLE = 'workspace_consolidation_meta'
_BACKUP_TABLE = 'workspace_id_consolidation_backup'


def _parse_x_args() -> dict:
    """Parse Alembic -x key=value arguments into a dict.

    Returns an empty dict when no x-arguments are supplied.
    """
    raw = context.get_x_argument() or []
    result = {}
    for item in raw:
        if not isinstance(item, str) or '=' not in item:
            continue
        key, _, value = item.partition('=')
        result[key.strip()] = value.strip()
    return result


def _resolve_target_workspace_id() -> str:
    """Resolve the target workspace UUID from WORKSPACE_ID or default."""
    raw = os.environ.get('WORKSPACE_ID')
    if raw is None:
        return _DEFAULT_WORKSPACE_ID
    try:
        uuid.UUID(raw)
    except (ValueError, AttributeError) as exc:
        raise ValueError(
            f"Environment variable WORKSPACE_ID must be a valid UUID, "
            f"got {raw!r}"
        ) from exc
    return raw


def _get_bind():
    """Return the current Alembic database connection."""
    return op.get_bind()


def _table_exists(bind, table: str) -> bool:
    return inspect(bind).has_table(table)


def _column_info(bind, table: str) -> dict:
    columns = inspect(bind).get_columns(table)
    return {col['name']: col for col in columns}


def _validate_schema(bind) -> None:
    """Validate all seven target tables match expected schema.

    Raises ValueError with a clear message on any mismatch.
    """
    for table in _TARGET_TABLES:
        if not _table_exists(bind, table):
            raise ValueError(
                f"Pre-flight validation failed: table '{table}' does not exist."
            )

        columns = _column_info(bind, table)

        # id column must exist and be UUID.
        id_col = columns.get('id')
        if id_col is None:
            raise ValueError(
                f"Pre-flight validation failed: table '{table}' is missing "
                f"column 'id'."
            )
        id_type = str(id_col['type'])
        if 'uuid' not in id_type.lower():
            raise ValueError(
                f"Pre-flight validation failed: table '{table}' column 'id' "
                f"is not UUID type (got {id_type!r})."
            )

        # id must be the single-column primary key.
        pk_constraint = inspect(bind).get_pk_constraint(table)
        pk_columns = pk_constraint.get('constrained_columns', [])
        if pk_columns != ['id']:
            raise ValueError(
                f"Pre-flight validation failed: table '{table}' primary key "
                f"is not single-column 'id' (got {pk_columns!r})."
            )

        # workspace_id column must exist and be UUID.
        ws_col = columns.get('workspace_id')
        if ws_col is None:
            raise ValueError(
                f"Pre-flight validation failed: table '{table}' is missing "
                f"column 'workspace_id'."
            )
        ws_type = str(ws_col['type'])
        if 'uuid' not in ws_type.lower():
            raise ValueError(
                f"Pre-flight validation failed: table '{table}' column "
                f"'workspace_id' is not UUID type (got {ws_type!r})."
            )

        # Nullability must match expected assumptions.
        expected_nullable = table in _NULLABLE_WORKSPACE_ID_TABLES
        if bool(ws_col.get('nullable', True)) != expected_nullable:
            raise ValueError(
                f"Pre-flight validation failed: table '{table}' column "
                f"'workspace_id' nullability mismatch: expected "
                f"nullable={expected_nullable}, got "
                f"nullable={ws_col.get('nullable')}."
            )


def _validate_no_previous_meta_or_backup(bind) -> None:
    """Fail if migration-owned tables already exist."""
    if _table_exists(bind, _META_TABLE):
        raise ValueError(
            f"Pre-flight validation failed: table '{_META_TABLE}' already "
            f"exists. Refusing to reuse or overwrite migration-owned metadata."
        )
    if _table_exists(bind, _BACKUP_TABLE):
        raise ValueError(
            f"Pre-flight validation failed: table '{_BACKUP_TABLE}' already "
            f"exists. Refusing to reuse or overwrite migration-owned backup."
        )


def _capture_legacy_workspace_ids(bind) -> dict:
    """Capture distinct workspace_id values per table, serialized as strings.

    NULL values are preserved as None (serialized as JSON null).
    """
    result = {}
    for table in _TARGET_TABLES:
        rows = bind.execute(
            sa.text(f"SELECT DISTINCT workspace_id FROM {table}")
        ).fetchall()
        values = []
        for (ws,) in rows:
            if ws is None:
                values.append(None)
            else:
                values.append(str(ws))
        # Deterministic ordering: None values sort first, then strings.
        values.sort(key=lambda v: (v is None, v if v is not None else ''))
        result[table] = values
    return result


def _create_meta_table() -> None:
    op.create_table(
        _META_TABLE,
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('mode', sa.String(length=1), nullable=False),
        sa.Column(
            'target_workspace_id',
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),
        sa.Column(
            'legacy_workspace_ids',
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            'consolidated_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint('id'),
        sa.CheckConstraint(
            'id = 1', name='chk_workspace_consolidation_meta_id'
        ),
    )


def _create_backup_table() -> None:
    op.create_table(
        _BACKUP_TABLE,
        sa.Column('table_name', sa.Text(), nullable=False),
        sa.Column('row_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            'old_workspace_id',
            postgresql.UUID(as_uuid=True),
            nullable=True,
        ),
        sa.PrimaryKeyConstraint('table_name', 'row_id'),
    )


def _populate_backup_table(bind) -> None:
    for table in _TARGET_TABLES:
        bind.execute(
            sa.text(
                f"INSERT INTO {_BACKUP_TABLE} "
                f"(table_name, row_id, old_workspace_id) "
                f"SELECT :table_name, id, workspace_id FROM {table}"
            ),
            {'table_name': table},
        )


def _update_workspace_ids(bind, target: str) -> None:
    for table in _TARGET_TABLES:
        bind.execute(
            sa.text(
                f"UPDATE {table} SET workspace_id = :target "
                f"WHERE workspace_id IS DISTINCT FROM :target"
            ),
            {'target': target},
        )


def _insert_meta_row(bind, mode: str, target: str, legacy_ids: dict) -> None:
    legacy_ids_json = json.dumps(legacy_ids)
    bind.execute(
        sa.text(
            f"INSERT INTO {_META_TABLE} "
            f"(id, mode, target_workspace_id, legacy_workspace_ids) "
            f"VALUES (1, :mode, :target, CAST(:legacy_ids AS jsonb))"
        ),
        {
            'mode': mode,
            'target': uuid.UUID(target),
            'legacy_ids': legacy_ids_json,
        },
    )


def _validate_meta_row(bind) -> dict:
    """Return the metadata row dict, validating existence and uniqueness."""
    if not _table_exists(bind, _META_TABLE):
        raise ValueError(
            "Downgrade validation failed: table 'workspace_consolidation_meta' "
            "does not exist. Cannot determine consolidation mode."
        )

    rows = bind.execute(
        sa.text(
            f"SELECT id, mode, target_workspace_id, legacy_workspace_ids "
            f"FROM {_META_TABLE}"
        )
    ).fetchall()

    if len(rows) == 0:
        raise ValueError(
            "Downgrade validation failed: table 'workspace_consolidation_meta' "
            "contains no rows. Cannot determine consolidation mode."
        )
    if len(rows) > 1:
        raise ValueError(
            "Downgrade validation failed: table 'workspace_consolidation_meta' "
            f"contains {len(rows)} rows. Expected exactly one."
        )

    row = rows[0]
    mode = row[1]
    if mode not in ('A', 'B'):
        raise ValueError(
            f"Downgrade validation failed: stored consolidation mode "
            f"{mode!r} is not 'A' or 'B'."
        )

    return {
        'mode': mode,
        'target_workspace_id': str(row[2]),
        'legacy_workspace_ids': row[3],
    }


def _validate_backup_table(bind) -> None:
    """Validate backup table columns, types, and composite primary key."""
    if not _table_exists(bind, _BACKUP_TABLE):
        raise ValueError(
            "Downgrade validation failed: table 'workspace_id_consolidation_backup' "
            "does not exist. Cannot restore Mode A consolidation."
        )

    columns = _column_info(bind, _BACKUP_TABLE)
    expected = {
        'table_name': ('text', False),
        'row_id': ('uuid', False),
        'old_workspace_id': ('uuid', True),
    }
    for col_name, (expected_type, expected_nullable) in expected.items():
        col = columns.get(col_name)
        if col is None:
            raise ValueError(
                f"Downgrade validation failed: backup table is missing column "
                f"'{col_name}'."
            )
        col_type = str(col['type'])
        if expected_type not in col_type.lower():
            raise ValueError(
                f"Downgrade validation failed: backup column '{col_name}' "
                f"is not {expected_type} type (got {col_type!r})."
            )
        if bool(col.get('nullable', True)) != expected_nullable:
            raise ValueError(
                f"Downgrade validation failed: backup column '{col_name}' "
                f"nullability mismatch: expected nullable={expected_nullable}, "
                f"got nullable={col.get('nullable')}."
            )

    pk_constraint = inspect(bind).get_pk_constraint(_BACKUP_TABLE)
    pk_columns = pk_constraint.get('constrained_columns', [])
    if sorted(pk_columns) != ['row_id', 'table_name']:
        raise ValueError(
            "Downgrade validation failed: backup table primary key is not "
            f"composite (table_name, row_id) (got {pk_columns!r})."
        )


def _restore_workspace_ids(bind) -> None:
    for table in _TARGET_TABLES:
        bind.execute(
            sa.text(
                f"UPDATE {table} t SET workspace_id = b.old_workspace_id "
                f"FROM {_BACKUP_TABLE} b "
                f"WHERE b.table_name = :table_name AND b.row_id = t.id"
            ),
            {'table_name': table},
        )


def upgrade() -> None:
    x_args = _parse_x_args()
    mode = x_args.get('consolidation_mode')
    confirm = x_args.get('consolidation_confirm')

    if mode not in ('A', 'B'):
        raise ValueError(
            "Migration 011 requires -x consolidation_mode=A or "
            "-x consolidation_mode=B. Mode A additionally requires "
            "-x consolidation_confirm=yes."
        )

    if mode == 'A' and confirm != 'yes':
        raise ValueError(
            "Mode A requires -x consolidation_confirm=yes to explicitly "
            "confirm that all legacy workspace data may be consolidated "
            "into a single workspace."
        )

    target = _resolve_target_workspace_id()

    bind = _get_bind()

    # Pre-flight validation: schema and existing migration-owned tables.
    _validate_schema(bind)
    _validate_no_previous_meta_or_backup(bind)

    # Capture legacy workspace IDs before any modification.
    legacy_ids = _capture_legacy_workspace_ids(bind)

    # Alembic wraps upgrade() in a transaction (env.py: do_run_migrations uses
    # context.begin_transaction()), so all DDL/DML below roll back together
    # on any failure.

    if mode == 'A':
        # 1. Create metadata table.
        _create_meta_table()
        # 2. Create backup table BEFORE populating it.
        _create_backup_table()
        # 3. Populate backup from all seven target tables.
        _populate_backup_table(bind)
        # 4. Update workspace IDs in all seven tables.
        _update_workspace_ids(bind, target)
    else:
        # Mode B: no backup table, no data changes.
        _create_meta_table()

    # 5/6. Insert exactly one metadata row.
    _insert_meta_row(bind, mode, target, legacy_ids)


def downgrade() -> None:
    bind = _get_bind()

    # Validate metadata table and row before restoring anything.
    meta = _validate_meta_row(bind)
    mode = meta['mode']

    # Revalidate target table schemas.
    _validate_schema(bind)

    # Mode A additionally validates and restores from backup.
    if mode == 'A':
        _validate_backup_table(bind)
        _restore_workspace_ids(bind)

    # Drop tables inside the Alembic-managed transaction.
    if mode == 'A':
        op.drop_table(_BACKUP_TABLE)
    op.drop_table(_META_TABLE)
