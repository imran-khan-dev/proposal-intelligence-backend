"""Safety tests for Alembic migration 011 (workspace ID consolidation).

These tests use scratch PostgreSQL databases and never touch the actual
project database. They verify:

- Upgrade preflight failures (existing meta/backup tables)
- Downgrade preflight failures (missing metadata, missing backup,
  invalid backup schema, invalid metadata mode)
- Transaction rollback on induced failure during Mode A upgrade
- Transaction rollback on induced failure during Mode A downgrade
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import uuid
from unittest.mock import patch

import psycopg
import pytest
from alembic import command
from alembic.config import Config

# Scratch database (separate from the actual project database).
SCRATCH_DB_URL = "postgresql+asyncpg://postgres:45.86.86.86@localhost:5432/rfp_ai_test_scratch_011"
SCRATCH_DB_PSYCOPG = "host=localhost port=5432 dbname=rfp_ai_test_scratch_011 user=postgres password=45.86.86.86"

TARGET_WORKSPACE = "550e8400-e29b-41d4-a716-446655440000"
LEGACY_WORKSPACE = "58031a62-8063-5a68-85b7-e340271ea0b4"

META_TABLE = "workspace_consolidation_meta"
BACKUP_TABLE = "workspace_id_consolidation_backup"

TARGET_TABLES = [
    "documents",
    "document_chunks",
    "extraction_runs",
    "requirements",
    "evidence_retrieval_runs",
    "evidence_records",
    "draft_generation_runs",
]


def _drop_migration_tables() -> None:
    """Drop migration-owned tables to ensure clean state between tests."""
    _run_psycopg(f"DROP TABLE IF EXISTS {BACKUP_TABLE}")
    _run_psycopg(f"DROP TABLE IF EXISTS {META_TABLE}")


def _set_x_args(cfg: Config, mode: str, confirm: bool = False) -> None:
    """Set x-arguments on an Alembic config object for migration 011."""
    if cfg.cmd_opts is None:
        cfg.cmd_opts = argparse.Namespace()
    x_args = [f"consolidation_mode={mode}"]
    if confirm:
        x_args.append("consolidation_confirm=yes")
    cfg.cmd_opts.x = x_args


def _run_psycopg(sql: str, params=None, fetch: bool = False):
    """Execute SQL against the scratch database via psycopg3."""
    conn = psycopg.connect(SCRATCH_DB_PSYCOPG)
    conn.autocommit = True
    try:
        cur = conn.cursor()
        cur.execute(sql, params or ())
        if fetch:
            try:
                return cur.fetchall()
            except psycopg.ProgrammingError:
                return []
        return None
    finally:
        conn.close()


def _table_exists(table: str) -> bool:
    rows = _run_psycopg(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = %s",
        (table,),
        fetch=True,
    )
    return rows[0][0] > 0 if rows else False


def _count_rows(table: str) -> int:
    rows = _run_psycopg(f"SELECT COUNT(*) FROM {table}", fetch=True)
    return rows[0][0] if rows else 0


def _distinct_workspace_ids(table: str) -> list:
    rows = _run_psycopg(
        f"SELECT DISTINCT workspace_id FROM {table} ORDER BY workspace_id",
        fetch=True,
    )
    return [str(r[0]) for r in rows] if rows else []


def _alembic_config() -> Config:
    cfg = Config("alembic.ini")
    cfg.set_main_option(
        "sqlalchemy.url",
        "postgresql+asyncpg://postgres:45.86.86.86@localhost:5432/rfp_ai_test_scratch_011",
    )
    return cfg


def _apply_migrations_001_to_010() -> None:
    """Bring the scratch DB to revision 010 (the parent of 011)."""
    prev_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = SCRATCH_DB_URL
    try:
        cfg = _alembic_config()
        command.upgrade(cfg, "010")
    finally:
        if prev_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = prev_url


def _run_alembic_upgrade_011(mode: str, confirm: bool = False) -> subprocess.CompletedProcess:
    """Run alembic upgrade to 011 via subprocess."""
    env = os.environ.copy()
    env["DATABASE_URL"] = SCRATCH_DB_URL
    cmd = [
        sys.executable,
        "-m",
        "alembic",
        "-x",
        f"consolidation_mode={mode}",
    ]
    if confirm:
        cmd.extend(["-x", "consolidation_confirm=yes"])
    cmd.extend(["upgrade", "011"])
    return subprocess.run(
        cmd,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _run_alembic_downgrade_010() -> subprocess.CompletedProcess:
    """Run alembic downgrade to 010 via subprocess."""
    env = os.environ.copy()
    env["DATABASE_URL"] = SCRATCH_DB_URL
    cmd = [
        sys.executable,
        "-m",
        "alembic",
        "downgrade",
        "010",
    ]
    return subprocess.run(
        cmd,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _seed_legacy_data() -> None:
    """Seed the scratch DB with multiple legacy workspace IDs across all tables."""
    import uuid as uuid_mod

    doc_a = uuid_mod.uuid4()
    doc_b = uuid_mod.uuid4()
    doc_c = uuid_mod.uuid4()

    _run_psycopg(
        "INSERT INTO documents (id, doc_id, workspace_id, source_type, title, created_at, updated_at) "
        "VALUES (%s, %s, %s, 'rfp', 'Doc A', now(), now()), "
        "(%s, %s, %s, 'rfp', 'Doc B', now(), now()), (%s, %s, %s, 'rfp', 'Doc C', now(), now())",
        [doc_a, "DOC-001", TARGET_WORKSPACE, doc_b, "DOC-002", LEGACY_WORKSPACE, doc_c, "DOC-003", LEGACY_WORKSPACE],
    )

    chunk_a = uuid_mod.uuid4()
    chunk_b = uuid_mod.uuid4()
    chunk_c = uuid_mod.uuid4()
    emb_str = "[" + ",".join(["0.1"] * 384) + "]"
    _run_psycopg(
        "INSERT INTO document_chunks (id, document_id, chunk_index, text, embedding, metadata, workspace_id, created_at) "
        "VALUES (%s, %s, 0, 'chunk a text', CAST(%s AS vector), '{}'::jsonb, NULL, now()), "
        "(%s, %s, 1, 'chunk b text', CAST(%s AS vector), '{}'::jsonb, %s, now()), "
        "(%s, %s, 2, 'chunk c text', CAST(%s AS vector), '{}'::jsonb, %s, now())",
        [chunk_a, doc_a, emb_str, chunk_b, doc_a, emb_str, LEGACY_WORKSPACE, chunk_c, doc_b, emb_str, LEGACY_WORKSPACE],
    )

    run_a = uuid_mod.uuid4()
    run_b = uuid_mod.uuid4()
    _run_psycopg(
        "INSERT INTO extraction_runs (id, workspace_id, document_id, doc_id, status, requirement_count, errors, created_at, updated_at) "
        "VALUES (%s, %s, %s, 'DOC-001', 'completed', 2, '[]'::jsonb, now(), now()), "
        "(%s, %s, %s, 'DOC-002', 'completed', 1, '[]'::jsonb, now(), now())",
        [run_a, TARGET_WORKSPACE, doc_a, run_b, LEGACY_WORKSPACE, doc_b],
    )

    req_a = uuid_mod.uuid4()
    req_b = uuid_mod.uuid4()
    req_c = uuid_mod.uuid4()
    _run_psycopg(
        "INSERT INTO requirements (id, workspace_id, document_id, run_id, requirement_key, doc_id, text, section_title, section_path, page_number, character_start, character_end, modality, category, cross_references, confidence, uncertainty_notes, extraction_method, created_at) "
        "VALUES (%s, %s, %s, %s, 'REQ-001', 'DOC-001', 'Requirement one', 'Section 1', '1', 1, 0, 100, 'mandatory', 'functional', '[]'::jsonb, 0.95, '[]'::jsonb, 'rule', now()), "
        "(%s, %s, %s, %s, 'REQ-002', 'DOC-001', 'Requirement two', 'Section 1', '1', 1, 101, 200, 'optional', 'technical', '[]'::jsonb, 0.85, '[]'::jsonb, 'llm', now()), "
        "(%s, %s, %s, %s, 'REQ-003', 'DOC-002', 'Requirement three', 'Section 2', '2', 2, 0, 150, 'mandatory', 'security', '[]'::jsonb, 0.75, '[]'::jsonb, 'hybrid', now())",
        [req_a, TARGET_WORKSPACE, doc_a, run_a, req_b, TARGET_WORKSPACE, doc_a, run_a, req_c, LEGACY_WORKSPACE, doc_b, run_b],
    )

    er_a = uuid_mod.uuid4()
    er_b = uuid_mod.uuid4()
    _run_psycopg(
        "INSERT INTO evidence_retrieval_runs (id, workspace_id, requirement_id, query_text, status, evidence_count, errors, created_at, updated_at) "
        "VALUES (%s, %s, %s, 'query one', 'completed', 2, '[]'::jsonb, now(), now()), "
        "(%s, %s, %s, 'query two', 'completed', 1, '[]'::jsonb, now(), now())",
        [er_a, TARGET_WORKSPACE, req_a, er_b, LEGACY_WORKSPACE, req_c],
    )

    ev_a = uuid_mod.uuid4()
    ev_b = uuid_mod.uuid4()
    ev_c = uuid_mod.uuid4()
    _run_psycopg(
        "INSERT INTO evidence_records (id, run_id, workspace_id, source_doc_id, source_filename, chunk_id, chunk_index, page_number, character_start, character_end, section_path, text, score, rank, created_at) "
        "VALUES (%s, %s, %s, 'DOC-001', 'file1.pdf', 'chunk-1', 0, 1, 0, 50, '1', 'evidence text one', 0.9, 1, now()), "
        "(%s, %s, %s, 'DOC-001', 'file1.pdf', 'chunk-2', 1, 1, 51, 100, '1', 'evidence text two', 0.85, 2, now()), "
        "(%s, %s, %s, 'DOC-002', 'file2.pdf', NULL, NULL, NULL, NULL, NULL, NULL, 'evidence text three', 0.8, 1, now())",
        [ev_a, er_a, TARGET_WORKSPACE, ev_b, er_a, TARGET_WORKSPACE, ev_c, er_b, LEGACY_WORKSPACE],
    )

    draft_a = uuid_mod.uuid4()
    draft_b = uuid_mod.uuid4()
    _run_psycopg(
        "INSERT INTO draft_generation_runs (id, workspace_id, requirement_id, retrieval_run_id, draft_answer, citations, evidence_found, uncertainty, uncertainty_notes, compliance_status, compliance_rationale, edited_answer, status, errors, created_at, updated_at) "
        "VALUES (%s, %s, %s, %s, 'Draft answer one', '[]'::jsonb, true, 'supported', '[]'::jsonb, NULL, NULL, NULL, 'completed', '[]'::jsonb, now(), now()), "
        "(%s, %s, %s, %s, 'Draft answer two', '[]'::jsonb, false, 'none', '[]'::jsonb, NULL, NULL, NULL, 'pending', '[]'::jsonb, now(), now())",
        [draft_a, TARGET_WORKSPACE, req_a, er_a, draft_b, LEGACY_WORKSPACE, req_c, er_b],
    )


def _create_meta_table_manually() -> None:
    """Create the migration-owned meta table directly (simulating a previous run)."""
    _run_psycopg(
        f"""
        CREATE TABLE IF NOT EXISTS {META_TABLE} (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            mode VARCHAR(1) NOT NULL,
            target_workspace_id UUID NOT NULL,
            legacy_workspace_ids JSONB NOT NULL,
            consolidated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )


def _create_backup_table_manually() -> None:
    """Create the migration-owned backup table directly (simulating a previous run)."""
    _run_psycopg(
        f"""
        CREATE TABLE IF NOT EXISTS {BACKUP_TABLE} (
            table_name TEXT NOT NULL,
            row_id UUID NOT NULL,
            old_workspace_id UUID NULL,
            PRIMARY KEY (table_name, row_id)
        )
        """
    )


def _insert_meta_row(mode: str) -> None:
    """Insert a metadata row with the given mode."""
    _run_psycopg(
        f"""
        INSERT INTO {META_TABLE} (id, mode, target_workspace_id, legacy_workspace_ids)
        VALUES (1, %s, %s, %s)
        """,
        [mode, TARGET_WORKSPACE, json.dumps({"documents": [TARGET_WORKSPACE]})],
    )


# ---------------------------------------------------------------------------
# Scratch database lifecycle
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scratch_db():
    """Create a fresh scratch database with migrations 001-010 applied.

    Yields control to tests, then drops the scratch database.
    """
    import psycopg
    from app.core.database import get_database_config

    # alembic/env.py overrides sqlalchemy.url from get_database_config().url,
    # which caches the first DATABASE_URL it observes. A sibling integration
    # suite may have cached a different database, so pin both the environment
    # and the cached config to the scratch DB for the lifetime of these tests.
    prev_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = SCRATCH_DB_URL
    get_database_config()._url = SCRATCH_DB_URL

    admin_conn = psycopg.connect(
        "host=localhost port=5432 dbname=postgres user=postgres password=45.86.86.86"
    )
    admin_conn.autocommit = True
    cur = admin_conn.cursor()
    cur.execute("DROP DATABASE IF EXISTS rfp_ai_test_scratch_011")
    cur.execute("CREATE DATABASE rfp_ai_test_scratch_011")
    cur.close()
    admin_conn.close()

    # Install pgvector extension.
    conn = psycopg.connect(SCRATCH_DB_PSYCOPG)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.close()
    conn.close()

    # Apply migrations 001-010.
    _apply_migrations_001_to_010()

    yield

    # Teardown: drop the scratch database.
    admin_conn = psycopg.connect(
        "host=localhost port=5432 dbname=postgres user=postgres password=45.86.86.86"
    )
    admin_conn.autocommit = True
    cur = admin_conn.cursor()
    cur.execute("DROP DATABASE IF EXISTS rfp_ai_test_scratch_011")
    cur.close()
    admin_conn.close()

    # Restore the previously cached config URL and DATABASE_URL.
    get_database_config()._url = prev_url
    if prev_url is None:
        os.environ.pop("DATABASE_URL", None)
    else:
        os.environ["DATABASE_URL"] = prev_url


# ---------------------------------------------------------------------------
# Upgrade preflight tests
# ---------------------------------------------------------------------------


class TestUpgradePreflight:
    """Tests for upgrade-time preflight validation failures."""

    def test_existing_meta_table_blocks_upgrade(self, scratch_db):
        """If workspace_consolidation_meta already exists, upgrade fails."""
        _create_meta_table_manually()

        result = _run_alembic_upgrade_011("A", confirm=True)

        assert result.returncode != 0
        combined = (result.stderr + result.stdout).lower()
        assert "already exists" in combined
        # Meta table should still exist (no changes made).
        assert _table_exists(META_TABLE)

    def test_existing_backup_table_blocks_upgrade(self, scratch_db):
        """If workspace_id_consolidation_backup already exists, upgrade fails."""
        _create_backup_table_manually()

        result = _run_alembic_upgrade_011("A", confirm=True)

        assert result.returncode != 0
        combined = (result.stderr + result.stdout).lower()
        assert "already exists" in combined
        # Backup table should still exist (no changes made).
        assert _table_exists(BACKUP_TABLE)


# ---------------------------------------------------------------------------
# Downgrade preflight tests
# ---------------------------------------------------------------------------


class TestDowngradePreflight:
    """Tests for downgrade-time preflight validation failures."""

    def test_missing_metadata_table_blocks_downgrade(self, scratch_db):
        """If meta table doesn't exist, downgrade fails."""
        # Clean up any leftover migration-owned tables from prior tests.
        _run_psycopg(f"DROP TABLE IF EXISTS {META_TABLE}")
        _run_psycopg(f"DROP TABLE IF EXISTS {BACKUP_TABLE}")
        # First upgrade to 011 in Mode A (creates meta table).
        result = _run_alembic_upgrade_011("A", confirm=True)
        assert result.returncode == 0, (result.stderr + result.stdout)
        # Drop the meta table manually (simulating post-upgrade state where
        # someone removed it).
        _run_psycopg(f"DROP TABLE IF EXISTS {META_TABLE}")
        # Now downgrade should fail because meta table is missing.
        result = _run_alembic_downgrade_010()
        assert result.returncode != 0
        combined = (result.stderr + result.stdout).lower()
        assert "does not exist" in combined

    def test_missing_backup_table_blocks_mode_a_downgrade(self, scratch_db):
        """If meta table exists (Mode A) but backup table is missing, downgrade fails."""
        _drop_migration_tables()
        _create_meta_table_manually()
        _insert_meta_row("A")

        result = _run_alembic_downgrade_010()
        assert result.returncode != 0
        combined = (result.stderr + result.stdout).lower()
        assert "backup" in combined
        # Meta table should still exist (no changes made).
        assert _table_exists(META_TABLE)

    def test_invalid_backup_schema_blocks_mode_a_downgrade(self, scratch_db):
        """If backup table has wrong columns, downgrade fails."""
        _drop_migration_tables()
        _create_meta_table_manually()
        _insert_meta_row("A")
        # Create backup table with wrong schema (missing old_workspace_id).
        _run_psycopg(
            f"""
            CREATE TABLE {BACKUP_TABLE} (
                table_name TEXT NOT NULL,
                row_id UUID NOT NULL,
                PRIMARY KEY (table_name, row_id)
            )
            """
        )

        result = _run_alembic_downgrade_010()
        assert result.returncode != 0
        combined = (result.stderr + result.stdout).lower()
        assert "backup" in combined

    def test_invalid_metadata_mode_blocks_downgrade(self, scratch_db):
        """If meta table has invalid mode (not A or B), downgrade fails."""
        _drop_migration_tables()
        _create_meta_table_manually()
        _insert_meta_row("X")  # invalid mode

        result = _run_alembic_downgrade_010()
        assert result.returncode != 0
        combined = (result.stderr + result.stdout).lower()
        assert "not 'a' or 'b'" in combined


# ---------------------------------------------------------------------------
# Transaction safety tests
# ---------------------------------------------------------------------------


def _fail_on_table_update(table_name: str, occurrence: int = 0):
    """Patch Connection.execute to fail on the Nth UPDATE of a specific table.

    occurrence=0 fails on the first matching UPDATE, occurrence=1 on the second,
    etc. Only matches statements containing both "UPDATE" and the target table
    name (word-bounded), so INSERT/SELECT/DDL operations are unaffected and
    substrings like "documents" cannot match "document_chunks".
    """
    import re

    from sqlalchemy.engine import Connection

    call_count = [0]
    original_execute = Connection.execute

    pattern = re.compile(r"\b" + re.escape(table_name) + r"\b", re.IGNORECASE)

    def failing_execute(self, *args, **kwargs):
        sql = ""
        if args:
            arg = args[0]
            if hasattr(arg, "text"):
                sql = arg.text
            elif isinstance(arg, str):
                sql = arg
            else:
                sql = str(arg)

        if "UPDATE" in sql.upper() and pattern.search(sql):
            if call_count[0] == occurrence:
                raise RuntimeError(f"induced failure on UPDATE {table_name}")
            call_count[0] += 1

        return original_execute(self, *args, **kwargs)

    return patch.object(Connection, "execute", failing_execute)


class TestTransactionSafety:
    """Tests that induced failures cause complete transaction rollback."""

    def test_mode_a_upgrade_rolls_back_completely(self, scratch_db):
        """Induced failure during Mode A upgrade after partial workspace updates
        rolls back everything: no partial backup, no metadata table, no
        workspace ID changes."""
        _drop_migration_tables()
        # Reset alembic version to 010 so the upgrade actually runs.
        cfg_stamp = _alembic_config()
        command.stamp(cfg_stamp, "010")
        _seed_legacy_data()

        # Record pre-failure state.
        pre_ws_ids = {t: _distinct_workspace_ids(t) for t in TARGET_TABLES}
        pre_counts = {t: _count_rows(t) for t in TARGET_TABLES}

        cfg = _alembic_config()
        _set_x_args(cfg, "A", confirm=True)

        # Fail on the UPDATE for extraction_runs (3rd table in _TARGET_TABLES).
        # documents and document_chunks are updated successfully first, proving
        # the failure occurs after at least one real database UPDATE.
        with _fail_on_table_update("extraction_runs", occurrence=0):
            with pytest.raises(RuntimeError, match="induced failure"):
                command.upgrade(cfg, "011")

        # Verify complete rollback: no meta table, no backup table.
        assert not _table_exists(META_TABLE), (
            "Meta table should not exist after upgrade rollback"
        )
        assert not _table_exists(BACKUP_TABLE), (
            "Backup table should not exist after upgrade rollback"
        )

        # Verify no workspace IDs were changed (including NULL values).
        for table in TARGET_TABLES:
            assert _distinct_workspace_ids(table) == pre_ws_ids[table], (
                f"Table {table} workspace IDs changed after rollback"
            )
            assert _count_rows(table) == pre_counts[table], (
                f"Table {table} row count changed after rollback"
            )

    def test_mode_a_downgrade_rolls_back_completely(self, scratch_db):
        """Induced failure during Mode A downgrade after partial restoration
        rolls back: workspace IDs remain consolidated, backup and meta tables
        intact."""
        _drop_migration_tables()
        # Reset alembic version to 010 so the upgrade actually runs.
        cfg_stamp = _alembic_config()
        command.stamp(cfg_stamp, "010")
        _seed_legacy_data()

        # First, successfully upgrade in Mode A.
        result = _run_alembic_upgrade_011("A", confirm=True)
        assert result.returncode == 0, f"Mode A upgrade failed: {result.stderr}"

        # Verify post-upgrade state: all workspace IDs are target.
        for table in TARGET_TABLES:
            assert _distinct_workspace_ids(table) == [TARGET_WORKSPACE], (
                f"Table {table} should be fully consolidated after Mode A upgrade"
            )

        # Verify meta and backup tables exist.
        assert _table_exists(META_TABLE)
        assert _table_exists(BACKUP_TABLE)

        # Capture pre-downgrade backup contents (deterministic ordering).
        pre_backup = (
            _run_psycopg(
                f"SELECT table_name, row_id, old_workspace_id "
                f"FROM {BACKUP_TABLE} ORDER BY table_name, row_id",
                fetch=True,
            )
            or []
        )
        # Capture pre-downgrade metadata row.
        pre_meta = (
            _run_psycopg(
                f"SELECT id, mode, target_workspace_id, legacy_workspace_ids "
                f"FROM {META_TABLE} WHERE id = 1",
                fetch=True,
            )
            or []
        )

        cfg = _alembic_config()

        # Fail on the UPDATE for extraction_runs during restoration.
        # documents and document_chunks are restored successfully first,
        # proving the failure occurs after at least one real database UPDATE.
        with _fail_on_table_update("extraction_runs", occurrence=0):
            with pytest.raises(RuntimeError, match="induced failure"):
                command.downgrade(cfg, "010")

        # Verify rollback: workspace IDs remain at consolidated (target) value.
        for table in TARGET_TABLES:
            assert _distinct_workspace_ids(table) == [TARGET_WORKSPACE], (
                f"Table {table} should remain consolidated after downgrade rollback"
            )

        # Verify backup table contents are identical after rollback.
        post_backup = (
            _run_psycopg(
                f"SELECT table_name, row_id, old_workspace_id "
                f"FROM {BACKUP_TABLE} ORDER BY table_name, row_id",
                fetch=True,
            )
            or []
        )
        assert post_backup == pre_backup, (
            "Backup table contents changed after downgrade rollback"
        )

        # Verify metadata row is identical after rollback.
        post_meta = (
            _run_psycopg(
                f"SELECT id, mode, target_workspace_id, legacy_workspace_ids "
                f"FROM {META_TABLE} WHERE id = 1",
                fetch=True,
            )
            or []
        )
        assert post_meta == pre_meta, (
            "Metadata row changed after downgrade rollback"
        )

        # Verify backup and metadata tables still exist.
        assert _table_exists(BACKUP_TABLE), (
            "Backup table should remain after downgrade rollback"
        )
        assert _table_exists(META_TABLE), (
            "Meta table should remain after downgrade rollback"
        )
