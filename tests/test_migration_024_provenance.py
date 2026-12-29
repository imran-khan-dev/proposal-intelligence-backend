"""Regression tests for migration 024: correct historical requirement provenance.

These tests use scratch PostgreSQL databases and never touch the actual
project database. They verify:

- Historical drafts/evidence only receive set provenance when the active
  RequirementSet.source_extraction_run_id matches the Requirement's
  originating run_id (Part 2 & 3).
- Incorrect associations remain NULL (Part 2).
- Duplicate (requirement_set_id, source_requirement_id) pairs cause the
  migration to fail with a clear error (Part 4).
- EvaluationRun provenance remains NULL (no requirement_id bridge) (Part 5).
- NULL requirement_id rows are left untouched (Part 7).
- Migration rerun/idempotency (Part 7).
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from unittest.mock import patch

import psycopg
import pytest
from alembic import command
from alembic.config import Config

# Scratch database (separate from the actual project database).
SCRATCH_DB_URL = "postgresql+asyncpg://postgres:45.86.86.86@localhost:5432/rfp_ai_test_scratch_024"
SCRATCH_DB_PSYCOPG = "host=localhost port=5432 dbname=rfp_ai_test_scratch_024 user=postgres password=45.86.86.86"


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


def _alembic_config() -> Config:
    cfg = Config("alembic.ini")
    cfg.set_main_option(
        "sqlalchemy.url",
        "postgresql+asyncpg://postgres:45.86.86.86@localhost:5432/rfp_ai_test_scratch_024",
    )
    return cfg


def _set_x_args(cfg: Config, mode: str = "A", confirm: bool = True) -> None:
    """Set x-arguments for migration 011 (workspace consolidation)."""
    if cfg.cmd_opts is None:
        cfg.cmd_opts = argparse.Namespace()
    x_args = [f"consolidation_mode={mode}"]
    if confirm:
        x_args.append("consolidation_confirm=yes")
    cfg.cmd_opts.x = x_args


def _apply_migrations_001_to_023() -> None:
    """Bring the scratch DB to revision 023 (the parent of 024).

    Migration 011 requires -x consolidation_mode x-arguments.
    """
    prev_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = SCRATCH_DB_URL
    try:
        cfg = _alembic_config()
        _set_x_args(cfg, "A", confirm=True)
        command.upgrade(cfg, "023")
    finally:
        if prev_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = prev_url


def _run_alembic_upgrade_024() -> None:
    """Run alembic upgrade to 024 via direct API."""
    cfg = _alembic_config()
    command.upgrade(cfg, "024")


def _run_alembic_upgrade_023() -> None:
    """Run alembic upgrade to 023 via direct API."""
    cfg = _alembic_config()
    command.upgrade(cfg, "023")


def _stamp_022() -> None:
    """Stamp alembic version to 022 so migration 023 can re-run after seeding."""
    cfg = _alembic_config()
    command.stamp(cfg, "022")


def _run_alembic_downgrade_023() -> None:
    """Run alembic downgrade to 023 via direct API."""
    cfg = _alembic_config()
    command.downgrade(cfg, "023")


def _get_alembic_version() -> str:
    rows = _run_psycopg("SELECT version_num FROM alembic_version", fetch=True)
    return rows[0][0] if rows else None


# ---------------------------------------------------------------------------
# Scratch database lifecycle
# ---------------------------------------------------------------------------


@pytest.fixture
def scratch_db():
    """Create a fresh scratch database with migrations 001-023 applied.

    Yields control to tests, then drops the scratch database.
    """
    import psycopg
    from app.core.database import get_database_config

    # alembic/env.py overrides sqlalchemy.url from get_database_config().url,
    # which caches the first DATABASE_URL it observes. Pin both the
    # environment and the cached config to the scratch DB for the lifetime
    # of these tests.
    prev_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = SCRATCH_DB_URL
    get_database_config()._url = SCRATCH_DB_URL

    admin_conn = psycopg.connect(
        "host=localhost port=5432 dbname=postgres user=postgres password=45.86.86.86"
    )
    admin_conn.autocommit = True
    cur = admin_conn.cursor()
    cur.execute("DROP DATABASE IF EXISTS rfp_ai_test_scratch_024")
    cur.execute("CREATE DATABASE rfp_ai_test_scratch_024")
    cur.close()
    admin_conn.close()

    # Install pgvector extension.
    conn = psycopg.connect(SCRATCH_DB_PSYCOPG)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.close()
    conn.close()

    # Apply migrations 001-023.
    _apply_migrations_001_to_023()

    yield

    # Teardown: drop the scratch database.
    admin_conn = psycopg.connect(
        "host=localhost port=5432 dbname=postgres user=postgres password=45.86.86.86"
    )
    admin_conn.autocommit = True
    cur = admin_conn.cursor()
    cur.execute("DROP DATABASE IF EXISTS rfp_ai_test_scratch_024")
    cur.close()
    admin_conn.close()

    # Restore the previously cached config URL and DATABASE_URL.
    get_database_config()._url = prev_url
    if prev_url is None:
        os.environ.pop("DATABASE_URL", None)
    else:
        os.environ["DATABASE_URL"] = prev_url


# ---------------------------------------------------------------------------
# Test data seeding helpers
# ---------------------------------------------------------------------------


def _seed_two_runs_draft_scenario():
    """Seed: RFP with two extraction runs (A older, B newer).

    - Run A creates Requirement X.
    - Run B creates Requirement Y.
    - Migration 023 creates backfilled set from run B (latest).
    - Draft D1 references Requirement X (from run A) → should NOT link to
      set from run B.
    - Draft D2 references Requirement Y (from run B) → should link to set
      from run B.
    """
    rfp_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    run_a = uuid.uuid4()  # older
    run_b = uuid.uuid4()  # newer

    _run_psycopg(
        """
        INSERT INTO documents (id, doc_id, title, source_type, created_at, updated_at)
        VALUES (%s, %s, 'Test RFP', 'rfp', now(), now())
        """,
        [doc_id, doc_id],
    )

    _run_psycopg(
        """
        INSERT INTO rfps (id, document_id, status, processing_status, analysis_metadata, created_at, updated_at)
        VALUES (%s, %s, 'uploaded', 'pending', '{}'::jsonb, now(), now())
        """,
        [rfp_id, doc_id],
    )

    # Run A (older, initiated first)
    _run_psycopg(
        """
        INSERT INTO extraction_runs (id, rfp_id, document_id, doc_id, status, requirement_count, errors, created_at, updated_at, initiated_at)
        VALUES (%s, %s, %s, 'DOC-A', 'completed', 1, '[]'::jsonb, now(), now(), now() - interval '1 hour')
        """,
        [run_a, rfp_id, doc_id],
    )

    # Run B (newer, initiated after A)
    _run_psycopg(
        """
        INSERT INTO extraction_runs (id, rfp_id, document_id, doc_id, status, requirement_count, errors, created_at, updated_at, initiated_at)
        VALUES (%s, %s, %s, 'DOC-B', 'completed', 1, '[]'::jsonb, now(), now(), now())
        """,
        [run_b, rfp_id, doc_id],
    )

    # Requirement X from run A
    req_x = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO requirements (id, rfp_id, document_id, run_id, requirement_key, doc_id, text, section_title, section_path, page_number, character_start, character_end, modality, category, cross_references, confidence, uncertainty_notes, extraction_method, created_at)
        VALUES (%s, %s, %s, %s, 'REQ-X', 'DOC-A', 'Requirement X text', 'Section 1', '1', 1, 0, 100, 'mandatory', 'functional', '[]'::jsonb, 0.95, '[]'::jsonb, 'llm', now())
        """,
        [req_x, rfp_id, doc_id, run_a],
    )

    # Requirement Y from run B
    req_y = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO requirements (id, rfp_id, document_id, run_id, requirement_key, doc_id, text, section_title, section_path, page_number, character_start, character_end, modality, category, cross_references, confidence, uncertainty_notes, extraction_method, created_at)
        VALUES (%s, %s, %s, %s, 'REQ-Y', 'DOC-B', 'Requirement Y text', 'Section 2', '2', 1, 101, 200, 'optional', 'technical', '[]'::jsonb, 0.85, '[]'::jsonb, 'llm', now())
        """,
        [req_y, rfp_id, doc_id, run_b],
    )

    # Draft D1 references Requirement X (from run A)
    draft_d1 = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO draft_generation_runs (id, requirement_id, requirement_text_snapshot, requirement_set_id, requirement_set_version, requirement_set_item_id, draft_answer, citations, evidence_found, uncertainty, uncertainty_notes, compliance_status, compliance_rationale, edited_answer, composed_answer, composed_segments, integrity, excluded_claims, review_notes, claim_semantic_results, status, errors, created_at, updated_at)
        VALUES (%s, %s, NULL, NULL, NULL, NULL, 'Draft D1 answer', '[]'::jsonb, true, 'supported', '[]'::jsonb, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 'completed', '[]'::jsonb, now(), now())
        """,
        [draft_d1, req_x],
    )

    # Draft D2 references Requirement Y (from run B)
    draft_d2 = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO draft_generation_runs (id, requirement_id, requirement_text_snapshot, requirement_set_id, requirement_set_version, requirement_set_item_id, draft_answer, citations, evidence_found, uncertainty, uncertainty_notes, compliance_status, compliance_rationale, edited_answer, composed_answer, composed_segments, integrity, excluded_claims, review_notes, claim_semantic_results, status, errors, created_at, updated_at)
        VALUES (%s, %s, NULL, NULL, NULL, NULL, 'Draft D2 answer', '[]'::jsonb, true, 'supported', '[]'::jsonb, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 'completed', '[]'::jsonb, now(), now())
        """,
        [draft_d2, req_y],
    )

    # Evidence run E1 references Requirement X (from run A) → should NOT link
    ev_e1 = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO evidence_retrieval_runs (id, requirement_id, requirement_text_snapshot, requirement_set_item_id, query_text, status, evidence_count, errors, created_at, updated_at)
        VALUES (%s, %s, NULL, NULL, 'query one', 'completed', 2, '[]'::jsonb, now(), now())
        """,
        [ev_e1, req_x],
    )

    # Evidence run E2 references Requirement Y (from run B) → should link
    ev_e2 = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO evidence_retrieval_runs (id, requirement_id, requirement_text_snapshot, requirement_set_item_id, query_text, status, evidence_count, errors, created_at, updated_at)
        VALUES (%s, %s, NULL, NULL, 'query two', 'completed', 1, '[]'::jsonb, now(), now())
        """,
        [ev_e2, req_y],
    )

    # Evaluation run (no requirement_id → cannot prove provenance)
    eval_run = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO evaluation_runs (id, rfp_id, status, started_at, completed_at, error_message, model_metadata, requirement_set_id, requirement_set_version, created_at, updated_at)
        VALUES (%s, %s, 'completed', now(), now(), NULL, '{}'::jsonb, NULL, NULL, now(), now())
        """,
        [eval_run, rfp_id],
    )

    # Draft with NULL requirement_id → should remain untouched
    draft_null = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO draft_generation_runs (id, requirement_id, requirement_text_snapshot, requirement_set_id, requirement_set_version, requirement_set_item_id, draft_answer, citations, evidence_found, uncertainty, uncertainty_notes, compliance_status, compliance_rationale, edited_answer, composed_answer, composed_segments, integrity, excluded_claims, review_notes, claim_semantic_results, status, errors, created_at, updated_at)
        VALUES (%s, NULL, NULL, NULL, NULL, NULL, 'Draft null answer', '[]'::jsonb, false, 'none', '[]'::jsonb, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 'pending', '[]'::jsonb, now(), now())
        """,
        [draft_null],
    )

    return {
        "rfp_id": rfp_id,
        "run_a": run_a,
        "run_b": run_b,
        "req_x": req_x,
        "req_y": req_y,
        "draft_d1": draft_d1,
        "draft_d2": draft_d2,
        "ev_e1": ev_e1,
        "ev_e2": ev_e2,
        "eval_run": eval_run,
        "draft_null": draft_null,
    }


def _seed_duplicate_items_scenario():
    """Seed: duplicate (requirement_set_id, source_requirement_id) pairs."""
    rfp_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    run_a = uuid.uuid4()

    _run_psycopg(
        """
        INSERT INTO documents (id, doc_id, title, source_type, created_at, updated_at)
        VALUES (%s, %s, 'Test RFP', 'rfp', now(), now())
        """,
        [doc_id, doc_id],
    )

    _run_psycopg(
        """
        INSERT INTO rfps (id, document_id, status, processing_status, analysis_metadata, created_at, updated_at)
        VALUES (%s, %s, 'uploaded', 'pending', '{}'::jsonb, now(), now())
        """,
        [rfp_id, doc_id],
    )

    _run_psycopg(
        """
        INSERT INTO extraction_runs (id, rfp_id, document_id, doc_id, status, requirement_count, errors, created_at, updated_at, initiated_at)
        VALUES (%s, %s, %s, 'DOC-A', 'completed', 1, '[]'::jsonb, now(), now(), now())
        """,
        [run_a, rfp_id, doc_id],
    )

    req_a = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO requirements (id, rfp_id, document_id, run_id, requirement_key, doc_id, text, section_title, section_path, page_number, character_start, character_end, modality, category, cross_references, confidence, uncertainty_notes, extraction_method, created_at)
        VALUES (%s, %s, %s, %s, 'REQ-A', 'DOC-A', 'Requirement A text', 'Section 1', '1', 1, 0, 100, 'mandatory', 'functional', '[]'::jsonb, 0.95, '[]'::jsonb, 'llm', now())
        """,
        [req_a, rfp_id, doc_id, run_a],
    )

    # Create a set seeded from run A
    set_id = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO requirement_sets (id, rfp_id, version, is_active, source_extraction_run_id, backfilled_by_migration, item_count, created_at)
        VALUES (%s, %s, 1, true, %s, false, 0, now())
        """,
        [set_id, rfp_id, run_a],
    )

    # Insert two items with the same (requirement_set_id, source_requirement_id)
    item_1 = uuid.uuid4()
    item_2 = uuid.uuid4()
    _run_psycopg(
        """
        INSERT INTO requirement_set_items (id, requirement_set_id, requirement_key, text, modality, category, item_type, source_references, origin, source_requirement_id, position, is_deleted, created_at)
        VALUES (%s, %s, 'KEY-1', 'Item one text', 'mandatory', 'functional', NULL, '[]'::jsonb, 'ai_extracted', %s, 0, false, now()),
               (%s, %s, 'KEY-2', 'Item two text', 'mandatory', 'functional', NULL, '[]'::jsonb, 'ai_extracted', %s, 1, false, now())
        """,
        [item_1, set_id, req_a, item_2, set_id, req_a],
    )

    return {"set_id": set_id, "req_a": req_a}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMigration024Provenance:
    """Tests for migration 024 historical provenance correction."""

    def test_migration_applies_cleanly(self, scratch_db):
        """Migration 024 applies without error on a clean DB at 023."""
        assert _get_alembic_version() == "023"
        _run_alembic_upgrade_024()
        assert _get_alembic_version() == "024"

    def test_unique_index_created(self, scratch_db):
        """The unique partial index exists after migration 024."""
        _run_alembic_upgrade_024()
        rows = _run_psycopg(
            """
            SELECT indexname FROM pg_indexes
            WHERE tablename = 'requirement_set_items'
              AND indexname = 'uq_requirement_set_item_source_req'
            """,
            fetch=True,
        )
        assert len(rows) == 1, "Unique index should exist"

    def test_draft_from_older_run_not_linked_to_newer_set(
        self, scratch_db
    ):
        """Part 2: Draft from run A must NOT link to set from run B."""
        _stamp_022()
        data = _seed_two_runs_draft_scenario()
        _run_alembic_upgrade_023()
        _run_alembic_upgrade_024()

        # Draft D1 (from run A) → set_id/version/item_id must be NULL
        # because the active set is from run B, not run A.
        rows = _run_psycopg(
            """
            SELECT requirement_set_id, requirement_set_version, requirement_set_item_id, requirement_text_snapshot
            FROM draft_generation_runs
            WHERE id = %s
            """,
            [data["draft_d1"]],
            fetch=True,
        )
        assert rows, "Draft D1 should exist"
        row = rows[0]
        assert row[0] is None, "D1 requirement_set_id must be NULL (wrong run)"
        assert row[1] is None, "D1 requirement_set_version must be NULL (wrong run)"
        assert row[2] is None, "D1 requirement_set_item_id must be NULL (wrong run)"
        assert row[3] == "Requirement X text", "D1 text_snapshot must be preserved"

        # Draft D2 (from run B) → should link to set from run B
        rows = _run_psycopg(
            """
            SELECT requirement_set_id, requirement_set_version, requirement_set_item_id, requirement_text_snapshot
            FROM draft_generation_runs
            WHERE id = %s
            """,
            [data["draft_d2"]],
            fetch=True,
        )
        assert rows, "Draft D2 should exist"
        row = rows[0]
        assert row[0] is not None, "D2 requirement_set_id must be set (correct run)"
        assert row[1] is not None, "D2 requirement_set_version must be set (correct run)"
        assert row[2] is not None, "D2 requirement_set_item_id must be set (correct run)"
        assert row[3] == "Requirement Y text", "D2 text_snapshot must be preserved"

    def test_evidence_provenance_matching_and_mismatching(self, scratch_db):
        """Part 4: Evidence provenance with matching and mismatching runs."""
        _stamp_022()
        data = _seed_two_runs_draft_scenario()
        _run_alembic_upgrade_023()
        _run_alembic_upgrade_024()

        # Evidence E1 (from run A) → set_id/version/item_id must be NULL
        rows = _run_psycopg(
            """
            SELECT requirement_set_id, requirement_set_version, requirement_set_item_id, requirement_text_snapshot
            FROM evidence_retrieval_runs
            WHERE id = %s
            """,
            [data["ev_e1"]],
            fetch=True,
        )
        assert rows, "Evidence E1 should exist"
        row = rows[0]
        assert row[0] is None, "E1 requirement_set_id must be NULL (wrong run)"
        assert row[1] is None, "E1 requirement_set_version must be NULL (wrong run)"
        assert row[2] is None, "E1 requirement_set_item_id must be NULL (wrong run)"
        assert row[3] == "Requirement X text", "E1 text_snapshot must be preserved"

        # Evidence E2 (from run B) → should link to set from run B
        rows = _run_psycopg(
            """
            SELECT requirement_set_id, requirement_set_version, requirement_set_item_id, requirement_text_snapshot
            FROM evidence_retrieval_runs
            WHERE id = %s
            """,
            [data["ev_e2"]],
            fetch=True,
        )
        assert rows, "Evidence E2 should exist"
        row = rows[0]
        assert row[0] is not None, "E2 requirement_set_id must be set (correct run)"
        assert row[1] is not None, "E2 requirement_set_version must be set (correct run)"
        assert row[2] is not None, "E2 requirement_set_item_id must be set (correct run)"
        assert row[3] == "Requirement Y text", "E2 text_snapshot must be preserved"

    def test_evaluation_run_provenance_remains_null(self, scratch_db):
        """Part 5: EvaluationRun has no requirement_id → provenance stays NULL."""
        _stamp_022()
        data = _seed_two_runs_draft_scenario()
        _run_alembic_upgrade_023()
        _run_alembic_upgrade_024()

        rows = _run_psycopg(
            """
            SELECT requirement_set_id, requirement_set_version
            FROM evaluation_runs
            WHERE id = %s
            """,
            [data["eval_run"]],
            fetch=True,
        )
        assert rows, "Evaluation run should exist"
        row = rows[0]
        assert row[0] is None, "EvaluationRun requirement_set_id must be NULL"
        assert row[1] is None, "EvaluationRun requirement_set_version must be NULL"

    def test_null_requirement_id_untouched(self, scratch_db):
        """Part 7: Historical rows with NULL requirement_id remain untouched."""
        _stamp_022()
        data = _seed_two_runs_draft_scenario()
        _run_alembic_upgrade_023()
        _run_alembic_upgrade_024()

        rows = _run_psycopg(
            """
            SELECT requirement_set_id, requirement_set_version, requirement_set_item_id, requirement_text_snapshot
            FROM draft_generation_runs
            WHERE id = %s
            """,
            [data["draft_null"]],
            fetch=True,
        )
        assert rows, "Draft with NULL requirement_id should exist"
        row = rows[0]
        assert row[0] is None
        assert row[1] is None
        assert row[2] is None
        assert row[3] is None, "text_snapshot should remain NULL when no requirement_id"

    def test_duplicate_items_fail_migration(self, scratch_db):
        """Part 4: Duplicate (set_id, source_requirement_id) → migration fails."""
        data = _seed_duplicate_items_scenario()

        # Migration should fail with a clear error about duplicates.
        try:
            _run_alembic_upgrade_024()
            assert False, "Migration should have raised an error for duplicates"
        except Exception as exc:
            msg = str(exc)
            assert "duplicate" in msg.lower(), (
                f"Error should mention duplicates, got: {msg}"
            )
            assert "requirement_set_id" in msg.lower() or "source_requirement_id" in msg.lower()

        # Alembic version should still be 023 (failed migration doesn't advance)
        assert _get_alembic_version() == "023"

    def test_migration_rerun_idempotent(self, scratch_db):
        """Part 8: Running migration 024 twice gives the same result."""
        _stamp_022()
        data = _seed_two_runs_draft_scenario()
        _run_alembic_upgrade_023()
        _run_alembic_upgrade_024()

        # Capture state after first run
        state_1 = _run_psycopg(
            """
            SELECT id, requirement_set_id, requirement_set_version, requirement_set_item_id, requirement_text_snapshot
            FROM draft_generation_runs
            ORDER BY id
            """,
            fetch=True,
        )

        # Run migration again
        _run_alembic_upgrade_024()

        # Capture state after second run
        state_2 = _run_psycopg(
            """
            SELECT id, requirement_set_id, requirement_set_version, requirement_set_item_id, requirement_text_snapshot
            FROM draft_generation_runs
            ORDER BY id
            """,
            fetch=True,
        )

        assert state_1 == state_2, "Migration rerun should produce identical state"

    def test_downgrade_preserves_data(self, scratch_db):
        """Downgrade drops the index but preserves provenance field values."""
        _stamp_022()
        data = _seed_two_runs_draft_scenario()
        _run_alembic_upgrade_023()
        _run_alembic_upgrade_024()

        # Capture state after upgrade
        state_upgrade = _run_psycopg(
            """
            SELECT id, requirement_set_id, requirement_set_version, requirement_set_item_id, requirement_text_snapshot
            FROM draft_generation_runs
            ORDER BY id
            """,
            fetch=True,
        )

        # Downgrade
        _run_alembic_downgrade_023()
        assert _get_alembic_version() == "023"

        # Index should be gone
        rows = _run_psycopg(
            """
            SELECT indexname FROM pg_indexes
            WHERE tablename = 'requirement_set_items'
              AND indexname = 'uq_requirement_set_item_source_req'
            """,
            fetch=True,
        )
        assert len(rows) == 0, "Unique index should be dropped on downgrade"

        # Provenance values should be preserved (not reversed)
        state_downgrade = _run_psycopg(
            """
            SELECT id, requirement_set_id, requirement_set_version, requirement_set_item_id, requirement_text_snapshot
            FROM draft_generation_runs
            ORDER BY id
            """,
            fetch=True,
        )
        assert state_upgrade == state_downgrade, (
            "Downgrade should preserve provenance field values"
        )


# ---------------------------------------------------------------------------
# Model-level tests (no database required)
# ---------------------------------------------------------------------------


class TestRequirementSetItemIndex:
    """Tests that the SQLAlchemy index metadata matches migration 024.

    These are pure unit tests that inspect the model's Table metadata; no
    database connection is required.
    """

    def test_index_name_matches_migration(self):
        """Index name must match migration 024 exactly."""
        index = self._find_index("uq_requirement_set_item_source_req")
        assert index is not None, (
            "Index uq_requirement_set_item_source_req must exist on "
            "RequirementSetItem"
        )

    def test_index_columns_match_migration(self):
        """Index columns must be (requirement_set_id, source_requirement_id)."""
        index = self._find_index("uq_requirement_set_item_source_req")
        assert index is not None
        col_names = [c.name for c in index.columns]
        assert col_names == ["requirement_set_id", "source_requirement_id"], (
            f"Expected columns ['requirement_set_id', 'source_requirement_id'], "
            f"got {col_names}"
        )

    def test_index_is_unique(self):
        """Index must be unique=True."""
        index = self._find_index("uq_requirement_set_item_source_req")
        assert index is not None
        assert index.unique is True, "Index must be unique"

    def test_index_has_postgresql_where_predicate(self):
        """Index must declare the partial predicate from migration 024."""
        index = self._find_index("uq_requirement_set_item_source_req")
        assert index is not None
        dialect_opts = index.dialect_options.get("postgresql", {})
        where = dialect_opts.get("where")
        assert where is not None, (
            "Index must declare postgresql_where predicate"
        )
        where_sql = str(where).lower()
        assert "source_requirement_id is not null" in where_sql, (
            f"Predicate must exclude NULL source_requirement_id, got: {where_sql}"
        )

    def test_multiple_null_source_requirement_id_allowed(self):
        """A partial unique index on source_requirement_id permits multiple
        NULL values (NULLs are excluded from the index)."""
        index = self._find_index("uq_requirement_set_item_source_req")
        assert index is not None
        dialect_opts = index.dialect_options.get("postgresql", {})
        where = dialect_opts.get("where")
        assert where is not None
        where_sql = str(where).lower()
        assert "source_requirement_id is not null" in where_sql, (
            "Partial index excludes NULLs, so multiple NULLs are allowed"
        )

    @staticmethod
    def _find_index(name: str):
        """Find an Index by name in RequirementSetItem.__table_args__."""
        from app.models.requirement_set import RequirementSetItem
        from sqlalchemy import Index

        for arg in RequirementSetItem.__table_args__:
            if isinstance(arg, Index) and arg.name == name:
                return arg
        return None


class TestVersionAmbiguity:
    """Tests for the historical version-ambiguity investigation (Problem B).

    These establish whether the schema permits multiple RequirementSet
    versions sharing the same source_extraction_run_id. Through normal
    application code this cannot occur (only create_requirement_set_from_items
    sets source_extraction_run_id, called once for v1; bulk_save_requirements
    leaves it NULL; migration 023 sets it once).  At the schema level there is
    no uniqueness constraint on source_extraction_run_id, so the schema itself
    does not prevent it.  Migration 024's active-set lookup is unambiguous
    because only one active set exists per RFP (partial unique index
    uq_rfp_active_requirement_set).  No historical version provenance is
    fabricated.
    """

    def test_source_extraction_run_id_is_nullable(self):
        """source_extraction_run_id column must be nullable."""
        from app.models.requirement_set import RequirementSet

        col = RequirementSet.__table__.columns["source_extraction_run_id"]
        assert col.nullable is True, (
            "source_extraction_run_id must be nullable"
        )

    def test_no_unique_constraint_on_source_extraction_run_id(self):
        """RequirementSet must NOT have a unique constraint on
        source_extraction_run_id (schema permits multiple versions sharing
        one source extraction run at the DB level, though app code prevents
        it)."""
        from app.models.requirement_set import RequirementSet
        from sqlalchemy import UniqueConstraint

        constraint_names = []
        for arg in RequirementSet.__table_args__:
            if isinstance(arg, UniqueConstraint):
                constraint_names.append(arg.name)
        # No constraint should reference only source_extraction_run_id.
        src_run_constraints = [
            c for c in constraint_names if "source_extraction_run_id" in c
        ]
        assert src_run_constraints == [], (
            f"No unique constraint on source_extraction_run_id expected, "
            f"found: {src_run_constraints}"
        )

    def test_active_set_uniqueness_partial_index_documents_safety(self):
        """Migration 021 creates a partial unique index
        uq_rfp_active_requirement_set on (rfp_id) WHERE is_active = true,
        ensuring exactly one active set per RFP.  This bounds migration 024's
        active-set subquery to at most one row, making LIMIT 1 safe."""
        # This is documented in migration 021 and migration 024's docstring.
        # The model itself does not declare this partial index (it is created
        # via op.execute in migration 021), so we verify via the migration
        # source text instead.
        import pathlib

        mig_path = pathlib.Path(
            "alembic/versions/021_create_requirement_sets.py"
        )
        source = mig_path.read_text()
        assert "uq_rfp_active_requirement_set" in source
        assert "WHERE is_active = true" in source


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
