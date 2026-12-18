"""Backfill RequirementSet v1 for RFPs with completed extraction runs.

Revision ID: 023
Revises: 022
Create Date: 2026-12-18
"""

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = '023'
down_revision = '022'
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()

    # For each RFP with a completed extraction run, create RequirementSet v1
    # only if no active set already exists.  Mark migration-created sets with
    # backfilled_by_migration=true so downgrade can safely distinguish them
    # from application-created sets.
    rfps_with_runs = conn.execute(sa.text("""
        SELECT DISTINCT r.id as rfp_id
        FROM rfps r
        JOIN extraction_runs er ON er.rfp_id = r.id
        WHERE er.status = 'completed'
        ORDER BY r.id
    """)).fetchall()

    for row in rfps_with_runs:
        rfp_id = row[0]

        # Skip if an active set already exists (idempotent re-run).
        existing_active = conn.execute(sa.text("""
            SELECT 1 FROM requirement_sets
            WHERE rfp_id = :rfp_id AND is_active = true
            LIMIT 1
        """), {"rfp_id": rfp_id}).fetchone()
        if existing_active:
            continue

        # Find the latest completed extraction run for this RFP.
        latest_run = conn.execute(sa.text("""
            SELECT id FROM extraction_runs
            WHERE rfp_id = :rfp_id AND status = 'completed'
            ORDER BY initiated_at DESC NULLS LAST, id DESC
            LIMIT 1
        """), {"rfp_id": rfp_id}).fetchone()
        if latest_run is None:
            continue
        run_id = latest_run[0]

        # Create RequirementSet v1.
        result = conn.execute(sa.text("""
            INSERT INTO requirement_sets
                (rfp_id, version, is_active, source_extraction_run_id, item_count, backfilled_by_migration, created_at)
            VALUES (:rfp_id, 1, true, :run_id, 0, true, now())
            RETURNING id
        """), {"rfp_id": rfp_id, "run_id": run_id})
        req_set_id = result.scalar()

        # Copy requirements from the extraction run to RequirementSetItems.
        conn.execute(sa.text("""
            INSERT INTO requirement_set_items
                (requirement_set_id, requirement_key, text, modality, category, item_type,
                 source_references, origin, source_requirement_id, position, is_deleted, created_at)
            SELECT
                :req_set_id,
                requirement_key,
                text,
                modality,
                category,
                item_type,
                source_references,
                'ai_extracted',
                id,
                ROW_NUMBER() OVER (ORDER BY page_number NULLS LAST, character_start NULLS LAST) - 1,
                false,
                now()
            FROM requirements
            WHERE run_id = :run_id
        """), {"req_set_id": req_set_id, "run_id": run_id})

        # Update item_count.
        conn.execute(sa.text("""
            UPDATE requirement_sets
            SET item_count = (
                SELECT COUNT(*) FROM requirement_set_items
                WHERE requirement_set_id = :req_set_id
            )
            WHERE id = :req_set_id
        """), {"req_set_id": req_set_id})

    # Backfill requirement_text_snapshot on existing draft runs from the
    # immutable Requirement.text.  Existing drafts reference a Requirement row
    # via requirement_id, and Requirement.text never changes after creation,
    # so this is the exact text that was used at generation time.
    conn.execute(sa.text("""
        UPDATE draft_generation_runs dgr
        SET requirement_text_snapshot = r.text,
            requirement_set_id = (
                SELECT rs.id FROM requirement_sets rs
                WHERE rs.rfp_id = r.rfp_id AND rs.is_active = true
                LIMIT 1
            ),
            requirement_set_version = (
                SELECT rs.version FROM requirement_sets rs
                WHERE rs.rfp_id = r.rfp_id AND rs.is_active = true
                LIMIT 1
            ),
            requirement_set_item_id = (
                SELECT rsi.id FROM requirement_set_items rsi
                JOIN requirement_sets rs ON rs.id = rsi.requirement_set_id
                WHERE rs.rfp_id = r.rfp_id
                  AND rs.is_active = true
                  AND rsi.source_requirement_id = dgr.requirement_id
                  AND rsi.requirement_key IS NOT NULL
                LIMIT 1
            )
        FROM requirements r
        WHERE dgr.requirement_id = r.id
          AND dgr.requirement_text_snapshot IS NULL
    """))

    conn.execute(sa.text("""
        UPDATE evidence_retrieval_runs err
        SET requirement_text_snapshot = r.text,
            requirement_set_item_id = (
                SELECT rsi.id FROM requirement_set_items rsi
                JOIN requirement_sets rs ON rs.id = rsi.requirement_set_id
                WHERE rs.rfp_id = r.rfp_id
                  AND rs.is_active = true
                  AND rsi.source_requirement_id = err.requirement_id
                LIMIT 1
            )
        FROM requirements r
        WHERE err.requirement_id = r.id
          AND err.requirement_text_snapshot IS NULL
    """))


def downgrade() -> None:
    # Delete only migration-created RequirementSets (backfilled_by_migration=true)
    # and their items.  Application-created sets (backfilled_by_migration=false)
    # are preserved to avoid destroying user data.
    op.execute(sa.text("""
        DELETE FROM requirement_set_items
        WHERE requirement_set_id IN (
            SELECT id FROM requirement_sets
            WHERE backfilled_by_migration = true
        )
    """))
    op.execute(sa.text("""
        DELETE FROM requirement_sets
        WHERE backfilled_by_migration = true
    """))

    # Note: requirement_text_snapshot backfill is not reversed.  The snapshot
    # values are harmless and reflect the immutable Requirement.text at the
    # time they were recorded.  Reversing them would require knowing which
    # values were backfilled vs. set by application code, which is not
    # reliably distinguishable without additional tracking.
