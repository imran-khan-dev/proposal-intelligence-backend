"""Correct historical requirement-set provenance from migration 023.

Migration 023 backfilled draft/evidence run provenance by linking to the
active RequirementSet for the RFP, without verifying that the set's
source_extraction_run_id matches the Requirement's originating run_id.
This caused misleading provenance when an RFP had multiple extraction runs.

Migration 024 corrects this by only assigning set/item provenance when
RequirementSet.source_extraction_run_id == Requirement.run_id (same
originating extraction run) AND the set belongs to the same RFP.

It also adds a unique index on
requirement_set_items(requirement_set_id, source_requirement_id)
to prevent ambiguous item matching.

Version ambiguity investigation:
--------------------------------
Migration 024 links historical drafts/evidence to a RequirementSet only when
RequirementSet.source_extraction_run_id == Requirement.run_id AND the set is
active.  A concern is whether multiple historical versions of a set could
share the same source_extraction_run_id, making it impossible to prove which
version a historical run originally used.

Investigation of the save/versioning code paths:
  * app/modules/rfp/service.py:517 — create_requirement_set_from_items() sets
    source_extraction_run_id=attempt_id, but is called exactly once (initial
    v1 creation after RFP completion).
  * app/requirements/repository.py:682-687 — bulk_save_requirements() creates
    new versions but does NOT pass source_extraction_run_id, so new versions
    always get NULL.
  * Migration 023 sets source_extraction_run_id once for its backfilled set.

Conclusion: Through normal application code, each source_extraction_run_id is
assigned to at most one RequirementSet. Multiple versions sharing the same
source_extraction_run_id cannot occur via the application. Therefore migration
024's active-set lookup (bounded by the partial unique index
uq_rfp_active_requirement_set, which allows exactly one active set per RFP)
is unambiguous. No historical version provenance is fabricated.

If future code paths assign source_extraction_run_id to multiple sets, the
LIMIT 1 subquery could become ambiguous; at that point provenance should be
left NULL when more than one active set matches.
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '024'
down_revision = '023'
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()

    # --- Step 0: Add missing provenance columns to evidence_retrieval_runs.
    # Migration 022 added requirement_set_id/version to evaluation_runs and
    # draft_generation_runs but overlooked evidence_retrieval_runs.  The
    # SQLAlchemy model (app/models/drafting.py) expects these columns.
    op.add_column(
        "evidence_retrieval_runs",
        sa.Column(
            "requirement_set_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("requirement_sets.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column(
        "evidence_retrieval_runs",
        sa.Column("requirement_set_version", sa.Integer, nullable=True),
    )
    op.create_index(
        "ix_evidence_runs_req_set_id",
        "evidence_retrieval_runs",
        ["requirement_set_id"],
    )

    # --- Step 1: Detect existing duplicate (requirement_set_id,
    # source_requirement_id) pairs and fail rather than silently choosing one.
    duplicates = conn.execute(sa.text("""
        SELECT requirement_set_id, source_requirement_id, COUNT(*) as cnt
        FROM requirement_set_items
        WHERE source_requirement_id IS NOT NULL
        GROUP BY requirement_set_id, source_requirement_id
        HAVING COUNT(*) > 1
    """)).fetchall()
    if duplicates:
        detail = "; ".join(
            f"set_id={row[0]}, source_requirement_id={row[1]}, count={row[2]}"
            for row in duplicates[:10]
        )
        raise RuntimeError(
            "Migration 024 cannot proceed: duplicate "
            "(requirement_set_id, source_requirement_id) pairs exist in "
            "requirement_set_items. Resolve duplicates before running this "
            "migration. Examples: " + detail
        )

    # --- Step 2: Add unique index to prevent ambiguous item matching.
    op.execute(sa.text("""
        CREATE UNIQUE INDEX IF NOT EXISTS
        uq_requirement_set_item_source_req
        ON requirement_set_items (requirement_set_id, source_requirement_id)
        WHERE source_requirement_id IS NOT NULL
    """))

    # --- Step 3: Correct historical draft provenance.
    # Only assign set/item provenance when the active RequirementSet was
    # seeded from the same extraction run that produced the Requirement.
    # Never associate a draft with a different extraction run merely because
    # its set is active. When no matching set+item can be proven, leave
    # requirement_set_id/version/item_id NULL. Always preserve the correct
    # requirement_text_snapshot from the source Requirement.
    conn.execute(sa.text("""
        UPDATE draft_generation_runs dgr
        SET requirement_text_snapshot = r.text,
            requirement_set_id = (
                SELECT rs.id FROM requirement_sets rs
                WHERE rs.rfp_id = r.rfp_id
                  AND rs.source_extraction_run_id = r.run_id
                  AND rs.is_active = true
                LIMIT 1
            ),
            requirement_set_version = (
                SELECT rs.version FROM requirement_sets rs
                WHERE rs.rfp_id = r.rfp_id
                  AND rs.source_extraction_run_id = r.run_id
                  AND rs.is_active = true
                LIMIT 1
            ),
            requirement_set_item_id = (
                SELECT rsi.id FROM requirement_set_items rsi
                JOIN requirement_sets rs ON rs.id = rsi.requirement_set_id
                WHERE rs.rfp_id = r.rfp_id
                  AND rs.source_extraction_run_id = r.run_id
                  AND rs.is_active = true
                  AND rsi.source_requirement_id = dgr.requirement_id
                  AND rsi.requirement_key IS NOT NULL
                LIMIT 1
            )
        FROM requirements r
        WHERE dgr.requirement_id = r.id
    """))

    # --- Step 4: Correct historical evidence provenance.
    # Same originating-run validation as drafts. Also populate
    # requirement_set_id and requirement_set_version (023 only set item_id).
    conn.execute(sa.text("""
        UPDATE evidence_retrieval_runs err
        SET requirement_text_snapshot = r.text,
            requirement_set_id = (
                SELECT rs.id FROM requirement_sets rs
                WHERE rs.rfp_id = r.rfp_id
                  AND rs.source_extraction_run_id = r.run_id
                  AND rs.is_active = true
                LIMIT 1
            ),
            requirement_set_version = (
                SELECT rs.version FROM requirement_sets rs
                WHERE rs.rfp_id = r.rfp_id
                  AND rs.source_extraction_run_id = r.run_id
                  AND rs.is_active = true
                LIMIT 1
            ),
            requirement_set_item_id = (
                SELECT rsi.id FROM requirement_set_items rsi
                JOIN requirement_sets rs ON rs.id = rsi.requirement_set_id
                WHERE rs.rfp_id = r.rfp_id
                  AND rs.source_extraction_run_id = r.run_id
                  AND rs.is_active = true
                  AND rsi.source_requirement_id = err.requirement_id
                LIMIT 1
            )
        FROM requirements r
        WHERE err.requirement_id = r.id
    """))

    # --- Step 5: EvaluationRun provenance is intentionally left NULL.
    # EvaluationRun has no requirement_id field, so there is no reliable
    # bridge from an evaluation run to a specific Requirement/
    # RequirementSetItem. Historical evaluation provenance cannot be
    # reconstructed from the existing schema.


def downgrade() -> None:
    # Drop the unique index added in upgrade.
    op.execute(sa.text("""
        DROP INDEX IF EXISTS uq_requirement_set_item_source_req
    """))

    # Drop the columns added to evidence_retrieval_runs in upgrade.
    op.drop_index(
        "ix_evidence_runs_req_set_id", table_name="evidence_retrieval_runs"
    )
    op.drop_column("evidence_retrieval_runs", "requirement_set_version")
    op.drop_column("evidence_retrieval_runs", "requirement_set_id")

    # Note: provenance field values (requirement_set_id,
    # requirement_set_version, requirement_set_item_id,
    # requirement_text_snapshot) on draft_generation_runs and
    # evidence_retrieval_runs are NOT reversed.  These values are harmless
    # and reflect the state at the time they were recorded.  Reversing them
    # would require knowing which values were set by this migration vs.
    # application code, which is not reliably distinguishable without
    # additional tracking.  Application-created requirement sets and
    # manually edited requirement-set items are preserved.
