"""End-to-end compatibility test: checkpointed raw extraction output → matching/scoring.

Builds deterministic mock section outcomes (no provider calls, no real PDFs),
serializes them into the existing run_baseline raw-output format, then feeds the
result through eval_matching.load_extracted_items / match_items / compute_metrics
to prove the checkpointed output is compatible with the existing matching and
scoring workflow.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.modules.rfp.section_extraction import (
    Actionability,
    ExtractionCategory,
    ExtractedItem,
    SectionExtractionOutcome,
)
from app.requirements.classification import RequirementCategory, RequirementModality
from app.requirements.schema import SourceRef

from tests.eval_dataset.eval_matching import (
    GroundTruthItem,
    MatchResultType,
    compute_metrics,
    load_extracted_items,
    match_items,
)
from tests.eval_dataset.run_baseline import serialize_item, serialize_outcome


def _source_ref() -> SourceRef:
    return SourceRef(
        page_number=1,
        section_title="Scope of Work",
        section_path="1",
        character_start=0,
        character_end=40,
        element_text="The contractor shall provide a portal.",
    )


def _item(text: str, item_type: str = "requirement") -> ExtractedItem:
    return ExtractedItem(
        text=text,
        item_type=ExtractionCategory(item_type),
        actionability=Actionability.ACTIONABLE,
        category=RequirementCategory.FUNCTIONAL,
        modality=RequirementModality.MANDATORY,
        confidence=0.95,
        source_section="Scope of Work",
        source_page=1,
        character_start=0,
        character_end=len(text),
        source_references=[_source_ref()],
        uncertainty_notes=[],
    )


def _outcome(title: str, items) -> SectionExtractionOutcome:
    return SectionExtractionOutcome(
        section_title=title,
        section_path="1",
        pages=[1],
        status="completed",
        items=list(items),
        error=None,
        warnings=[],
    )


def _build_raw_output(tmp_path: Path) -> Path:
    """Serialize mock outcomes into the existing run_baseline raw-output format."""
    items = [
        _item("The contractor shall provide a portal."),
        _item("The system must support SAML 2.0 single sign-on.", "requirement"),
        _item("The vendor shall provide a user guide.", "deliverable"),
    ]
    outcomes = [
        _outcome("Scope of Work", items[:1]),
        _outcome("Functional Requirements", items[1:]),
    ]

    raw = {
        "run_metadata": {
            "run_id": "mockrun0001",
            "timestamp": "2026-12-31T00:00:00Z",
            "dataset_version": "rfp_benchmark_v1",
            "provider": "MockProvider",
            "model": "mock-model",
            "document_id": "docA",
            "page_count": 1,
            "total_characters": 200,
            "input_fixtures": ["NUMBERED_PAGE"],
            "input_pages": [{"page_number": 1, "character_start": 0, "character_end": 200, "text_length": 200}],
        },
        "extraction_summary": {
            "total_sections": 2,
            "completed_sections": 2,
            "failed_sections": 0,
            "incomplete": False,
            "total_items_extracted": len(items),
            "warnings": [],
        },
        "sections": [serialize_outcome(o) for o in outcomes],
        "items": [serialize_item(i) for i in items],
    }

    out_path = tmp_path / "baseline_mock_20261231T000000Z_mockrun0001.json"
    out_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def _ground_truth():
    return [
        GroundTruthItem(
            id="GT-1", text="The contractor shall provide a portal.", classification="actionable",
            quality="high", expected_item_type="requirement", needs_human_review=False,
            source_fixture="NUMBERED_PAGE", section="1", page=1,
        ),
        GroundTruthItem(
            id="GT-2", text="The system must support SAML 2.0 single sign-on.", classification="actionable",
            quality="high", expected_item_type="requirement", needs_human_review=False,
            source_fixture="NUMBERED_PAGE", section="1", page=1,
        ),
        GroundTruthItem(
            id="GT-3", text="The vendor shall provide a user guide.", classification="actionable",
            quality="high", expected_item_type="deliverable", needs_human_review=False,
            source_fixture="NUMBERED_PAGE", section="1", page=1,
        ),
    ]


def test_checkpointed_raw_output_feeds_matching_and_scoring(tmp_path):
    """Checkpointed raw extraction output converts to matching input and scores validly."""
    raw_path = _build_raw_output(tmp_path)

    # Step 1: existing matching workflow can load the checkpointed raw output.
    extracted = load_extracted_items(raw_path)
    assert len(extracted) == 3
    assert extracted[0].text == "The contractor shall provide a portal."
    assert extracted[0].item_type == "requirement"
    assert extracted[0].source_page == 1
    assert extracted[0].source_refs == [{"page_number": 1, "section_title": "Scope of Work", "section_path": "1", "character_start": 0, "character_end": 40, "element_text": "The contractor shall provide a portal."}]

    # Step 2: match against ground truth.
    gt = _ground_truth()
    results, stats = match_items(gt, extracted, input_fixtures={"NUMBERED_PAGE"})

    # All three actionable GT items match exactly with correct item types.
    tp = [r for r in results if r.result_type == MatchResultType.TRUE_POSITIVE]
    assert len(tp) == 3, tp
    assert stats["true_positive"] == 3
    assert stats["false_negative"] == 0
    assert stats["false_positive"] == 0

    # Step 3: compute_metrics produces valid results.
    metrics = compute_metrics(stats, actionable_gt_count=3)
    strict = metrics["strict"]
    coverage = metrics["extraction_coverage"]
    assert strict["precision"] == 1.0
    assert strict["recall"] == 1.0
    assert strict["f1"] == 1.0
    assert coverage["precision"] == 1.0
    assert coverage["recall"] == 1.0
    assert coverage["f1"] == 1.0

    # Per-result dicts are JSON-serializable (scoring output is valid).
    for r in results:
        d = r.to_dict()
        json.dumps(d, ensure_ascii=False)


def test_checkpointed_raw_output_handles_mismatches_and_misses(tmp_path):
    """Checkpointed output correctly scores item-type mismatches and false negatives."""
    # Only one item extracted; a second GT item is missed (false negative).
    items = [_item("The contractor shall provide a portal.", "deliverable")]
    outcomes = [_outcome("Scope of Work", items)]

    raw = {
        "run_metadata": {
            "run_id": "mockrun0002", "timestamp": "2026-12-31T00:00:00Z",
            "dataset_version": "rfp_benchmark_v1", "provider": "MockProvider",
            "model": "mock-model", "document_id": "docA", "page_count": 1,
            "total_characters": 200, "input_fixtures": ["NUMBERED_PAGE"],
            "input_pages": [{"page_number": 1, "character_start": 0, "character_end": 200, "text_length": 200}],
        },
        "extraction_summary": {
            "total_sections": 1, "completed_sections": 1, "failed_sections": 0,
            "incomplete": False, "total_items_extracted": 1, "warnings": [],
        },
        "sections": [serialize_outcome(o) for o in outcomes],
        "items": [serialize_item(i) for i in items],
    }
    raw_path = tmp_path / "baseline_mock_2.json"
    raw_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")

    extracted = load_extracted_items(raw_path)
    assert len(extracted) == 1

    gt = _ground_truth()[:2]  # portal (requirement) + SAML (requirement)
    results, stats = match_items(gt, extracted, input_fixtures={"NUMBERED_PAGE"})

    # Portal extracted as deliverable but GT expects requirement → item_type_mismatch (counts as FN).
    mismatches = [r for r in results if r.result_type == MatchResultType.ITEM_TYPE_MISMATCH]
    fns = [r for r in results if r.result_type == MatchResultType.FALSE_NEGATIVE]
    assert len(mismatches) == 1
    assert len(fns) == 1  # SAML not extracted

    metrics = compute_metrics(stats, actionable_gt_count=2)
    assert metrics["strict"]["precision"] == 0.0  # tp=0, fp=0 → 0
    assert metrics["strict"]["recall"] == 0.0     # tp=0 / 2
    assert metrics["strict"]["item_type_mismatches"] == 1
