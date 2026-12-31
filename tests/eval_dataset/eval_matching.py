#!/usr/bin/env python
"""
Evaluation matching module for Stage 3E.2.4.

Implements one-to-one matching between ground-truth items and extracted items
with proper handling of duplicates, source references, and item-type mismatches.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional


class MatchResultType(str, Enum):
    """Result of matching a ground-truth item to an extraction."""

    TRUE_POSITIVE = "true_positive"
    ITEM_TYPE_MISMATCH = "item_type_mismatch"
    FALSE_NEGATIVE = "false_negative"
    FALSE_POSITIVE = "false_positive"
    AMBIGUOUS_EXTRACTED = "ambiguous_extracted"
    CORRECTLY_REJECTED = "correctly_rejected"
    NOT_EVALUATED = "not_evaluated"
    UNRESOLVED = "unresolved"


@dataclass
class GroundTruthItem:
    """A single ground-truth evaluation item."""

    id: str
    text: str
    classification: str
    quality: str
    expected_item_type: Optional[str]
    needs_human_review: bool
    source_fixture: str
    section: Optional[str] = None
    page: Optional[int] = None
    reason: Optional[str] = None
    context: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> GroundTruthItem:
        return cls(
            id=d["id"],
            text=d["text"],
            classification=d["classification"],
            quality=d["quality"],
            expected_item_type=d.get("expected_item_type"),
            needs_human_review=d.get("needs_human_review", False),
            source_fixture=d.get("source_fixture", ""),
            section=d.get("section"),
            page=d.get("page"),
            reason=d.get("reason"),
            context=d.get("context"),
        )

    def normalized_text(self) -> str:
        return re.sub(r"\s+", " ", self.text.strip().lower())


@dataclass
class ExtractedItem:
    """A single item extracted by the production pipeline."""

    text: str
    item_type: str
    category: Optional[str]
    modality: str
    confidence: float
    source_section: Optional[str]
    source_page: Optional[int]
    source_refs: list[dict] = field(default_factory=list)
    character_start: Optional[int] = None
    character_end: Optional[int] = None

    def normalized_text(self) -> str:
        return re.sub(r"\s+", " ", self.text.strip().lower())


@dataclass
class MatchResult:
    """Result of matching one ground-truth item."""

    gt_id: str
    gt_text: str
    gt_classification: str
    gt_expected_type: Optional[str]
    gt_needs_review: bool
    result_type: MatchResultType
    extracted_item: Optional[ExtractedItem] = None
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "gt_id": self.gt_id,
            "gt_text": self.gt_text,
            "gt_classification": self.gt_classification,
            "gt_expected_type": self.gt_expected_type,
            "gt_needs_review": self.gt_needs_review,
            "result_type": self.result_type.value,
            "extracted_text": self.extracted_item.text if self.extracted_item else None,
            "extracted_item_type": self.extracted_item.item_type if self.extracted_item else None,
            "extracted_category": self.extracted_item.category if self.extracted_item else None,
            "extracted_modality": self.extracted_item.modality if self.extracted_item else None,
            "extracted_confidence": self.extracted_item.confidence if self.extracted_item else None,
            "extracted_source_section": self.extracted_item.source_section if self.extracted_item else None,
            "extracted_source_page": self.extracted_item.source_page if self.extracted_item else None,
            "extracted_source_refs": self.extracted_item.source_refs if self.extracted_item else [],
            "notes": self.notes,
        }


def normalize(text: str) -> str:
    """Normalize text for comparison."""
    return re.sub(r"\s+", " ", text.strip().lower())


def text_similarity(a: str, b: str) -> float:
    """Compute character-level similarity ratio."""
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio()


def load_ground_truth(path: Path) -> list[GroundTruthItem]:
    """Load ground-truth items from JSON dataset."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [GroundTruthItem.from_dict(e) for e in data["examples"]]


def load_extracted_items(path: Path) -> list[ExtractedItem]:
    """Load extracted items from raw JSON output."""
    data = json.loads(path.read_text(encoding="utf-8"))
    items = []
    for e in data.get("items", []):
        items.append(ExtractedItem(
            text=e["text"],
            item_type=e["item_type"],
            category=e.get("category"),
            modality=e["modality"],
            confidence=e["confidence"],
            source_section=e.get("source_section"),
            source_page=e.get("source_page"),
            source_refs=e.get("source_references", []),
            character_start=e.get("character_start"),
            character_end=e.get("character_end"),
        ))
    return items


def match_items(
    ground_truth: list[GroundTruthItem],
    extracted: list[ExtractedItem],
    input_fixtures: set[str] | None = None,
) -> tuple[list[MatchResult], dict]:
    """
    Match ground-truth items to extracted items using one-to-one assignment.

    Returns (results, stats) where stats contains aggregate counts.
    """
    # Track which extracted items have been matched
    matched_extracted = set()

    # Build a map of normalized text -> list of extracted item indices
    # This handles duplicates from consolidation (same text, multiple source refs)
    extracted_by_text: dict[str, list[int]] = {}
    for i, ext in enumerate(extracted):
        key = ext.normalized_text()
        extracted_by_text.setdefault(key, []).append(i)

    results = []
    stats = {
        "true_positive": 0,
        "item_type_mismatch": 0,
        "false_negative": 0,
        "false_positive": 0,
        "ambiguous_extracted": 0,
        "correctly_rejected": 0,
        "not_evaluated": 0,
        "unresolved": 0,
    }

    for gt in ground_truth:
        # Check if this example was in the input
        if input_fixtures is not None and gt.source_fixture not in input_fixtures:
            results.append(MatchResult(
                gt_id=gt.id,
                gt_text=gt.text,
                gt_classification=gt.classification,
                gt_expected_type=gt.expected_item_type,
                gt_needs_review=gt.needs_human_review,
                result_type=MatchResultType.NOT_EVALUATED,
                notes=f"Source fixture '{gt.source_fixture}' not in evaluation input",
            ))
            stats["not_evaluated"] += 1
            continue

        # Find best match among unmatched extracted items
        gt_norm = gt.normalized_text()
        best_idx = None
        best_score = 0.0

        # First try exact normalized text match among unmatched
        if gt_norm in extracted_by_text:
            for idx in extracted_by_text[gt_norm]:
                if idx not in matched_extracted:
                    best_idx = idx
                    best_score = 1.0
                    break

        # If no exact match, try partial match (substring) among unmatched
        if best_idx is None:
            for i, ext in enumerate(extracted):
                if i in matched_extracted:
                    continue
                ext_norm = ext.normalized_text()
                if len(gt_norm) > 10 and len(ext_norm) > 10:
                    if gt_norm in ext_norm or ext_norm in gt_norm:
                        score = text_similarity(gt_norm, ext_norm)
                        if score > best_score:
                            best_score = score
                            best_idx = i

        # If still no match, try fuzzy match with threshold
        if best_idx is None:
            for i, ext in enumerate(extracted):
                if i in matched_extracted:
                    continue
                score = text_similarity(gt_norm, ext.normalized_text())
                if score >= 0.85 and score > best_score:
                    best_score = score
                    best_idx = i

        if best_idx is not None:
            matched_extracted.add(best_idx)
            ext = extracted[best_idx]

            # Determine result type based on classification and item type
            if gt.classification == "actionable":
                if ext.item_type == gt.expected_item_type:
                    results.append(MatchResult(
                        gt_id=gt.id,
                        gt_text=gt.text,
                        gt_classification=gt.classification,
                        gt_expected_type=gt.expected_item_type,
                        gt_needs_review=gt.needs_human_review,
                        result_type=MatchResultType.TRUE_POSITIVE,
                        extracted_item=ext,
                        notes=f"Exact text match, correct item type ({ext.item_type})",
                    ))
                    stats["true_positive"] += 1
                else:
                    results.append(MatchResult(
                        gt_id=gt.id,
                        gt_text=gt.text,
                        gt_classification=gt.classification,
                        gt_expected_type=gt.expected_item_type,
                        gt_needs_review=gt.needs_human_review,
                        result_type=MatchResultType.ITEM_TYPE_MISMATCH,
                        extracted_item=ext,
                        notes=f"Text extracted but item type mismatch: expected {gt.expected_item_type}, got {ext.item_type}",
                    ))
                    stats["item_type_mismatch"] += 1
                    stats["false_negative"] += 1  # Count as FN for strict classification

            elif gt.classification == "ambiguous":
                results.append(MatchResult(
                    gt_id=gt.id,
                    gt_text=gt.text,
                    gt_classification=gt.classification,
                    gt_expected_type=gt.expected_item_type,
                    gt_needs_review=gt.needs_human_review,
                    result_type=MatchResultType.AMBIGUOUS_EXTRACTED,
                    extracted_item=ext,
                    notes=f"Ambiguous GT extracted as {ext.item_type}/{ext.modality}. Policy decision needed (HR-1).",
                ))
                stats["ambiguous_extracted"] += 1

            elif gt.classification in ("descriptive", "structural_fragment"):
                # These should not be extracted
                results.append(MatchResult(
                    gt_id=gt.id,
                    gt_text=gt.text,
                    gt_classification=gt.classification,
                    gt_expected_type=gt.expected_item_type,
                    gt_needs_review=gt.needs_human_review,
                    result_type=MatchResultType.FALSE_POSITIVE,
                    extracted_item=ext,
                    notes=f"Non-actionable GT ({gt.classification}) was extracted as {ext.item_type}",
                ))
                stats["false_positive"] += 1
        else:
            # No match found
            if gt.classification == "actionable":
                results.append(MatchResult(
                    gt_id=gt.id,
                    gt_text=gt.text,
                    gt_classification=gt.classification,
                    gt_expected_type=gt.expected_item_type,
                    gt_needs_review=gt.needs_human_review,
                    result_type=MatchResultType.FALSE_NEGATIVE,
                    notes=f"Actionable GT not extracted",
                ))
                stats["false_negative"] += 1
            elif gt.classification in ("descriptive", "structural_fragment", "ambiguous"):
                results.append(MatchResult(
                    gt_id=gt.id,
                    gt_text=gt.text,
                    gt_classification=gt.classification,
                    gt_expected_type=gt.expected_item_type,
                    gt_needs_review=gt.needs_human_review,
                    result_type=MatchResultType.CORRECTLY_REJECTED,
                    notes=f"Non-actionable GT ({gt.classification}) correctly not extracted",
                ))
                stats["correctly_rejected"] += 1
            else:
                results.append(MatchResult(
                    gt_id=gt.id,
                    gt_text=gt.text,
                    gt_classification=gt.classification,
                    gt_expected_type=gt.expected_item_type,
                    gt_needs_review=gt.needs_human_review,
                    result_type=MatchResultType.UNRESOLVED,
                    notes=f"Unknown classification",
                ))
                stats["unresolved"] += 1

    # Check for unmatched extracted items (false positives not tied to any GT)
    for i, ext in enumerate(extracted):
        if i not in matched_extracted:
            # This is an extracted item that doesn't match any GT
            results.append(MatchResult(
                gt_id="",
                gt_text="",
                gt_classification="",
                gt_expected_type=None,
                gt_needs_review=False,
                result_type=MatchResultType.FALSE_POSITIVE,
                extracted_item=ext,
                notes=f"Extracted item with no matching ground truth: {ext.text[:80]}",
            ))
            stats["false_positive"] += 1

    return results, stats


def compute_metrics(stats: dict, actionable_gt_count: int) -> dict:
    """Compute precision, recall, F1 from stats."""
    tp = stats["true_positive"]
    fp = stats["false_positive"]
    fn = stats["false_negative"]
    type_mismatch = stats.get("item_type_mismatch", 0)

    # Strict classification metrics (item type must match)
    strict_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    strict_recall = tp / actionable_gt_count if actionable_gt_count > 0 else 0.0
    strict_f1 = 2 * strict_precision * strict_recall / (strict_precision + strict_recall) if (strict_precision + strict_recall) > 0 else 0.0

    # Extraction coverage metrics (item type ignored)
    coverage_tp = tp + type_mismatch
    coverage_precision = coverage_tp / (coverage_tp + fp) if (coverage_tp + fp) > 0 else 0.0
    coverage_recall = coverage_tp / actionable_gt_count if actionable_gt_count > 0 else 0.0
    coverage_f1 = 2 * coverage_precision * coverage_recall / (coverage_precision + coverage_recall) if (coverage_precision + coverage_recall) > 0 else 0.0

    return {
        "strict": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "item_type_mismatches": type_mismatch,
            "precision": round(strict_precision, 4),
            "recall": round(strict_recall, 4),
            "f1": round(strict_f1, 4),
        },
        "extraction_coverage": {
            "true_positives": coverage_tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(coverage_precision, 4),
            "recall": round(coverage_recall, 4),
            "f1": round(coverage_f1, 4),
        },
    }


def print_results_table(results: list[MatchResult]) -> None:
    """Print a formatted results table."""
    print(f"{'ID':<10} {'GT Class':<16} {'Extracted':<10} {'Ext Type':<14} {'Modality':<10} {'Match':<10} {'Result':<25} {'Notes'}")
    print("-" * 140)
    for r in results:
        gt_class = r.gt_classification or "-"
        extracted = "Yes" if r.extracted_item else "No"
        ext_type = r.extracted_item.item_type if r.extracted_item else "-"
        modality = r.extracted_item.modality if r.extracted_item else "-"
        match = "exact" if r.extracted_item and normalize(r.extracted_item.text) == normalize(r.gt_text) else ("partial" if r.extracted_item else "-")
        print(f"{r.gt_id:<10} {gt_class:<16} {extracted:<10} {ext_type:<14} {modality:<10} {match:<10} {r.result_type.value:<25} {r.notes[:60]}")


def print_summary(metrics: dict, stats: dict, actionable_gt: int) -> None:
    """Print summary metrics."""
    print("\n" + "=" * 80)
    print("AGGREGATE METRICS")
    print("=" * 80)
    print(f"Ground truth actionable items: {actionable_gt}")
    print(f"  True positives (strict):     {metrics['strict']['true_positives']}")
    print(f"  Item-type mismatches:        {metrics['strict']['item_type_mismatches']}")
    print(f"  False negatives (not found): {metrics['strict']['false_negatives'] - metrics['strict']['item_type_mismatches']}")
    print(f"  False positives:             {metrics['strict']['false_positives']}")
    print(f"  Precision (strict):          {metrics['strict']['precision']:.2%}")
    print(f"  Recall (strict):             {metrics['strict']['recall']:.2%}")
    print(f"  F1 (strict):                 {metrics['strict']['f1']:.2%}")
    print()
    print(f"  Extraction coverage TP:      {metrics['extraction_coverage']['true_positives']}")
    print(f"  Precision (coverage):        {metrics['extraction_coverage']['precision']:.2%}")
    print(f"  Recall (coverage):           {metrics['extraction_coverage']['recall']:.2%}")
    print(f"  F1 (coverage):               {metrics['extraction_coverage']['f1']:.2%}")
    print()
    print("Per-result breakdown:")
    for k, v in stats.items():
        if v > 0:
            print(f"  {k}: {v}")


def validate_dataset_counts(json_path: Path) -> bool:
    """Validate that summary counts match actual rows."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    examples = data["examples"]
    counts = data.get("counts", {})

    errors = []

    # Check total
    if counts.get("total_examples") != len(examples):
        errors.append(f"total_examples: JSON says {counts.get('total_examples')}, actual {len(examples)}")

    # Check by_classification - handle both flat (primary) and nested (synthetic) structures
    by_class = {}
    for e in examples:
        by_class[e["classification"]] = by_class.get(e["classification"], 0) + 1

    # Primary has flat counts, synthetic has nested by_classification
    json_class = counts.get("by_classification", {})
    if not json_class:  # Flat structure (primary)
        json_class = {k: v for k, v in counts.items() if k in ("actionable", "ambiguous", "descriptive", "structural_fragment")}

    for k, v in by_class.items():
        if json_class.get(k) != v:
            errors.append(f"by_classification[{k}]: JSON says {json_class.get(k)}, actual {v}")
    for k in json_class:
        if k not in by_class:
            # Allow zero-count keys in JSON if actual is also 0
            if json_class[k] != 0:
                errors.append(f"by_classification has extra key: {k}")

    # Check by_quality - handle both flat (primary) and nested (synthetic) structures
    by_qual = {}
    for e in examples:
        by_qual[e["quality"]] = by_qual.get(e["quality"], 0) + 1

    json_qual = counts.get("by_quality", {})
    if not json_qual:  # Flat structure (primary)
        flat_qual = {k: v for k, v in counts.items() if k in ("adequate_quality", "vague_quality", "incomplete_quality", "not_applicable_quality")}
        # Rename keys to match
        key_map = {
            "adequate_quality": "adequate",
            "vague_quality": "vague",
            "incomplete_quality": "incomplete",
            "not_applicable_quality": "not_applicable",
        }
        json_qual = {key_map.get(k, k): v for k, v in flat_qual.items()}

    for k, v in by_qual.items():
        if json_qual.get(k) != v:
            errors.append(f"by_quality[{k}]: JSON says {json_qual.get(k)}, actual {v}")
    for k in json_qual:
        if k not in by_qual:
            # Allow zero-count keys in JSON if actual is also 0
            if json_qual[k] != 0:
                errors.append(f"by_quality has extra key: {k}")

    # Check needs_human_review
    hr_count = sum(1 for e in examples if e.get("needs_human_review"))
    if counts.get("needs_human_review") != hr_count:
        errors.append(f"needs_human_review: JSON says {counts.get('needs_human_review')}, actual {hr_count}")

    if errors:
        print(f"Validation FAILED for {json_path.name}:")
        for err in errors:
            print(f"  - {err}")
        return False
    else:
        print(f"Validation PASSED for {json_path.name}")
        return True


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "validate":
        validate_dataset_counts(Path("tests/eval_dataset/primary_evaluation.json"))
        validate_dataset_counts(Path("tests/eval_dataset/synthetic_regression.json"))
