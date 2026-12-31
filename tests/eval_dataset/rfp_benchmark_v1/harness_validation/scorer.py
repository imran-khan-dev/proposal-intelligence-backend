"""Matching and scoring protocol for the RFP extraction benchmark.

Implements:
- Text normalization (whitespace/case/unicode normalization).
- Exact and character-level Levenshtein fuzzy matching at fixed threshold 0.90.
- Ambiguous match status for scores in [0.80, 0.90) or compound/split candidates.
- Compound requirement full-coverage handling.
- Appendix A occurrence-level scoring with shared semantic clusters.
- Precision/recall/F1, confirmed recall, classification confusion matrix,
  actionability metrics, page attribution accuracy.
- Separate core and Appendix A reporting.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_LEVENSHTEIN_CACHE: Dict[Tuple[str, str], float] = {}


def normalize_text(text: str) -> str:
    """Normalize whitespace, case, and unicode without changing meaning."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2010", "-").replace("\u2011", "-").replace("\u2012", "-").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def levenshtein_similarity(a: str, b: str) -> float:
    """Character-level Levenshtein similarity ratio in [0, 1]."""
    key = (a, b)
    if key in _LEVENSHTEIN_CACHE:
        return _LEVENSHTEIN_CACHE[key]
    if a == b:
        _LEVENSHTEIN_CACHE[key] = 1.0
        return 1.0
    if not a or not b:
        _LEVENSHTEIN_CACHE[key] = 0.0
        return 0.0
    # Ensure b is the shorter string for space efficiency.
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            current[j] = min(
                current[j - 1] + 1,      # insertion
                previous[j] + 1,         # deletion
                previous[j - 1] + cost,  # substitution
            )
        previous = current
    distance = previous[len(b)]
    max_len = max(len(a), len(b))
    similarity = 1.0 - (distance / max_len)
    _LEVENSHTEIN_CACHE[key] = similarity
    return similarity


# Matching thresholds (fixed; not tuned to benchmark scores).
EXACT_MATCH = 1.0
FUZZY_THRESHOLD = 0.90
AMBIGUOUS_LOWER = 0.80
AMBIGUOUS_UPPER = 0.90


@dataclass
class MatchResult:
    benchmark_id: str
    extracted_text: Optional[str]
    match_status: str  # 'exact', 'fuzzy', 'ambiguous', 'unmatched'
    similarity: float
    extracted_item: Optional[Any] = None
    category_match: bool = False
    actionability_match: bool = False
    page_match: bool = False
    page_expected: Optional[int] = None
    page_attributed: Optional[int] = None


@dataclass
class ExtractionOutput:
    document_id: str
    items: List[Any]
    failed_sections: List[str]
    completed_sections: int
    failed_section_count: int


# ---------------------------------------------------------------------------
# Matching engine
# ---------------------------------------------------------------------------


class BenchmarkMatcher:
    """Matches extracted items against benchmark records per the approved
    matching protocol."""

    def __init__(self, benchmark_records: List[dict]):
        self.benchmark_records = list(benchmark_records)
        self._by_id: Dict[str, dict] = {r["record_id"]: r for r in benchmark_records}

    def match(
        self,
        extracted_items: List[Any],
        match_compound_full: bool = True,
    ) -> Tuple[List[MatchResult], List[Any]]:
        """Return (benchmark match results, unmatched extracted items).

        Each benchmark record is matched against extracted items. An extracted
        item can match at most one benchmark record (greedy, best-similarity
        first).  Ambiguous matches are reported separately, not counted as TP
        or FP.
        """
        # Compute similarity matrix: benchmark x extracted.
        pairs: List[Tuple[float, str, int]] = []  # (similarity, bench_id, extracted_idx)
        for bi, bench in enumerate(self.benchmark_records):
            bench_text = normalize_text(bench["source_text"])
            for ei, item in enumerate(extracted_items):
                item_text = normalize_text(getattr(item, "text", "") or "")
                if not item_text:
                    continue
                sim = levenshtein_similarity(bench_text, item_text)
                pairs.append((sim, bench["record_id"], ei))

        # Sort by similarity descending for greedy assignment.
        pairs.sort(key=lambda p: -p[0])

        used_extracted: Set[int] = set()
        used_bench: Set[str] = set()
        results: Dict[str, MatchResult] = {}

        for sim, bench_id, ei in pairs:
            if bench_id in used_bench or ei in used_extracted:
                continue
            bench = self._by_id[bench_id]
            item = extracted_items[ei]

            if sim >= EXACT_MATCH:
                status = "exact"
            elif sim >= FUZZY_THRESHOLD:
                status = "fuzzy"
            elif sim >= AMBIGUOUS_LOWER:
                status = "ambiguous"
            else:
                continue  # too dissimilar

            used_bench.add(bench_id)
            used_extracted.add(ei)

            expected_page = bench.get("page_number")
            attributed_page = getattr(item, "source_page", None)
            page_match = (
                expected_page is not None
                and attributed_page is not None
                and expected_page == attributed_page
            )

            results[bench_id] = MatchResult(
                benchmark_id=bench_id,
                extracted_text=getattr(item, "text", None),
                match_status=status,
                similarity=sim,
                extracted_item=item,
                page_expected=expected_page,
                page_attributed=attributed_page,
                page_match=page_match,
            )

        # Benchmarks with no match -> unmatched.
        bench_results: List[MatchResult] = []
        for bench in self.benchmark_records:
            bid = bench["record_id"]
            if bid in results:
                bench_results.append(results[bid])
            else:
                bench_results.append(
                    MatchResult(
                        benchmark_id=bid,
                        extracted_text=None,
                        match_status="unmatched",
                        similarity=0.0,
                        page_expected=bench.get("page_number"),
                        page_attributed=None,
                        page_match=False,
                    )
                )

        # Unmatched extracted items.
        unmatched_extracted = [
            item
            for ei, item in enumerate(extracted_items)
            if ei not in used_extracted
        ]

        return bench_results, unmatched_extracted
