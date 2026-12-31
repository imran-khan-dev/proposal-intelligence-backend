import os
from types import SimpleNamespace

from tests.eval_dataset.rfp_benchmark_v1.harness_validation.scorer import (
    BenchmarkMatcher,
    normalize_text,
    levenshtein_similarity,
)


def I(text, item_type="requirement", actionability="actionable", page=1):
    return SimpleNamespace(text=text, item_type=SimpleNamespace(value=item_type),
                           actionability=SimpleNamespace(value=actionability), source_page=page)


def B(rid, text, item_type="requirement", actionability="actionable", page=1, cluster=None, occ=None):
    return {"record_id": rid, "source_text": text, "item_type": item_type,
            "actionability": actionability, "page_number": page,
            "annotation_status": "adjudicated",
            "semantic_cluster_id": cluster or rid, "source_occurrence_id": occ or rid}


def test_scenario_01_exact_match():
    bench = [B("B1", "Exact text.")]
    items = [I("Exact text.")]
    br, ue = BenchmarkMatcher(bench).match(items)
    assert br[0].match_status == "exact"
    assert br[0].similarity == 1.0
    assert ue == []


def test_scenario_02_fuzzy_match_at_or_above_090():
    bench = [B("B1", "The vendor shall provide a detailed security plan.")]
    items = [I("The vendor shall provide a detailed security plan")]
    br, ue = BenchmarkMatcher(bench).match(items)
    assert br[0].match_status in ("exact", "fuzzy")
    assert levenshtein_similarity(normalize_text(bench[0]["source_text"]), normalize_text(items[0].text)) >= 0.90


def test_scenario_03_ambiguous_match_080_to_below_090():
    a = "abcdefghijklmnopqrst"
    b = "abcdefghijklmnopwxyz"
    sim = levenshtein_similarity(normalize_text(a), normalize_text(b))
    assert 0.80 <= sim < 0.90
    bench = [B("B1", a)]
    items = [I(b)]
    br, ue = BenchmarkMatcher(bench).match(items)
    assert br[0].match_status == "ambiguous"


def test_scenario_04_unmatched_benchmark_record():
    bench = [B("B1", "Completely different benchmark text.")]
    items = [I("Nothing similar here at all.")]
    br, ue = BenchmarkMatcher(bench).match(items)
    assert br[0].match_status == "unmatched"
    assert br[0].similarity < 0.80


def test_scenario_05_unmatched_extracted_item():
    bench = [B("B1", "Benchmark text only.")]
    items = [I("Benchmark text only."), I("Extra extracted item.")]
    br, ue = BenchmarkMatcher(bench).match(items)
    assert len(ue) == 1
    assert ue[0].text == "Extra extracted item."


def test_scenario_06_compound_requirement_full_coverage():
    bench = [B("B1", "Compound requirement full text.")]
    items = [I("Compound requirement full text.")]
    br, ue = BenchmarkMatcher(bench).match(items)
    assert br[0].match_status == "exact"
    assert br[0].extracted_item.text == "Compound requirement full text."


def test_scenario_07_split_extraction_no_unauthorized_one_to_many():
    bench = [B("B1", "Full original compound requirement text.")]
    items = [I("Full original"), I("compound requirement text.")]
    br, ue = BenchmarkMatcher(bench).match(items)
    # Neither split part should exact-match the full benchmark text.
    assert br[0].match_status in ("unmatched", "ambiguous")


def test_scenario_08_grouped_appendix_a_no_automatic_multi_credit():
    bench = [B("AA1", "Appendix feature text.", occ="O1", cluster="C1"),
             B("AA2", "Appendix feature text.", occ="O2", cluster="C1")]
    items = [I("Appendix feature text.")]
    br, ue = BenchmarkMatcher(bench).match(items)
    matched = [r for r in br if r.match_status in ("exact", "fuzzy")]
    assert len(matched) == 1


def test_scenario_09_b27_separate_occurrences_shared_cluster():
    bench = [B("AA-BC-B27-1", "B27 occurrence one text.", occ="O1", cluster="C27"),
             B("AA-BC-B27-2", "B27 occurrence two text.", occ="O2", cluster="C27")]
    items = [I("B27 occurrence one text."), I("B27 occurrence two text.")]
    br, ue = BenchmarkMatcher(bench).match(items)
    assert all(r.match_status in ("exact", "fuzzy") for r in br)
    assert len({r.extracted_item.text for r in br}) == 2


def test_scenario_10_correct_text_wrong_item_type():
    bench = [B("B1", "Correct text.", item_type="requirement")]
    items = [I("Correct text.", item_type="deliverable")]
    br, ue = BenchmarkMatcher(bench).match(items)
    assert br[0].match_status == "exact"
    assert br[0].extracted_item.item_type.value == "deliverable"


def test_scenario_11_incorrect_actionability():
    bench = [B("B1", "Correct text.", actionability="actionable")]
    items = [I("Correct text.", actionability="informational")]
    br, ue = BenchmarkMatcher(bench).match(items)
    assert br[0].match_status == "exact"
    assert br[0].extracted_item.actionability.value == "informational"


def test_scenario_12_incorrect_page_attribution():
    bench = [B("B1", "Correct text.", page=5)]
    items = [I("Correct text.", page=9)]
    br, ue = BenchmarkMatcher(bench).match(items)
    assert br[0].match_status == "exact"
    assert br[0].page_expected == 5
    assert br[0].page_attributed == 9
    assert br[0].page_match is False


def test_scenario_13_failed_section_retained():
    from tests.eval_dataset.rfp_benchmark_v1.harness_validation.harness import ExtractionOutput
    out = ExtractionOutput(document_id="d", items=[], failed_sections=["S1"], completed_sections=1, failed_section_count=1)
    assert out.failed_sections == ["S1"]
    assert out.failed_section_count == 1


def test_scenario_14_empty_extraction():
    bench = [B("B1", "Some benchmark text.")]
    items = []
    br, ue = BenchmarkMatcher(bench).match(items)
    assert br[0].match_status == "unmatched"
    assert ue == []
