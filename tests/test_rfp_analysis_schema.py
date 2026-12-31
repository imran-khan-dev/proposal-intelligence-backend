"""Regression tests for RFPAnalysis.evaluation_criteria normalization.

Covers LiteLLM provider responses that return ``evaluation_criteria`` as
dictionaries containing a ``criterion`` field instead of plain strings.
"""

import pytest

from app.modules.rfp.schema import RFPAnalysis


def test_evaluation_criteria_plain_strings_pass_through():
    analysis = RFPAnalysis(
        evaluation_criteria=["Technical approach", "Experience", "Cost"]
    )
    assert analysis.evaluation_criteria == [
        "Technical approach",
        "Experience",
        "Cost",
    ]


def test_evaluation_criteria_dict_entries_extract_criterion():
    analysis = RFPAnalysis(
        evaluation_criteria=[
            {"criterion": "Technical approach"},
            {"criterion": "Experience"},
            {"criterion": "Cost"},
        ]
    )
    assert analysis.evaluation_criteria == [
        "Technical approach",
        "Experience",
        "Cost",
    ]


def test_evaluation_criteria_mixed_strings_and_dicts():
    analysis = RFPAnalysis(
        evaluation_criteria=[
            "Technical approach",
            {"criterion": "Experience"},
            "Cost",
        ]
    )
    assert analysis.evaluation_criteria == [
        "Technical approach",
        "Experience",
        "Cost",
    ]


def test_evaluation_criteria_empty_list():
    analysis = RFPAnalysis()
    assert analysis.evaluation_criteria == []

    analysis = RFPAnalysis(evaluation_criteria=[])
    assert analysis.evaluation_criteria == []


def test_evaluation_criteria_name_key_accepted():
    analysis = RFPAnalysis(
        evaluation_criteria=[{"name": "Technical approach"}]
    )
    assert analysis.evaluation_criteria == ["Technical approach"]


def test_evaluation_criteria_criterion_takes_precedence():
    analysis = RFPAnalysis(
        evaluation_criteria=[
            {"criterion": "Criterion text", "name": "Name text"}
        ]
    )
    assert analysis.evaluation_criteria == ["Criterion text"]


def test_evaluation_criteria_non_string_criterion_rejected():
    with pytest.raises(ValueError, match="string 'criterion' key"):
        RFPAnalysis(evaluation_criteria=[{"criterion": 42}])


def test_evaluation_criteria_plain_dict_rejected():
    with pytest.raises(ValueError, match="'criterion' key"):
        RFPAnalysis(evaluation_criteria=[{"criterion": None}])


def test_evaluation_criteria_non_string_non_dict_entry_rejected():
    with pytest.raises(ValueError, match="criterion objects"):
        RFPAnalysis(evaluation_criteria=[42])


def test_evaluation_criteria_not_a_list_rejected():
    with pytest.raises(ValueError, match="must be a list"):
        RFPAnalysis(evaluation_criteria="Technical approach")


def test_evaluation_criteria_blank_plain_string_rejected():
    with pytest.raises(ValueError, match="non-blank strings"):
        RFPAnalysis(evaluation_criteria=[""])


def test_evaluation_criteria_whitespace_only_plain_string_rejected():
    with pytest.raises(ValueError, match="non-blank strings"):
        RFPAnalysis(evaluation_criteria=["   "])


def test_evaluation_criteria_blank_criterion_in_dict_rejected():
    with pytest.raises(ValueError, match="non-blank string 'criterion' key"):
        RFPAnalysis(evaluation_criteria=[{"criterion": ""}])


def test_evaluation_criteria_whitespace_only_criterion_in_dict_rejected():
    with pytest.raises(ValueError, match="non-blank string 'criterion' key"):
        RFPAnalysis(evaluation_criteria=[{"criterion": "  \t  "}])


def test_field_type_remains_list_str():
    analysis = RFPAnalysis(evaluation_criteria=["a", {"criterion": "b"}])
    assert isinstance(analysis.evaluation_criteria, list)
    assert all(isinstance(item, str) for item in analysis.evaluation_criteria)
