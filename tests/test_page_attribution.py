from app.modules.rfp.section_extraction import (
    Actionability,
    ExtractedItem,
    Section,
    _ElementRef,
    _attribute_page,
)
from app.requirements.schema import SourceRef
from app.requirements.classification import RequirementModality


def _el(text: str, page: int, start: int = 0, end: int | None = None) -> _ElementRef:
    return _ElementRef(
        text=text,
        page_number=page,
        character_start=start,
        character_end=len(text) if end is None else end,
    )


def _section(title: str, page_numbers: list[int], elements: list[_ElementRef]) -> Section:
    start = page_numbers[0] if page_numbers else 0
    end = page_numbers[-1] if page_numbers else 0
    return Section(
        title=title,
        path="1",
        level=1,
        start_page=start,
        end_page=end,
        page_numbers=page_numbers,
        text="\n".join(el.text for el in elements),
        element_count=len(elements),
        elements=elements,
    )


def _item(text: str, page: int | None = None) -> ExtractedItem:
    return ExtractedItem(
        text=text,
        item_type="requirement",
        actionability=Actionability.ACTIONABLE,
        modality=RequirementModality.MANDATORY,
        confidence=0.9,
        source_page=page,
    )


def _attribute(item: ExtractedItem, section: Section):
    warnings: list[str] = []
    _attribute_page(item, section, warnings)
    return item.source_page, warnings


def test_exact_match_still_works():
    section = _section(
        "Scope", [1], [_el("The system must support SSO.", 1)]
    )
    item = _item("The system must support SSO.")
    page, _ = _attribute(item, section)
    assert page == 1


def test_split_item_contained_in_element_resolves_page():
    section = _section(
        "Accessibility",
        [2],
        [_el("Vendor shall identify the accessibility standard and conformance evidence it can substantiate.", 2)],
    )
    item = _item("Vendor shall identify the accessibility standard and conformance evidence")
    page, _ = _attribute(item, section)
    assert page == 2


def test_multiple_elements_same_page_resolve():
    section = _section(
        "Security",
        [3],
        [
            _el("Vendor shall identify any current FedRAMP authorization applicable.", 3),
            _el("Vendor shall describe code review and dependency review practices.", 3),
        ],
    )
    item = _item("Vendor shall describe code review and dependency review practices")
    page, _ = _attribute(item, section)
    assert page == 3


def test_candidates_on_multiple_pages_return_null():
    section = _section(
        "Scope",
        [1, 2],
        [
            _el("Vendor shall identify any current FedRAMP authorization applicable to proposed service.", 1),
            _el("Vendor shall identify any current FedRAMP authorization applicable to proposed service.", 2),
        ],
    )
    item = _item("Vendor shall identify any current FedRAMP authorization applicable to proposed service")
    page, _ = _attribute(item, section)
    assert page is None


def test_short_generic_text_does_not_match():
    section = _section(
        "Scope",
        [1],
        [_el("The scope includes deployment and integration.", 1)],
    )
    item = _item("deployment")
    page, _ = _attribute(item, section)
    assert page is None


def test_section_fallback_single_page():
    section = _section(
        "Scope",
        [1],
        [_el("Some text on the only page.", 1)],
    )
    item = _item("This item is not present in the section.")
    page, _ = _attribute(item, section)
    assert page == 1


def test_section_fallback_does_not_apply_multipage():
    section = _section(
        "Scope",
        [1, 2],
        [_el("Some text on page one.", 1), _el("Some text on page two.", 2)],
    )
    item = _item("This item is not present in the section.")
    page, _ = _attribute(item, section)
    assert page is None


def test_missing_page_metadata_produces_null():
    section = _section(
        "Scope",
        [],
        [],
    )
    item = _item("Some item text that is quite long enough to be considered.")
    page, _ = _attribute(item, section)
    assert page is None


def test_long_item_containing_short_element_does_not_match():
    section = _section(
        "Scope",
        [1, 2],
        [
            _el("Vendor shall identify any current FedRAMP authorization.", 1, 0, 51),
        ],
    )
    item = _item(
        "Vendor shall identify any current FedRAMP authorization applicable to proposed service and more"
    )
    page, _ = _attribute(item, section)
    assert page is None


def test_multiple_exact_matches_different_pages_return_null():
    section = _section(
        "Scope",
        [1, 2, 3],
        [
            _el("The system must support SAML 2.0 single sign-on.", 1, 0, 45),
            _el("The system must support SAML 2.0 single sign-on.", 2, 0, 45),
            _el("A longer statement containing the phrase somewhere.", 3, 0, 100),
        ],
    )
    item = _item("The system must support SAML 2.0 single sign-on.")
    page, _ = _attribute(item, section)
    assert page is None


def test_multiple_exact_matches_same_page_resolve_deterministically():
    section = _section(
        "Scope",
        [1],
        [
            _el("The system must support SAML 2.0 single sign-on.", 1, 100, 145),
            _el("The system must support SAML 2.0 single sign-on.", 1, 500, 545),
        ],
    )
    item = _item("The system must support SAML 2.0 single sign-on.")
    page, _ = _attribute(item, section)
    assert page == 1
    assert item.character_start == 100


def test_same_page_containment_selects_most_specific_and_offsets():
    long_text = "Vendor shall identify any current FedRAMP authorization applicable to proposed service and more detail follows"
    short_text = "Vendor shall identify any current FedRAMP authorization applicable to proposed service"
    section = _section(
        "Scope",
        [1],
        [
            _el(long_text, 1, 0, len(long_text)),
            _el(short_text, 1, 5000, 5000 + len(short_text)),
        ],
    )
    item = _item("Vendor shall identify any current FedRAMP authorization applicable")
    page, _ = _attribute(item, section)
    assert page == 1
    assert item.character_start == 5000
    assert item.character_end == 5000 + len(short_text)


def test_page_zero_and_negative_rejected():
    section = _section(
        "Scope",
        [1],
        [_el("The system must support SAML 2.0 single sign-on.", 0, 0, 45)],
    )
    item = _item("The system must support SAML 2.0 single sign-on.")
    page, _ = _attribute(item, section)
    assert page is None

    section_neg = _section(
        "Scope",
        [1],
        [_el("The system must support SAML 2.0 single sign-on.", -1, 0, 45)],
    )
    page_neg, _ = _attribute(item, section_neg)
    assert page_neg is None


def test_contradictory_section_page_metadata_returns_null():
    section = _section(
        "Scope",
        [1],
        [_el("Some text that actually lives on page two here.", 2, 0, 80)],
    )
    item = _item("This item text is long enough to be substantive.")
    page, _ = _attribute(item, section)
    assert page is None