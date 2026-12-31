"""Section-aware LLM-based RFP requirement extraction.

Implements the first stage of the agreed RFP extraction architecture:

    PDF text extraction -> section identification -> section-aware LLM
    extraction -> Python validation and consolidation -> validated result.

This module is decoupled from the production Analyze/persistence pipeline and
is intentionally not integrated into it.  No database models, migrations,
chunking, embeddings, or vector storage are touched, and no existing function
is removed or modified.

Pipeline (per document):
1. identify_sections(pages, max_chars=...) -> List[Section]
   (oversized sections are split at element boundaries into extraction units)
2. extract_section(section, provider) -> SectionExtractionOutcome
   (one LLM call per unit; page attribution is element-based)
3. consolidate(outcomes, page_count) -> ConsolidatedExtractionResult
"""

from __future__ import annotations

import difflib
import re
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator

from app.requirements.classification import RequirementCategory, RequirementModality
from app.requirements.parsing import StructuredTextParser
from app.requirements.schema import SourceRef
from app.requirements.structured_document import DocumentElement

# Default maximum characters per extraction unit.  One LLM request is made
# per unit; oversized sections are split only at element boundaries so the
# model's context window is not exceeded.
_MAX_SECTION_CHARS = 7000


# ---------------------------------------------------------------------------
# Category model
# ---------------------------------------------------------------------------


class ExtractionCategory(str, Enum):
    """High-level category assigned by the extraction LLM.

    Mirrors the four structured fields of ``RFPAnalysis`` (requirements,
    deliverables, evaluation_criteria, submission_requirements) so the
    section-aware extractor produces the same categorization with per-item
    modality and source references.
    """

    REQUIREMENT = "requirement"
    DELIVERABLE = "deliverable"
    SUBMISSION_REQUIREMENT = "submission_requirement"
    EVALUATION_CRITERION = "evaluation_criterion"


class Actionability(str, Enum):
    """Whether an item imposes an actionable vendor obligation."""

    ACTIONABLE = "actionable"
    INFORMATIONAL = "informational"


_ALLOWED_CATEGORIES = {c.value for c in ExtractionCategory}
_ALLOWED_MODALITIES = {m.value for m in RequirementModality}
_ALLOWED_SUBJECT_CATEGORIES = {c.value for c in RequirementCategory}

# Near-duplicate similarity threshold.  Near-duplicates are flagged with a
# warning but are never automatically removed; distinct obligations must be
# preserved.
_NEAR_DUPLICATE_RATIO = 0.95

_FRONT_MATTER_PATH = "__front_matter__"


# ---------------------------------------------------------------------------
# Internal element reference (preserves original element boundaries)
# ---------------------------------------------------------------------------


class _ElementRef(BaseModel):
    """A parsed document element together with its source page.

    Used internally to attribute extracted items back to their original
    page-level element.  Not part of the public extraction schema.
    """

    text: str = Field(..., description="Element text")
    page_number: int = Field(..., description="1-based page number")
    character_start: int = Field(..., description="Absolute character start offset")
    character_end: int = Field(..., description="Absolute character end offset")


# ---------------------------------------------------------------------------
# Section model (one extraction unit)
# ---------------------------------------------------------------------------


class Section(BaseModel):
    """One extraction unit: a document section with its source refs.

    Sections may span multiple pages.  The ``text`` field concatenates the
    unit's elements in reading order so the LLM receives the full surrounding
    context needed to interpret statements.  ``elements`` preserves the
    original element boundaries and page numbers used for source-page
    attribution.
    """

    title: str = Field(..., description="Section heading title")
    path: str = Field(..., description="Dotted section path")
    level: int = Field(..., description="Heading level (1-based); 0 for front matter")
    start_page: int = Field(..., description="First page this unit appears on")
    end_page: int = Field(..., description="Last page this unit appears on")
    page_numbers: List[int] = Field(
        ..., description="Sorted unique page numbers covered by this unit"
    )
    text: str = Field(..., description="Unit text in reading order")
    element_count: int = Field(..., description="Number of parsed elements in the unit")
    elements: List[_ElementRef] = Field(
        default_factory=list,
        description="Original elements with source pages (used for attribution)",
    )


# ---------------------------------------------------------------------------
# LLM output schema
# ---------------------------------------------------------------------------


class ExtractedItem(BaseModel):
    """A single item extracted from one section by the LLM.

    ``item_type`` is the item dimension (requirement, deliverable,
    submission_requirement, evaluation_criterion) — what kind of artifact the
    text represents.  ``category`` is the subject-area dimension (functional,
    technical, security, ...) — what the text is about.  They are independent:
    a requirement can be technical or security; a deliverable can be
    implementation or support_and_maintenance.  ``actionability`` is a
    transient classification deciding whether the text imposes an actionable
    vendor obligation or is informational context; it is not persisted on
    Requirement/RequirementSetItem.
    """

    text: str = Field(..., description="Item text, original wording preserved")
    item_type: ExtractionCategory = Field(
        ...,
        description="Item type: requirement | deliverable | submission_requirement | evaluation_criterion",
    )
    actionability: Actionability = Field(
        default=Actionability.ACTIONABLE,
        description="actionable | informational. Required in LLM responses; "
        "the default is only for internal/test construction.",
    )
    category: Optional[RequirementCategory] = Field(
        None,
        description="Subject-area category: functional | technical | security | compliance | integration | implementation | support_and_maintenance | vendor_qualifications | submission | other | uncertain",
    )
    modality: RequirementModality = Field(..., description="Bindingness")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in [0, 1]")
    source_section: Optional[str] = Field(
        None, description="Section title where the item was found"
    )
    source_page: Optional[int] = Field(
        None, description="1-based page number where the item was found"
    )
    character_start: Optional[int] = Field(
        None, description="Absolute character start offset in source text"
    )
    character_end: Optional[int] = Field(
        None, description="Absolute character end offset in source text"
    )
    source_references: List[SourceRef] = Field(
        default_factory=list,
        description="All source locations where this item appeared",
    )
    uncertainty_notes: List[str] = Field(
        default_factory=list, description="Uncertainty / disambiguation notes"
    )


class SectionExtraction(BaseModel):
    """Structured LLM output for a single section."""

    items: List[ExtractedItem] = Field(
        default_factory=list, description="Extracted items for the section"
    )

    @model_validator(mode="before")
    @classmethod
    def _require_actionability(cls, values):
        """Reject LLM responses that omit actionability (fail closed).

        ExtractedItem has a default for internal/test construction, but the
        provider response must explicitly carry the field so omission cannot
        silently become actionable.
        """
        if isinstance(values, dict):
            items = values.get("items")
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and "actionability" not in item:
                        raise ValueError(
                            "Each extracted item must include 'actionability'; "
                            "omission is rejected."
                        )
        return values


# ---------------------------------------------------------------------------
# Per-section outcome
# ---------------------------------------------------------------------------


class SectionExtractionOutcome(BaseModel):
    """Result of extracting one section, including failure information."""

    section_title: str = Field(..., description="Section title")
    section_path: str = Field(..., description="Section dotted path")
    pages: List[int] = Field(..., description="Pages covered by the section")
    status: str = Field(..., description="\"completed\" or \"failed\"")
    items: List[ExtractedItem] = Field(
        default_factory=list, description="Extracted items (only when completed)"
    )
    error: Optional[str] = Field(
        None, description="Error message when status is \"failed\""
    )
    warnings: List[str] = Field(
        default_factory=list, description="Non-fatal warnings for this section"
    )


# ---------------------------------------------------------------------------
# Consolidated result
# ---------------------------------------------------------------------------


class ConsolidatedExtractionResult(BaseModel):
    """Validated, consolidated extraction result for a document."""

    document_id: str = Field(..., description="Source document identifier")
    total_sections: int = Field(..., description="Total sections identified")
    completed_sections: int = Field(
        ..., description="Sections extracted successfully"
    )
    failed_sections: int = Field(..., description="Sections that failed extraction")
    sections: List[SectionExtractionOutcome] = Field(
        default_factory=list, description="Per-section outcomes"
    )
    items: List[ExtractedItem] = Field(
        default_factory=list, description="Consolidated, de-duplicated items"
    )
    warnings: List[str] = Field(
        default_factory=list, description="Non-fatal warnings (dups, failures, etc.)"
    )

    @property
    def incomplete(self) -> bool:
        """True if any section failed, meaning extraction is incomplete."""
        return self.failed_sections > 0


# ---------------------------------------------------------------------------
# LLM prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an expert RFP analyst extracting items from a single section of an RFP document.

Your task is to identify the actual vendor requirements, deliverables, submission requirements, and evaluation criteria stated in the section, and assign each item an item type, a subject-area category, and a modality.

Two independent dimensions must be assigned:

Item type (what kind of artifact the text represents). Apply these decision rules strictly:
- requirement: a functional or technical need/capability the responder must satisfy or provide. Includes scope statements of needs ("The scope includes X"), compliance obligations, and vendor capabilities. NOT a tangible output.
- deliverable: a tangible output, document, or work product the responder must produce and hand over (reports, plans, training, artifacts). Only use when the text names a concrete artifact to be delivered.
- submission_requirement: a procedural requirement for submitting the proposal (format, file types, contact, portal, deadline, references, evidence to include). Use when the vendor is asked to state/describe/identify something in the proposal.
- evaluation_criterion: a scoring factor or rubric the evaluator will use to grade submissions.

Decision boundaries:
- "Vendor shall describe/state/identify/provide evidence of X in the proposal" -> submission_requirement, not deliverable.
- A deliverable must name a concrete artifact; if only an activity/capability is mentioned, use requirement.
- Do not treat a scope summary as a requirement merely because it lists project activities.

Actionability (does the text impose an actionable vendor obligation?):
- actionable: vendor obligations, required system capabilities, required services and activities, requested deliverables, proposal submission instructions, and evaluation criteria.
- informational: buyer intentions and objectives, procurement invitations, general project background, descriptions of existing problems, explanatory scope summaries that do not independently impose an obligation, and statements about the City's procurement rights or internal processes.
Do not rely exclusively on words such as must, shall or will. Evaluate who is acting and whether an obligation is imposed. Buyer intentions can sometimes communicate genuine desired capabilities; judge the surrounding context. A compound passage containing context and an actual obligation is actionable — extract only the obligation. Do not split every capability sentence into a separate item.

Subject-area category (what the text is about):
- functional: features, capabilities, user-facing behavior.
- technical: architecture, infrastructure, platform, cloud, database, performance, scalability.
- security: authentication, authorization, encryption, SSO, vulnerability, access control, PII.
- compliance: regulatory, HIPAA, FERPA, GDPR, CCPA, WCAG, ADA, section 508, audit, certification.
- integration: interfaces, data exchange, third-party, web service, REST, SFTP, EDI.
- implementation: deployment, migration, timeline, project plan, training, go-live, rollout, onboarding.
- support_and_maintenance: support, maintenance, warranty, help desk, service desk, patch, monitoring, 24/7, SLA.
- vendor_qualifications: vendor, contractor, qualification, experience, references, past performance, insurance, bonding.
- submission: submit, submission, proposal, deadline, due date, format, portal, contact, signature, appendix, attachment, exhibit.
- other: none of the above.
- uncertain: the subject area cannot be determined from the text.

Item type and subject area are different dimensions. Examples:
- "The system shall support role-based access control." → item_type=requirement, actionability=actionable, category=security
- "Vendor shall provide a delivery plan." → item_type=deliverable, actionability=actionable, category=implementation
- "Proposals must include three vendor references." → item_type=submission_requirement, actionability=actionable, category=submission
- "Vendor shall describe code review and dependency review practices." → item_type=submission_requirement, actionability=actionable, category=submission
- "Vendor shall identify any current FedRAMP authorization applicable to proposed service." → item_type=requirement, actionability=actionable, category=compliance
- "The City intends to replace fragmented permit-tracking processes with a secure, accessible service." → item_type=requirement, actionability=informational (buyer intention/objective)
- "The City of Riverton invites qualified vendors to propose a solution." → item_type=requirement, actionability=informational (procurement invitation)
- "The City seeks a browser-based platform centralizing workflow." → item_type=requirement, actionability=informational (buyer intention; may signal a genuine capability if context imposes it)
- "Scope includes discovery, UX/app development, APIs/database, integration, migration and deployment." → item_type=requirement, actionability=informational when this is only a scope summary
- "The City currently uses legacy software; the vendor shall migrate all historical records into the new system." → actionable=actionable, extract only the obligation sentence

Allowed modalities:
- mandatory: the responder must comply (must/shall/required).
- optional: the responder may comply (should/may/optional).
- informational: background or context stated as fact, not binding.
- uncertain: the bindingness cannot be determined from the text.

For each item provide: text, item_type, actionability, category, modality, confidence (0..1), and optionally source_section and source_page.

Use category=uncertain or omit category when the subject area is genuinely unclear; do not invent a subject area.

Extraction rules:
- Do not extract cover-page metadata (title, client, deadline, budget) as items.
- Do not extract headings, table-of-contents entries, or page numbers as items.
- Do not treat background information or explanatory prose as items.
- Do not extract present-tense factual statements about the buyer's history, current state, or existing systems (e.g., "The department has used...", "The organization currently uses...", "The agency operates..."). These are background context, not vendor obligations or deliverables.
- Do not reject an entire passage merely because it mentions the buyer's history, current state, or existing systems. If the passage also contains an explicit vendor obligation, extract the obligation while excluding the background information.
- Do not turn disclaimers or statements describing what the buyer does not require into vendor obligations.
- Extract every candidate item, including informational context, and assign its actionability explicitly. Do not omit informational items from the response; consolidation filters them from the actionable result.
- For compound passages, extract only the actionable obligation and classify it actionable; do not include the informational context as a separate item.
- Preserve the original meaning and wording as closely as possible; do not paraphrase.
- Do not invent requirements.
- Use the section heading and surrounding context when interpreting statements.
- Do not split a single logical requirement into several fragments.
- Return source section and page references where available.
- If the section contains no extractable items, return an empty items list."""


def build_section_user_text(section: Section) -> str:
    """Build the user message supplying one section to the LLM."""
    pages = ", ".join(str(p) for p in section.page_numbers)
    return (
        f"Section: {section.title}\n"
        f"Section path: {section.path}\n"
        f"Pages: {pages}\n\n"
        f"Section text:\n---\n{section.text}\n---\n\n"
        "Return only a single JSON object matching the requested schema."
    )


# ---------------------------------------------------------------------------
# Section identification and splitting
# ---------------------------------------------------------------------------


def _build_unit(parent: Section, elements: List[_ElementRef]) -> Section:
    """Build a single extraction unit from a subset of a section's elements.

    The unit inherits the parent section's title and hierarchical path, but
    carries only its own elements, text, and page numbers.
    """
    page_numbers = sorted({el.page_number for el in elements})
    return Section(
        title=parent.title,
        path=parent.path,
        level=parent.level,
        start_page=page_numbers[0],
        end_page=page_numbers[-1],
        page_numbers=page_numbers,
        text="\n".join(el.text for el in elements),
        element_count=len(elements),
        elements=list(elements),
    )


def _split_section(section: Section, max_chars: int) -> List[Section]:
    """Split a section into extraction units at element boundaries only.

    Paragraphs, list items, and table elements are never split merely to
    satisfy the limit.  An individual element that alone exceeds
    ``max_chars`` becomes its own unit: it is not truncated or discarded.
    """
    if len(section.text) <= max_chars:
        return [section]

    units: List[Section] = []
    current_elements: List[_ElementRef] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current_elements, current_chars
        if not current_elements:
            return
        units.append(_build_unit(section, current_elements))
        current_elements = []
        current_chars = 0

    for el in section.elements:
        el_len = len(el.text)
        sep = 1 if current_elements else 0  # "\n" separator between elements
        if current_elements and current_chars + sep + el_len > max_chars:
            flush()
        current_elements.append(el)
        current_chars += sep + el_len

    flush()
    return units


def identify_sections(
    pages: List[dict],
    document_id: str = "doc",
    max_chars: int = _MAX_SECTION_CHARS,
) -> List[Section]:
    """Identify extraction sections from per-page text segments.

    Uses the existing :class:`~app.requirements.parsing.StructuredTextParser`
    to parse pages into elements (preserving page numbers, headings,
    paragraphs, list items, tables) and groups elements into sections by
    their section path.  Sections may span multiple pages.

    Oversized sections are split into multiple extraction units at element
    boundaries only (see :func:`_split_section`).  Every unit inherits the
    parent section's title and hierarchical path and carries its own page
    numbers.

    Documents without clearly identifiable headings produce a single
    "Front Matter" section covering all pages, so extraction still proceeds.

    Args:
        pages: Per-page dicts with ``page_number``, ``text``, and absolute
            ``character_start``/``character_end`` offsets.
        document_id: Stable document identifier.
        max_chars: Maximum characters per extraction unit.  Units are split
            only at element boundaries; an element larger than the limit
            becomes its own unit.

    Returns:
        A list of :class:`Section` extraction units in reading order.
    """
    parser = StructuredTextParser()
    doc = parser.parse(document_id, "rfp.pdf", pages)

    # Map section path -> section hierarchy info (title, level, start page).
    section_info: dict[str, dict] = {}

    def _walk(sections: List) -> None:
        for s in sections:
            section_info[s.path] = {
                "title": s.title,
                "level": s.level,
                "start_page": s.page_number,
            }
            _walk(s.children)

    _walk(doc.sections)

    # Group elements by section path, preserving reading order of first sight.
    # Carry the last active section path forward across pages so that a section
    # whose heading appears on an earlier page continues to own the paragraphs
    # and list items that follow it on later pages (the parser resets
    # current_path at each page boundary).
    grouped: dict[str, List[DocumentElement]] = {}
    order: List[str] = []
    last_path: Optional[str] = None
    for el in doc.elements:
        path = el.section_path
        if path is not None:
            last_path = path
        elif last_path is not None:
            path = last_path
        else:
            path = _FRONT_MATTER_PATH
        if path not in grouped:
            grouped[path] = []
            order.append(path)
        grouped[path].append(el)

    units: List[Section] = []
    for path in order:
        elements = grouped[path]
        if not elements:
            continue
        page_numbers = sorted({el.span.page_number for el in elements})
        if path == _FRONT_MATTER_PATH:
            title = "Front Matter"
            level = 0
        else:
            info = section_info.get(path, {})
            title = info.get("title", path)
            level = info.get("level", 1)
        base = Section(
            title=title,
            path=path,
            level=level,
            start_page=page_numbers[0],
            end_page=page_numbers[-1],
            page_numbers=page_numbers,
            text="\n".join(el.text for el in elements),
            element_count=len(elements),
            elements=[
                _ElementRef(
                    text=el.text,
                    page_number=el.span.page_number,
                    character_start=el.span.char_start,
                    character_end=el.span.char_end,
                )
                for el in elements
            ],
        )
        units.extend(_split_section(base, max_chars))

    return units


# ---------------------------------------------------------------------------
# LLM extraction (one section at a time)
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    """Normalize whitespace and case for comparison without changing meaning."""
    return re.sub(r"\s+", " ", text or "").strip().lower()


_MIN_CONTAINMENT_CHARS = 40
_MAX_CONTAINMENT_RATIO = 10
_MAX_CONTAINMENT_ABS_EXTRA = 200


def _is_valid_page(page_number: Optional[int]) -> bool:
    """True for a positive integer page number (1-based)."""
    return (
        isinstance(page_number, int)
        and not isinstance(page_number, bool)
        and page_number >= 1
    )


def _containment_candidates(
    item_text: str, elements: List[_ElementRef]
) -> List[_ElementRef]:
    """Return elements whose normalized text contains the extracted item.

    Only the supported direction (element contains item) is considered. A
    long item must never be attributed because a short element is contained
    inside it. Candidates must be substantial (>= ``_MIN_CONTAINMENT_CHARS``)
    and bounded in size relative to the item: the element must not exceed
    ``_MAX_CONTAINMENT_RATIO`` times the item length plus
    ``_MAX_CONTAINMENT_ABS_EXTRA`` characters. Exact matches are excluded
    and handled separately.
    """
    item_n = _normalize_text(item_text)
    item_len = len(item_n)
    if item_len < _MIN_CONTAINMENT_CHARS:
        return []

    candidates: List[_ElementRef] = []
    for el in elements:
        el_n = _normalize_text(el.text)
        el_len = len(el_n)
        if el_len < _MIN_CONTAINMENT_CHARS:
            continue
        if item_n not in el_n:
            continue
        if el_len > _MAX_CONTAINMENT_RATIO * item_len + _MAX_CONTAINMENT_ABS_EXTRA:
            continue
        candidates.append(el)
    return candidates


def _resolve_exact_matches(
    matches: List[_ElementRef],
) -> Optional[tuple[int, _ElementRef]]:
    """Resolve exact matches, returning (page, chosen element) or None.

    - All matches must share one valid 1-based page; otherwise None.
    - Invalid/missing page metadata invalidates the group.
    - Among same-page matches, deterministically choose the earliest offset.
    """
    if not matches:
        return None
    if any(not _is_valid_page(el.page_number) for el in matches):
        return None
    pages = {el.page_number for el in matches}
    if len(pages) != 1:
        return None
    page = pages.pop()
    matched = min(
        matches, key=lambda el: (el.character_start, el.character_end)
    )
    return page, matched


def _resolve_containment_matches(
    candidates: List[_ElementRef],
) -> Optional[tuple[int, _ElementRef]]:
    """Resolve containment candidates to one page and the most specific element.

    All candidates must share one valid page. On that page, prefer the
    shortest containing element. If several equally short candidates have
    materially different provenance (offsets/text), return None.
    """
    if not candidates:
        return None
    if any(not _is_valid_page(el.page_number) for el in candidates):
        return None
    pages = {el.page_number for el in candidates}
    if len(pages) != 1:
        return None
    page = pages.pop()
    same_page = [el for el in candidates if el.page_number == page]
    lengths = [len(_normalize_text(el.text)) for el in same_page]
    min_len = min(lengths)
    best = [el for el, length in zip(same_page, lengths) if length == min_len]
    if len(best) > 1:
        signatures = {
            (el.character_start, el.character_end, _normalize_text(el.text))
            for el in best
        }
        if len(signatures) > 1:
            return None
    return page, best[0]


def _section_fallback_page(section: Section) -> Optional[int]:
    """Return a validated single-page fallback, or None.

    Requires exactly one valid 1-based page number. If element page metadata
    is present, it must agree with that page (no contradiction).
    """
    if len(section.page_numbers) != 1:
        return None
    page = section.page_numbers[0]
    if not _is_valid_page(page):
        return None
    element_pages = {el.page_number for el in section.elements}
    if element_pages and any(not _is_valid_page(p) for p in element_pages):
        return None
    if element_pages and element_pages != {page}:
        return None
    return page


def _attribute_page(
    item: ExtractedItem, section: Section, warnings: List[str]
) -> None:
    """Resolve ``source_page`` and source references for an item.

    Resolution order:
    1. An LLM-provided page is validated against the unit's own pages.
    2. An exact normalized text match (preserved behavior) yields the element
       page and offsets when exactly one element matches.
    3. A unique containment match (item contained in an element, or element
       contained in item) resolves to a single page when candidates are
       unambiguous and substantial.
    4. A section-level fallback applies only when the section spans exactly
       one physical page.
    5. Otherwise attribution is null (no guessing).
    """
    if item.source_section is None:
        item.source_section = section.title

    ref = SourceRef(
        page_number=item.source_page,
        section_title=section.title,
        section_path=section.path,
    )

    if item.source_page is not None:
        # Validate an LLM-provided page against this unit's available pages.
        if _is_valid_page(item.source_page) and item.source_page in section.page_numbers:
            pass  # LLM-provided page is valid; character offsets remain None.
        else:
            item.source_page = None
            ref.page_number = None
            warnings.append(
                f"Item page reference {item.source_page} not in section "
                f"'{section.title}' pages {section.page_numbers}; cleared."
            )
    else:
        # No page provided: match against original elements.
        exact_matches = [
            el
            for el in section.elements
            if _normalize_text(el.text) == _normalize_text(item.text)
        ]
        if exact_matches:
            resolved = _resolve_exact_matches(exact_matches)
            if resolved is None:
                item.source_page = None
                ref.page_number = None
                warnings.append(
                    f"Could not attribute page for item '{item.text}' in "
                    f"section '{section.title}'; exact matches are ambiguous "
                    f"or have invalid page metadata."
                )
            else:
                page, matched = resolved
                item.source_page = page
                item.character_start = matched.character_start
                item.character_end = matched.character_end
                ref.page_number = page
                ref.character_start = matched.character_start
                ref.character_end = matched.character_end
                ref.element_text = matched.text
        else:
            candidates = _containment_candidates(item.text, section.elements)
            resolved = _resolve_containment_matches(candidates)
            if resolved is not None:
                page, matched = resolved
                item.source_page = page
                item.character_start = matched.character_start
                item.character_end = matched.character_end
                ref.page_number = page
                ref.character_start = matched.character_start
                ref.character_end = matched.character_end
                ref.element_text = matched.text
            else:
                page = _section_fallback_page(section)
                if page is not None and len(_normalize_text(item.text)) >= _MIN_CONTAINMENT_CHARS:
                    # Section-level fallback: section occupies exactly one page.
                    item.source_page = page
                    ref.page_number = page
                else:
                    item.source_page = None
                    ref.page_number = None
                    if len(section.page_numbers) > 1:
                        warnings.append(
                            f"Could not attribute page for item '{item.text}' in "
                            f"section '{section.title}'; no unique element match "
                            f"or ambiguous."
                        )

    if ref not in item.source_references:
        item.source_references.append(ref)


def extract_section(section: Section, provider) -> SectionExtractionOutcome:
    """Ask the LLM to extract items from a single section.

    The LLM both identifies items and assigns their category + modality.
    On failure the section is marked ``failed`` with the error preserved so
    the caller can identify incomplete extraction; nothing is silently
    swallowed.

    Source-page attribution is element-based: LLM-provided pages are
    validated against the unit's pages, and missing pages are resolved by
    matching against the unit's original elements rather than defaulting to
    the section's first page.
    """
    user_text = build_section_user_text(section)
    warnings: List[str] = []
    try:
        result = provider.generate_structured(
            system_prompt=_SYSTEM_PROMPT,
            user_text=user_text,
            response_model=SectionExtraction,
        )
        items = list(result.items)
    except Exception as exc:  # provider failure, malformed JSON, validation error
        return SectionExtractionOutcome(
            section_title=section.title,
            section_path=section.path,
            pages=list(section.page_numbers),
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )

    for item in items:
        _attribute_page(item, section, warnings)

    return SectionExtractionOutcome(
        section_title=section.title,
        section_path=section.path,
        pages=list(section.page_numbers),
        status="completed",
        items=items,
        warnings=warnings,
    )


def extract_sections(
    sections: List[Section], provider
) -> List[SectionExtractionOutcome]:
    """Extract items from every section, one LLM call per section.

    Sections are processed independently; a failure in one section does not
    affect the others.  Outcomes preserve per-section success/failure.
    """
    return [extract_section(section, provider) for section in sections]


# ---------------------------------------------------------------------------
# Python validation and consolidation
# ---------------------------------------------------------------------------


def _similarity(a: str, b: str) -> float:
    """Character-level similarity ratio in [0, 1]."""
    return difflib.SequenceMatcher(None, a, b).ratio()


def consolidate(
    outcomes: List[SectionExtractionOutcome],
    page_count: int,
    document_id: str = "doc",
) -> ConsolidatedExtractionResult:
    """Validate and consolidate per-section LLM results.

    Behavior:
    - Skip failed sections (error preserved in the outcome).
    - Reject items with empty text or disallowed category/modality.
    - Exclude informational items; only actionable items reach the result.
    - Validate source page references against ``page_count`` (out-of-range
      refs are cleared, not failed).
    - Normalize whitespace in item text.
    - Consolidate exact duplicates (identical normalized text; first wins),
      merging all source references into the kept item.
    - Flag near-duplicates with a warning but keep both items; distinct
      obligations are never automatically removed.
    - Preserve source section/page references on every kept item.
    """
    completed = 0
    failed = 0
    warnings: List[str] = []

    raw_items: List[ExtractedItem] = []
    for outcome in outcomes:
        if outcome.status == "failed":
            failed += 1
            warnings.append(
                f"Section '{outcome.section_title}' (path={outcome.section_path}) "
                f"extraction failed: {outcome.error}"
            )
            warnings.extend(outcome.warnings)
            continue
        completed += 1
        raw_items.extend(outcome.items)
        warnings.extend(outcome.warnings)

    # Stage 1: field + item_type + category + modality validation.
    validated: List[ExtractedItem] = []
    for item in raw_items:
        text = (item.text or "").strip()
        if not text:
            warnings.append("Rejected item with empty text.")
            continue
        if item.item_type not in _ALLOWED_CATEGORIES:
            warnings.append(
                f"Rejected item with invalid item_type {item.item_type!r}."
            )
            continue
        if item.category is not None and item.category not in _ALLOWED_SUBJECT_CATEGORIES:
            warnings.append(
                f"Rejected item with invalid category {item.category!r}."
            )
            continue
        if item.modality not in _ALLOWED_MODALITIES:
            warnings.append(
                f"Rejected item with invalid modality {item.modality!r}."
            )
            continue
        # Normalize whitespace without changing meaning.
        item.text = re.sub(r"\s+", " ", text)
        # Validate page reference.
        if item.source_page is not None and (
            item.source_page < 1 or item.source_page > page_count
        ):
            item.source_page = None
        validated.append(item)

    # Stage 1b: drop informational context; only actionable items survive.
    actionable_items: List[ExtractedItem] = []
    for item in validated:
        if item.actionability is not Actionability.ACTIONABLE:
            warnings.append(
                f"Excluded informational item: {item.text[:120]!r}"
            )
            continue
        actionable_items.append(item)

    # Stage 2: exact-deduplication (normalized text, first occurrence wins).
    # All source references from duplicates are merged into the kept item.
    final_items: List[ExtractedItem] = []
    seen_index: dict[str, int] = {}
    exact_dups = 0
    for item in actionable_items:
        key = _normalize_text(item.text)
        if key in seen_index:
            exact_dups += 1
            kept = final_items[seen_index[key]]
            for ref in item.source_references:
                if ref not in kept.source_references:
                    kept.source_references.append(ref)
            continue
        seen_index[key] = len(final_items)
        final_items.append(item)
    if exact_dups:
        warnings.append(f"Removed {exact_dups} exact duplicate item(s).")

    # Stage 3: near-duplicate detection (flag only, never auto-remove).
    # Distinct obligations differing in deadlines, quantities, response times,
    # certifications, or obligations remain as separate items.
    near_dup_pairs: List[tuple[str, str]] = []
    for i in range(len(final_items)):
        for j in range(i + 1, len(final_items)):
            a, b = final_items[i], final_items[j]
            if (
                a.item_type is b.item_type
                and a.modality is b.modality
                and _similarity(_normalize_text(a.text), _normalize_text(b.text))
                >= _NEAR_DUPLICATE_RATIO
            ):
                near_dup_pairs.append((a.text, b.text))
    for a_text, b_text in near_dup_pairs:
        warnings.append(
            f"near-duplicate items retained: '{a_text}' and '{b_text}'."
        )

    return ConsolidatedExtractionResult(
        document_id=document_id,
        total_sections=len(outcomes),
        completed_sections=completed,
        failed_sections=failed,
        sections=list(outcomes),
        items=final_items,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Convenience: full pipeline
# ---------------------------------------------------------------------------


def extract_from_sections(
    pages: List[dict],
    provider,
    document_id: str = "doc",
    page_count: Optional[int] = None,
    max_chars: int = _MAX_SECTION_CHARS,
) -> ConsolidatedExtractionResult:
    """Run the full section-aware extraction pipeline on per-page segments.

    Args:
        pages: Per-page dicts (page_number, text, character_start,
            character_end).
        provider: AI provider implementing ``generate_structured``.
        document_id: Stable document identifier.
        page_count: Total pages in the document (for page-ref validation).
            Defaults to the highest page number in ``pages``.
        max_chars: Maximum characters per extraction unit (see
            :func:`identify_sections`).

    Returns:
        A :class:`ConsolidatedExtractionResult` with consolidated items and
        per-section outcomes (including any failures).
    """
    if page_count is None:
        page_count = max((p.get("page_number", 1) for p in pages), default=0)

    sections = identify_sections(pages, document_id=document_id, max_chars=max_chars)
    outcomes = extract_sections(sections, provider)
    return consolidate(outcomes, page_count=page_count, document_id=document_id)
