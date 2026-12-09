"""PDF renderer for internal-review RFP draft export (reportlab)."""

from __future__ import annotations

from io import BytesIO
from typing import List

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

from app.modules.drafting.export.data import (
    ExportCitation,
    ExportDocument,
    ExportRequirement,
)

_INTERNAL_REVIEW = "INTERNAL REVIEW \u2014 NOT A FINAL SUBMISSION"
_EDITED_MARKER = "MANUALLY EDITED \u2014 NOT RE-VERIFIED"
_UNANSWERED = "No answer generated."
_SOURCE_UNAVAILABLE = "Source details unavailable."


def _esc(value: object) -> str:
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _styles():
    base = getSampleStyleSheet()
    styles = {
        "banner": ParagraphStyle(
            "banner",
            parent=base["Normal"],
            textColor=colors.red,
            fontName="Helvetica-Bold",
            fontSize=11,
            spaceAfter=10,
        ),
        "title": base["Title"],
        "h1": base["Heading1"],
        "h2": base["Heading2"],
        "normal": base["Normal"],
        "edited": ParagraphStyle(
            "edited",
            parent=base["Normal"],
            textColor=colors.red,
            fontName="Helvetica-Bold",
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["Normal"],
            leftIndent=0.25 * inch,
            spaceAfter=2,
        ),
    }
    return styles


def _labelled(styles, label: str, value: str) -> Paragraph:
    return Paragraph(f"<b>{_esc(label)}:</b> {_esc(value)}", styles["normal"])


def _citation_flowables(citation: ExportCitation, styles) -> List:
    flow = [Paragraph(f"<b>Excerpt:</b> {_esc(citation.excerpt or '(not available)')}", styles["bullet"])]
    details = []
    if citation.source_filename:
        details.append(f"Source: {citation.source_filename}")
    if citation.page_number is not None:
        details.append(f"Page: {citation.page_number}")
    if citation.section_path:
        details.append(f"Section: {citation.section_path}")
    if details:
        flow.append(Paragraph(_esc(" | ".join(details)), styles["bullet"]))
    elif not citation.source_details_available:
        flow.append(Paragraph(_esc(_SOURCE_UNAVAILABLE), styles["bullet"]))
    if citation.verified is not None:
        status = "verified" if citation.verified else "not verified"
        line = f"Verification: {status}"
        if citation.reason:
            line += f" ({citation.reason})"
        flow.append(Paragraph(_esc(line), styles["bullet"]))
    return flow


def _requirement_flowables(req: ExportRequirement, styles) -> List:
    flow = [
        Paragraph(f"Requirement {_esc(req.requirement_key)}", styles["h1"]),
        Paragraph(_esc(req.requirement_text), styles["normal"]),
    ]
    if req.answer_is_edited:
        flow.append(Paragraph(_EDITED_MARKER, styles["edited"]))
        if req.original_draft_answer is not None:
            flow.append(Paragraph("Original generated answer", styles["h2"]))
            flow.append(Paragraph(_esc(req.original_draft_answer), styles["normal"]))
        flow.append(
            Paragraph(
                _esc(
                    "The original generated answer and its verification/compliance "
                    "metadata are shown below; they apply to the original answer, "
                    "not the edited text."
                ),
                styles["normal"],
            )
        )
    flow.append(Paragraph("Effective answer", styles["h2"]))
    flow.append(
        Paragraph(_esc(req.effective_answer) if req.answered else _UNANSWERED, styles["normal"])
    )
    if req.compliance_status or req.compliance_rationale:
        flow.append(Paragraph("Compliance (original answer)", styles["h2"]))
        flow.append(_labelled(styles, "Status", req.compliance_status or "(not available)"))
        if req.compliance_rationale:
            flow.append(_labelled(styles, "Rationale", req.compliance_rationale))
    if req.integrity or req.review_notes:
        flow.append(Paragraph("Composition integrity & review (original answer)", styles["h2"]))
        flow.append(_labelled(styles, "Integrity", req.integrity or "(not available)"))
        for note in req.review_notes:
            flow.append(Paragraph(_esc(note), styles["bullet"]))
    if req.citations:
        flow.append(Paragraph("Citations & source references (original answer)", styles["h2"]))
        for citation in req.citations:
            flow.extend(_citation_flowables(citation, styles))
    flow.append(Spacer(1, 0.15 * inch))
    return flow


def render_pdf(document: ExportDocument) -> bytes:
    """Render an :class:`ExportDocument` to PDF bytes."""
    styles = _styles()
    story: List = [
        Paragraph(_INTERNAL_REVIEW, styles["banner"]),
        Paragraph(_esc(document.rfp_title or "Untitled RFP"), styles["title"]),
        _labelled(styles, "Issuing organization", document.issuing_organization or "(not available)"),
        _labelled(styles, "RFP ID", document.rfp_id),
        _labelled(styles, "Document ID", document.doc_id),
        _labelled(styles, "Export date", document.export_date.isoformat()),
        Spacer(1, 0.15 * inch),
    ]
    for req in document.requirements:
        story.extend(_requirement_flowables(req, styles))

    buffer = BytesIO()
    pdf = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        title=document.rfp_title or "RFP Draft Export",
        author="RFP Analyzer",
    )
    pdf.build(story)
    return buffer.getvalue()
