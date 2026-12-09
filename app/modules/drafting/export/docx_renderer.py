"""DOCX renderer for internal-review RFP draft export (python-docx)."""

from __future__ import annotations

from io import BytesIO

from docx import Document

from app.modules.drafting.export.data import (
    ExportCitation,
    ExportDocument,
    ExportRequirement,
)

_INTERNAL_REVIEW = "INTERNAL REVIEW \u2014 NOT A FINAL SUBMISSION"
_EDITED_MARKER = "MANUALLY EDITED \u2014 NOT RE-VERIFIED"
_UNANSWERED = "No answer generated."
_SOURCE_UNAVAILABLE = "Source details unavailable."


def _add_labelled(doc: Document, label: str, value: str) -> None:
    para = doc.add_paragraph()
    run = para.add_run(f"{label}: ")
    run.bold = True
    para.add_run(value)


def _add_citation(doc: Document, citation: ExportCitation) -> None:
    para = doc.add_paragraph(style="List Bullet")
    if citation.excerpt:
        para.add_run(f"Excerpt: {citation.excerpt}")
    else:
        para.add_run("Excerpt: (not available)")
    details = []
    if citation.source_filename:
        details.append(f"Source: {citation.source_filename}")
    if citation.page_number is not None:
        details.append(f"Page: {citation.page_number}")
    if citation.section_path:
        details.append(f"Section: {citation.section_path}")
    if details:
        doc.add_paragraph("  " + " | ".join(details), style="List Bullet 2")
    elif not citation.source_details_available:
        doc.add_paragraph(f"  {_SOURCE_UNAVAILABLE}", style="List Bullet 2")
    if citation.verified is not None:
        status = "verified" if citation.verified else "not verified"
        line = f"  Verification: {status}"
        if citation.reason:
            line += f" ({citation.reason})"
        doc.add_paragraph(line, style="List Bullet 2")


def _add_requirement(doc: Document, req: ExportRequirement) -> None:
    doc.add_heading(f"Requirement {req.requirement_key}", level=1)
    doc.add_paragraph(req.requirement_text)

    if req.answer_is_edited:
        marker = doc.add_paragraph()
        run = marker.add_run(_EDITED_MARKER)
        run.bold = True
        if req.original_draft_answer is not None:
            doc.add_heading("Original generated answer", level=2)
            doc.add_paragraph(req.original_draft_answer)
        doc.add_paragraph(
            "The original generated answer and its verification/compliance "
            "metadata are shown below; they apply to the original answer, not "
            "the edited text."
        )

    doc.add_heading("Effective answer", level=2)
    if req.answered:
        doc.add_paragraph(req.effective_answer or "")
    else:
        doc.add_paragraph(_UNANSWERED)

    if req.compliance_status or req.compliance_rationale:
        doc.add_heading("Compliance (original answer)", level=2)
        _add_labelled(doc, "Status", req.compliance_status or "(not available)")
        if req.compliance_rationale:
            _add_labelled(doc, "Rationale", req.compliance_rationale)

    if req.integrity or req.review_notes:
        doc.add_heading("Composition integrity & review (original answer)", level=2)
        _add_labelled(doc, "Integrity", req.integrity or "(not available)")
        for note in req.review_notes:
            doc.add_paragraph(note, style="List Bullet")

    if req.citations:
        doc.add_heading("Citations & source references (original answer)", level=2)
        for citation in req.citations:
            _add_citation(doc, citation)


def render_docx(document: ExportDocument) -> bytes:
    """Render an :class:`ExportDocument` to DOCX bytes."""
    doc = Document()

    banner = doc.add_paragraph()
    banner_run = banner.add_run(_INTERNAL_REVIEW)
    banner_run.bold = True

    doc.add_heading(document.rfp_title or "Untitled RFP", level=0)
    if document.issuing_organization:
        _add_labelled(doc, "Issuing organization", document.issuing_organization)
    _add_labelled(doc, "RFP ID", document.rfp_id)
    _add_labelled(doc, "Document ID", document.doc_id)
    _add_labelled(doc, "Export date", document.export_date.isoformat())

    for req in document.requirements:
        _add_requirement(doc, req)

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
