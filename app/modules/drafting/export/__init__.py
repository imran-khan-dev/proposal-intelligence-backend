"""RFP draft export package: normalized data + DOCX/PDF renderers."""

from __future__ import annotations

from enum import Enum

from app.modules.drafting.export.data import (
    ExportCitation,
    ExportDocument,
    ExportError,
    ExportRequirement,
    RfpNotFoundError,
    UnsupportedFormatError,
    build_export_document,
)
from app.modules.drafting.export.docx_renderer import render_docx
from app.modules.drafting.export.pdf_renderer import render_pdf

DOCX_MEDIA_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
PDF_MEDIA_TYPE = "application/pdf"


class ExportFormat(str, Enum):
    """Supported export formats."""

    DOCX = "docx"
    PDF = "pdf"


def parse_format(value: str) -> ExportFormat:
    """Normalize a raw ``format`` query value, raising on unsupported input."""
    normalized = (value or "").strip().lower()
    if normalized == ExportFormat.DOCX.value:
        return ExportFormat.DOCX
    if normalized == ExportFormat.PDF.value:
        return ExportFormat.PDF
    raise UnsupportedFormatError(value)


def render_export(
    document: ExportDocument, export_format: ExportFormat
) -> tuple[bytes, str, str]:
    """Render ``document`` to ``(bytes, media_type, extension)``."""
    if export_format is ExportFormat.PDF:
        return render_pdf(document), PDF_MEDIA_TYPE, "pdf"
    return render_docx(document), DOCX_MEDIA_TYPE, "docx"


__all__ = [
    "ExportCitation",
    "ExportDocument",
    "ExportError",
    "ExportFormat",
    "ExportRequirement",
    "RfpNotFoundError",
    "UnsupportedFormatError",
    "build_export_document",
    "parse_format",
    "render_export",
    "render_docx",
    "render_pdf",
    "DOCX_MEDIA_TYPE",
    "PDF_MEDIA_TYPE",
]
