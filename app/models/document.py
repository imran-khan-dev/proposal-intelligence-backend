"""Document SQLAlchemy model."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import DateTime, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base

if TYPE_CHECKING:
    from app.models.document_chunk import DocumentChunk
    from app.models.rfp import Rfp


class Document(Base):
    """Document model for storing document metadata."""

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        nullable=False,
        index=True,
    )
    doc_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    # Distinguishes document categories sharing the same workspace-scoped
    # vector store (e.g. ``"rfp"`` vs ``"company_knowledge"``).  Requirement
    # drafting only retrieves ``company_knowledge`` documents.
    source_type: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="rfp",
        server_default="rfp",
        index=True,
    )
    title: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    lifecycle_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="active",
        server_default="active",
        index=True,
    )
    # Document lifecycle status. Defaults to ``"active"`` so newly ingested
    # documents are immediately discoverable. Soft-delete timestamps record
    # when a document was trashed, when its retention expires, and when it was
    # permanently deleted.
    lifecycle_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="active",
        server_default="active",
        index=True,
    )
    trashed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    retention_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    permanently_deleted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Relationships
    chunks: Mapped[list["DocumentChunk"]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    rfp: Mapped[Optional["Rfp"]] = relationship(
        "Rfp",
        back_populates="document",
        uselist=False,
    )

    def __repr__(self) -> str:
        return f"<Document(id={self.id}, workspace_id={self.workspace_id}, doc_id={self.doc_id})>"
