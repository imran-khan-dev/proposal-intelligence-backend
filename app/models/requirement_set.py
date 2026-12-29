"""Requirement set SQLAlchemy models.

RequirementSet is a versioned, approved collection of requirements for one RFP.
RequirementSetItem is an immutable snapshot of one requirement within a
specific set version. These records are the authoritative editable values
used by drafting; Requirement remains an immutable AI extraction record.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text as sa_text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base

if TYPE_CHECKING:
    from app.models.extraction_run import ExtractionRun
    from app.models.requirement import Requirement


class RequirementSet(Base):
    """A versioned, user-approved collection of requirements for one RFP.

    Exactly one active set may exist per RFP, enforced by a partial unique
    index on (rfp_id) WHERE is_active = true.  New versions are created
    through bulk save or adoption; the previous active set is deactivated
    atomically within the same transaction.
    """

    __tablename__ = "requirement_sets"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    rfp_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("rfps.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default="false",
    )
    source_extraction_run_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("extraction_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    item_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default="0",
    )
    backfilled_by_migration: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default="false",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    items: Mapped[list["RequirementSetItem"]] = relationship(
        "RequirementSetItem",
        back_populates="requirement_set",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="RequirementSetItem.position",
    )

    __table_args__ = (
        UniqueConstraint(
            "rfp_id",
            "version",
            name="uq_requirement_set_rfp_version",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<RequirementSet(id={self.id}, rfp_id={self.rfp_id}, "
            f"version={self.version}, is_active={self.is_active})>"
        )


class RequirementSetItem(Base):
    """One immutable requirement snapshot within a RequirementSet version.

    This is the authoritative editable record used by drafting.  Fields
    reflect the user-approved values at the time the set version was saved.
    ``source_requirement_id`` links back to the original AI extraction row
    (when origin is ``ai_extracted``) but is NULL for user-added items.
    """

    __tablename__ = "requirement_set_items"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    requirement_set_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("requirement_sets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    requirement_key: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )
    modality: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )
    category: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    item_type: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
    )
    source_references: Mapped[list] = mapped_column(
        "source_references",
        JSONB,
        nullable=False,
        default=list,
    )
    origin: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
    )
    source_requirement_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("requirements.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    position: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default="0",
    )
    is_deleted: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default="false",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    requirement_set: Mapped["RequirementSet"] = relationship(
        "RequirementSet",
        back_populates="items",
    )
    source_requirement: Mapped[Optional["Requirement"]] = relationship(
        "Requirement",
        foreign_keys=[source_requirement_id],
    )

    __table_args__ = (
        UniqueConstraint(
            "requirement_set_id",
            "requirement_key",
            name="uq_requirement_set_item_set_key",
        ),
        Index(
            "uq_requirement_set_item_source_req",
            "requirement_set_id",
            "source_requirement_id",
            unique=True,
            postgresql_where=sa_text("source_requirement_id IS NOT NULL"),
        ),
        CheckConstraint(
            "origin IN ('ai_extracted', 'user_added')",
            name="ck_requirement_set_item_origin",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<RequirementSetItem(id={self.id}, key={self.requirement_key}, "
            f"origin={self.origin}, position={self.position})>"
        )
