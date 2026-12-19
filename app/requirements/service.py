"""Requirement extraction service.

Orchestrates the pipeline:

    stored chunks (or page segments)
        -> reconstruct normalized pages (reusing ingestion source refs)
        -> structured parse
        -> requirement extraction + hybrid classification
        -> persist requirements + run status

The service is persistence-agnostic (takes a
:class:`~app.requirements.repository.RequirementRepository`) and
provider-optional (LLM classification is best-effort).  No background-job
infrastructure is used: extraction runs inline within the request and the run
record captures status/errors for later reporting.
"""

from __future__ import annotations

import logging
import uuid
from typing import List, Optional

from app.requirements.extraction import (
    ExtractedRequirement,
    extract_requirements,
)
from app.requirements.parsing import (
    StructuredTextParser,
    reconstruct_pages_from_chunks,
)
from app.requirements.repository import RequirementRepository
from app.requirements.schema import (
    BulkSaveRequest,
    BulkSaveResponse,
    ConflictResponse,
    ExtractionRunRecord,
    NoOpSaveResponse,
    RequirementRecord,
    RequirementSetItemInput,
    RequirementSetItemResponse,
    RequirementSetResponse,
)

logger = logging.getLogger(__name__)

_parser = StructuredTextParser()


async def extract_from_pages(
    doc_id: str,
    filename: str,
    pages: List[dict],
    repo: RequirementRepository,
    provider=None,
    document_id: Optional[uuid.UUID] = None,
    rfp_id: Optional[uuid.UUID] = None,
    run_id: Optional[str] = None,
) -> tuple[ExtractionRunRecord, List[ExtractedRequirement], List[str]]:
    """Parse, extract, and persist requirements from page segments.

    Returns:
        ``(run_record, requirements, warnings)``.

    If ``run_id`` is provided, the run is expected to already exist
    (created during the analysis claim transaction) and is reused instead of
    creating a new one.
    """
    if run_id is not None:
        run = ExtractionRunRecord(
            run_id=run_id,
            doc_id=doc_id,
            rfp_id=str(rfp_id) if rfp_id is not None else None,
            status="running",
            requirement_count=0,
            errors=[],
        )
    else:
        run = await repo.create_run(doc_id, rfp_id=rfp_id)
    try:
        doc = _parser.parse(doc_id, filename, pages)
        requirements = extract_requirements(doc, provider=provider)
        await repo.save_requirements(
            run.run_id,
            doc_id,
            requirements,
            document_id=document_id,
            rfp_id=rfp_id,
        )
        await repo.complete_run(run.run_id, len(requirements))
        run.status = "completed"
        run.requirement_count = len(requirements)
        return run, requirements, list(doc.extraction_warnings)
    except Exception as exc:  # noqa: BLE001 - record and re-raise as failure
        logger.exception("Requirement extraction failed for doc %s", doc_id)
        errors = [f"{type(exc).__name__}: {exc}"]
        await repo.fail_run(run.run_id, errors)
        run.status = "failed"
        run.errors = errors
        raise


async def extract_from_chunks(
    doc_id: str,
    chunks: List[dict],
    repo: RequirementRepository,
    provider=None,
    filename: Optional[str] = None,
    document_id: Optional[uuid.UUID] = None,
    rfp_id: Optional[uuid.UUID] = None,
    run_id: Optional[str] = None,
) -> tuple[ExtractionRunRecord, List[ExtractedRequirement], List[str]]:
    """Reconstruct pages from stored chunks, then extract requirements.

    Reuses the source references captured at ingestion; the original file is
    not re-read.

    If ``run_id`` is provided, the run is expected to already exist
    (created during the analysis claim transaction) and is reused instead of
    creating a new one.
    """
    pages = reconstruct_pages_from_chunks(chunks)
    if not pages:
        raise ValueError(
            f"No usable source references found for document '{doc_id}'"
        )
    if filename is None:
        filename = _first_source_filename(chunks) or doc_id
    return await extract_from_pages(
        doc_id=doc_id,
        filename=filename,
        pages=pages,
        repo=repo,
        provider=provider,
        document_id=document_id,
        rfp_id=rfp_id,
        run_id=run_id,
    )


def _first_source_filename(chunks: List[dict]) -> Optional[str]:
    for c in chunks:
        name = c.get("source_filename")
        if name:
            return name
    return None


async def list_requirements(
    doc_id: str,
    repo: RequirementRepository,
) -> List[RequirementRecord]:
    """Return the requirements for a document's latest run."""
    return await repo.list_requirements(doc_id)


async def get_status(
    doc_id: str,
    repo: RequirementRepository,
) -> Optional[ExtractionRunRecord]:
    """Return the latest extraction run status for a document, or ``None``."""
    return await repo.get_latest_run(doc_id)


async def list_requirements_for_rfp(
    rfp_id: uuid.UUID,
    repo: RequirementRepository,
) -> List[RequirementRecord]:
    """Return requirements associated with an RFP."""
    return await repo.list_requirements_for_rfp(rfp_id)


async def get_requirement_for_rfp(
    rfp_id: uuid.UUID,
    requirement_key: str,
    repo: RequirementRepository,
) -> Optional[RequirementRecord]:
    """Return a single requirement for an RFP, or ``None``."""
    return await repo.get_requirement_for_rfp(rfp_id, requirement_key)


async def get_active_requirement_set(
    rfp_id: uuid.UUID,
    repo: RequirementRepository,
) -> Optional[dict]:
    """Return the active RequirementSet for an RFP, or None."""
    return await repo.get_active_requirement_set(rfp_id)


async def create_requirement_set_from_extraction(
    rfp_id: uuid.UUID,
    extraction_run_id: uuid.UUID,
    repo: RequirementRepository,
) -> Optional[dict]:
    """Create RequirementSet v1 from a completed extraction run.

    Only creates a set if no active set already exists (idempotent).
    Returns the created set dict, or None if an active set already exists.
    """
    # Fetch requirements from the completed extraction run.
    # We need to query requirements by run_id. Use the repo's internal
    # query through the active set path: since no active set exists yet,
    # we need to get requirements directly from the extraction run.
    # The repository doesn't expose a direct "get requirements by run_id"
    # method, so we use the Requirement model through the session.
    # For now, we delegate to the repository which will need to support
    # this. We'll use a simpler approach: the caller passes the items.
    # This method is called from _finalize_rfp_success which has access
    # to the requirements that were just persisted.
    raise NotImplementedError(
        "create_requirement_set_from_extraction requires items to be passed "
        "directly; use create_requirement_set_from_items instead"
    )


async def create_requirement_set_from_items(
    rfp_id: uuid.UUID,
    version: int,
    items: List[dict],
    source_extraction_run_id: Optional[uuid.UUID] = None,
    is_active: bool = False,
    repo: RequirementRepository = None,
) -> dict:
    """Create a RequirementSet with items."""
    return await repo.create_requirement_set(
        rfp_id=rfp_id,
        version=version,
        items=items,
        source_extraction_run_id=source_extraction_run_id,
        is_active=is_active,
    )


async def _validate_bulk_save_items(
    items: List[RequirementSetItemInput],
    rfp_id: uuid.UUID,
    repo: RequirementRepository,
) -> None:
    """Validate bulk save items for consistency and ownership."""
    seen_keys: set[str] = set()
    seen_positions: set[int] = set()

    for item in items:
        # Duplicate key check within the request.
        if item.requirement_key in seen_keys:
            raise ValueError(
                f"Duplicate requirement_key '{item.requirement_key}' in save request"
            )
        seen_keys.add(item.requirement_key)

        # Duplicate position check within the request.
        if item.position in seen_positions:
            raise ValueError(
                f"Duplicate position {item.position} in save request"
            )
        seen_positions.add(item.position)

        # Origin-specific validation.
        if item.origin == "ai_extracted":
            if item.source_requirement_id is None:
                raise ValueError(
                    f"Item '{item.requirement_key}' with origin='ai_extracted' "
                    "requires a source_requirement_id"
                )
            # Validate that source_requirement_id belongs to the same RFP
            # and to a completed extraction run.
            if not await repo.validate_source_requirement(
                rfp_id, item.source_requirement_id
            ):
                raise ValueError(
                    f"Item '{item.requirement_key}' with origin='ai_extracted' "
                    f"references source_requirement_id {item.source_requirement_id} "
                    "that does not belong to this RFP or is not from a "
                    "completed extraction run."
                )
        elif item.origin == "user_added":
            if item.source_requirement_id is not None:
                raise ValueError(
                    f"Item '{item.requirement_key}' with origin='user_added' "
                    "must have source_requirement_id=NULL"
                )
            # User-added items should use usr- keys.
            if not item.requirement_key.startswith("usr-"):
                raise ValueError(
                    f"User-added item key '{item.requirement_key}' must start with 'usr-'"
                )


async def bulk_save_requirements(
    rfp_id: uuid.UUID,
    request: BulkSaveRequest,
    repo: RequirementRepository,
) -> BulkSaveResponse | NoOpSaveResponse:
    """Atomically save a complete requirement set as a new version.

    Performs full replacement: the request contains the complete desired
    state of the requirement set.  Creates a new version atomically.
    """
    # Validate items.
    await _validate_bulk_save_items(request.items, rfp_id, repo)

    # Check for identical save (no-op).
    active_set = await repo.get_active_requirement_set(rfp_id)
    if active_set is not None:
        existing_items = active_set.get("items", [])
        if _items_equivalent(existing_items, request.items):
            return NoOpSaveResponse(
                requirement_set_id=active_set["requirement_set_id"],
                rfp_id=uuid.UUID(active_set["rfp_id"]),
                version=active_set["version"],
                is_active=active_set["is_active"],
                item_count=active_set["item_count"],
                created_at=active_set["created_at"],
                no_op=True,
                items=[
                    RequirementSetItemResponse(
                        id=uuid.UUID(str(item["id"])) if "id" in item else uuid.uuid4(),
                        requirement_key=item["requirement_key"],
                        text=item["text"],
                        modality=item["modality"],
                        category=item["category"],
                        item_type=item.get("item_type"),
                        source_references=item.get("source_references", []),
                        origin=item["origin"],
                        source_requirement_id=(
                            uuid.UUID(str(item["source_requirement_id"]))
                            if item.get("source_requirement_id")
                            else None
                        ),
                        position=item.get("position", 0),
                        is_deleted=item.get("is_deleted", False),
                        created_at=item.get("created_at", ""),
                    )
                    for item in existing_items
                ],
            )

    # Convert input items to dict format for the repository.
    items_dict = [
        {
            "requirement_key": item.requirement_key,
            "text": item.text,
            "modality": item.modality.value,
            "category": item.category.value,
            "item_type": item.item_type,
            "source_references": [
                ref.model_dump() if hasattr(ref, "model_dump") else ref
                for ref in item.source_references
            ],
            "origin": item.origin,
            "source_requirement_id": item.source_requirement_id,
            "position": item.position,
            "is_deleted": item.is_deleted,
        }
        for item in request.items
    ]

    # Delegate to repository (handles locking, version validation, transaction).
    result = await repo.bulk_save_requirements(
        rfp_id=rfp_id,
        expected_version=request.expected_version,
        items=items_dict,
    )

    return BulkSaveResponse(
        requirement_set_id=uuid.UUID(result["requirement_set_id"]),
        rfp_id=uuid.UUID(result["rfp_id"]),
        version=result["version"],
        is_active=result["is_active"],
        item_count=result["item_count"],
        created_at=result["created_at"],
        items=[
            RequirementSetItemResponse(
                id=uuid.UUID(str(item["id"])),
                requirement_key=item["requirement_key"],
                text=item["text"],
                modality=item["modality"],
                category=item["category"],
                item_type=item.get("item_type"),
                source_references=item.get("source_references", []),
                origin=item["origin"],
                source_requirement_id=(
                    uuid.UUID(str(item["source_requirement_id"]))
                    if item.get("source_requirement_id")
                    else None
                ),
                position=item.get("position", 0),
                is_deleted=item.get("is_deleted", False),
                created_at=item.get("created_at", ""),
            )
            for item in result.get("items", [])
        ],
    )


def _items_equivalent(
    existing: List[dict],
    new_items: List[RequirementSetItemInput],
) -> bool:
    """Check if two item collections are equivalent (no-op save)."""
    if len(existing) != len(new_items):
        return False
    # Sort by position for comparison.
    existing_sorted = sorted(existing, key=lambda x: x.get("position", 0))
    new_sorted = sorted(new_items, key=lambda x: x.position)
    for old_item, new_item in zip(existing_sorted, new_sorted):
        if (
            old_item.get("requirement_key") != new_item.requirement_key
            or old_item.get("text") != new_item.text
            or old_item.get("modality") != new_item.modality.value
            or old_item.get("category") != new_item.category.value
            or old_item.get("item_type") != new_item.item_type
            or old_item.get("origin") != new_item.origin
            or old_item.get("position") != new_item.position
            or old_item.get("is_deleted") != new_item.is_deleted
        ):
            return False
    return True
