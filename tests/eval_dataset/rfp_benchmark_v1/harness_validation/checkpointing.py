"""Checkpointing helpers for the evaluation harness (harness only).

Persists per-section extraction results incrementally so a baseline run can be
interrupted and resumed without repeating successfully completed provider
calls.  Each checkpoint is bound to a source document, a stable section
identifier, and an evaluation configuration (source PDF hash, provider, model
and extraction settings).  Incompatible or stale checkpoints are rejected
rather than silently reused.

All write operations are atomic (temp file + os.replace) so partial writes
cannot corrupt an existing checkpoint.  Failed sections are recorded
separately and remain retryable; retry attempts are appended to the attempt
history and never overwrite the original failure record.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# Configuration keys that must match for a checkpoint to be reused on resume.
CONFIG_KEYS = ("source_hash", "provider", "model", "max_chars", "dataset_version")

DEFAULT_MAX_CHARS = 7000
DEFAULT_DATASET_VERSION = "rfp_benchmark_v1"


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _checkpoint_dir(output_dir: str, document_id: str) -> str:
    d = os.path.join(output_dir, "checkpoints", document_id)
    os.makedirs(d, exist_ok=True)
    return d


def _section_checkpoint_path(output_dir: str, document_id: str, section_key: str) -> str:
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in section_key)
    return os.path.join(_checkpoint_dir(output_dir, document_id), safe + ".json")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def build_config(
    source_hash: str,
    provider_name: str,
    model_name: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    dataset_version: str = DEFAULT_DATASET_VERSION,
) -> dict:
    """Build the evaluation configuration bound to every checkpoint."""
    return {
        "source_hash": source_hash,
        "provider": provider_name,
        "model": model_name,
        "max_chars": int(max_chars),
        "dataset_version": dataset_version,
    }


def config_compatible(record: Optional[dict], config: dict) -> bool:
    """Return True only if the checkpoint record matches the current config.

    A record is incompatible (and must not be reused) when any configuration
    field differs, when the record is missing, or when it carries no config
    at all.  Legacy records that store config fields at the top level are
    also accepted for comparison.
    """
    if not isinstance(record, dict):
        return False
    rec_cfg = record.get("config")
    if not isinstance(rec_cfg, dict):
        rec_cfg = record
    for key in CONFIG_KEYS:
        if rec_cfg.get(key) != config.get(key):
            return False
    return True


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------


def _atomic_write_json(path: str, record: dict) -> None:
    """Write JSON to ``path`` atomically via a temp file and os.replace."""
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".ckpt_tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Section identifiers
# ---------------------------------------------------------------------------


def section_key_for(section: Any, split_ordinal: int = 0) -> str:
    """Stable checkpoint key for a section.

    Uses the section's dotted path (a semantic, hierarchical identifier) rather
    than list position, so re-ordering or adding/removing sections does not
    invalidate existing checkpoints.  ``split_ordinal`` disambiguates multiple
    extraction units produced by splitting one logical section; it is derived
    deterministically from the unit's position within its section, never from
    a global list index.
    """
    base = getattr(section, "path", "") or getattr(section, "title", "") or "section"
    if split_ordinal:
        base = f"{base}::u{split_ordinal}"
    return base


# ---------------------------------------------------------------------------
# Read / write
# ---------------------------------------------------------------------------


def save_section_checkpoint(
    output_dir: str,
    document_id: str,
    section_key: str,
    section: Any,
    outcome: Any,
    attempt: Optional[dict] = None,
    config: Optional[dict] = None,
) -> str:
    """Save (or append to) the checkpoint for one section.

    Attempts are accumulated: an original attempt and any later retry attempts
    are all preserved, so retrying never overwrites the original failure
    history.  The write is atomic.
    """
    path = _section_checkpoint_path(output_dir, document_id, section_key)
    record: dict = {
        "document_id": document_id,
        "section_key": section_key,
        "section_title": getattr(outcome, "section_title", None),
        "section_path": getattr(section, "path", None),
        "start_page": getattr(section, "start_page", None),
        "end_page": getattr(section, "end_page", None),
        "pages": list(getattr(outcome, "pages", [])),
        "status": getattr(outcome, "status", None),
        "items": [_item_to_dict(i) for i in getattr(outcome, "items", [])],
        "error": getattr(outcome, "error", None),
        "warnings": list(getattr(outcome, "warnings", [])),
        "completed_at": datetime.now(timezone.utc).isoformat() + "Z",
        "attempts": [],
        "config": config or {},
    }
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                prev = json.load(f)
            if isinstance(prev, dict):
                record["attempts"] = list(prev.get("attempts", []))
        except Exception:
            record["attempts"] = []
    if attempt is not None:
        record["attempts"].append(dict(attempt))
    elif not record["attempts"]:
        record["attempts"].append(
            {
                "status": record["status"],
                "error": record["error"],
                "timestamp": record["completed_at"],
                "attempt": "original",
            }
        )
    _atomic_write_json(path, record)
    return path


def load_section_checkpoint(output_dir: str, document_id: str, section_key: str) -> Optional[dict]:
    """Load the checkpoint record for one section, or None if absent/invalid."""
    path = _section_checkpoint_path(output_dir, document_id, section_key)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        return rec if isinstance(rec, dict) else None
    except Exception:
        return None


def load_section_checkpoints(output_dir: str, document_id: str) -> dict:
    """Load all checkpoint records for a document, keyed by section key."""
    d = _checkpoint_dir(output_dir, document_id)
    out: dict = {}
    if not os.path.isdir(d):
        return out
    for fn in os.listdir(d):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(d, fn), encoding="utf-8") as f:
                rec = json.load(f)
            if isinstance(rec, dict) and rec.get("section_key"):
                out[rec["section_key"]] = rec
        except Exception:
            continue
    return out


def is_section_completed(output_dir: str, document_id: str, section_key: str) -> bool:
    rec = load_section_checkpoint(output_dir, document_id, section_key)
    return bool(rec and rec.get("status") == "completed")


# ---------------------------------------------------------------------------
# Outcome reconstruction
# ---------------------------------------------------------------------------


def outcome_from_checkpoint(section: Any, record: dict) -> Any:
    """Reconstruct a minimal SectionExtractionOutcome from a checkpoint record.

    Used on resume so completed sections do not call the provider again.
    """
    from app.modules.rfp.section_extraction import ExtractedItem, SectionExtractionOutcome

    items = [
        ExtractedItem(**{k: v for k, v in it.items() if k in ExtractedItem.model_fields})
        for it in record.get("items", [])
    ]
    return SectionExtractionOutcome(
        section_title=record.get("section_title") or getattr(section, "title", ""),
        section_path=record.get("section_path") or getattr(section, "path", ""),
        pages=list(record.get("pages", []) or getattr(section, "page_numbers", [])),
        status=record.get("status", "completed"),
        items=items,
        warnings=list(record.get("warnings", [])),
        error=record.get("error"),
    )


def _item_to_dict(item: Any) -> dict:
    return {
        "text": getattr(item, "text", None),
        "item_type": item.item_type.value if getattr(item, "item_type", None) is not None and hasattr(item.item_type, "value") else str(getattr(item, "item_type", None)),
        "actionability": item.actionability.value if getattr(item, "actionability", None) is not None and hasattr(item.actionability, "value") else str(getattr(item, "actionability", None)),
        "category": item.category.value if getattr(item, "category", None) is not None and hasattr(item.category, "value") else (str(item.category) if getattr(item, "category", None) is not None else None),
        "modality": item.modality.value if getattr(item, "modality", None) is not None and hasattr(item.modality, "value") else str(getattr(item, "modality", None)),
        "confidence": getattr(item, "confidence", None),
        "source_section": getattr(item, "source_section", None),
        "source_page": getattr(item, "source_page", None),
        "character_start": getattr(item, "character_start", None),
        "character_end": getattr(item, "character_end", None),
        "source_references": [
            {
                "page_number": ref.page_number,
                "section_title": ref.section_title,
                "section_path": ref.section_path,
                "character_start": ref.character_start,
                "character_end": ref.character_end,
                "element_text": getattr(ref, "element_text", None),
            }
            for ref in getattr(item, "source_references", [])
        ],
        "uncertainty_notes": list(getattr(item, "uncertainty_notes", [])),
    }


# ---------------------------------------------------------------------------
# Document-level extraction with resume
# ---------------------------------------------------------------------------


def extract_document_with_checkpoints(
    pages: List[dict],
    document_id: str,
    provider: Any,
    output_dir: str,
    config: dict,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> tuple:
    """Extract a document section-by-section with checkpointing and resume.

    Returns ``(result, outcomes, keyed_sections)``.  Completed sections are
    resumed from checkpoints without calling the provider; failed sections are
    recorded and left retryable.  Each section result is checkpointed
    immediately after its extraction attempt.
    """
    from app.modules.rfp.section_extraction import (
        SectionExtractionOutcome,
        consolidate,
        extract_section,
        identify_sections,
    )

    sections = identify_sections(pages, document_id=document_id, max_chars=max_chars)
    # Assign stable keys: section path plus a deterministic split ordinal so
    # split units of one logical section get distinct checkpoints.
    seen: dict = {}
    keyed: List[tuple] = []
    for section in sections:
        ordinal = seen.get(section.path, 0)
        seen[section.path] = ordinal + 1
        key = section_key_for(section, split_ordinal=ordinal if ordinal else 0)
        keyed.append((key, section))

    cps = load_section_checkpoints(output_dir, document_id)
    outcomes: List[Any] = []
    for key, section in keyed:
        rec = cps.get(key)
        if rec and rec.get("status") == "completed" and config_compatible(rec, config):
            outcomes.append(outcome_from_checkpoint(section, rec))
            continue
        attempt_ts = datetime.now(timezone.utc).isoformat() + "Z"
        outcome = extract_section(section, provider)
        attempt = {
            "status": outcome.status,
            "error": outcome.error,
            "timestamp": attempt_ts,
            "attempt": "original",
        }
        save_section_checkpoint(
            output_dir, document_id, key, section, outcome,
            attempt=attempt, config=config,
        )
        outcomes.append(outcome)

    page_count = max((p.get("page_number", 1) for p in pages), default=0)
    result = consolidate(outcomes, page_count=page_count, document_id=document_id)
    return result, outcomes, keyed


def retry_failed_sections(
    pages: List[dict],
    document_id: str,
    provider: Any,
    output_dir: str,
    config: dict,
    keyed: List[tuple],
    max_chars: int = DEFAULT_MAX_CHARS,
) -> List[Any]:
    """Retry every failed section for a document.

    Only sections whose checkpoint status is ``failed`` and whose config is
    still compatible are retried.  Successful sections are never reprocessed.
    Each retry attempt is appended to the attempt history (recorded separately
    from the original attempt).
    """
    from app.modules.rfp.section_extraction import extract_section

    cps = load_section_checkpoints(output_dir, document_id)
    retried: List[Any] = []
    for key, section in keyed:
        rec = cps.get(key)
        if not rec or rec.get("status") != "failed":
            continue
        if not config_compatible(rec, config):
            continue
        attempt_ts = datetime.now(timezone.utc).isoformat() + "Z"
        outcome = extract_section(section, provider)
        attempt = {
            "status": outcome.status,
            "error": outcome.error,
            "timestamp": attempt_ts,
            "attempt": "retry",
        }
        save_section_checkpoint(
            output_dir, document_id, key, section, outcome,
            attempt=attempt, config=config,
        )
        retried.append(outcome)
    return retried
