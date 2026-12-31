#!/usr/bin/env python
"""Run production section-aware extraction on the real benchmark source PDFs
(DeltaTech, Burke, Meriden) with incremental checkpointing and resume.

Each section result is checkpointed immediately after its extraction attempt.
Completed sections are resumed without calling the provider again; failed
sections are recorded separately and remain retryable.  Checkpoints are bound
to the source PDF hash, provider, model and evaluation configuration, and
incompatible or stale checkpoints are rejected rather than silently reused.

All outputs are written under a new unique run directory in
tests/eval_dataset/rfp_benchmark_v1/runs/.  Checkpoint data lives under
<run_dir>/checkpoints/<document_id>/ and final aggregate outputs under
<run_dir>/results/.  Existing baseline run directories are never touched.

This module is evaluation-harness only: it does not modify production
extraction functions, the LiteLLM provider, prompts, or Pydantic schemas.
"""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import fitz

backend_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(backend_root))

# Load .env before importing factory (real provider only).
from dotenv import load_dotenv
load_dotenv(backend_root / ".env")

from tests.fixtures import rfp_fixtures as fx  # noqa: E402  (kept for backwards compatibility)
from app.modules.rfp.section_extraction import (
    ExtractedItem,
    SectionExtractionOutcome,
    consolidate,
    identify_sections,
    extract_section,
)  # noqa: E402
from app.ai.factory import get_rfp_provider  # noqa: E402
from tests.eval_dataset.rfp_benchmark_v1.harness_validation.checkpointing import (  # noqa: E402
    build_config,
    config_compatible,
    extract_document_with_checkpoints,
    load_section_checkpoints,
    outcome_from_checkpoint,
    retry_failed_sections,
    save_section_checkpoint,
    section_key_for,
)

BENCHMARK_DIR = backend_root / "tests" / "eval_dataset" / "rfp_benchmark_v1"
MANIFEST_PATH = BENCHMARK_DIR / "manifest.json"
RUNS_DIR = BENCHMARK_DIR / "runs"
DEFAULT_MAX_CHARS = 7000
DEFAULT_DATASET_VERSION = "rfp_benchmark_v1"


# ---------------------------------------------------------------------------
# Serialization (preserved for backwards compatibility)
# ---------------------------------------------------------------------------


def serialize_item(item) -> dict:
    return {
        "text": item.text,
        "item_type": item.item_type.value if hasattr(item.item_type, 'value') else str(item.item_type),
        "category": item.category.value if item.category and hasattr(item.category, 'value') else (str(item.category) if item.category else None),
        "modality": item.modality.value if hasattr(item.modality, 'value') else str(item.modality),
        "confidence": item.confidence,
        "source_section": item.source_section,
        "source_page": item.source_page,
        "character_start": item.character_start,
        "character_end": item.character_end,
        "source_references": [
            {
                "page_number": ref.page_number,
                "section_title": ref.section_title,
                "section_path": ref.section_path,
                "character_start": ref.character_start,
                "character_end": ref.character_end,
                "element_text": getattr(ref, 'element_text', None),
            }
            for ref in item.source_references
        ],
        "uncertainty_notes": getattr(item, 'uncertainty_notes', []),
    }


def serialize_outcome(outcome) -> dict:
    return {
        "section_title": outcome.section_title,
        "section_path": outcome.section_path,
        "pages": outcome.pages,
        "status": outcome.status,
        "error": outcome.error,
        "warnings": outcome.warnings,
        "items": [serialize_item(item) for item in outcome.items],
    }


# ---------------------------------------------------------------------------
# PDF / manifest helpers
# ---------------------------------------------------------------------------


def load_manifest(manifest_path=MANIFEST_PATH) -> dict:
    with open(manifest_path, encoding="utf-8") as f:
        return json.load(f)


def iter_source_pdfs(manifest=None, backend_root=backend_root):
    if manifest is None:
        manifest = load_manifest()
    for filename, expected_hash in manifest["source_files"].items():
        pdf_path = backend_root / filename
        yield filename, pdf_path, expected_hash


def extract_pages_from_pdf(pdf_path) -> list:
    doc = fitz.open(pdf_path)
    pages = []
    for i, p in enumerate(doc):
        pages.append({
            "page_number": i + 1,
            "text": p.get_text(),
            "character_start": 0,
            "character_end": len(p.get_text()),
        })
    return pages


# ---------------------------------------------------------------------------
# Run directory management
# ---------------------------------------------------------------------------


def new_run_dir(runs_dir=RUNS_DIR):
    """Create a new unique run directory.  Existing runs are never touched."""
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    run_id = f"{stamp}_{str(uuid.uuid4())[:8]}"
    run_dir = runs_dir / run_id
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    return run_dir, run_id


def save_json_atomic(path, record) -> None:
    from tests.eval_dataset.rfp_benchmark_v1.harness_validation.checkpointing import _atomic_write_json
    _atomic_write_json(str(path), record)


def save_run_meta(run_dir, run_id, provider_name, model_name, config, document_infos) -> Path:
    meta = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat() + "Z",
        "provider": provider_name,
        "model": model_name,
        "config": config,
        "documents": document_infos,
    }
    path = Path(run_dir) / "run_meta.json"
    save_json_atomic(path, meta)
    return path


# ---------------------------------------------------------------------------
# Core per-document checkpointed extraction
# ---------------------------------------------------------------------------


def _serialize_result(result) -> dict:
    return {
        "document_id": result.document_id,
        "total_sections": result.total_sections,
        "completed_sections": result.completed_sections,
        "failed_sections": result.failed_sections,
        "incomplete": result.incomplete,
        "total_items_extracted": len(result.items),
        "warnings": result.warnings,
        "sections": [serialize_outcome(o) for o in result.sections],
        "items": [serialize_item(item) for item in result.items],
    }


def save_document_result(run_dir, document_id, result) -> Path:
    result_path = Path(run_dir) / "results" / f"{document_id}.json"
    save_json_atomic(result_path, _serialize_result(result))
    return result_path


def process_pages(
    pages,
    document_id,
    source_hash,
    provider,
    provider_name,
    model_name,
    output_dir,
    max_chars=DEFAULT_MAX_CHARS,
    dataset_version=DEFAULT_DATASET_VERSION,
    retry_failed=False,
):
    """Checkpointed extraction of one document from in-memory pages.

    Returns ``(result, keyed, output_dir)``.  Each section is checkpointed
    immediately after its attempt; completed sections are resumed on repeat
    calls without re-calling the provider.  When ``retry_failed`` is true,
    failed sections are retried (recording retry attempts separately).
    """
    config = build_config(source_hash, provider_name, model_name, max_chars, dataset_version)
    result, outcomes, keyed = extract_document_with_checkpoints(
        pages, document_id, provider, str(output_dir), config, max_chars=max_chars
    )
    if retry_failed:
        retry_failed_sections(
            pages, document_id, provider, str(output_dir), config, keyed,
            max_chars=max_chars,
        )
        # Rebuild the result so it reflects any retried outcomes.
        cps = load_section_checkpoints(str(output_dir), document_id)
        refreshed = []
        for key, section in keyed:
            rec = cps.get(key)
            if rec and rec.get("status") == "completed" and config_compatible(rec, config):
                refreshed.append(outcome_from_checkpoint(section, rec))
            else:
                # Keep the last known outcome for this section.
                for o in outcomes:
                    if o.section_title == section.title and o.section_path == section.path:
                        refreshed.append(o)
                        break
        page_count = max((p.get("page_number", 1) for p in pages), default=0)
        result = consolidate(refreshed, page_count=page_count, document_id=document_id)
    return result, keyed, str(output_dir)


def process_document(
    pdf_path,
    document_id,
    source_hash,
    provider,
    provider_name,
    model_name,
    output_dir,
    max_chars=DEFAULT_MAX_CHARS,
    dataset_version=DEFAULT_DATASET_VERSION,
    retry_failed=False,
):
    pages = extract_pages_from_pdf(pdf_path)
    return process_pages(
        pages, document_id, source_hash, provider, provider_name, model_name,
        output_dir, max_chars=max_chars, dataset_version=dataset_version,
        retry_failed=retry_failed,
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


async def main(resume_dir=None):
    provider = get_rfp_provider()
    provider_name = provider.__class__.__name__
    model_name = provider._model if hasattr(provider, '_model') else 'unknown'
    print(f"Provider: {provider_name}")
    print(f"Model: {model_name}")

    manifest = load_manifest()
    config = build_config(
        source_hash="", provider_name=provider_name, model_name=model_name,
        max_chars=DEFAULT_MAX_CHARS, dataset_version=DEFAULT_DATASET_VERSION,
    )

    if resume_dir:
        run_dir = Path(resume_dir)
        run_id = run_dir.name
        print(f"Resuming run directory: {run_dir}")
    else:
        run_dir, run_id = new_run_dir()
        print(f"New run directory: {run_dir}")

    document_infos = []
    for filename, pdf_path, source_hash in iter_source_pdfs(manifest):
        print(f"\nProcessing {filename} (sha256={source_hash[:12]}...)")
        config["source_hash"] = source_hash
        result, _keyed, output_dir = process_document(
            pdf_path, filename, source_hash, provider, provider_name, model_name,
            run_dir, max_chars=DEFAULT_MAX_CHARS,
            dataset_version=DEFAULT_DATASET_VERSION,
        )
        save_document_result(run_dir, filename, result)
        document_infos.append({
            "filename": filename,
            "source_hash": source_hash,
            "total_sections": result.total_sections,
            "completed_sections": result.completed_sections,
            "failed_sections": result.failed_sections,
            "incomplete": result.incomplete,
            "checkpoint_dir": str(Path(output_dir) / "checkpoints" / filename),
            "result_file": f"results/{filename}.json",
        })
        print(f"  sections={result.total_sections} completed={result.completed_sections} "
              f"failed={result.failed_sections}")

    save_run_meta(run_dir, run_id, provider_name, model_name, config, document_infos)
    print(f"\nRun complete. Run ID: {run_id}")
    print(f"Directory: {run_dir}")
    return run_dir


if __name__ == "__main__":
    asyncio.run(main())
